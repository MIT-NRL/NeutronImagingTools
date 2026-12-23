"""Scientific integration of real TIFF sources and atomic Zarr checkpoints."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import threading

import numpy as np
import pytest
import tifffile

from neutron_imaging_tools import workflow_runner as runner
from neutron_imaging_tools.merging import combine_images
from neutron_imaging_tools.workflow import StageStore, default_recipe


@pytest.fixture
def recipe(tmp_path):
    result = default_recipe()
    for role, count, level in (("white", 2, 110), ("dark", 2, 10)):
        paths = []
        for index in range(count):
            path = (
                tmp_path
                / f"{'WhiteField' if role == 'white' else 'DarkField'}-{index}.tif"
            )
            tifffile.imwrite(path, np.full((10, 12), level, dtype=np.uint16))
            paths.append(str(path))
        result["input"][f"{role}_files"] = paths
    paths = []
    for index in range(6):
        path = tmp_path / f"projection-{index}.tif"
        tifffile.imwrite(
            path,
            np.full((10, 12), 30 + index * 10, dtype=np.uint16),
            description=f"SampleTheta1_VAL = {index * 60.0}; DetectorPixelSize = 50",
        )
        paths.append(str(path))
    result["input"]["projection_files"] = paths
    return result


@pytest.mark.parametrize("method,expected", [("gridrec", 5.2), ("fbp", 5.7), ("sirt", 5.7)])
def test_preview_converts_pixel_center_for_selected_tomopy_kernel(recipe, tmp_path, monkeypatch, method, expected):
    tomopy = pytest.importorskip("tomopy")
    run_dir = tmp_path / "preview"
    recipe["geometry"]["center"] = 5.2
    recipe["reconstruction"].update(backend="tomopy", method=method)
    runner.run_recipe(recipe, run_dir=run_dir, until="prepare")
    calls = []

    def reconstruct(data, angles, *, center, **options):
        calls.append((center, options["algorithm"]))
        width = data.shape[-1]
        return np.zeros((1, width, width), np.float32)

    monkeypatch.setattr(tomopy, "recon", reconstruct)
    payload = runner.preview_recipe(recipe, run_dir, [4])
    assert calls == [(expected, method)]
    assert payload["geometry"]["center"] == 5.2


def test_later_preparation_stages_use_workers_and_preserve_results(recipe, tmp_path, monkeypatch):
    from neutron_imaging_tools import resources

    monkeypatch.setattr(resources, "detect_local_limits", lambda: {
        "cpus": 2, "memory_gb": 3, "memory_bytes": 3 * 1024**3, "allocation_bytes": 3 * 1024**3,
    })
    recipe["preparation"].update(ring_method="sorting", denoise="median")
    messages = []
    outputs = []
    for workers in (1, 2):
        recipe["execution"]["cpus"] = workers
        run_dir = tmp_path / str(workers)
        progress = lambda _, message: messages.append(message)
        runner.prepare_recipe(recipe, run_dir=run_dir, progress=progress)
        stage = runner.attenuation_stage(recipe, run_dir, progress=progress)
        outputs.append(stage["projections"][:])
    np.testing.assert_array_equal(*outputs)
    for prefix in ("Normalized", "Ring correction", "Denoising", "Attenuation"):
        assert any(msg.startswith(prefix) and "2 workers" in msg for msg in messages)


def test_gpu_bm3d_full_preparation_uses_one_device_and_precedes_attenuation(recipe, tmp_path, monkeypatch):
    from neutron_imaging_tools import denoising

    calls, progress = [], []
    recipe["preparation"].update(denoise="bm3d_gpu", denoise_params={"sigma": .02, "chunk_size": 512})

    def fake_denoise(image, method, params, **_kwargs):
        calls.append((method, params, threading.get_ident()))
        return image + np.float32(.05)

    monkeypatch.setattr(denoising, "denoise_image", fake_denoise)
    runner.prepare_recipe(recipe, run_dir=tmp_path, progress=lambda _, message: progress.append(message))
    store = StageStore(tmp_path / "checkpoints")
    source = store.open_stage("normalized")["projections"][:]
    prepared = store.open_stage("preprocessed")["projections"][:]
    np.testing.assert_array_equal(prepared, source + np.float32(.05))
    np.testing.assert_array_equal(store.open_stage(runner.PREPARED_ATTENUATION)["projections"][:],
                                  -np.log(prepared))
    assert calls == [("bm3d_gpu", {"sigma": .02, "chunk_size": 512}, threading.get_ident())] * len(source)
    assert len([message for message in progress if "1 CUDA GPU" in message]) == len(source)


def test_geometry_trials_reuse_prepared_attenuation(recipe, tmp_path, monkeypatch):
    from neutron_imaging_tools import reconstruction

    run_dir = tmp_path / "reuse-attenuation"
    runner.run_recipe(recipe, run_dir=run_dir, until="prepare")
    store = StageStore(run_dir / "checkpoints")
    transmission = store.open_stage("preprocessed")["projections"][:]
    prepared = store.open_stage(runner.PREPARED_ATTENUATION, parent="preprocessed", verify_data=True)
    np.testing.assert_array_equal(
        prepared["projections"][:], -np.log(np.maximum(transmission, np.float32(1e-6)))
    )
    assert "geometry" not in prepared.attrs["metadata"]
    path = store.stage_path(runner.PREPARED_ATTENUATION)
    identity = store.manifest(runner.PREPARED_ATTENUATION)["identity"]

    def unexpected_write(*args, **kwargs):
        pytest.fail("A geometry edit rewrote attenuation")

    monkeypatch.setattr(runner, "_write_attenuation", unexpected_write)
    monkeypatch.setattr(
        runner, "_leap_setup", lambda recipe, run_dir, group: (None, runner._attenuation_info(recipe, group))
    )
    monkeypatch.setattr(
        reconstruction, "reconstruct_leap_chunk",
        lambda model, data, **kwargs: SimpleNamespace(
            recon_core=data[:1, kwargs["slice_start"], :][:, None, :]
        ),
    )
    for center, tilt in ((4.5, 0.8), (5.2, -2.1)):
        recipe["geometry"].update(center=center, roll_deg=tilt, correction="model")
        messages = []
        payload = runner.preview_recipe(recipe, run_dir, [4], progress=lambda _, message: messages.append(message))
        assert "Opening saved attenuation checkpoint…" in messages
        assert payload["geometry"]["center"] == center
        assert payload["geometry"]["roll_deg"] == tilt
        np.testing.assert_array_equal(payload["images"][0], prepared["projections"][0, 4:5])
        assert store.manifest(path.name)["identity"] == identity
    assert sorted(p.name for p in store.root.glob("attenuation-*")) == [path.name]


def test_leap_comparison_previews_a_contiguous_padded_slab(recipe, tmp_path, monkeypatch):
    from neutron_imaging_tools import reconstruction

    runner.prepare_recipe(recipe, run_dir=tmp_path)
    recipe["reconstruction"].update(
        method="RWLS + TV", num_iter=8, pad_each=2, preconditioner="SARR",
        regularization={"beta": 10, "delta": .001},
    )
    monkeypatch.setattr(
        runner, "_leap_setup", lambda recipe, run_dir, group: (None, runner._attenuation_info(recipe, group))
    )
    calls = []

    def chunk(model, data, **kwargs):
        calls.append(kwargs)
        start, count = kwargs["slice_start"], kwargs["chunk_size"]
        return SimpleNamespace(recon_core=np.asarray(data[0, start:start + count])[..., None])

    monkeypatch.setattr(reconstruction, "reconstruct_leap_chunk", chunk)
    result = runner.preview_recipe(recipe, tmp_path, [3, 4, 5], contiguous=True)
    assert result["rows"] == [3, 4, 5]
    assert len(result["images"]) == 3
    assert len(calls) == 1
    call = calls[0]
    assert (call["slice_start"], call["chunk_size"], call["pad_each"]) == (3, 3, 2)
    assert (call["iterative_method"], call["num_iter"], call["preconditioner"]) == ("RWLS", 8, "SARR")
    assert callable(call["filters"])
    with pytest.raises(ValueError, match="consecutive rows"):
        runner.preview_recipe(recipe, tmp_path, [3, 5], contiguous=True)


def test_older_preparation_creates_native_attenuation_on_first_use(recipe, tmp_path):
    import shutil

    runner.prepare_recipe(recipe, run_dir=tmp_path)
    store = StageStore(tmp_path / "checkpoints")
    shutil.rmtree(store.stage_path(runner.PREPARED_ATTENUATION))
    recipe["geometry"].update(center=4.7, roll_deg=1.2, correction="model")
    group = runner.attenuation_stage(recipe, tmp_path)
    assert runner._attenuation_info(recipe, group)["geometry"]["roll_deg"] == 1.2
    assert store.manifest(runner.PREPARED_ATTENUATION)["parent"] == store.manifest("preprocessed")["identity"]


def test_resampled_roll_still_interpolates_transmission_before_attenuation(recipe, tmp_path):
    from neutron_imaging_tools.advanced import correct_detector_roll

    path = recipe["input"]["projection_files"][0]
    with tifffile.TiffFile(path) as source:
        frame = source.asarray().astype(np.float32)
        description = source.pages[0].description
    frame[:, :5] += 10
    tifffile.imwrite(path, frame, description=description)
    runner.prepare_recipe(recipe, run_dir=tmp_path)
    store = StageStore(tmp_path / "checkpoints")
    transmission = store.open_stage("preprocessed")["projections"][0:1]
    recipe["geometry"].update(center=4.7, roll_deg=5.0, correction="resample")
    geometry = recipe["geometry"]
    deskewed, info = correct_detector_roll(
        transmission, geometry["roll_deg"], center=geometry["center"], crop=True,
        pixel_width=geometry["pixel_size_mm"],
        pixel_height=geometry.get("pixel_height_mm", geometry["pixel_size_mm"]),
    )
    group = runner.attenuation_stage(recipe, tmp_path)
    assert runner._attenuation_info(recipe, group)["crop_offset"] == info["crop_offset"]
    np.testing.assert_array_equal(group["projections"][0:1], -np.log(np.maximum(deskewed, 1e-6)))
    assert store.manifest(runner._attenuation_name(recipe))["parent"] == store.manifest("preprocessed")["identity"]


def test_geometry_cache_replacement_preserves_native_and_volume_parents(recipe, tmp_path):
    runner.prepare_recipe(recipe, run_dir=tmp_path)
    store = StageStore(tmp_path / "checkpoints")
    recipe["geometry"].update(center=4.7, roll_deg=5.0, correction="resample")
    first = runner._attenuation_name(recipe)
    group = runner.attenuation_stage(recipe, tmp_path)
    original = np.asarray(group["projections"])
    recipe["geometry"]["roll_deg"] = 6.0
    second = runner._attenuation_name(recipe)
    runner.attenuation_stage(recipe, tmp_path)
    assert not store.stage_path(first).exists()
    assert store.stage_path(second).exists()
    assert store.stage_path(runner.PREPARED_ATTENUATION).exists()

    # A saved reconstruction or slab still needs its attenuation parent.
    store.write_stage("chunk-protected", {"volume": np.zeros((1, 2, 2), np.float32)}, {}, parent=second)
    recipe["geometry"]["roll_deg"] = 5.0
    np.testing.assert_array_equal(runner.attenuation_stage(recipe, tmp_path)["projections"][:], original)
    assert store.stage_path(second).exists()
    recipe["geometry"]["roll_deg"] = 7.0
    third = runner._attenuation_name(recipe)
    runner.attenuation_stage(recipe, tmp_path)
    assert not store.stage_path(first).exists()
    assert store.stage_path(second).exists()
    assert store.stage_path(third).exists()
    assert runner.prune_geometry_attenuation(tmp_path, third) == []
    with pytest.raises(ValueError, match="saved reconstruction or slab"):
        runner.delete_geometry_attenuation(tmp_path, second)
    with pytest.raises(ValueError, match="geometry-specific"):
        runner.delete_geometry_attenuation(tmp_path, runner.PREPARED_ATTENUATION)
    runner.delete_geometry_attenuation(tmp_path, third)
    assert not store.stage_path(third).exists()
    assert store.stage_path(second).exists()
    assert runner.attenuation_stage(recipe, tmp_path)["projections"].shape[0] > 0
    assert store.stage_path(third).exists()


def test_gridrec_batches_match_serial_trials_including_border(recipe, tmp_path, monkeypatch):
    pytest.importorskip("tomopy")
    from neutron_imaging_tools import resources

    monkeypatch.setattr(resources, "detect_local_limits", lambda: {
        "cpus": 3, "memory_gb": 3, "memory_bytes": 3 * 1024**3, "allocation_bytes": 3 * 1024**3,
    })
    for i, path in enumerate(recipe["input"]["projection_files"]):
        frame = np.full((10, 12), 45, np.float32)
        frame[:, 3 + i % 2:8] -= np.arange(10, dtype=np.float32)[:, None]
        tifffile.imwrite(path, frame, description=f"SampleTheta1_VAL = {i * 30}")
    run_dir = tmp_path / "gridrec"
    recipe["reconstruction"].update(backend="tomopy", method="gridrec")
    recipe["execution"]["cpus"] = 1
    runner.prepare_recipe(recipe, run_dir=run_dir)
    rows = [6, 3, 0, 3]
    serial = runner.preview_recipe(recipe, run_dir, rows)["images"]
    recipe["execution"]["cpus"] = 3
    parallel = runner.preview_recipe(recipe, run_dir, rows)["images"]
    np.testing.assert_array_equal(parallel, serial)


def test_tiff_metadata_selection_crop_binning_normalization_and_resume(
    recipe, tmp_path, monkeypatch
):
    recipe["loading"].update(
        crop=[2, 10, 2, 12], binning=[2, 2], stride=2, max_projections=3
    )
    run_dir = tmp_path / "prepared"
    summary = runner.run_recipe(recipe, run_dir=run_dir, until="prepare")
    assert summary["shape"] == [3, 4, 5]
    assert summary["angles_deg"] == [0, 120, 240]
    store = StageStore(run_dir / "checkpoints")
    assert {stage["name"] for stage in store.list_stages()} == {
        runner.PREPARED_ATTENUATION,
        "references",
        "normalized",
        "preprocessed",
    }
    refs = store.open_stage("references", verify_data=True)
    np.testing.assert_array_equal(refs["white"][:], 110)
    np.testing.assert_array_equal(refs["dark"][:], 10)
    normalized = store.open_stage("normalized", verify_data=True)
    for index, expected in enumerate((0.2, 0.4, 0.6)):
        np.testing.assert_array_equal(
            normalized["projections"][index],
            np.full((4, 5), expected, dtype=np.float32),
        )
    np.testing.assert_array_equal(
        store.open_stage("preprocessed")["projections"][:], normalized["projections"][:]
    )
    assert normalized.attrs["metadata"]["angle_source"].startswith("TIFF explicit")
    assert runner.discover_dataset(tmp_path)["pixel_size_mm"] == pytest.approx(0.05)
    monkeypatch.setattr(
        runner, "_read", lambda *args, **kwargs: pytest.fail("resume reread raw images")
    )
    changed_resources = copy.deepcopy(recipe)
    changed_resources["execution"]["cpus"] = 2
    runner.run_recipe(changed_resources, run_dir=run_dir, until="prepare")
    request_paths = [
        path
        for path in (run_dir / "requests").glob("*.json")
        if not path.name.endswith(".environment.json")
    ]
    assert len(request_paths) == 2
    requests = [json.loads(path.read_text()) for path in request_paths]
    assert sorted(request["execution"]["cpus"] for request in requests) == [2, 10]
    assert json.loads((run_dir / "run-status.json").read_text())["state"] == "completed"


def test_implicit_shared_calibration_can_reconstruct_from_explicit_checkpoint(recipe, tmp_path):
    options = recipe["preparation"]["outliers"]
    options.update(enabled=True, threshold_mode="shared")
    runner.prepare_recipe(recipe, run_dir=tmp_path)
    options.pop("threshold_mode")
    recipe["geometry"]["center"] = 6
    assert runner.attenuation_stage(recipe, tmp_path)["projections"].shape[0] > 0
    options["threshold_mode"] = "per_image"
    with pytest.raises(ValueError, match="preparation changed"):
        runner.attenuation_stage(recipe, tmp_path)


def test_prepare_rejects_scientific_mismatch_and_missing_white(recipe, tmp_path):
    run_dir = tmp_path / "run"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    changed = copy.deepcopy(recipe)
    changed["preparation"]["outliers"]["enabled"] = True
    with pytest.raises(ValueError, match="identity mismatch"):
        runner.prepare_recipe(changed, run_dir=run_dir)
    with pytest.raises(FileExistsError):
        runner.prepare_recipe(recipe, run_dir=run_dir, resume=False)
    changed["input"]["white_files"] = []
    with pytest.raises(ValueError, match="white"):
        runner.prepare_recipe(changed, run_dir=tmp_path / "missing-white")


@pytest.mark.parametrize("filter_raw", [False, True])
def test_prepare_white_only(recipe, tmp_path, filter_raw):
    recipe["input"]["dark_files"] = []
    recipe["preparation"]["outliers"]["enabled"] = filter_raw
    run_dir = tmp_path / "white-only"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    store = StageStore(run_dir / "checkpoints")
    assert store.manifest("references")["metadata"]["dark_correction_applied"] is False
    assert store.manifest("normalized")["metadata"]["normalization"] == "sample/white"
    np.testing.assert_allclose(store.open_stage("normalized")["projections"][0], 30 / 110)
    runner.prepare_recipe(recipe, run_dir=run_dir)


def test_prepare_memory_budget_rejects_before_decoding_acquisition(
    recipe, tmp_path, monkeypatch
):
    recipe["execution"]["memory_gb"] = 1
    recipe["input"]["angles_deg"] = [index * 60.0 for index in range(6)]
    monkeypatch.setattr(
        runner, "tiff_metadata", lambda *_: {"shape": [32768, 32768], "dtype": "uint16"}
    )
    monkeypatch.setattr(
        runner,
        "_read",
        lambda *a, **k: pytest.fail("oversized acquisition was decoded"),
    )
    with pytest.raises(MemoryError, match="Preparation needs.*effective budget"):
        runner.prepare_recipe(recipe, run_dir=tmp_path / "oversized")
    assert not (tmp_path / "oversized" / "checkpoints" / "normalized").exists()


def test_local_preparation_records_effective_caps_without_mutating_request(
    recipe, tmp_path, monkeypatch
):
    from neutron_imaging_tools import resources

    monkeypatch.setattr(
        resources,
        "detect_local_limits",
        lambda: {"cpus": 1, "memory_gb": 2, "memory_bytes": 2 * 1024**3},
    )
    original = copy.deepcopy(recipe)
    runner.prepare_recipe(recipe, run_dir=tmp_path / "capped")
    from neutron_imaging_tools.workflow import load_recipe

    prepared = load_recipe(tmp_path / "capped" / "prepared-recipe.json")
    assert prepared["execution"]["cpus"] == 1
    assert prepared["execution"]["memory_gb"] == 2
    assert recipe == original


def test_explicit_angles_and_missing_or_duplicate_metadata_rejected(recipe, tmp_path):
    for path in recipe["input"]["projection_files"]:
        tifffile.imwrite(path, np.full((10, 12), 60, dtype=np.uint16))
    with pytest.raises(ValueError, match="angle metadata"):
        runner.prepare_recipe(recipe, run_dir=tmp_path / "missing-angles")
    recipe["input"]["angles_deg"] = [0, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="distinct"):
        runner.prepare_recipe(recipe, run_dir=tmp_path / "duplicate-angles")
    recipe["input"]["angles_deg"] = [0, 60, 120, 180, 240, 300]
    summary = runner.prepare_recipe(recipe, run_dir=tmp_path / "explicit-angles")
    assert summary["angles_deg"] == recipe["input"]["angles_deg"]


def test_cancel_preserves_completed_references_and_resume(recipe, tmp_path):
    event = threading.Event()
    run_dir = tmp_path / "run"

    def progress(fraction, message):
        if message.startswith("Normalized"):
            event.set()

    with pytest.raises(Exception, match="canceled|cancelled|Canceled|Cancelled"):
        runner.run_recipe(
            recipe,
            run_dir=run_dir,
            until="prepare",
            progress=progress,
            cancel_event=event,
        )
    store = StageStore(run_dir / "checkpoints")
    assert [stage["name"] for stage in store.list_stages()] == ["references"]
    assert json.loads((run_dir / "run-status.json").read_text())["state"] == "canceled"
    event.clear()
    runner.run_recipe(recipe, run_dir=run_dir, until="prepare", cancel_event=event)
    assert len(store.list_stages()) == 4


def test_mocked_leap_chunk_indices_attenuation_identity_and_resume(
    recipe, tmp_path, monkeypatch
):
    from neutron_imaging_tools import reconstruction

    run_dir = tmp_path / "run"
    recipe["reconstruction"].update(
        z_range=[2, 8], chunk_size=4, pad_each=3, preconditioner="SQS"
    )
    calls = []

    def setup(recipe, directory, group):
        _, height, width = group["projections"].shape
        return SimpleNamespace(
            get_numZ=lambda: height, get_numY=lambda: width, get_numX=lambda: width
        ), {}

    def chunk(model, data, **kwargs):
        assert not isinstance(data, np.ndarray), (
            "whole projection stack must remain lazy"
        )
        calls.append(kwargs)
        start, count = kwargs["slice_start"], kwargs["chunk_size"]
        volume = np.broadcast_to(
            np.arange(start, start + count, dtype=np.float32)[:, None, None],
            (count, model.get_numY(), model.get_numX()),
        ).copy()
        return SimpleNamespace(recon_core=volume)

    monkeypatch.setattr(runner, "_leap_setup", setup)
    monkeypatch.setattr(reconstruction, "reconstruct_leap_chunk", chunk)
    summary = runner.run_recipe(recipe, run_dir=run_dir)
    assert [
        (call["slice_start"], call["chunk_size"], call["pad_each"]) for call in calls
    ] == [(2, 4, 3), (6, 2, 3)]
    assert all(call["preconditioner"] == "SQS" for call in calls)
    store = StageStore(run_dir / "checkpoints")
    result = store.open_stage(summary["stage"], verify_data=True)
    np.testing.assert_array_equal(
        result["volume"][:, 0, 0], np.arange(2, 8, dtype=np.float32)
    )
    attenuation_name = runner._attenuation_name(recipe)
    attenuation = store.open_stage(attenuation_name, verify_data=True)
    np.testing.assert_allclose(
        attenuation["projections"][0], -np.log(np.float32(0.2)), rtol=0, atol=0
    )
    assert (
        store.manifest(summary["stage"])["parent"]
        == store.manifest(attenuation_name)["identity"]
    )
    assert runner.run_recipe(recipe, run_dir=run_dir)["resumed"]
    assert len(calls) == 2

    from neutron_imaging_tools.checkpoint_retention import keep_final_preparation

    assert keep_final_preparation(run_dir)["cleared"]
    with monkeypatch.context() as context:
        def unexpected_source_read(*_args, **_kwargs):
            pytest.fail("A retained reconstruction must use its final snapshot")

        context.setattr(runner, "_read", unexpected_source_read)
        context.setattr(runner, "_fingerprints", unexpected_source_read)
        assert runner.run_recipe(recipe, run_dir=run_dir)["resumed"]
        assert len(calls) == 2
        changed_preparation = copy.deepcopy(recipe)
        changed_preparation["preparation"]["denoise"] = "nlm"
        with pytest.raises(ValueError, match="Preparation settings changed"):
            runner.run_recipe(changed_preparation, run_dir=run_dir)
    changed = copy.deepcopy(recipe)
    changed["reconstruction"]["chunk_size"] = 3
    alternative = runner.reconstruct_recipe(changed, run_dir)
    assert alternative["stage"] != summary["stage"]
    assert (
        store.manifest(alternative["stage"])["parent"]
        == store.manifest(summary["stage"])["parent"]
    )

    # A volume committed before native attenuation was shared remains resumable.
    legacy_name = runner._geometry_attenuation_name(recipe)
    store.write_stage(
        legacy_name,
        {key: np.asarray(attenuation[key]) for key in ("projections", "angles_deg")},
        {"geometry": recipe["geometry"]}, parent="preprocessed",
    )
    volume, volume_metadata = np.asarray(result["volume"]), dict(result.attrs["metadata"])
    assert store.stage_path(summary["stage"]) == store.archive_path(summary["stage"])
    result.store.close()
    store.archive_path(summary["stage"]).unlink()
    store.write_stage(summary["stage"], {"volume": volume}, volume_metadata, parent=legacy_name)
    n_calls = len(calls)
    assert runner.reconstruct_recipe(recipe, run_dir)["resumed"]
    assert len(calls) == n_calls


def test_default_adaptive_references_equal_whole_image_merge(recipe, tmp_path):
    rng = np.random.default_rng(723)
    height, width = 96, 18
    # Deliberately vary counting statistics by detector band; the adaptive MAD
    # floor is a global image statistic, independent of checkpoint row layout.
    signal = np.broadcast_to(np.linspace(500, 1500, width), (height, width))
    scale = np.repeat([0.1, 8.0, 60.0], 32)[:, None]
    white_stack = (signal[None] + rng.normal(size=(5, height, width)) * scale).astype(
        np.float32
    )
    for role, stack in (
        ("white", white_stack),
        ("dark", np.zeros((2, height, width), np.float32)),
    ):
        paths = []
        for index, image in enumerate(stack):
            path = tmp_path / f"large-{role}-{index}.tif"
            tifffile.imwrite(path, image)
            paths.append(str(path))
        recipe["input"][f"{role}_files"] = paths
    projections = []
    for index in range(3):
        path = tmp_path / f"large-proj-{index}.tif"
        tifffile.imwrite(path, (signal * 0.5).astype(np.float32))
        projections.append(str(path))
    recipe["input"].update(projection_files=projections, angles_deg=[0, 120, 240])
    runner.prepare_recipe(recipe, run_dir=tmp_path / "large-run")
    actual = StageStore(tmp_path / "large-run" / "checkpoints").open_stage(
        "references"
    )["white"][:]
    expected = combine_images(white_stack, method="mad_adaptive")
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-4)


@pytest.mark.parametrize(
    "raw_enabled,normalized_enabled",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_independent_raw_and_transmission_filters(
    recipe, tmp_path, raw_enabled, normalized_enabled
):
    # A white-field defect only becomes a projection spike after division.
    for path in recipe["input"]["white_files"]:
        image = np.full((10, 12), 110, np.uint16)
        image[6, 6] = 20
        tifffile.imwrite(path, image)
    path = recipe["input"]["projection_files"][0]
    image = np.full((10, 12), 30, np.uint16)
    image[3, 3] = 500
    tifffile.imwrite(path, image)
    recipe["input"]["angles_deg"] = [0, 60, 120, 180, 240, 300]
    recipe["preparation"]["outliers"].update(
        enabled=raw_enabled, dif=100, backend="scipy"
    )
    recipe["preparation"]["normalized_outliers"].update(
        enabled=normalized_enabled, dif=0.1, backend="scipy"
    )
    run_dir = tmp_path / "filters"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    store = StageStore(run_dir / "checkpoints")
    baseline = store.open_stage("normalized")["projections"][0]
    final = store.open_stage("preprocessed", verify_data=True)["projections"][0]
    assert baseline[3, 3] == pytest.approx(0.2 if raw_enabled else 4.9)
    assert baseline[6, 6] == pytest.approx(2.0)
    assert final[3, 3] == pytest.approx(
        0.2 if raw_enabled or normalized_enabled else 4.9
    )
    assert final[6, 6] == pytest.approx(0.2 if normalized_enabled else 2.0)
    parent = "filtered" if normalized_enabled else "normalized"
    assert (
        store.manifest("preprocessed")["parent"] == store.manifest(parent)["identity"]
    )
    assert store.stage_path("filtered").exists() == normalized_enabled
    if raw_enabled:
        meta = store.manifest("normalized")["metadata"]
        assert meta["filter_domain"] == "raw_counts"
        assert meta["filter_diagnostics"][0]["backend"] == "scipy"
    if normalized_enabled:
        filtered = store.open_stage("filtered", verify_data=True)
        np.testing.assert_array_equal(filtered["projections"][0], final)
        assert filtered.attrs["metadata"]["domain"] == "transmission"
        assert (
            store.manifest("filtered")["parent"]
            == store.manifest("normalized")["identity"]
        )
    identities = {item["name"]: item["identity"] for item in store.list_stages()}
    runner.prepare_recipe(recipe, run_dir=run_dir)
    assert {
        item["name"]: item["identity"] for item in store.list_stages()
    } == identities


def test_shared_threshold_calibrates_acquisition_once_per_domain(
    recipe, tmp_path, monkeypatch
):
    from neutron_imaging_tools import filtering

    rng = np.random.default_rng(93)
    paths = []
    for i in range(12):
        path = tmp_path / f"noise-{i}.tif"
        tifffile.imwrite(
            path, (60 + rng.normal(0, 1 + i / 3, (10, 12))).astype(np.float32)
        )
        paths.append(str(path))
    recipe["input"].update(projection_files=paths, angles_deg=list(range(0, 360, 30)))
    for key in ("outliers", "normalized_outliers"):
        recipe["preparation"][key].update(enabled=True, backend="scipy", threshold=20.0)
    calibrations = []
    estimate = filtering.estimate_outlier_threshold

    def tracked(images, **kwargs):
        calibrations.append(np.asarray(images).shape)
        return estimate(images, **kwargs)

    monkeypatch.setattr(filtering, "estimate_outlier_threshold", tracked)
    run_dir = tmp_path / "shared"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    assert len(calibrations) == 4  # White, dark, projections, transmission.
    assert [shape[0] for shape in calibrations] == [1, 1, 8, 8]
    assert all(np.prod(shape) <= 1_000_000 for shape in calibrations)
    store = StageStore(run_dir / "checkpoints")
    thresholds = []
    for name in ("normalized", "filtered"):
        meta = store.manifest(name)["metadata"]
        calibration = meta["filter_calibration"]
        assert calibration["frame_indices"] == np.linspace(0, 11, 8, dtype=int).tolist()
        assert calibration["acquisition_frame_count"] == 12
        assert {item["dif"] for item in meta["filter_diagnostics"]} == {
            calibration["dif"]
        }
        thresholds.append(calibration["dif"])
    assert thresholds[0] > 50 * thresholds[1]
    runner.prepare_recipe(recipe, run_dir=run_dir)
    assert len(calibrations) == 4


@pytest.mark.parametrize("backend", ["auto", "scipy", "opencv", "tomopy"])
def test_filter_options_forwarded_at_both_stages(
    recipe, tmp_path, monkeypatch, backend
):
    from neutron_imaging_tools import filtering

    calls = []

    def record(image, **kwargs):
        calls.append(kwargs)
        return np.asarray(image, np.float32), {"backend": backend, "dif": kwargs["dif"]}

    monkeypatch.setattr(filtering, "remove_outliers", record)
    for key in ("outliers", "normalized_outliers"):
        recipe["preparation"][key].update(
            enabled=True,
            backend=backend,
            dif=0.1,
            symmetric=False,
            threshold_mode="per_image",
        )
    recipe["execution"]["cpus"] = 2
    runner.prepare_recipe(recipe, run_dir=tmp_path / "forwarding")
    assert len(calls) == 14  # Six projections in each domain, plus merged white/dark.
    assert all(
        call["backend"] == backend
        and call["symmetric"] is False
        and call["threshold_mode"] == "per_image"
        # Frame-parallel workers split the CPU budget; references use it all.
        and 1 <= call["ncore"] <= 2
        and call["sigma_multiplier"] in (5, 8)
        for call in calls
    )
    assert [call["sigma_multiplier"] for call in calls] == [8] * 8 + [5] * 6


@pytest.mark.parametrize(
    "params",
    [
        {"local_window": 17, "edge_guard_size": 25, "noise_sample_stride": 7},
        {"local_window": 9, "edge_guard_size": 5, "noise_sample_stride": 64},
        {"local_window": 7, "edge_guard_size": 3, "noise_factor": 2.5},
    ],
)
def test_custom_adaptive_reference_options_match_full_merge(recipe, tmp_path, params):
    rng = np.random.default_rng(723)
    h, w = 98, 24
    signal = np.full((h, w), 500.0, dtype=np.float32)
    signal[:, 12:] = 1500.0
    stack = (signal[None] + rng.normal(size=(5, h, w)) * 20).astype(np.float32)
    stack[0, 29:36, 11:14] += 400
    for role, images in (("white", stack), ("dark", np.zeros((2, h, w), np.float32))):
        paths = []
        for i, image in enumerate(images):
            path = tmp_path / f"custom-{role}-{i}.tif"
            tifffile.imwrite(path, image)
            paths.append(str(path))
        recipe["input"][f"{role}_files"] = paths
    paths = []
    for i in range(3):
        path = tmp_path / f"custom-proj-{i}.tif"
        tifffile.imwrite(path, signal * 0.5)
        paths.append(str(path))
    recipe["input"].update(projection_files=paths, angles_deg=[0, 120, 240])
    recipe["preparation"]["reference_params"] = params
    run_dir = tmp_path / "custom-merge"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    store = StageStore(run_dir / "checkpoints")
    actual = store.open_stage("references")["white"][:]
    expected = combine_images(stack, method="mad_adaptive", **params)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-4)
    assert store.manifest("references")["metadata"]["reference_params"] == params
    changed = copy.deepcopy(recipe)
    changed["preparation"]["reference_params"]["local_window"] = 19
    with pytest.raises(ValueError, match="identity mismatch"):
        runner.prepare_recipe(changed, run_dir=run_dir)


def test_old_disabled_checkpoint_metadata_stays_compatible(
    recipe, tmp_path, monkeypatch
):
    del recipe["preparation"]["normalized_outliers"]
    del recipe["preparation"]["reference_params"]
    run_dir = tmp_path / "old"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    store = StageStore(run_dir / "checkpoints")
    assert "reference_params" not in store.manifest("references")["metadata"]
    assert "filter_domain" not in store.manifest("normalized")["metadata"]
    assert (
        store.manifest("normalized")["metadata"]["outliers"]
        == recipe["preparation"]["outliers"]
    )
    # Simulate a prepared recipe saved before the two optional sections existed.
    (run_dir / "prepared-recipe.json").write_text(json.dumps(recipe))
    runner.attenuation_stage(recipe, run_dir)
    monkeypatch.setattr(
        runner, "_read", lambda *a, **k: pytest.fail("disabled resume reread TIFF")
    )
    runner.prepare_recipe(recipe, run_dir=run_dir)


def test_invalid_reference_options_rejected_before_checkpoint_write(recipe, tmp_path):
    recipe["preparation"]["reference_params"] = {"local_window": 4}
    run_dir = tmp_path / "invalid"
    with pytest.raises(ValueError, match="reference_params"):
        runner.prepare_recipe(recipe, run_dir=run_dir)
    assert not (run_dir / "checkpoints").exists()


def test_resume_rejects_changed_source_even_when_size_mtime_preserved(recipe, tmp_path):
    run_dir = tmp_path / "run"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    path = Path(recipe["input"]["projection_files"][0])
    before = path.stat()
    image = tifffile.memmap(path, mode="r+")
    image[0, 0] += 1
    image.flush()
    del image
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    with pytest.raises(ValueError, match="identity mismatch"):
        runner.prepare_recipe(recipe, run_dir=run_dir)


def test_leap_geometry_uses_hashed_checkpoint_not_mutable_sidecar(
    recipe, tmp_path, monkeypatch
):
    from neutron_imaging_tools import reconstruction

    run_dir = tmp_path / "run"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    attenuation = runner.attenuation_stage(recipe, run_dir)
    sidecar = run_dir / (runner._attenuation_name(recipe) + "-geometry.json")
    sidecar.write_text(
        json.dumps({"geometry": {"center": 999, "roll_deg": 90}, "crop_offset": [0, 0]})
    )
    captured = {}
    sentinel = object()

    def create(projections, angles, **kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(reconstruction, "create_leap_model", create)
    monkeypatch.setattr(
        reconstruction, "apply_leap_center_and_tilt", lambda *args, **kwargs: None
    )
    model, info = runner._leap_setup(recipe, run_dir, attenuation)
    assert model is sentinel
    assert captured["center_col"] == pytest.approx(5.5)
    assert info["geometry"]["roll_deg"] == 0
    sidecar.unlink()
    runner._leap_setup(recipe, run_dir, attenuation)


def test_canceled_reconstruction_reuses_completed_slab(recipe, tmp_path, monkeypatch):
    from concurrent.futures import CancelledError
    from neutron_imaging_tools import reconstruction

    run_dir = tmp_path / "run"
    recipe["reconstruction"].update(z_range=[1, 8], chunk_size=3, pad_each=1)
    calls = []

    def setup(recipe, directory, group):
        return SimpleNamespace(
            get_numZ=lambda: 10, get_numY=lambda: 12, get_numX=lambda: 12
        ), {}

    def chunk(model, data, **kwargs):
        start, count = kwargs["slice_start"], kwargs["chunk_size"]
        calls.append((start, count))
        values = np.broadcast_to(
            np.arange(start, start + count, dtype=np.float32)[:, None, None],
            (count, 12, 12),
        ).copy()
        return SimpleNamespace(recon_core=values)

    monkeypatch.setattr(runner, "_leap_setup", setup)
    monkeypatch.setattr(reconstruction, "reconstruct_leap_chunk", chunk)
    event = threading.Event()

    def cancel_after_first_slab(fraction, message):
        if message.startswith("Reconstructed slices"):
            event.set()

    with pytest.raises((CancelledError, InterruptedError)):
        runner.run_recipe(
            recipe,
            run_dir=run_dir,
            progress=cancel_after_first_slab,
            cancel_event=event,
        )
    assert calls == [(1, 3)]
    store = StageStore(run_dir / "checkpoints")
    names = [stage["name"] for stage in store.list_stages()]
    assert len([name for name in names if name.startswith("chunk-")]) == 1
    assert not any(name.startswith("reconstruction-") for name in names)
    event.clear()
    result = runner.run_recipe(recipe, run_dir=run_dir, cancel_event=event)
    assert calls == [(1, 3), (4, 3), (7, 1)], (
        "completed z=1 slab must not be recomputed"
    )
    volume = store.open_stage(result["stage"], verify_data=True)["volume"]
    np.testing.assert_array_equal(volume[:, 0, 0], np.arange(1, 8, dtype=np.float32))


def test_output_crop_applies_to_committed_slabs_and_final_volume(recipe, tmp_path, monkeypatch):
    from neutron_imaging_tools import reconstruction

    recipe["reconstruction"].update(z_range=[1, 5], xy_crop=[2, 7, 3, 9], chunk_size=2)
    model = SimpleNamespace(
        get_numZ=lambda: 10, get_numY=lambda: 12, get_numX=lambda: 12,
        z_samples=lambda: np.arange(10), y_samples=lambda: 2 * np.arange(12),
        x_samples=lambda: 2 * np.arange(12),
    )
    monkeypatch.setattr(runner, "_leap_setup", lambda *args: (model, {}))
    full = np.arange(10 * 12 * 12, dtype=np.float32).reshape(10, 12, 12)

    def chunk(_model, _data, *, slice_start, chunk_size, progress, **kwargs):
        progress(0.5, "LEAP iteration 1/2")
        return SimpleNamespace(recon_core=full[slice_start:slice_start + chunk_size])

    monkeypatch.setattr(reconstruction, "reconstruct_leap_chunk", chunk)
    blocks, messages = [], []
    result = runner.run_recipe(recipe, run_dir=tmp_path,
                               checkpoint=lambda *block: blocks.append(block),
                               progress=lambda fraction, text: messages.append((fraction, text)))
    store = StageStore(tmp_path / "checkpoints")
    stage = store.open_stage(result["stage"])
    np.testing.assert_array_equal(stage["volume"][:], full[1:5, 2:7, 3:9])
    assert stage.attrs["metadata"]["index_origin"] == [1, 2, 3]
    assert stage.attrs["metadata"]["world_origin_mm"] == [1.0, 4.0, 6.0]
    assert [(start, stop) for _, start, stop in blocks] == [(1, 3), (3, 5)]
    for name, start, stop in blocks:
        np.testing.assert_array_equal(store.open_stage(name)["volume"][:], full[start:stop, 2:7, 3:9])
        assert len(list((store.stage_path(name) / "volume").glob("c.*"))) == 1
    assert any("LEAP iteration" in text and 0.1 < fraction < 1 for fraction, text in messages)


def test_rotation_stage_fields_explicit_readback_and_transform(recipe, tmp_path):
    for i, path in enumerate(recipe["input"]["projection_files"]):
        tifffile.imwrite(
            path,
            np.full((10, 12), 60, np.uint16),
            description=(
                f"SampleTheta1_VAL={i * 60}; SampleTheta1_RVAL={i * 60 + 0.1}; "
                f"SampleTheta2_VAL={i * 20}; SampleTheta2_RVAL={i * 20 + 0.2}; "
                f"SampleTheta3_VAL={i * 10}; SampleTheta3_RVAL={i * 10 + 0.3}; "
                "SampleTheta_VAL=123; SampleTheta_RVAL=124; RotationAngle=125"
            ),
        )
    metadata = runner.tiff_metadata(recipe["input"]["projection_files"][0])
    assert set(metadata["angle_fields"]) == set(runner.ANGLE_FIELDS)
    assert metadata["angle_deg"] == 0
    assert (
        runner.tiff_metadata(
            recipe["input"]["projection_files"][0], "SampleTheta2_RVAL"
        )["angle_deg"]
        == 0.2
    )
    recipe["loading"].update(stride=2)
    recipe["input"].update(
        angle_key="SampleTheta2_RVAL", angle_scale=-2, angle_offset_deg=5
    )
    run_dir = tmp_path / "angle-selection"
    summary = runner.prepare_recipe(recipe, run_dir=run_dir)
    np.testing.assert_allclose(summary["angles_deg"], [4.6, -75.4, -155.4])
    origin = StageStore(run_dir / "checkpoints").manifest("normalized")["metadata"][
        "angle_source"
    ]
    assert (
        "SampleTheta2_RVAL" in origin
        and "scale=-2" in origin
        and "offset_deg=5" in origin
    )


def test_explicit_angle_field_missing_never_falls_back(recipe, tmp_path):
    recipe["input"]["angle_key"] = "SampleTheta2_RVAL"
    with pytest.raises(ValueError, match="angle metadata"):
        runner.prepare_recipe(recipe, run_dir=tmp_path / "missing-readback")
    with pytest.raises(ValueError, match="angle_key"):
        runner.tiff_metadata(recipe["input"]["projection_files"][0], "SampleTheta4_VAL")


@pytest.mark.parametrize("manual", [[0, 30, 60, 90, 120, 150], [0, 60, 120]])
def test_manual_original_or_selected_angles_transform_after_selection(recipe, manual):
    recipe["loading"]["stride"] = 2
    recipe["input"].update(
        angles_deg=manual,
        angle_key="SampleTheta2_RVAL",
        angle_scale=2,
        angle_offset_deg=-7,
    )
    files, indices = runner._selected(recipe)
    angles, origin = runner._angles(recipe, files, indices)
    np.testing.assert_allclose(angles, [-7, 113, 233])
    assert "explicit recipe" in origin and "scale=2" in origin


@pytest.mark.parametrize(
    "angles", [[0, 60, 60, 120, 180, 240], [0, 60, 120, 0, 60, 120]]
)
def test_repeated_angles_rejected_even_with_three_distinct_values(
    recipe, tmp_path, angles
):
    recipe["input"]["angles_deg"] = angles
    with pytest.raises(ValueError, match="Repeated"):
        runner.prepare_recipe(recipe, run_dir=tmp_path / "repeated")


def test_preprocessed_data_corruption_rejected_before_attenuation(recipe, tmp_path):
    import zarr

    run_dir = tmp_path / "corrupt"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    group = zarr.open_group(str(run_dir / "checkpoints" / "preprocessed"), mode="r+")
    group["projections"][0, 0, 0] = 0.7
    with pytest.raises(ValueError, match="checksum mismatch"):
        runner.attenuation_stage(recipe, run_dir)


def test_same_run_concurrent_writer_rejected_without_overwriting_status(
    recipe, tmp_path
):
    run_dir = tmp_path / "locked"
    errors = []

    def competing():
        try:
            runner.run_recipe(recipe, run_dir=run_dir, until="prepare")
        except BaseException as exc:
            errors.append(exc)

    with runner._run_lock(run_dir):
        (run_dir / "run-status.json").write_text('{"state":"owner"}')
        thread = threading.Thread(target=competing)
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert len(errors) == 1 and "Another workflow" in str(errors[0])
        assert json.loads((run_dir / "run-status.json").read_text())["state"] == "owner"
        assert not (run_dir / "requests").exists()


def test_roll_model_vectors_match_resample_coordinate_origin(recipe, tmp_path):
    pytest.importorskip("leapctype")
    from neutron_imaging_tools.advanced import correct_detector_roll

    recipe["geometry"].update(
        center=6.7, roll_deg=3.0, pixel_size_mm=0.1, pixel_height_mm=0.07
    )
    run_dir = tmp_path / "geometry"
    runner.prepare_recipe(recipe, run_dir=run_dir)
    group = runner.attenuation_stage(recipe, run_dir)
    model, _ = runner._leap_setup(recipe, run_dir, group)
    # The native measured center on the middle row must be exactly the physical
    # origin of every detector, including for off-center anisotropic pixels.
    row = (10 - 1) / 2
    column = recipe["geometry"]["center"]
    detector_point = (
        model.get_moduleCenters()
        + (row - (10 - 1) / 2) * 0.07 * model.get_rowVectors()
        + (column - (12 - 1) / 2) * 0.1 * model.get_colVectors()
    )
    angle = np.deg2rad(3.0)
    transverse = model.get_colVectors() * np.cos(
        angle
    ) - model.get_rowVectors() * np.sin(angle)
    np.testing.assert_allclose((detector_point * transverse).sum(axis=1), 0, atol=2e-7)
    np.testing.assert_allclose(detector_point[:, 2], 0, atol=2e-7)
    _, transformed = correct_detector_roll(
        np.ones((1, 10, 12)), 3.0, center=column, pixel_width=0.1, pixel_height=0.07
    )
    native = np.array([row, column])
    matrix = np.asarray(transformed["output_to_input_matrix"])
    offset = np.asarray(transformed["output_to_input_offset"])
    output = np.linalg.solve(matrix, native - offset)
    np.testing.assert_allclose(
        output, [transformed["center_row"], transformed["center_col"]]
    )


def test_angle_wrap_must_be_explicitly_unwrapped_before_scale_and_offset(recipe):
    recipe["input"].update(
        angles_deg=[300, 330, 0, 30, 60, 90], angle_scale=-2, angle_offset_deg=5
    )
    files, indices = runner._selected(recipe)
    with pytest.raises(ValueError, match="ordered monotonically"):
        runner._angles(recipe, files, indices)
    recipe["input"]["angle_unwrap"] = True
    values, origin = runner._angles(recipe, files, indices)
    np.testing.assert_allclose(values, 5 - 2 * np.arange(300, 451, 30))
    assert "unwrap=True" in origin


def test_cancel_at_preparation_completion_cannot_start_reconstruction(
    recipe, tmp_path, monkeypatch
):
    from concurrent.futures import CancelledError

    event = threading.Event()

    def progress(fraction, message):
        if message == "Prepared transmission and attenuation checkpoints saved":
            event.set()

    monkeypatch.setattr(
        runner,
        "reconstruct_recipe",
        lambda *a, **kw: pytest.fail("canceled request started reconstruction"),
    )
    run_dir = tmp_path / "boundary-cancel"
    with pytest.raises(CancelledError):
        runner.run_recipe(
            recipe, run_dir=run_dir, progress=progress, cancel_event=event
        )
    assert json.loads((run_dir / "run-status.json").read_text())["state"] == "canceled"
    assert StageStore(run_dir / "checkpoints").stage_path("preprocessed").exists()


def test_sparse_invalid_references_repaired_before_dose_and_resume(recipe, tmp_path, monkeypatch):
    for path in recipe['input']['white_files']:
        white = tifffile.imread(path)
        white[4, 4:6] = [10, 0]
        tifffile.imwrite(path, white)
    recipe['preparation']['dose_roi'] = [3, 6, 3, 7]
    run_dir = tmp_path / 'repaired'
    runner.prepare_recipe(recipe, run_dir=run_dir)
    store = StageStore(run_dir / 'checkpoints')
    normalized = store.open_stage('normalized', verify_data=True)
    assert np.isfinite(normalized['projections'][:]).all()
    np.testing.assert_allclose(normalized['projections'][:], 1, rtol=2e-7)
    metadata = normalized.attrs['metadata']
    assert metadata['normalization_policy']['invalid_denominator'] == 'nan'
    assert all(d['repaired_nonfinite_pixels'] == 2 for d in metadata['normalization_diagnostics'])
    monkeypatch.setattr(runner, '_read', lambda *a, **kw: pytest.fail('resume read pixels'))
    runner.prepare_recipe(recipe, run_dir=run_dir)
    monkeypatch.setattr(runner, 'NORMALIZATION_POLICY', {**runner.NORMALIZATION_POLICY, 'version': 999})
    with pytest.raises(ValueError, match='identity mismatch'):
        runner.prepare_recipe(recipe, run_dir=run_dir)


@pytest.mark.parametrize("mode,sizes", [("grouped", [4, 4, 2]), ("global", [10])])
@pytest.mark.parametrize("method", ["RWLS", "SIRT", "MLTR", "ASDPOCS"])
def test_shared_solve_checkpoint(recipe, tmp_path, monkeypatch, mode, sizes, method):
    from neutron_imaging_tools import reconstruction
    from neutron_imaging_tools.workflow import validate_recipe

    recipe["reconstruction"].update(
        method=method, chunk_size=1, pad_each=2, chunk_mode=mode,
    )
    calls = []

    def setup(*args):
        return SimpleNamespace(get_numZ=lambda: 10, get_numY=lambda: 12, get_numX=lambda: 12), {}

    def solve(model, projections, **kwargs):
        z, size = kwargs["slice_start"], kwargs["chunk_size"]
        assert kwargs["iterative_method"] == method
        assert kwargs["projector_batch"] == 1 and kwargs["pad_each"] == 2
        calls.append(size)
        volume = np.broadcast_to(np.arange(z, z + size, dtype="f")[:, None, None], (size, 12, 12))
        return SimpleNamespace(recon_core=volume)

    monkeypatch.setattr(runner, "_leap_setup", setup)
    monkeypatch.setattr(reconstruction, "reconstruct_leap_chunk", solve)
    directory = tmp_path / "run"
    summary = runner.run_recipe(recipe, run_dir=directory)
    volume = StageStore(directory / "checkpoints").open_stage(summary["stage"], verify_data=True)
    np.testing.assert_array_equal(volume["volume"][:, 0, 0], np.arange(10))
    assert runner.reconstruct_recipe(recipe, directory)["resumed"]
    assert calls == sizes
    recipe["reconstruction"]["chunk_mode"] = "invalid"
    with pytest.raises(ValueError, match="chunk_mode"):
        validate_recipe(recipe)


def test_reference_weight_formula():
    from neutron_imaging_tools.reconstruction import _reference_weights

    model = SimpleNamespace(BlurFilter2D=lambda g, width: None,
                            expNeg=lambda g: np.exp(-g, out=g))
    g = np.array([[[0, -np.log(.1)]]], dtype="f")
    weights = _reference_weights(model, g, (.01, 15, 15))
    np.testing.assert_allclose(weights[0, 0, 0], 1, rtol=1e-6)
    assert 0 < weights[0, 0, 1] < .1
    assert not np.shares_memory(g, weights)
