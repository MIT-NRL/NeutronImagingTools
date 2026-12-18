"""Recipe identity and interrupted/lossless checkpoint regression tests."""
import copy
import hashlib
import json
import threading
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest

from neutron_imaging_tools.workflow import (
    StageStore, default_recipe, freeze_recipe, load_recipe, migrate_recipe, plane_checkpoint_spec,
    save_recipe, scientific_recipe_hash, slab_checkpoint_spec, source_identity, validate_recipe,
)


def require_zarr3():
    zarr = pytest.importorskip("zarr")
    if int(zarr.__version__.split(".")[0]) < 3:
        pytest.skip("Zarr v3 optional workflow dependency is unavailable")


def test_recipe_identity_and_immutable_request(tmp_path):
    recipe = default_recipe()
    recipe["input"]["projection_files"] = ["a.tif", "b.tif"]
    baseline = scientific_recipe_hash(recipe)
    modified = copy.deepcopy(recipe)
    modified["execution"].update(cpus=4, gpus=0)
    modified["output"]["directory"] = "/different/output"
    modified["provenance"] = {"created": "today"}
    assert scientific_recipe_hash(modified) == baseline
    for section, key, value in (("loading", "stride", 2), ("geometry", "roll_deg", 1.0),
                                ("reconstruction", "chunk_size", 2)):
        changed = copy.deepcopy(recipe)
        changed[section][key] = value
        assert scientific_recipe_hash(changed) != baseline
    frozen = freeze_recipe(recipe)
    recipe["input"]["projection_files"].append("c.tif")
    assert len(frozen["input"]["projection_files"]) == 2
    with pytest.raises(TypeError):
        frozen["geometry"]["roll_deg"] = 9
    path = save_recipe(frozen, tmp_path / "recipe.json")
    assert len(load_recipe(path)["input"]["projection_files"]) == 2


def test_recipe_validation_and_explicit_migration():
    recipe = default_recipe()
    recipe["geometry"]["pixel_size_mm"] = float("nan")
    with pytest.raises(ValueError):
        validate_recipe(recipe)
    legacy = {"schema": "neutron-imaging-gui/tomography-recipe-v1",
              "loading": {"skip_files": 3, "max_files": 7},
              "geometry": {"center_col": 42.5, "tilt_degrees": 1.2, "pixel_size_mm": None},
              "volume": {"chunk_size": 20, "pad_each": 5}}
    with pytest.raises(ValueError):
        validate_recipe(legacy)
    migrated = migrate_recipe(legacy)
    assert migrated["migration"]["review_required"]
    assert migrated["loading"]["stride"] == 3
    assert migrated["geometry"]["center"] == 42.5
    assert migrated["reconstruction"]["chunk_size"] == 20


@pytest.mark.parametrize("stage", ["outliers", "normalized_outliers"])
@pytest.mark.parametrize("key,value", [
    ("enabled", 1), ("size", 4), ("size", 3.0), ("size", True),
    ("dif", 0), ("dif", "1.2"), ("threshold", -1), ("threshold", float("inf")),
    ("symmetric", "false"), ("backend", "unknown"), ("threshold_mode", "global"),
    ("unsupported", 4),
])
def test_filter_settings_reject_invalid_values(stage, key, value):
    recipe = default_recipe()
    recipe["preparation"][stage][key] = value
    with pytest.raises(ValueError, match=stage):
        validate_recipe(recipe)


@pytest.mark.parametrize("method,params", [
    ("mean", {"local_window": 5}), ("mad", {"bright_clip_sigma": 6}),
    ("mad_adaptive", {"local_window": 4}), ("mad_adaptive", {"edge_guard_size": 0}),
    ("mad_adaptive", {"noise_sample_stride": 1.5}),
    ("mad_adaptive", {"noise_factor": float("nan")}),
    ("mad", {"axis": 1}), ("mad_adaptive", {"return_diagnostics": True}),
])
def test_reference_settings_reject_invalid_or_unsupported_values(method, params):
    recipe = default_recipe()
    recipe["preparation"].update(reference_method=method, reference_params=params)
    with pytest.raises(ValueError, match="reference_params"):
        validate_recipe(recipe)


def test_old_preparation_defaults_and_roundtrip(tmp_path):
    recipe = default_recipe()
    del recipe["preparation"]["normalized_outliers"]
    del recipe["preparation"]["reference_params"]
    raw_options = copy.deepcopy(recipe["preparation"]["outliers"])
    validated = validate_recipe(recipe)
    assert validated["preparation"]["outliers"] == raw_options
    assert not validated["preparation"]["normalized_outliers"]["enabled"]
    assert validated["preparation"]["reference_params"] == {}
    assert load_recipe(save_recipe(recipe, tmp_path / "old-recipe.json")) == validated


def test_source_identity_detects_same_size_replacement(tmp_path):
    path = tmp_path / "source.tif"
    path.write_bytes(b"first")
    first = source_identity([path])
    path.write_bytes(b"other")
    second = source_identity([path])
    assert first["files"][0]["sha256"] != second["files"][0]["sha256"]
    assert first["identity"] != second["identity"]


def test_checkpoint_hash_streams_oversized_planes_in_original_byte_order(monkeypatch):
    from neutron_imaging_tools import workflow

    expected = np.arange(105, dtype=">i2").reshape(3, 7, 5)
    monkeypatch.setattr(workflow, "_HASH_BLOCK_BYTES", 20)

    class ReadBoundedArray:
        shape = expected.shape
        dtype = expected.dtype

        def __getitem__(self, selection):
            result = expected[selection]
            assert result.nbytes <= 20
            return result

    assert workflow._array_hash(ReadBoundedArray()) == hashlib.sha256(expected.tobytes()).hexdigest()


def test_zarr_lossless_special_values_parent_and_identity(tmp_path):
    require_zarr3()
    # Include payload NaNs, signed zeros and subnormals; compare bytes, not allclose.
    bits = np.array([0, 0x80000000, 0x7FC00001, 0x7FC00002, 0x7F800000,
                     0xFF800000, 1, 0x3F800000], dtype=np.uint32)
    array = bits.view(np.float32).reshape(2, 2, 2)
    store = StageStore(tmp_path)
    negative_zero = np.full((2, 2), -0.0, dtype=np.float64)
    store.write_stage("references", {"white": array[0], "valid": np.ones((2, 2), dtype=bool),
                                     "negative_zero": negative_zero}, {"source": "abc"})
    refs = store.open_stage("references", verify_data=True)
    assert refs["negative_zero"][:].tobytes() == negative_zero.tobytes()
    assert refs["white"].metadata.dimension_names == ("row", "column")
    parent = store.manifest("references")["identity"]
    writer = store.create_stage("attenuation", {"projections": {"shape": array.shape, "dtype": array.dtype}},
                                {"settings": {"roll_deg": 0}}, parent="references")
    writer.write_block("projections", np.s_[0:1, :, :], array[0:1])
    writer.write_block("projections", np.s_[1:2, :, :], array[1:2])
    writer.finalize()
    group = store.open_stage("attenuation", verify_data=True, parent=parent)
    assert group["projections"][:].tobytes() == array.tobytes()
    assert group["projections"].dtype == array.dtype
    assert group.metadata.zarr_format == 3
    assert group["projections"].metadata.dimension_names == ("angle", "row", "column")
    assert store.manifest("attenuation")["arrays"]["projections"]["dimension_names"] == ["angle", "row", "column"]
    assert group.attrs["metadata"] == {"settings": {"roll_deg": 0}}
    assert len(store.list_stages()) == 2
    with pytest.raises(ValueError, match="identity mismatch"):
        store.open_stage("attenuation", expected_metadata={"settings": {"roll_deg": 1}})
    with pytest.raises(ValueError, match="parent identity mismatch"):
        store.open_stage("attenuation", parent="different-parent")
    with pytest.raises(FileExistsError):
        store.write_stage("attenuation", {"projections": array}, {})


def test_sharded_plane_checkpoint_preserves_identity_and_reads(tmp_path):
    require_zarr3()
    store = StageStore(tmp_path)
    shape, chunks = (3, 13, 17), (1, 4, 6)
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    data[1, :4, :6].fill(-0.0)
    data.view(np.uint32)[2, 5, 11] = 0x7FC00001
    spec = plane_checkpoint_spec(shape, data.dtype, chunks)
    legacy_spec = {key: spec[key] for key in ("shape", "dtype", "chunks")}
    for name, layout in (("legacy", legacy_spec), ("sharded", spec)):
        with store.create_stage(name, {"volume": layout}, {"units": "inverse_mm"}) as writer:
            for index, plane in enumerate(data):
                writer.write_block("volume", (index, slice(None), slice(None)), plane)
            writer.finalize()

    assert store.manifest("legacy") == store.manifest("sharded")
    volume = store.open_stage("sharded", verify_data=True)["volume"]
    assert volume.chunks == chunks
    assert volume.shards == (1, 16, 18)
    for selection in (np.s_[1, :, :], np.s_[:, :, 11], np.s_[:, 5, :], np.s_[:, 3:7, 4:13]):
        assert volume[selection].tobytes() == data[selection].tobytes()
    assert len(list((tmp_path / "legacy" / "volume" / "c").glob("*/*/*"))) == 36
    assert len(list((tmp_path / "sharded" / "volume").glob("c.*"))) == 3


def test_restart_slab_packs_small_outputs_and_limits_large_shards(tmp_path):
    require_zarr3()
    shape = (9, 262, 513)
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    store = StageStore(tmp_path)
    with store.create_stage("slab", {"volume": slab_checkpoint_spec(shape, data.dtype)}, {}) as writer:
        writer.write_block("volume", Ellipsis, data)
        writer.finalize()
    volume = store.open_stage("slab", verify_data=True)["volume"]
    assert volume.chunks == (8, 262, 257)
    assert volume.shards == (16, 262, 514)
    assert len(list((tmp_path / "slab" / "volume").glob("c.*"))) == 1
    np.testing.assert_array_equal(volume[8], data[8])

    native = slab_checkpoint_spec((32, 2023, 2023), data.dtype)
    assert native["chunks"] == (8, 253, 506)
    assert native["shards"] == (8, 253, 2024)
    assert np.prod(native["shards"]) * data.dtype.itemsize <= 16 * 1024**2


def test_completed_archive_supports_partial_reads_and_parent_lookup(tmp_path):
    require_zarr3()
    store = StageStore(tmp_path)
    data = np.arange(5 * 11 * 13, dtype=np.float32).reshape(5, 11, 13)
    data.view(np.uint32)[1, 2, 3] = 0x7FC12345
    spec = {"shape": data.shape, "dtype": data.dtype,
            "chunks": (2, 4, 4), "shards": (2, 8, 8)}
    with store.create_stage("volume", {"volume": spec}, {"reconstruction": "fbp"}, archive=True) as writer:
        assert writer.temporary_path.is_file()
        assert store.list_stages() == []
        with pytest.raises(ValueError, match="whole shards"):
            writer.write_block("volume", np.s_[:1], data[:1])
        writer.write_block("volume", np.s_[:2], data[:2])
        with pytest.raises(ValueError, match="overlap"):
            writer.write_block("volume", np.s_[:2], data[:2])
        writer.write_block("volume", np.s_[2:4], data[2:4])
        writer.write_block("volume", np.s_[4:], data[4:])
        archive = writer.finalize()
    assert archive == store.archive_path("volume") == store.stage_path("volume")
    assert list(tmp_path.iterdir()) == [archive]
    with ZipFile(archive) as packed:
        assert "complete.json" in packed.namelist()
        assert all(item.compress_type == ZIP_STORED for item in packed.infolist())
        assert len(set(packed.namelist())) == len(packed.namelist())

    archive_group = store.open_stage("volume", verify_data=True)
    try:
        volume = archive_group["volume"]
        assert volume.chunks == (2, 4, 4)
        for selection in (np.s_[1], np.s_[:, 2, :], np.s_[:, :, 3], np.s_[:, 1:4, 2:6]):
            assert volume[selection].tobytes() == data[selection].tobytes()
    finally:
        archive_group.store.close()

    store.write_stage("child", {"volume": data[:1]}, {}, parent="volume")
    assert store.manifest("child")["parent"] == store.manifest("volume")["identity"]
    assert [stage["name"] for stage in store.list_stages()] == ["child", "volume"]
    assert store.stage_mtime_ns("volume") == archive.stat().st_mtime_ns
    with pytest.raises(FileExistsError):
        store.create_stage("volume", {"volume": spec}, {})


def test_repacked_archive_preserves_original_manifest_with_new_chunks(tmp_path):
    require_zarr3()
    import zarr

    store = StageStore(tmp_path / "original")
    data = np.arange(5 * 11 * 13, dtype=np.float32).reshape(5, 11, 13)
    original = store.write_stage("volume", {"volume": data}, {"source": "test"})
    completion_time = store.stage_mtime_ns("volume")
    manifest = store.manifest("volume")

    archive = store.archive_stage("volume")
    assert original.is_dir()
    assert store.stage_mtime_ns("volume") == completion_time
    assert store.manifest("volume") == manifest
    archive.unlink()

    repack = tmp_path / "repack"
    group = zarr.open_group(str(repack), mode="w", zarr_format=3)
    group.attrs.update(store.open_stage("volume").attrs.asdict())
    chunks = (2, 4, 4)
    shards = (2, 8, 8)
    group.create_array("volume", data=data, chunks=chunks, shards=shards,
                       dimension_names=("z", "y", "x"))
    with ZipFile(archive, "w") as packed:
        for path in repack.rglob("*"):
            if path.is_file():
                packed.write(path, path.relative_to(repack).as_posix())
        packed.write(original / "complete.json", "complete.json")
        packed.writestr("storage.json", json.dumps({"volume": {"chunks": chunks, "shards": shards}}))

    assert store.manifest("volume") == manifest
    checked = store.open_stage("volume", verify_data=True)
    try:
        assert checked["volume"].chunks == chunks
        np.testing.assert_array_equal(checked["volume"][:], data)
    finally:
        checked.store.close()


def test_incomplete_and_canceled_writes_never_adopted(tmp_path):
    require_zarr3()
    store = StageStore(tmp_path)
    writer = store.create_stage("partial", {"data": {"shape": (4, 3), "dtype": "float32"}}, {})
    writer.write_block("data", np.s_[:2, :], np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="unwritten"):
        writer.finalize()
    assert store.list_stages() == []
    assert not store.stage_path("partial").exists()
    with pytest.raises(ValueError, match="completion"):
        store.open_stage("partial")
    writer.abort()

    event = threading.Event()
    writer = store.create_stage("canceled-archive", {"data": {"shape": (2,), "dtype": "int16"}},
                                {}, cancel_event=event, archive=True)
    writer.write_block("data", Ellipsis, np.array([1, 2], dtype=np.int16))
    event.set()
    with pytest.raises(InterruptedError):
        writer.finalize()
    writer.abort()
    assert list(tmp_path.iterdir()) == []
    event = threading.Event()
    writer = store.create_stage("canceled", {"data": {"shape": (2,), "dtype": "int16"}}, {}, cancel_event=event)
    writer.write_block("data", Ellipsis, np.array([1, 2], dtype=np.int16))
    event.set()
    with pytest.raises(InterruptedError):
        writer.finalize()
    assert store.list_stages() == []
    writer.abort()


def test_tampered_manifest_rejected(tmp_path):
    require_zarr3()
    store = StageStore(tmp_path)
    store.write_stage("one", {"data": np.arange(4, dtype=np.int32)}, {"source": "abc"})
    record = tmp_path / "one" / "complete.json"
    manifest = json.loads(record.read_text())
    manifest["metadata"]["source"] = "def"
    record.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity mismatch"):
        store.open_stage("one")


@pytest.mark.parametrize("section,key,value", [
    ("input", "angle_key", "SampleTheta4_VAL"), ("input", "angle_scale", 0),
    ("input", "angle_scale", True), ("input", "angle_offset_deg", float("inf")),
    ("geometry", "pixel_height_mm", 0), ("geometry", "pitch_deg", 1),
    ("geometry", "roll_deg", 90), ("geometry", "estimator", "unknown"),
    ("reconstruction", "backend", "tomocupy"), ("reconstruction", "method", "ignored"),
    ("reconstruction", "preconditioner", "ignored"),
    ("reconstruction", "regularization", {"weight": 1}),
    ("preparation", "ring_method", "unknown"), ("preparation", "denoise", "unknown"),
    ("preparation", "ring", {"ignored": 2}), ("geometry", "unused", 1),
    ("execution", "cpus", False),
])
def test_reject_unsupported_or_invalid_scientific_controls(section, key, value):
    recipe = default_recipe()
    recipe[section][key] = value
    with pytest.raises(ValueError):
        validate_recipe(recipe)


def test_regularization_cannot_be_silently_ignored_by_fbp_or_tomopy():
    for backend, method in (("leap", "FBP"), ("leap", "SIRT"), ("tomopy", "gridrec")):
        recipe = default_recipe()
        recipe["reconstruction"].update(backend=backend, method=method, regularization={"beta": 1})
        with pytest.raises(ValueError, match="regularization"):
            validate_recipe(recipe)
