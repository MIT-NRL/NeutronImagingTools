from dataclasses import replace
from pathlib import Path

import numpy as np

from neutron_imaging_tools import reconstruction
from neutron_imaging_tools.radiography import process_radiography_groups
from neutron_imaging_tools.reconstruction import (
    TomographyData,
    combine_tomography_references,
    filter_tomography_outliers,
    normalize_white_dark,
    prepare_tomography_data,
)


def test_radiography_uses_matched_reference_methods_by_default():
    sample = np.full((7, 9), 50.0, dtype=np.float32)
    white = np.full((7, 9), 100.0, dtype=np.float32)
    dark = np.full((7, 9), 10.0, dtype=np.float32)
    grouped = {
        "sample": {
            "images": np.repeat(sample[None, ...], 3, axis=0),
            "scan_name": "sample",
        }
    }

    result = process_radiography_groups(
        grouped,
        white=np.repeat(white[None, ...], 3, axis=0),
        dark=np.repeat(dark[None, ...], 3, axis=0),
        return_transmission=True,
        show_progress=False,
    )["sample"]

    np.testing.assert_allclose(result["combined_image"], sample)
    np.testing.assert_allclose(result["transmission"], (sample - dark) / (white - dark))
    assert result["processing"]["combine"] == "mad_adaptive"
    assert result["processing"]["white_combine"] == "mad_adaptive"
    assert result["processing"]["dark_combine"] == "mad_adaptive"
    assert result["processing"]["gamma_filter"] is True
    assert result["processing"]["filter_white"] is True
    assert result["processing"]["filter_dark"] is True


def test_reference_methods_can_be_overridden_together():
    sample_stack = np.stack(
        [
            np.full((5, 6), 40.0, dtype=np.float32),
            np.full((5, 6), 50.0, dtype=np.float32),
            np.full((5, 6), 60.0, dtype=np.float32),
        ]
    )
    white_stack = sample_stack + 50.0
    dark_stack = sample_stack - 40.0
    grouped = {"sample": {"images": sample_stack}}

    result = process_radiography_groups(
        grouped,
        combine="mean",
        white=white_stack,
        dark=dark_stack,
        return_transmission=True,
        show_progress=False,
    )["sample"]

    np.testing.assert_allclose(result["combined_image"], 50.0)
    np.testing.assert_allclose(result["transmission"], 40.0 / 90.0)
    assert result["processing"]["white_combine"] == "mean"
    assert result["processing"]["dark_combine"] == "mean"


def test_tomography_combines_only_repeated_references():
    projections = np.full((2, 6, 7), 55.0, dtype=np.float32)
    white = np.stack(
        [np.full((6, 7), value, dtype=np.float32) for value in (99, 100, 101)]
    )
    dark = np.stack(
        [np.full((6, 7), value, dtype=np.float32) for value in (9, 10, 11)]
    )
    data = TomographyData(
        projections=projections.copy(),
        white_field=white,
        dark_field=dark,
    )

    combined = combine_tomography_references(data, method="median")

    np.testing.assert_array_equal(combined.projections, projections)
    np.testing.assert_allclose(combined.white_combined, 100.0)
    np.testing.assert_allclose(combined.dark_combined, 10.0)
    assert combined.white_field.ndim == 3
    assert combined.dark_field.ndim == 3

    normalized = normalize_white_dark(combined)
    np.testing.assert_allclose(normalized.projections, 0.5)


def test_normalization_preserves_an_aligned_white_reference():
    shape = (5, 6)
    data = TomographyData(
        projections=np.full((2, *shape), 61.0, dtype=np.float32),
        white_field=np.full((3, *shape), 100.0, dtype=np.float32),
        dark_field=np.full((3, *shape), 10.0, dtype=np.float32),
        white_combined=np.full(shape, 100.0, dtype=np.float32),
        white_shifted=np.full(shape, 112.0, dtype=np.float32),
        white_shift=(1.0, 2.0),
    )

    normalized = normalize_white_dark(data, method="median")

    np.testing.assert_allclose(normalized.projections, 0.5)
    np.testing.assert_allclose(normalized.white_shifted, 112.0)
    assert normalized.white_shift == (1.0, 2.0)


def test_legacy_averaging_override_keeps_reference_methods_matched():
    shape = (5, 6)
    white = np.stack(
        [np.full(shape, value, dtype=np.float32) for value in (90, 100, 130)]
    )
    dark = np.stack(
        [np.full(shape, value, dtype=np.float32) for value in (5, 10, 20)]
    )
    data = TomographyData(
        projections=np.full((2, *shape), 55.0, dtype=np.float32),
        white_field=white,
        dark_field=dark,
        white_combined=np.full(shape, 111.0, dtype=np.float32),
        white_shifted=np.full(shape, 111.0, dtype=np.float32),
        white_shift=(0.0, 0.0),
    )

    normalized = normalize_white_dark(data, averaging="median")

    np.testing.assert_allclose(normalized.white_combined, 100.0)
    np.testing.assert_allclose(normalized.dark_combined, 10.0)
    np.testing.assert_allclose(normalized.white_shifted, 100.0)
    np.testing.assert_allclose(normalized.projections, 0.5)


def test_default_radiography_filter_removes_a_persistent_pixel():
    sample = np.full((3, 17, 19), 50.0, dtype=np.float32)
    sample[:, 8, 9] = 5.0
    grouped = {"sample": {"images": sample}}

    result = process_radiography_groups(
        grouped,
        show_progress=False,
    )["sample"]

    np.testing.assert_array_equal(result["combined_image"], 50.0)


def test_tomography_filter_combines_references_before_filtering():
    shape = (17, 19)
    projections = np.stack(
        [np.full(shape, value, dtype=np.float32) for value in (50, 55, 60)]
    )
    projections[0, 8, 9] = 500.0
    projections[1, 9, 10] = -500.0
    white = np.full((3, *shape), 100.0, dtype=np.float32)
    dark = np.full((3, *shape), 10.0, dtype=np.float32)
    data = TomographyData(
        projections=projections,
        white_field=white,
        dark_field=dark,
    )

    filtered, diagnostics = filter_tomography_outliers(
        data,
        dif=100.0,
        backend="scipy",
        return_diagnostics=True,
    )

    assert filtered.white_combined is not None
    assert filtered.dark_combined is not None
    np.testing.assert_array_equal(filtered.projections[0], 50.0)
    np.testing.assert_array_equal(filtered.projections[1], 55.0)
    np.testing.assert_array_equal(filtered.projections[2], 60.0)
    assert set(diagnostics) == {
        "white_combined",
        "dark_combined",
        "projections",
    }


def _patch_post_normalization_steps(monkeypatch):
    def unchanged_beam_normalization(data, roi, **kwargs):
        return replace(data, projections=data.projections.copy())

    monkeypatch.setattr(
        reconstruction,
        "normalize_beam_roi",
        unchanged_beam_normalization,
    )
    monkeypatch.setattr(
        reconstruction,
        "remove_tomography_stripes",
        lambda projections, **kwargs: projections.copy(),
    )
    monkeypatch.setattr(
        reconstruction,
        "linearize_projections",
        lambda projections, **kwargs: -np.log(projections),
    )


def _diagnostic_tomography_data():
    shape = (17, 19)
    projections = np.full((4, *shape), 55.0, dtype=np.float32)
    projections[2, 8, 9] = 500.0
    white = np.full((3, *shape), 100.0, dtype=np.float32)
    dark = np.full((3, *shape), 10.0, dtype=np.float32)
    return TomographyData(
        projections=projections,
        white_field=white,
        dark_field=dark,
    )


def test_prepare_tomography_data_disables_diagnostics_by_default(
    monkeypatch,
    tmp_path,
):
    _patch_post_normalization_steps(monkeypatch)
    unused_directory = tmp_path / "unused"

    prepared = prepare_tomography_data(
        _diagnostic_tomography_data(),
        reference_method="median",
        outlier_kwargs={"dif": 100.0, "backend": "scipy"},
        stripe_kwargs={},
    )

    np.testing.assert_allclose(prepared.projections, -np.log(0.5))
    assert not unused_directory.exists()


def test_prepare_tomography_data_exports_headless_diagnostics(
    monkeypatch,
    tmp_path,
):
    _patch_post_normalization_steps(monkeypatch)
    diagnostics_dir = tmp_path / "diagnostics"

    prepared, diagnostics = prepare_tomography_data(
        _diagnostic_tomography_data(),
        reference_method="median",
        outlier_kwargs={"dif": 100.0, "backend": "scipy"},
        beam_roi=[0, 0, 4, 4],
        beam_roi_is_binned=True,
        stripe_kwargs={},
        diagnostics_dir=diagnostics_dir,
        diagnostic_projection_index=1,
        diagnostic_sinogram_row=8,
        diagnostic_coordinates_are_binned=True,
        return_diagnostics=True,
    )

    np.testing.assert_allclose(prepared.projections, -np.log(0.5))
    expected_files = {
        "01_raw_projection.png",
        "02_merged_white_field.png",
        "02_merged_dark_field.png",
        "03_outliers_projection_selected.png",
        "03_outliers_projection_most_changed.png",
        "03_outliers_white_field.png",
        "03_outliers_dark_field.png",
        "03_outlier_summary.png",
        "04_white_dark_normalized.png",
        "04_normalized_residual_outlier_check.png",
        "05_dose_normalization_projection.png",
        "05_dose_normalization_sinogram.png",
        "05_dose_normalization.png",
        "06_stripe_removal_projection.png",
        "06_stripe_removal_sinogram.png",
        "07_attenuation_projection.png",
        "07_attenuation_sinogram.png",
    }
    assert {path.name for path in diagnostics_dir.glob("*.png")} == expected_files
    assert len(diagnostics["files"]) == len(expected_files)
    assert diagnostics["projection_index"] == 1
    assert diagnostics["sinogram_row"] == 8
    assert diagnostics["normalized_residual_check"]["changed_fraction"] == 0.0


def test_tomography_loader_forwards_progress_setting(monkeypatch):
    calls = []

    def fake_import_tiff_stack(**kwargs):
        calls.append(kwargs)
        stack = np.ones((2, 3, 4), dtype=np.uint16)
        if kwargs["include_tags"]:
            metadata = {
                "files": [Path("projection_0000.tif")],
                "angle": np.array([0.0, 1.0]),
                "tif_tags": [{}],
            }
        else:
            metadata = {}
        return stack, metadata

    monkeypatch.setattr(
        reconstruction,
        "import_tiff_stack",
        fake_import_tiff_stack,
    )

    reconstruction.load_tomography_inputs(
        {
            "data_dir": ".",
            "show_progress": False,
            "angles_deg": [0, 1],
        }
    )

    assert len(calls) == 3
    assert all(call["show_progress"] is False for call in calls)
