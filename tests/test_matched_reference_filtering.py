"""Bin/merge/filter all calibration roles before tomography normalization."""

from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from neutron_imaging_tools.workflow import RAW_FILTER_SCOPE, StageStore, default_recipe
from neutron_imaging_tools.workflow_runner import prepare_recipe


def test_binned_merged_references_are_filtered_with_samples_before_division(tmp_path):
    recipe = default_recipe()
    recipe["loading"]["binning"] = [2, 2]
    recipe["preparation"]["reference_method"] = "mean"
    recipe["preparation"]["outliers"].update(enabled=True, dif=100, backend="scipy")
    for role, level in [("white", 110.0), ("dark", 10.0), ("projection", 60.0)]:
        paths = []
        for i in range(3):
            # Native 2x2 blocks represent one loaded pixel.
            image = np.full((64, 64), level, np.float32)
            y, x = {"white": (5, 5), "dark": (6, 6), "projection": (7, 7)}[role]
            image[y * 2 : y * 2 + 2, x * 2 : x * 2 + 2] = 1000.0
            if role == "white" and i == 0:
                image[16:18, 16:18] = (
                    350.0  # Mean=190: below post-merge difference=100.
                )
            path = tmp_path / f"{role}-{i}.tif"
            tifffile.imwrite(path, image)
            paths.append(str(path))
        recipe["input"][role + "_files"] = paths
    recipe["input"]["angles_deg"] = [0.0, 120.0, 240.0]
    summary = prepare_recipe(recipe, run_dir=tmp_path / "run")
    assert "bad_pixels" not in summary  # No denominator interpolation was needed.
    store = StageStore(tmp_path / "run" / "checkpoints")
    original = store.open_stage("references", verify_data=True)
    filtered = store.open_stage(
        "references_filtered", parent="references", verify_data=True
    )
    assert original["white"][5, 5] == 1000 and original["dark"][6, 6] == 1000
    assert filtered["white"][5, 5] == 110 and filtered["dark"][6, 6] == 10
    assert filtered["white"][8, 8] == 190  # Proves merge precedes filtering.
    normalized = store.open_stage(
        "normalized", parent="references_filtered", verify_data=True
    )
    expected = np.full((3, 32, 32), 0.5, np.float32)
    expected[:, 8, 8] = np.float32(50 / 180)
    np.testing.assert_array_equal(normalized["projections"][:], expected)
    assert normalized.attrs["metadata"]["raw_filter_scope"] == RAW_FILTER_SCOPE
    assert set(filtered.attrs["metadata"]["filter_diagnostics"]) == {"white", "dark"}
    with (
        patch(
            "neutron_imaging_tools.workflow_runner._read",
            side_effect=AssertionError("resume decoded pixels"),
        ),
        patch(
            "neutron_imaging_tools.workflow_runner._filter_frame",
            side_effect=AssertionError("resume refiltered"),
        ),
    ):
        prepare_recipe(recipe, run_dir=tmp_path / "run")


def test_invalid_denominators_are_rejected_without_any_interpolation(tmp_path):
    recipe = default_recipe()
    for role, level in [("white", 10.0), ("dark", 20.0), ("projection", 15.0)]:
        paths = []
        for i in range(3):
            path = tmp_path / f"{role}-{i}.tif"
            tifffile.imwrite(path, np.full((32, 32), level, np.float32))
            paths.append(str(path))
        recipe["input"][role + "_files"] = paths
    recipe["input"]["angles_deg"] = [0.0, 120.0, 240.0]
    recipe["preparation"]["outliers"].update(enabled=True, backend="scipy", dif=5.0)
    # Even a saved temporary policy cannot silently repair invalid data.
    recipe["preparation"]["bad_pixels"] = {"method": "interpolate", "max_fraction": 1.0}
    with pytest.raises(
        ValueError, match="1024 flat-dark pixels remain invalid after matched"
    ):
        prepare_recipe(recipe, run_dir=tmp_path / "run")
    store = StageStore(tmp_path / "run" / "checkpoints")
    assert store.stage_path("references_filtered").exists()
    assert not store.stage_path("normalized").exists()
    assert not store.stage_path("detector_mask").exists()
