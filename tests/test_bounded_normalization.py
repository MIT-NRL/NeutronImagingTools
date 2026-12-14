import numpy as np
import pytest

from neutron_imaging_tools import workflow_runner as runner
from neutron_imaging_tools import preparation_memory, resources


def test_reference_bands_preserve_dose_and_repair_at_band_edges(monkeypatch):
    monkeypatch.setattr(runner, "NORMALIZATION_ROWS", 4)
    raw = np.arange(99, dtype=np.float32).reshape(11, 9) + 20
    dark = np.full_like(raw, 3)
    white = np.full_like(raw, 15)
    white[0, 0] = np.nan
    white[3:6, 2:5] = dark[3:6, 2:5]
    raw[6, 4] = np.nan
    raw[-1, -1] = np.inf
    roi = (3, 8, 1, 7)

    expected, expected_info = runner._normalized_frame(raw, white, dark, roi)
    actual, actual_info = runner._reference_normalized_frame(
        raw, {"white": white, "dark": dark}, roi, None
    )

    np.testing.assert_array_equal(actual, expected)
    assert actual_info == expected_info


def test_reference_bands_report_unsupported_pixel_in_detector_coordinates(monkeypatch):
    monkeypatch.setattr(runner, "NORMALIZATION_ROWS", 4)
    raw = np.full((11, 9), 6, np.float32)
    dark = np.zeros_like(raw)
    white = np.full_like(raw, 10)
    white[2:7, 2:7] = 0

    with pytest.raises(ValueError, match=r"detector pixel \(4, 4\) has no finite support"):
        runner._reference_normalized_frame(raw, {"white": white, "dark": dark}, None, None)


def test_preparation_budget_does_not_deduct_resident_memory_from_runtime_headroom(monkeypatch):
    mib = 1024**2
    monkeypatch.setattr(preparation_memory, "process_resident_bytes", lambda: 768 * mib)
    monkeypatch.setattr(resources, "detect_local_limits", lambda: {"memory_bytes": 300 * mib})

    assert preparation_memory.preparation_available_bytes(1) == 256 * mib
    assert preparation_memory.preparation_available_bytes(2) == 300 * mib
