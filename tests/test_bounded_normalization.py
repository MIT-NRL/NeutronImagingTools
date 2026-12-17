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


def test_application_headroom_is_stable_and_respects_pressure_and_scheduler(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    gib = 1024**3
    limits = dict(allocation_bytes=16*gib, memory_bytes=4*gib)
    headroom = preparation_memory.application_headroom
    assert headroom(13*gib, limits, gib) == 12*gib
    assert headroom(13*gib, dict(limits, memory_bytes=9*gib), gib) == 12*gib
    assert headroom(13*gib, limits, 5*gib) == 8*gib
    assert headroom(16*gib, limits, gib) == 14*gib
    assert headroom(3*gib, limits, 4*gib) == 0
    assert headroom(13*gib, dict(limits, memory_bytes=gib//2), gib) == gib//4
    assert headroom(13*gib, dict(limits, allocation_constrained=True), gib) == 4*gib
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    assert headroom(13*gib, limits, gib) == 4*gib


def test_application_resident_includes_private_worker_pages(monkeypatch):
    import psutil
    from unittest.mock import Mock
    parent = Mock()
    worker = Mock()
    worker.memory_full_info.return_value.uss = 73
    parent.children.return_value = [worker]
    monkeypatch.setattr(psutil, "Process", lambda: parent)
    monkeypatch.setattr(preparation_memory, "process_resident_bytes", lambda: 101)
    assert preparation_memory.application_resident_bytes() == 174


def test_local_supervised_job_counts_gui_once(monkeypatch):
    import psutil
    from unittest.mock import Mock
    gui, job = Mock(pid=77), Mock(pid=78)
    gui.memory_info.return_value.rss = 120
    job.parents.return_value = [gui]
    job.memory_full_info.return_value.uss = 80
    job.children.return_value = []
    gui.children.return_value = [job]
    monkeypatch.setenv("NIT_LOCAL_LAUNCHER_PID", "77")
    monkeypatch.setattr(psutil, "Process", lambda: job)
    monkeypatch.setattr(preparation_memory, "process_resident_bytes", lambda: 90)
    assert preparation_memory.application_resident_bytes() == 200
    job.parents.return_value = []
    assert preparation_memory.application_resident_bytes() == 90
