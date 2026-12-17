"""Frame/row parallelism must be exact and the verification caches safe."""
import os
import threading
import time

import numpy as np
import pytest
from scipy.ndimage import median_filter

from neutron_imaging_tools import advanced, filtering, workflow
from neutron_imaging_tools.workflow_runner import _ordered_parallel, _stripe_block_plan, _stripe_blocks


@pytest.mark.parametrize("size", [3, 5, 7])
@pytest.mark.parametrize("shape", [(37, 53), (1031, 611)])
def test_banded_scipy_median_is_bit_identical(size, shape, monkeypatch):
    monkeypatch.setattr(filtering, "_MIN_BAND_PIXELS", 64)
    frame = np.random.default_rng(size).normal(size=shape).astype(np.float32)
    expected = median_filter(frame, size=(size, size), mode="reflect")
    assert np.array_equal(filtering._banded_median(frame, size, 13), expected)


def test_ordered_parallel_preserves_order_and_bounds_inflight():
    active, peak = [0], [0]

    def work(value):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        time.sleep(0.002 * (value % 3))
        active[0] -= 1
        return value * 2

    assert list(_ordered_parallel(work, range(40), 4, None)) == list(range(0, 80, 2))
    assert peak[0] <= 5


def test_stripe_memory_plan_does_not_spend_the_row_block_on_worker_scratch():
    # A prime chunk height used to force a 1-row block when the full chunk
    # did not fit. Reserve scratch and block rows within the same budget.
    chunk_rows = 257
    workers, rows = _stripe_block_plan(chunk_rows, 8, 100, 5, 1067)
    assert (workers, rows) == (7, 20)
    blocks = list(_stripe_blocks(2 * chunk_rows + 5, chunk_rows, rows))
    assert blocks[-1] == (2 * chunk_rows, 2 * chunk_rows + 5)
    assert all(workers <= stop - start <= rows for start, stop in blocks[:-1])
    assert all(start // chunk_rows == (stop - 1) // chunk_rows for start, stop in blocks)
    assert all(previous[1] == current[0] for previous, current in zip(blocks, blocks[1:]))

def test_tomopy_filter_concurrent_frames_match_original_two_passes():
    tomopy = pytest.importorskip("tomopy")
    source = np.random.default_rng(31).normal(0, 2, (4, 37, 53)).astype(np.float32)
    bright = tomopy.remove_outlier(source, dif=2.5, size=5, axis=0, ncore=1)
    reference = -tomopy.remove_outlier(-bright, dif=2.5, size=5, axis=0, ncore=1)
    actual = list(_ordered_parallel(
        lambda frame: filtering._tomopy_filter_frame(frame, 5, 2.5, True, 1),
        source, 3, None,
    ))
    np.testing.assert_array_equal(actual, reference)


def test_vo_row_workers_match_tomopy_without_its_shared_dispatcher(monkeypatch):
    stripe = pytest.importorskip("tomopy.prep.stripe")

    rng = np.random.default_rng(90)
    source = rng.uniform(.4, .8, (25, 4, 60)).astype(np.float32)
    source[:, :, 27] *= .75
    params = {"snr": 2.5, "la_size": 15, "sm_size": 7, "ncore": 1, "nchunk": 1}
    kernel = stripe._remove_all_stripe
    reference = source.copy()
    kernel(reference, 2.5, 15, 7, 1)
    rendezvous = threading.Barrier(2, timeout=10)

    def synchronized(*args, **kwargs):
        rendezvous.wait()
        return kernel(*args, **kwargs)

    def reject_nested_dispatch(*args, **kwargs):
        pytest.fail("Vo row worker called TomoPy's shared multiprocessing dispatcher")

    monkeypatch.setattr(stripe, "_remove_all_stripe", synchronized)
    monkeypatch.setattr(stripe.mproc, "distribute_jobs", reject_nested_dispatch)
    actual = source.copy()
    list(_ordered_parallel(
        lambda row: advanced._stripe_rows(actual[:, row:row + 1], "vo", params),
        range(source.shape[1]), 2, None,
    ))
    np.testing.assert_array_equal(actual, reference)


def test_verified_stage_skips_rehash_until_a_chunk_changes(tmp_path, monkeypatch):
    store = workflow.StageStore(tmp_path)
    store.write_stage("s", {"a": np.arange(12, dtype=np.float32).reshape(3, 4)}, {})
    calls = []
    original = workflow._array_hash
    monkeypatch.setattr(workflow, "_array_hash", lambda *a, **k: calls.append(1) or original(*a, **k))
    # Stamps recorded within the racy window are re-hashed once.
    monkeypatch.setattr(workflow, "_RACY_NS", 0)
    store.open_stage("s", verify_data=True)
    store.open_stage("s", verify_data=True)
    assert len(calls) <= 1
    import zarr

    group = zarr.open_group(str(tmp_path / "s"), mode="r+")
    group["a"][0, 0] = 99.0
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.open_stage("s", verify_data=True)


def test_source_hash_cache_rejects_racy_rewrite(tmp_path):
    path = tmp_path / "x.tif"
    path.write_bytes(b"first")
    first = workflow.source_identity([path])
    path.write_bytes(b"other")
    second = workflow.source_identity([path])
    assert first["files"][0]["sha256"] != second["files"][0]["sha256"]
