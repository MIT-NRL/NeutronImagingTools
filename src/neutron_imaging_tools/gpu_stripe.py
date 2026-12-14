"""Run the TomoCuPy Vo filter on a single visible CUDA device."""

import numpy as np


def cuda_backend():
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no CUDA GPU is visible")
        from ._tomocupy_vo import remove_all_stripe
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"Vo GPU needs CuPy and a visible NVIDIA CUDA GPU: {exc}"
        ) from exc
    return cupy, remove_all_stripe


def filter_vo_gpu(data, params, *, cancel_event=None, report=None):
    """Correct a host row block in place with bounded device transfers."""
    from .advanced import _cancel

    _cancel(cancel_event)
    cupy, correct = cuda_backend()
    angles, rows, width = data.shape
    if width < 5:
        raise ValueError("Vo GPU requires at least five detector columns")
    with cupy.cuda.Device(0):
        free_bytes, _ = cupy.cuda.runtime.memGetInfo()
        # Sorting uses full-size int64 indices and temporary radix-sort buffers.
        # Keep space for driver allocations and other users of this GPU.
        budget = max(0, min(free_bytes * 3 // 4, free_bytes - 256 * 1024**2))
        batch = min(rows, 32, budget // (128 * angles * width))
        if not batch:
            raise MemoryError("Insufficient free GPU memory for one Vo detector row")
        pool = cupy.cuda.MemoryPool()
        pool.set_limit(size=budget)
        start = 0
        with cupy.cuda.using_allocator(pool.malloc):
            while start < rows:
                _cancel(cancel_event)
                stop = min(rows, start + batch)
                try:
                    device_data = cupy.asarray(np.ascontiguousarray(data[:, start:stop, :]))
                    result = cupy.asnumpy(correct(device_data, **params))
                except cupy.cuda.memory.OutOfMemoryError:
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
                    continue
                finally:
                    device_data = None
                _cancel(cancel_event)
                if result.shape != (angles, stop - start, width) or not np.isfinite(result).all():
                    raise ValueError("Vo GPU returned invalid sinogram data")
                data[:, start:stop, :] = result
                if report is not None:
                    for row in range(start + 1, stop + 1):
                        report(row)
                start = stop
