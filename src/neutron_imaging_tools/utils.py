"""Shared utility functions."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from threading import Lock

import numpy as np
from skimage import filters, measure


def find_center(image, use_largest=True, weighted=False):
    """Estimate the center of the foreground object in a 2D image.

    The image is thresholded with Otsu's method, connected components are
    measured, and either the largest component or first component centroid is
    returned as integer ``(row, col)`` coordinates.
    """
    threshold_value = filters.threshold_otsu(image)
    binary = image > threshold_value

    labeled = measure.label(binary)
    props = measure.regionprops(labeled, intensity_image=image)

    if not props:
        raise ValueError("No foreground region found in image.")

    if use_largest:
        region = max(props, key=lambda p: p.area)
    else:
        region = props[0]

    center = region.weighted_centroid if weighted else region.centroid
    return tuple(map(int, center))

def epics_timestamp_to_local_datetime(epics_timestamp):
    """
    Convert an EPICS timestamp (seconds since 1990-01-01) to a local datetime object.
    """
    unix_epoch = datetime(1970, 1, 1)
    epics_epoch = datetime(1990, 1, 1)
    offset = (epics_epoch - unix_epoch).total_seconds()
    unix_timestamp = epics_timestamp + offset
    return datetime.fromtimestamp(unix_timestamp)

def bin_2d_array(arr, bin_size):
    """
    Bins a 2D array by averaging over non-overlapping windows of size (bin_size_x, bin_size_y).
    If the array shape is not divisible by the bin size, it will be cropped from the end.

    Parameters:
        arr (np.ndarray): Input 2D array.
        bin_size (tuple): (bin_size_x, bin_size_y) for rows and columns.

    Returns:
        np.ndarray: The binned 2D array.
    """
    if arr.ndim != 2:
        raise ValueError("Input array must be 2D")

    bin_size_x, bin_size_y = bin_size
    if bin_size_x == 1 and bin_size_y == 1:
        return arr

    m, n = arr.shape

    # Crop the array so that its shape is divisible by the bin sizes
    new_m = m - (m % bin_size_x)
    new_n = n - (n % bin_size_y)
    if new_m != m or new_n != n:
        arr = arr[:new_m, :new_n]

    # Reshape and compute the mean over the binned sections
    return arr.reshape(new_m // bin_size_x, bin_size_x, new_n // bin_size_y, bin_size_y).mean(axis=(1, 3))


_NUMBA_MODULE = None

try:
    import numba as _NUMBA_MODULE
except Exception:
    _NUMBA_MODULE = None


if _NUMBA_MODULE is not None:
    _prange = _NUMBA_MODULE.prange

    def _bin2d_kernel(arr, bx, by):
        m, n = arr.shape
        out = np.empty((m // bx, n // by), dtype=np.float32)
        inv = 1.0 / (bx * by)
        for i in _prange(out.shape[0]):
            for j in range(out.shape[1]):
                total = 0.0
                for di in range(bx):
                    for dj in range(by):
                        total += arr[i * bx + di, j * by + dj]
                out[i, j] = total * inv
        return out

    _bin2d_serial = _NUMBA_MODULE.njit(nogil=True)(_bin2d_kernel)
    _bin2d_parallel = _NUMBA_MODULE.njit(nogil=True, parallel=True)(_bin2d_kernel)
    _workqueue_lock = Lock()


def _set_numba_threads_if_needed(ncore):
    """
    Set the calling thread's Numba mask when its requested value changes.
    """
    if _NUMBA_MODULE is None or ncore is None:
        return
    ncore = int(ncore)
    if ncore < 1:
        raise ValueError("ncore must be >= 1")
    # NUMBA_NUM_THREADS can be lower than Slurm's allocation. Numba fixes
    # the pool size at import and rejects masks larger than that pool.
    ncore = min(ncore, _NUMBA_MODULE.config.NUMBA_NUM_THREADS)
    if _NUMBA_MODULE.get_num_threads() != ncore:
        _NUMBA_MODULE.set_num_threads(ncore)

def bin_2d_array_fast(arr, bin_size, ncore=None, out_dtype=np.float32):
    """
    Fast 2D binning with optional multithreading via Numba.
    Falls back to a NumPy implementation if Numba is unavailable.

    Parameters:
        arr (np.ndarray): Input 2D array.
        bin_size (int or tuple): Bin factor as int or (row_bin, col_bin).
        ncore (int or None): Number of CPU threads for Numba path.
            If None, Numba default thread count is used.
        out_dtype (np.dtype): Output/accumulator dtype for NumPy fallback path.

    Returns:
        np.ndarray: Binned 2D array.
    """
    if arr.ndim != 2:
        raise ValueError("Input array must be 2D")

    if isinstance(bin_size, int):
        bx = by = bin_size
    else:
        bx, by = bin_size

    if bx < 1 or by < 1:
        raise ValueError("bin_size values must be >= 1")
    if bx == 1 and by == 1:
        return arr

    m, n = arr.shape
    new_m = (m // bx) * bx
    new_n = (n // by) * by
    if new_m == 0 or new_n == 0:
        raise ValueError("bin_size is larger than array dimensions")

    a = arr[:new_m, :new_n]

    if ncore is not None and int(ncore) < 1:
        raise ValueError("ncore must be >= 1")
    if _NUMBA_MODULE is not None:
        # One-thread file workers use a serial kernel that releases the GIL
        # without entering Numba's parallel scheduler.
        if ncore == 1 or _NUMBA_MODULE.config.NUMBA_NUM_THREADS == 1:
            try:
                return _bin2d_serial(a, bx, by)
            except Exception:
                pass
        else:
            _set_numba_threads_if_needed(ncore)
            _NUMBA_MODULE.get_num_threads()  # Initializes the selected backend.
            lock = _workqueue_lock if _NUMBA_MODULE.threading_layer() == "workqueue" else nullcontext()
            try:
                with lock:
                    return _bin2d_parallel(a, bx, by)
            except Exception:
                pass

    # Fallback path: pure NumPy, still fully vectorized.
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    out = a.reshape(new_m // bx, bx, new_n // by, by).sum(axis=(1, 3), dtype=out_dtype)
    out *= 1.0 / (bx * by)
    return out


__all__ = [
    "find_center",
    "epics_timestamp_to_local_datetime",
    "bin_2d_array",
    "bin_2d_array_fast",
]
