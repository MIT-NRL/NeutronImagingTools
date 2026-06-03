"""Shared utility functions."""

from __future__ import annotations

from datetime import datetime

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


_NUMBA_BIN2D_PARALLEL = None
_NUMBA_MODULE = None
_NUMBA_THREADS_SET = None

try:
    import numba as _NUMBA_MODULE
except Exception:
    _NUMBA_MODULE = None


def _get_numba_bin2d_parallel():
    """
    Lazily compile/load the parallel Numba kernel used by bin_2d_array_fast.
    """
    global _NUMBA_BIN2D_PARALLEL
    if _NUMBA_BIN2D_PARALLEL is None:
        if _NUMBA_MODULE is None:
            return None
        njit = _NUMBA_MODULE.njit
        prange = _NUMBA_MODULE.prange

        @njit(cache=False, parallel=True)
        def _bin2d_parallel(arr, bx, by):
            m, n = arr.shape
            new_m = (m // bx) * bx
            new_n = (n // by) * by
            out_m = new_m // bx
            out_n = new_n // by
            out = np.empty((out_m, out_n), dtype=np.float32)
            inv = 1.0 / (bx * by)

            for i in prange(out_m):
                ii = i * bx
                for j in range(out_n):
                    jj = j * by
                    s = 0.0
                    for di in range(bx):
                        for dj in range(by):
                            s += arr[ii + di, jj + dj]
                    out[i, j] = s * inv
            return out

        _NUMBA_BIN2D_PARALLEL = _bin2d_parallel

    return _NUMBA_BIN2D_PARALLEL

def _set_numba_threads_if_needed(ncore):
    """
    Set Numba thread count only when the requested value changes.
    """
    global _NUMBA_THREADS_SET
    if _NUMBA_MODULE is None or ncore is None:
        return
    ncore = int(ncore)
    if ncore < 1:
        raise ValueError("ncore must be >= 1")
    if _NUMBA_THREADS_SET != ncore:
        _NUMBA_MODULE.set_num_threads(ncore)
        _NUMBA_THREADS_SET = ncore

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

    # Fast path: parallel Numba kernel.
    kernel = _get_numba_bin2d_parallel()
    if kernel is not None:
        _set_numba_threads_if_needed(ncore)
        # Keep original dtype/layout to avoid unnecessary copies; Numba handles strided arrays.
        try:
            return kernel(a, bx, by)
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
