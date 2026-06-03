"""Filtering and artifact-removal utilities."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter


def remove_gammas(
    image,
    size=6,
    ncore=None,
    dif=-1,
    axis=0,
    symmetric=True,
    preserve_dtype=True,
    verbose=False,
):
    """
    Remove bright and optionally dark gamma/zinger artifacts using TomoPy.

    This function intentionally uses TomoPy's ``remove_outlier`` implementation.
    If ``symmetric`` is True, the same TomoPy filter is applied to ``-image`` to
    suppress dark zingers as well.
    """
    try:
        import tomopy as tp
    except ImportError as exc:
        raise ImportError("remove_gammas requires tomopy to be installed") from exc

    image_array = np.asarray(image)
    original_dtype = image_array.dtype

    if verbose:
        print(f"remove_gammas input:  min={np.min(image_array)}, max={np.max(image_array)}")

    filtered = tp.remove_outlier(
        image_array,
        dif=float(dif),
        size=int(size),
        axis=axis,
        ncore=ncore,
    )

    if verbose:
        print(f"after bright pass:    min={np.min(filtered)}, max={np.max(filtered)}")

    if symmetric:
        filtered = -tp.remove_outlier(
            -filtered,
            dif=float(dif),
            size=int(size),
            axis=axis,
            ncore=ncore,
        )
        if verbose:
            print(f"after dark pass:      min={np.min(filtered)}, max={np.max(filtered)}")

    if not preserve_dtype:
        return filtered

    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        return np.clip(filtered, info.min, info.max).astype(original_dtype)

    return filtered.astype(original_dtype, copy=False)


def _spotclean(img, size=5, threshold=0.95):
    """Median-filter outlier replacement for one 2D image."""
    fimg = median_filter(img, size)
    dimg = np.abs(img - fimg)

    nbins = 256
    h, dx = np.histogram(dimg, bins=nbins, density=True)
    ch = np.cumsum(h)
    ch = ch / np.max(ch)
    th = np.min(dx[np.where(ch > threshold)])
    mask = dimg < th
    return mask * img + (1 - mask) * fimg


def spotclean(img, size=5, threshold=0.95):
    """Apply median-based spot cleaning to a 2D image or each plane of a 3D stack."""
    if len(img.shape) == 2:
        return _spotclean(img, size, threshold)

    fimg = np.zeros(img.shape)
    for idx in range(img.shape[0]):
        fimg[idx] = _spotclean(img[idx], size, threshold)
    return fimg


__all__ = ["remove_gammas", "spotclean"]
