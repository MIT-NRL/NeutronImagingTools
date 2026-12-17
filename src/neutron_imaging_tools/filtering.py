"""Filtering and detector-artifact removal utilities."""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.ndimage import median_filter


def _as_image_stack(images, axis=0):
    """Return an image or projection stack as ``(N, H, W)``."""
    image_array = np.asarray(images)
    if image_array.ndim == 2:
        return image_array[None, ...], True
    if image_array.ndim != 3:
        raise ValueError("images must be a 2-D image or 3-D image stack")

    axis = int(axis)
    if axis < 0:
        axis += image_array.ndim
    if not 0 <= axis < image_array.ndim:
        raise ValueError(f"axis {axis} is invalid for a {image_array.ndim}-D stack")
    return np.moveaxis(image_array, axis, 0), False


def _robust_scale(values):
    """Return the center and Gaussian-consistent MAD of finite values."""
    values = np.asarray(values)
    finite_values = values[np.isfinite(values)].astype(np.float64, copy=False)
    if finite_values.size == 0:
        raise ValueError("No finite values are available for noise estimation")

    center = float(np.median(finite_values))
    scale = float(
        1.4826 * np.median(np.abs(finite_values - center))
    )
    return center, max(scale, float(np.finfo(np.float32).eps))


def estimate_outlier_threshold(
    images,
    *,
    size=5,
    sigma_multiplier=8.0,
    axis=0,
    target_samples=1_000_000,
    calibration_frames=8,
    return_diagnostics=False,
):
    """Estimate an outlier-replacement threshold from the full detector field.

    Representative frames are distributed through the input stack, and full
    detector rows are sampled from each selected frame. A horizontal median
    residual is used only to estimate the ordinary pixel-noise scale. The
    returned threshold is ``sigma_multiplier`` times the Gaussian-consistent
    MAD of those residuals.

    Sampling complete rows preserves the median neighborhood while bounding
    memory use. No hand-selected ROI is used, so the estimate works for a set
    of radiographs or tomography projections without experiment-specific
    coordinates.
    """
    if size < 3 or size % 2 == 0:
        raise ValueError("size must be an odd integer >= 3")
    if sigma_multiplier <= 0:
        raise ValueError("sigma_multiplier must be positive")
    if target_samples < 1 or calibration_frames < 1:
        raise ValueError("target_samples and calibration_frames must be >= 1")

    stack, _ = _as_image_stack(images, axis=axis)
    n_images, height, width = stack.shape
    n_calibration = min(n_images, int(calibration_frames))
    frame_indices = np.unique(
        np.linspace(0, n_images - 1, n_calibration, dtype=int)
    )
    target_per_frame = max(1, int(target_samples) // frame_indices.size)
    sampled_rows = max(1, target_per_frame // width)
    row_step = max(1, height // sampled_rows)

    residual_samples = []
    for frame_index in frame_indices:
        sampled = np.asarray(
            stack[frame_index, ::row_step, :],
            dtype=np.float32,
        )
        reference = median_filter(
            sampled,
            size=(1, size),
            mode="reflect",
        )
        residual = sampled - reference
        residual_samples.append(residual[np.isfinite(residual)].ravel())

    residual_samples = np.concatenate(residual_samples)
    residual_center, noise_sigma = _robust_scale(residual_samples)
    threshold = float(sigma_multiplier * noise_sigma)

    if not return_diagnostics:
        return threshold
    return threshold, {
        "dif": threshold,
        "noise_sigma": noise_sigma,
        "residual_center": residual_center,
        "sigma_multiplier": float(sigma_multiplier),
        "sample_count": int(residual_samples.size),
        "frame_indices": frame_indices,
        "row_step": int(row_step),
        "size": int(size),
    }


def _resolve_backend(backend, size):
    backend = str(backend).strip().lower()
    if backend not in {"auto", "opencv", "scipy", "tomopy"}:
        raise ValueError("backend must be 'auto', 'opencv', 'scipy', or 'tomopy'")

    if backend in {"auto", "opencv"}:
        try:
            import cv2  # noqa: F401
        except ImportError:
            if backend == "opencv":
                raise ImportError(
                    "The OpenCV backend requires cv2. Install it with "
                    "'mamba install -c conda-forge opencv'."
                ) from None
        else:
            if size in {3, 5}:
                return "opencv"
            if backend == "opencv":
                raise ValueError(
                    "OpenCV supports float32 median filtering only for "
                    "size 3 or 5; use backend='scipy' for larger windows"
                )
            return "scipy"
        global _SCIPY_FALLBACK_WARNED
        if not _SCIPY_FALLBACK_WARNED:
            _SCIPY_FALLBACK_WARNED = True
            warnings.warn(
                "OpenCV (cv2) is not installed; outlier filtering uses the slower "
                "threaded SciPy median. Install opencv for much faster 3x3/5x5 filtering.",
                RuntimeWarning,
                stacklevel=3,
            )

    return "scipy" if backend == "auto" else backend


def _finite_working_frame(frame):
    """Convert one frame to float32 and replace nonfinite input safely."""
    working = np.asarray(frame, dtype=np.float32)
    nonfinite = ~np.isfinite(working)
    if not np.any(nonfinite):
        return working, nonfinite

    finite_sample = working[:: max(1, working.shape[0] // 256), ::8]
    finite_sample = finite_sample[np.isfinite(finite_sample)]
    fill_value = float(np.median(finite_sample)) if finite_sample.size else 0.0
    working = working.copy()
    working[nonfinite] = fill_value
    return working, nonfinite


_SCIPY_FALLBACK_WARNED = False
# Below this many pixels per band, thread start-up outweighs the gain.
_MIN_BAND_PIXELS = 256 * 1024


def _default_ncore():
    import os

    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _banded_median(frame, size, ncore):
    """Bit-identical SciPy median filter evaluated in parallel row bands.

    SciPy's ``rank_filter`` is single-threaded but releases the GIL. Each band
    carries a ``size // 2`` row halo, so every output row sees exactly the
    neighborhood of the serial call; outer bands keep the true image edge so
    ``mode="reflect"`` boundary handling is unchanged.
    """
    height, width = frame.shape
    workers = max(1, min(int(ncore), height // max(1, size),
                         (height * width) // _MIN_BAND_PIXELS))
    if workers <= 1:
        return median_filter(frame, size=(size, size), mode="reflect")
    from concurrent.futures import ThreadPoolExecutor

    halo = size // 2
    edges = np.linspace(0, height, workers + 1).astype(int)
    output = np.empty_like(frame)

    def band(index):
        start, stop = int(edges[index]), int(edges[index + 1])
        low, high = max(0, start - halo), min(height, stop + halo)
        output[start:stop] = median_filter(
            frame[low:high], size=(size, size), mode="reflect"
        )[start - low:stop - low]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(band, range(workers)))
    return output


def _spatial_median(frame, size, backend, ncore=None):
    if backend == "opencv":
        import cv2

        return cv2.medianBlur(np.ascontiguousarray(frame), int(size))
    return _banded_median(frame, size, _default_ncore() if ncore is None else ncore)


def _tomopy_filter_frame(frame, size, dif, symmetric, ncore):
    """Apply TomoPy's ordered outlier passes without changing NumExpr threads."""
    try:
        import tomopy  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "The TomoPy backend requires tomopy. Install it with "
            "'conda install -c conda-forge tomopy'."
        ) from exc

    workers = _default_ncore() if ncore is None else ncore
    threshold = np.float32(dif)

    def bright_pass(image):
        median = _banded_median(image, size, workers)
        return np.where(image - median >= threshold, median, image)

    filtered = bright_pass(frame)
    if symmetric:
        filtered = -bright_pass(-filtered)
    return filtered


def remove_outliers(
    images,
    *,
    size=5,
    dif="auto",
    sigma_multiplier=8.0,
    symmetric=True,
    backend="auto",
    axis=0,
    threshold_mode="shared",
    target_samples=1_000_000,
    calibration_frames=8,
    ncore=None,
    preserve_dtype=True,
    return_diagnostics=False,
):
    """Replace sparse bright and dark detector outliers with a spatial median.

    A pixel is replaced only when its difference from a spatial median is at
    least ``dif``. With the default ``dif="auto"``, NIT measures the robust
    image-noise scale and uses ``8 * noise_sigma``. Ordinary pixels are copied
    unchanged, so this is selective outlier replacement rather than median
    filtering of the full image.

    ``backend="auto"`` uses OpenCV's optimized C++ 5x5 median routine when
    available and otherwise falls back to SciPy. The default one-pass
    symmetric mask detects bright and dark outliers against the same median,
    avoiding the order dependence of consecutive bright and dark passes.
    ``backend="opencv"`` requires the optional ``opencv`` Conda package;
    ``backend="tomopy"`` requires the optional ``tomopy`` Conda package.

    For a stack, ``threshold_mode="shared"`` estimates one threshold from up
    to ``calibration_frames`` distributed images. This is recommended for
    tomography because every projection receives a consistent criterion.
    ``threshold_mode="per_image"`` estimates a separate threshold per frame.
    Spatial filtering is always independent for every projection; values are
    never mixed between projection angles.
    """
    if size < 3 or size % 2 == 0:
        raise ValueError("size must be an odd integer >= 3")
    if threshold_mode not in {"shared", "per_image"}:
        raise ValueError("threshold_mode must be 'shared' or 'per_image'")

    stack, was_2d = _as_image_stack(images, axis=axis)
    original_dtype = stack.dtype
    backend_used = _resolve_backend(backend, size)
    threshold_diagnostics = None

    automatic = dif is None or (
        isinstance(dif, str) and dif.strip().lower() == "auto"
    )
    if isinstance(dif, str) and not automatic:
        raise ValueError("dif must be a positive number or 'auto'")

    if automatic and threshold_mode == "shared":
        thresholds, threshold_diagnostics = estimate_outlier_threshold(
            stack,
            size=size,
            sigma_multiplier=sigma_multiplier,
            target_samples=target_samples,
            calibration_frames=calibration_frames,
            return_diagnostics=True,
        )
        thresholds = np.full(stack.shape[0], thresholds, dtype=np.float64)
    elif automatic:
        threshold_info = [
            estimate_outlier_threshold(
                frame,
                size=size,
                sigma_multiplier=sigma_multiplier,
                target_samples=target_samples,
                calibration_frames=1,
                return_diagnostics=True,
            )
            for frame in stack
        ]
        thresholds = np.asarray([item[0] for item in threshold_info])
        threshold_diagnostics = {
            "dif": thresholds.copy(),
            "noise_sigma": np.asarray(
                [item[1]["noise_sigma"] for item in threshold_info]
            ),
            "sigma_multiplier": float(sigma_multiplier),
            "size": int(size),
        }
    else:
        manual_dif = float(dif)
        if not np.isfinite(manual_dif) or manual_dif <= 0:
            raise ValueError("dif must be positive; use 'auto' for estimation")
        thresholds = np.full(stack.shape[0], manual_dif, dtype=np.float64)

    output_dtype = original_dtype if preserve_dtype else np.dtype(np.float32)
    output = np.empty(stack.shape, dtype=output_dtype)
    changed_counts = np.zeros(stack.shape[0], dtype=np.int64)
    bright_counts = np.zeros(stack.shape[0], dtype=np.int64)
    dark_counts = np.zeros(stack.shape[0], dtype=np.int64)
    nonfinite_counts = np.zeros(stack.shape[0], dtype=np.int64)
    start_time = time.perf_counter()

    for frame_index, source_frame in enumerate(stack):
        frame, nonfinite = _finite_working_frame(source_frame)
        threshold = float(thresholds[frame_index])

        if backend_used == "tomopy":
            corrected = _tomopy_filter_frame(
                frame,
                size,
                threshold,
                symmetric,
                ncore,
            )
            changed = (corrected != frame) | nonfinite
            reference = _spatial_median(frame, size, "scipy", ncore)
            residual = frame - reference
            bright = residual >= threshold
            dark = (residual <= -threshold) if symmetric else np.zeros_like(bright)
        else:
            reference = _spatial_median(frame, size, backend_used, ncore)
            residual = frame - reference
            bright = residual >= threshold
            dark = (residual <= -threshold) if symmetric else np.zeros_like(bright)
            changed = bright | dark | nonfinite
            corrected = np.where(changed, reference, frame)

        changed_counts[frame_index] = np.count_nonzero(changed)
        bright_counts[frame_index] = np.count_nonzero(bright)
        dark_counts[frame_index] = np.count_nonzero(dark)
        nonfinite_counts[frame_index] = np.count_nonzero(nonfinite)

        if np.issubdtype(output_dtype, np.integer):
            limits = np.iinfo(output_dtype)
            corrected = np.clip(corrected, limits.min, limits.max)
        output[frame_index] = corrected.astype(output_dtype, copy=False)

    elapsed = time.perf_counter() - start_time
    output = output[0] if was_2d else np.moveaxis(output, 0, axis)

    if not return_diagnostics:
        return output

    pixels_per_frame = stack.shape[1] * stack.shape[2]
    diagnostics = {
        "backend": backend_used,
        "size": int(size),
        "dif": float(thresholds[0]) if was_2d else thresholds,
        "sigma_multiplier": float(sigma_multiplier) if automatic else None,
        "threshold_mode": threshold_mode,
        "symmetric": bool(symmetric),
        "changed_fraction": float(np.sum(changed_counts) / stack.size),
        "changed_fraction_per_image": changed_counts / pixels_per_frame,
        "bright_fraction_per_image": bright_counts / pixels_per_frame,
        "dark_fraction_per_image": dark_counts / pixels_per_frame,
        "input_nonfinite_fraction_per_image": nonfinite_counts / pixels_per_frame,
        "elapsed_seconds": float(elapsed),
        "threshold_diagnostics": threshold_diagnostics,
    }
    return output, diagnostics


def _legacy_tomopy_remove_gammas(
    image,
    *,
    size,
    ncore,
    dif,
    axis,
    symmetric,
    preserve_dtype,
):
    """Preserve the historical negative-``dif`` TomoPy behavior."""
    try:
        import tomopy as tp
    except ImportError as exc:
        raise ImportError(
            "Legacy negative-dif filtering requires tomopy. Install it with "
            "'conda install -c conda-forge tomopy'."
        ) from exc

    image_array = np.asarray(image)
    original_dtype = image_array.dtype
    filtered = tp.remove_outlier(
        image_array,
        dif=float(dif),
        size=int(size),
        axis=axis,
        ncore=ncore,
    )
    if symmetric:
        filtered = -tp.remove_outlier(
            -filtered,
            dif=float(dif),
            size=int(size),
            axis=axis,
            ncore=ncore,
        )
    if not preserve_dtype:
        return filtered
    if np.issubdtype(original_dtype, np.integer):
        limits = np.iinfo(original_dtype)
        return np.clip(filtered, limits.min, limits.max).astype(original_dtype)
    return filtered.astype(original_dtype, copy=False)


def remove_gammas(
    image,
    size=5,
    ncore=None,
    dif="auto",
    axis=0,
    symmetric=True,
    preserve_dtype=True,
    verbose=False,
    backend="auto",
    sigma_multiplier=8.0,
    return_diagnostics=False,
    **kwargs,
):
    """Compatibility name for :func:`remove_outliers`.

    New calls use automatic selective filtering and do not require TomoPy.
    An explicitly negative ``dif`` retains the historical TomoPy behavior for
    old notebooks, but it effectively replaces most pixels and can blur data.
    """
    if not isinstance(dif, str) and dif is not None and float(dif) < 0:
        warnings.warn(
            "Negative dif uses the legacy TomoPy two-pass behavior and can "
            "blur the image. Prefer dif='auto'.",
            FutureWarning,
            stacklevel=2,
        )
        if return_diagnostics:
            raise ValueError(
                "Diagnostics are unavailable for legacy negative-dif filtering"
            )
        return _legacy_tomopy_remove_gammas(
            image,
            size=size,
            ncore=ncore,
            dif=dif,
            axis=axis,
            symmetric=symmetric,
            preserve_dtype=preserve_dtype,
        )

    result = remove_outliers(
        image,
        size=size,
        dif=dif,
        sigma_multiplier=sigma_multiplier,
        symmetric=symmetric,
        backend=backend,
        axis=axis,
        ncore=ncore,
        preserve_dtype=preserve_dtype,
        return_diagnostics=return_diagnostics,
        **kwargs,
    )
    if verbose:
        diagnostics = result[1] if return_diagnostics else None
        if diagnostics is None:
            print(
                f"remove_gammas: backend={_resolve_backend(backend, size)}, "
                f"size={size}, dif={dif}"
            )
        else:
            print(
                f"remove_gammas: backend={diagnostics['backend']}, "
                f"dif={diagnostics['dif']}, "
                f"changed={100 * diagnostics['changed_fraction']:.5f}%"
            )
    return result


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


__all__ = [
    "estimate_outlier_threshold",
    "remove_outliers",
    "remove_gammas",
    "spotclean",
]
