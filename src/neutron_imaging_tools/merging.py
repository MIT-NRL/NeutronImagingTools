"""Temporal combination methods for repeated neutron images.

The robust methods in this module combine measurements at the same detector
pixel across time. Spatial neighborhoods are used only to estimate local
variation, choose temporal weights, and identify unstable edges. Neighboring
pixel intensities are never averaged into an output pixel, so ``local_window``
is not a box-filter width and does not directly blur the image.
"""

from __future__ import annotations

from collections.abc import Callable
import warnings

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter


MERGE_METHODS = ("mean", "median", "mad", "mad_adaptive")


def _as_temporal_stack(images, axis=0):
    """Return ``images`` as an ``(N, H, W)`` array and flag a 2-D input."""
    image_array = np.asarray(images)
    if image_array.size == 0:
        raise ValueError("images must contain nonempty detector images")
    if image_array.ndim == 2:
        return image_array[None, ...], True
    if image_array.ndim != 3:
        raise ValueError("images must be a 2-D image or 3-D stack")

    axis = int(axis)
    if axis < 0:
        axis += image_array.ndim
    if not 0 <= axis < image_array.ndim:
        raise ValueError(f"axis {axis} is invalid for a {image_array.ndim}-D stack")
    return np.moveaxis(image_array, axis, 0), False


def _validate_robust_options(stack, local_window, chunk_rows):
    if stack.shape[0] < 2:
        raise ValueError("MAD combination requires at least two images")
    if local_window < 3 or local_window % 2 == 0:
        raise ValueError("local_window must be an odd integer >= 3")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be >= 1")


def _temporal_median_and_mad(stack, chunk_rows):
    """Calculate a pixel-wise temporal median and Gaussian-scaled MAD."""
    _, height, width = stack.shape
    temporal_median = np.empty((height, width), dtype=np.float32)
    temporal_mad = np.empty((height, width), dtype=np.float32)

    for row_start in range(0, height, chunk_rows):
        row_stop = min(row_start + chunk_rows, height)
        block = np.asarray(stack[:, row_start:row_stop, :], dtype=np.float32)
        finite = np.isfinite(block)
        median = np.median if finite.all() else np.nanmedian
        if not finite.all():
            block = np.where(finite, block, np.nan)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
            block_median = median(block, axis=0).astype(np.float32)
            temporal_median[row_start:row_stop] = block_median
            temporal_mad[row_start:row_stop] = (
                1.4826 * median(np.abs(block - block_median[None, :, :]), axis=0)
            ).astype(np.float32)

    return temporal_median, temporal_mad


def _local_inverse_sd(frame, local_window, local_std_floor):
    """Return inverse local SD without spatially filtering output values."""
    finite = np.isfinite(frame)
    if finite.all():
        local_mean = uniform_filter(frame, size=local_window, mode='reflect')
        local_mean_sq = uniform_filter(np.square(frame), size=local_window, mode='reflect')
    else:
        support = uniform_filter(finite.astype(np.float32), size=local_window, mode='reflect')
        values = np.where(finite, frame, 0.)
        local_mean = np.divide(uniform_filter(values, size=local_window, mode='reflect'), support,
                               out=np.zeros_like(frame), where=support > 0)
        local_mean_sq = np.divide(uniform_filter(np.square(values), size=local_window, mode='reflect'), support,
                                  out=np.zeros_like(frame), where=support > 0)
    local_variance = np.maximum(
        local_mean_sq - np.square(local_mean),
        0.0,
    )
    weights = np.reciprocal(np.maximum(np.sqrt(local_variance), local_std_floor))
    return np.where(finite, weights, 0.)


def mad_average(
    images,
    *,
    axis=0,
    clip_sigma=8.0,
    local_window=5,
    scale_floor=1e-6,
    local_std_floor=1e-6,
    chunk_rows=128,
    return_diagnostics=False,
):
    """Combine repeated images with a MAD-gated, locally weighted average.

    A temporal median and median absolute deviation (MAD) are calculated at
    every detector pixel. Measurements farther than ``clip_sigma`` robust
    standard deviations from that temporal median are rejected. Accepted
    measurements are averaged across time with inverse-local-SD weights.

    The ``local_window`` neighborhood determines only the reliability weight
    assigned to each exposure. It never supplies replacement pixel values and
    therefore is not equivalent to spatial box or median filtering.

    This method is appropriate for registered repeated radiographs containing
    transient bright or dark artifacts. ``mad_adaptive_average`` is generally
    preferred when small inter-exposure motion may occur.
    """
    stack, was_2d = _as_temporal_stack(images, axis=axis)
    if was_2d or stack.shape[0] == 1:
        output = np.asarray(stack[0], dtype=np.float32)
        if return_diagnostics:
            return output, {
                "method": "mad",
                "n_images": 1,
                "rejected_fraction": 0.0,
                "accepted_count": np.isfinite(output).astype(np.uint32),
            }
        return output

    _validate_robust_options(stack, local_window, chunk_rows)
    if clip_sigma <= 0:
        raise ValueError("clip_sigma must be positive")
    if scale_floor <= 0 or local_std_floor <= 0:
        raise ValueError("scale floors must be positive")

    temporal_median, temporal_mad = _temporal_median_and_mad(
        stack, chunk_rows
    )
    rejection_scale = np.maximum(temporal_mad, scale_floor)
    weighted_sum = np.zeros(temporal_median.shape, dtype=np.float32)
    weight_sum = np.zeros(temporal_median.shape, dtype=np.float32)
    accepted_count = (
        np.zeros(temporal_median.shape, dtype=np.uint32)
        if return_diagnostics
        else None
    )
    rejected_samples = 0

    for source_frame in stack:
        frame = np.asarray(source_frame, dtype=np.float32)
        accepted = (
            np.abs(frame - temporal_median) <= clip_sigma * rejection_scale
        )
        weights = _local_inverse_sd(
            frame, local_window, local_std_floor
        )
        weights *= accepted
        weighted_sum += weights * np.where(accepted, frame, 0.)
        weight_sum += weights
        if accepted_count is not None:
            accepted_count += accepted
            rejected_samples += int(accepted.size - np.count_nonzero(accepted))

    combined = np.divide(
        weighted_sum,
        weight_sum,
        out=temporal_median.copy(),
        where=weight_sum > 0,
    ).astype(np.float32, copy=False)

    if not return_diagnostics:
        return combined
    return combined, {
        "method": "mad",
        "n_images": int(stack.shape[0]),
        "rejected_fraction": float(rejected_samples / stack.size),
        "accepted_count": accepted_count,
        "temporal_median": temporal_median,
        "temporal_mad": temporal_mad,
    }


def mad_adaptive_average(
    images,
    *,
    axis=0,
    bright_clip_sigma=6.0,
    dark_clip_sigma=6.0,
    local_window=5,
    edge_threshold_sigma=3.0,
    instability_ratio=2.5,
    edge_guard_size=11,
    noise_sample_stride=8,
    scale_floor=1e-6,
    local_std_floor=1e-6,
    chunk_rows=128,
    return_diagnostics=False,
    noise_factor=None,
):
    """Combine repeated images with adaptive MAD rejection and edge guarding.

    ``noise_factor`` may supply an externally calibrated global counting-noise
    factor for exact blockwise merging; None estimates it from this image.

    This begins with the same temporal MAD rejection and inverse-local-SD
    weighting used by :func:`mad_average`. It then adds two safeguards:

    1. A signal-dependent noise floor prevents an unusually small temporal MAD
       from rejecting normal counting-noise fluctuations.
    2. Where a strong spatial edge is also temporally unstable, the locally
       weighted result is replaced by the pixel-wise temporal median. This
       avoids blending the two sides of a slightly moving edge.

    The temporal median always uses the same detector coordinate across
    exposures. Spatial neighborhoods only estimate weights and the edge mask;
    neighboring intensities are not mixed into the output. Consequently, the
    5x5 default ``local_window`` is not a 5x5 spatial blur. Nonfinite exposures
    are omitted at their own detector pixel, with locally masked variance weights.
    A pixel with no finite exposures remains NaN; no spatial replacement is made.
    """
    stack, was_2d = _as_temporal_stack(images, axis=axis)
    if was_2d or stack.shape[0] == 1:
        output = np.asarray(stack[0], dtype=np.float32)
        if return_diagnostics:
            zeros = np.zeros(output.shape, dtype=bool)
            return output, {
                "method": "mad_adaptive",
                "n_images": 1,
                "rejected_fraction": 0.0,
                "edge_guard_fraction": 0.0,
                "edge_guard_mask": zeros,
                "accepted_count": np.isfinite(output).astype(np.uint32),
            }
        return output

    _validate_robust_options(stack, local_window, chunk_rows)
    if bright_clip_sigma <= 0 or dark_clip_sigma <= 0:
        raise ValueError("bright_clip_sigma and dark_clip_sigma must be positive")
    if edge_threshold_sigma <= 0 or instability_ratio <= 0:
        raise ValueError("edge thresholds must be positive")
    if edge_guard_size < 1 or edge_guard_size % 2 == 0:
        raise ValueError("edge_guard_size must be a positive odd integer")
    if noise_sample_stride < 1:
        raise ValueError("noise_sample_stride must be >= 1")
    if scale_floor <= 0 or local_std_floor <= 0:
        raise ValueError("scale floors must be positive")

    temporal_median, temporal_mad = _temporal_median_and_mad(
        stack, chunk_rows
    )
    sqrt_signal = np.sqrt(np.maximum(np.abs(temporal_median), 1.0))
    sampled_ratio = (
        temporal_mad[::noise_sample_stride, ::noise_sample_stride]
        / sqrt_signal[::noise_sample_stride, ::noise_sample_stride]
    )
    valid_ratio = np.isfinite(sampled_ratio) & (sampled_ratio > 0)
    if noise_factor is None:
        noise_factor = (
            float(np.median(sampled_ratio[valid_ratio]))
            if np.any(valid_ratio) else 1.0
        )
    elif not np.isfinite(noise_factor) or noise_factor <= 0:
        raise ValueError("noise_factor must be positive and finite")
    expected_noise = np.maximum(
        noise_factor * sqrt_signal, scale_floor
    ).astype(np.float32)
    rejection_scale = np.maximum(temporal_mad, expected_noise)

    weighted_sum = np.zeros(temporal_median.shape, dtype=np.float32)
    weight_sum = np.zeros(temporal_median.shape, dtype=np.float32)
    accepted_count = (
        np.zeros(temporal_median.shape, dtype=np.uint32)
        if return_diagnostics
        else None
    )
    rejected_samples = 0

    for source_frame in stack:
        frame = np.asarray(source_frame, dtype=np.float32)
        residual = frame - temporal_median
        accepted = (
            (residual <= bright_clip_sigma * rejection_scale)
            & (residual >= -dark_clip_sigma * rejection_scale)
        )
        weights = _local_inverse_sd(
            frame, local_window, local_std_floor
        )
        weights *= accepted
        weighted_sum += weights * np.where(accepted, frame, 0.)
        weight_sum += weights
        if accepted_count is not None:
            accepted_count += accepted
            rejected_samples += int(accepted.size - np.count_nonzero(accepted))

    combined = np.divide(
        weighted_sum,
        weight_sum,
        out=temporal_median.copy(),
        where=weight_sum > 0,
    ).astype(np.float32, copy=False)

    # A singleton detector dimension has no spatial derivative along that axis.
    gradient_y = np.gradient(temporal_median, axis=0) if temporal_median.shape[0] > 1 else np.zeros_like(temporal_median)
    gradient_x = np.gradient(temporal_median, axis=1) if temporal_median.shape[1] > 1 else np.zeros_like(temporal_median)
    gradient_magnitude = np.hypot(gradient_y, gradient_x)
    structural_edge = gradient_magnitude > edge_threshold_sigma * rejection_scale
    temporally_unstable = temporal_mad > instability_ratio * expected_noise
    edge_guard_mask = maximum_filter(
        structural_edge & temporally_unstable,
        size=edge_guard_size,
        mode="reflect",
    )
    combined[edge_guard_mask] = temporal_median[edge_guard_mask]

    if not return_diagnostics:
        return combined
    return combined, {
        "method": "mad_adaptive",
        "n_images": int(stack.shape[0]),
        "rejected_fraction": float(rejected_samples / stack.size),
        "edge_guard_fraction": float(np.mean(edge_guard_mask)),
        "accepted_count": accepted_count,
        "edge_guard_mask": edge_guard_mask,
        "estimated_noise_factor": noise_factor,
        "temporal_median": temporal_median,
        "temporal_mad": temporal_mad,
    }


def combine_images(
    images,
    method: str | Callable = "mad_adaptive",
    *,
    axis=0,
    return_diagnostics=False,
    **method_kwargs,
):
    """Combine a repeated-image stack with one named temporal method.

    Parameters
    ----------
    images : array-like
        A 3-D repeated-image stack. A single 2-D image is returned unchanged.
    method : {"mean", "median", "mad", "mad_adaptive"} or callable
        ``mad`` rejects temporal MAD outliers and averages accepted values with
        inverse-local-SD temporal weights. ``mad_adaptive`` additionally
        stabilizes rejection using the measured noise and switches to the
        temporal median at spatial edges that are temporally unstable.
    axis : int, default 0
        Stack axis indexing repeated measurements.
    return_diagnostics : bool, default False
        Return ``(combined, diagnostics)``. Robust methods provide rejection
        information; conventional methods provide basic method metadata.
    **method_kwargs
        Options forwarded to the selected robust method or callable.
    """
    if callable(method):
        result = method(images, axis=axis, **method_kwargs)
        if return_diagnostics:
            image_array = np.asarray(images)
            n_images = 1 if image_array.ndim == 2 else image_array.shape[axis]
            return np.asarray(result), {
                "method": getattr(method, "__name__", "callable"),
                "n_images": int(n_images),
            }
        return np.asarray(result)

    method = str(method).strip().lower()
    if method == "mad":
        return mad_average(
            images,
            axis=axis,
            return_diagnostics=return_diagnostics,
            **method_kwargs,
        )
    if method == "mad_adaptive":
        return mad_adaptive_average(
            images,
            axis=axis,
            return_diagnostics=return_diagnostics,
            **method_kwargs,
        )

    if method not in {"mean", "median", "sum", "first", "last"}:
        choices = ", ".join(
            repr(name)
            for name in (*MERGE_METHODS, "sum", "first", "last")
        )
        raise ValueError(f"Unknown merge method {method!r}; choose {choices}")
    if method_kwargs:
        unexpected = ", ".join(sorted(method_kwargs))
        raise TypeError(f"{method!r} does not accept method options: {unexpected}")

    stack, was_2d = _as_temporal_stack(images, axis=axis)
    if was_2d or stack.shape[0] == 1:
        combined = np.asarray(stack[0], dtype=np.float32)
    elif method == "mean":
        combined = np.mean(stack, axis=0, dtype=np.float32)
    elif method == "median":
        combined = np.median(stack, axis=0).astype(np.float32)
    elif method == "sum":
        combined = np.sum(stack, axis=0, dtype=np.float32)
    elif method == "first":
        combined = np.asarray(stack[0], dtype=np.float32)
    else:
        combined = np.asarray(stack[-1], dtype=np.float32)

    if not return_diagnostics:
        return combined
    return combined, {
        "method": method,
        "n_images": int(stack.shape[0]),
    }


__all__ = [
    "MERGE_METHODS",
    "combine_images",
    "mad_average",
    "mad_adaptive_average",
]
