"""Quantitative preprocessing and parallel-beam geometry initializers.

Arrays use ``(angle, detector_row, detector_column)``. Centers are zero-based
pixel-center coordinates, including fractional pixels, as in LEAP ``centerCol``.
This module does not estimate out-of-plane axis pitch or angle-dependent wobble.
"""

from concurrent.futures import CancelledError
from importlib import import_module

import numpy as np
from scipy import ndimage


_BACKENDS = {
    "vo": ("tomopy.prep.stripe", "_remove_all_stripe"),
    "fourier_wavelet": ("algotom.prep.removal", "remove_stripe_based_wavelet_fft"),
    "bm3d": ("bm3dornl.bm3d", "bm3d_ring_artifact_removal"),
    "fourier_svd": ("bm3dornl.fourier_svd", "fourier_svd_removal"),
}


def _backend(method):
    module, name = _BACKENDS[method]
    try:
        implementation = import_module(module)
        if method in ("bm3d", "fourier_svd"):
            # BM3DORNL can import its Python wrapper with a missing native
            # extension; inspect the actual processing dependency as well.
            import_module("bm3dornl.bm3d_rust")
        return getattr(implementation, name)
    except (ImportError, AttributeError, OSError) as exc:
        raise ImportError(f"{method} requires a working {module}.{name}: {exc}") from exc


def advanced_capabilities():
    """Report usable ring-removal backends, including import/linker failures."""
    result = {name: {"available": True, "error": None}
              for name in ("none", "sorting")}
    for name in _BACKENDS:
        try:
            _backend(name)
            result[name] = {"available": True, "error": None}
        except ImportError as exc:
            result[name] = {"available": False, "error": str(exc)}
    from .gpu_stripe import cuda_backend

    try:
        cuda_backend()
    except RuntimeError as exc:
        result["vo_gpu"] = {"available": False, "error": str(exc)}
    else:
        result["vo_gpu"] = {"available": True, "error": None}
    return result


def _stack(projections, *, finite=True):
    data = np.asarray(projections, dtype=np.float32)
    if data.ndim != 3 or min(data.shape) < 1:
        raise ValueError("Expected nonempty (angle, row, column) projections")
    if finite and not np.isfinite(data).all():
        raise ValueError("Projections contain nonfinite values; supply valid detector support")
    return data


def _cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Processing cancelled")


def _sorting(sinogram, size=21, dim=1):
    """Vo et al. (2018), sorting algorithm 3; angle is axis 0.

    https://doi.org/10.1364/OE.26.028396
    Sort each detector column, smooth neighboring columns at equal ranks, and
    invert each column's permutation. No angular median is applied for dim=1.
    """
    size = int(size)
    if size < 1 or dim not in (1, 2):
        raise ValueError("Sorting requires size >= 1 and dim in (1, 2)")
    indices = np.argsort(sinogram, axis=0, kind="stable")
    ordered = np.take_along_axis(sinogram, indices, axis=0)
    ordered = ndimage.median_filter(ordered, size=(1 if dim == 1 else size, size),
                                    mode="reflect")
    result = np.empty_like(sinogram)
    np.put_along_axis(result, indices, ordered, axis=0)
    return result


def _stripe_rows(data, method, params, *, cancel_event=None, report=None):
    """Filter finite float32 transmission in place, with private row buffers."""
    if method == "vo_gpu":
        from .gpu_stripe import filter_vo_gpu

        filter_vo_gpu(data, params, cancel_event=cancel_event, report=report)
        return
    native_bm3d = method in ("bm3d", "fourier_svd")
    function = _sorting if method == "sorting" else _backend(method)
    if native_bm3d:
        from ._bm3d_worker import run_bm3d
    if method == "fourier_svd" and min(data.shape[0], data.shape[2]) < 10:
        raise ValueError("Fourier-SVD requires at least 10 angles and 10 detector columns")
    if method == "bm3d" and params.get("log_domain_input", False):
        raise ValueError("Transmission input requires log_domain_input=False")
    if method == "vo":
        # TomoPy's public dispatcher uses module-global shared-memory state
        # and creates a multiprocessing manager even with ncore=1. Its row
        # kernel only uses its arguments and can run concurrently in threads.
        params = {"snr": 3, "la_size": 61, "sm_size": 21, "dim": 1} | params
        params.pop("ncore", None)
        params.pop("nchunk", None)
    for row in range(data.shape[1]):
        _cancel(cancel_event)
        sino = np.array(data[:, row, :], order="C", copy=True)
        if method == "vo":
            function(sino[:, None, :], **params)
            corrected = sino
        elif native_bm3d:
            corrected = np.asarray(run_bm3d(method, sino, params, backend=function), dtype=np.float32)
        else:
            corrected = np.asarray(function(sino, **params), dtype=np.float32)
        if corrected.shape != sino.shape or not np.isfinite(corrected).all():
            raise ValueError(f"{method} returned invalid sinogram data")
        data[:, row, :] = corrected
        if report is not None:
            report(row + 1)


def preprocess_projections(projections, settings, *, progress=None, cancel_event=None):
    """Return processed float32 transmission and diagnostics without rescaling.

    Flat/dark normalization and raw-count outlier removal precede this call;
    minus-log follows it. ``ring_params`` and ``denoise_params`` are passed in
    physical input intensity units. Ring methods operate on each (angle, column)
    sinogram; denoisers operate on each (row, column) projection. The input is
    never modified. Missing optional implementations raise ImportError.
    ``progress(fraction, message)`` is called between cancellable work units.
    """
    source = _stack(projections)
    data = source.copy()
    ring = str(settings.get("ring_method", "none")).lower().replace("-", "_")
    denoise = str(settings.get("denoise_method", settings.get("denoise", "none"))).lower()
    ring_params = dict(settings.get("ring_params") or {})
    denoise_params = dict(settings.get("denoise_params") or {})
    if ring not in ("none", "sorting", "vo_gpu", *_BACKENDS):
        raise ValueError(f"Unknown ring-removal method: {ring}")
    if denoise not in ("none", "median", "bilateral", "nlm", "bm3d_cpu", "bm3d_gpu"):
        raise ValueError(f"Unknown denoiser: {denoise}")
    _cancel(cancel_event)
    total = (data.shape[1] if ring != "none" else 0) + (data.shape[0] if denoise != "none" else 0)
    done = 0

    def report(message):
        nonlocal done
        done += 1
        if progress is not None:
            progress(min(1.0, done / max(total, 1)), message)

    if ring != "none":
        _stripe_rows(
            data, ring, ring_params, cancel_event=cancel_event,
            report=lambda row: report(f"Ring removal: row {row}/{data.shape[1]}"),
        )
    if denoise != "none":
        from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma

        for index in range(data.shape[0]):
            _cancel(cancel_event)
            image = data[index]
            if denoise in ("bm3d_cpu", "bm3d_gpu"):
                from .denoising import denoise_image

                filtered = denoise_image(
                    image, denoise, denoise_params, cancel_event=cancel_event,
                    memory_budget_mb=settings.get("denoise_memory_budget_mb"),
                    planned_headroom=settings.get("planned_headroom", False),
                )
            elif denoise == "median":
                filtered = ndimage.median_filter(image, **({"size": 3} | denoise_params))
            elif denoise == "bilateral":
                filtered = denoise_bilateral(image, **({"channel_axis": None,
                    "sigma_color": 0.05, "sigma_spatial": 1, "mode": "reflect"} | denoise_params))
            else:
                params = {"channel_axis": None, "preserve_range": True,
                          "patch_size": 5, "patch_distance": 6, "fast_mode": True} | denoise_params
                sigma = float(params.setdefault("sigma", estimate_sigma(image, channel_axis=None)))
                params.setdefault("h", max(0.8 * sigma, np.finfo(np.float32).eps))
                filtered = denoise_nl_means(image, **params)
            if not np.isfinite(filtered).all():
                raise ValueError(f"{denoise} returned nonfinite intensities")
            data[index] = filtered
            report(f"Denoising: projection {index + 1}/{data.shape[0]}")
    _cancel(cancel_event)
    if progress is not None:
        progress(1.0, "Preprocessing complete")
    difference = data.astype(np.float64) - source
    return data, {"domain": "transmission", "ring_method": ring,
                  "ring_params": ring_params, "denoise_method": denoise,
                  "denoise_params": denoise_params, "source_shape": list(source.shape),
                  "difference_rms": float(np.sqrt(np.mean(difference ** 2))),
                  "input_range": [float(source.min()), float(source.max())],
                  "output_range": [float(data.min()), float(data.max())],
                  "nonpositive_count": int(np.count_nonzero(data <= 0))}


def _opposite_pairs(angles, tolerance, max_pairs):
    # Inspect actual metadata; the last frame is never presumed conjugate.
    if max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    candidates = []
    for first, angle in enumerate(angles):
        errors = np.abs((angles[first + 1:] - angle) % 360 - 180)
        if errors.size:
            relative = int(np.argmin(errors))
            if errors[relative] <= tolerance:
                candidates.append((first, first + relative + 1, float(errors[relative])))
    if not candidates:
        raise ValueError("No genuine 180-degree opposite projection pair within tolerance")
    if len(candidates) > max_pairs:
        candidates = [candidates[i] for i in np.linspace(0, len(candidates)-1, max_pairs, dtype=int)]
    return candidates


def _profile_shift(reference, moving, upsample, max_shift, expected_shift):
    from skimage.registration import phase_cross_correlation

    reference = np.asarray(reference, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    reference -= np.median(np.r_[reference[:3], reference[-3:]])
    moving -= np.median(np.r_[moving[:3], moving[-3:]])
    if min(np.std(reference), np.std(moving)) < 1e-7:
        raise ValueError("Empty/constant row band")
    width = reference.size
    # Zero-padding avoids circular boundary registration for translated objects.
    a, b = np.pad(reference, width), np.pad(moving, width)
    shift = float(phase_cross_correlation(a, b, upsample_factor=upsample,
                                        normalization=None)[0][0])
    if abs(shift - expected_shift) > max_shift:
        raise ValueError("Phase shift exceeds search range around center hint")
    aligned = ndimage.shift(moving, shift, order=1, mode="constant", cval=np.nan)
    valid = np.isfinite(aligned)
    if valid.sum() < width / 3:
        raise ValueError("Insufficient opposite-pair overlap")
    quality = float(np.corrcoef(reference[valid], aligned[valid])[0, 1])
    return shift, quality


def _robust_line(rows, centers, reference_row):
    x, y = np.asarray(rows) - reference_row, np.asarray(centers)
    # Median of pairwise slopes supplies a robust initializer before clipping.
    slopes = [(y[j] - y[i]) / (x[j] - x[i])
              for i in range(len(x)) for j in range(i + 1, len(x)) if x[j] != x[i]]
    slope = float(np.median(slopes)) if slopes else 0.0
    intercept = float(np.median(y - slope * x))
    keep = np.ones(len(x), dtype=bool)
    for _ in range(5):
        residual = y - (intercept + slope * x)
        sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        keep = np.abs(residual - np.median(residual)) <= max(0.15, 3.5 * sigma)
        if keep.sum() < 2 or np.ptp(x[keep]) == 0:
            slope, intercept = 0.0, float(np.median(y[keep]))
            break
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
    return float(intercept), float(slope), y - (intercept + slope * x), keep


def estimate_geometry(projections, angles_deg, *, method="consensus", row_bands=7,
                      pair_tolerance_deg=None, center_hint=None, cancel_event=None,
                      progress=None, **settings):
    """Estimate parallel-beam center and apparent in-plane detector-axis roll.

    Input is normalized transmission by default; ``input_domain='attenuation'``
    accepts line integrals. No logarithm or display normalization is performed.
    Consensus fits center versus detector row using multiple real opposite pairs
    and robust clipping. Same-row matching is a small-roll initializer: row
    mixing, truncation, motion, and out-of-plane pitch can bias it. Check returned
    pair agreement, correlations and residuals before accepting a calibration.

    Positive roll means the axis moves right as row increases (image rows point
    down). ``roll_deg = atan(slope * pixel_width / pixel_height)``. This is an
    *apparent axis* convention, not automatically LEAP's detector-model angle.
    The native/current input-array center is at ``reference_row=(rows-1)/2``.
    """
    _cancel(cancel_event)
    data = _stack(projections, finite=False)
    allowed = {"input_domain", "pixel_width", "pixel_height", "valid_mask", "vo_params",
               "max_pairs", "min_quality", "upsample_factor", "max_shift"}
    if set(settings) - allowed:
        raise ValueError(f"Unsupported geometry estimator options: {sorted(set(settings) - allowed)}")
    for name, value in (("row_bands", row_bands), ("max_pairs", settings.get("max_pairs", 12)),
                        ("upsample_factor", settings.get("upsample_factor", 50))):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if center_hint is not None and not np.isfinite(center_hint):
        raise ValueError("center_hint must be finite")
    for name, default in (("max_shift", data.shape[2] / 2), ("min_quality", .25)):
        value = settings.get(name, default)
        if not np.isfinite(value) or (name == "max_shift" and value < 0) or (name == "min_quality" and not -1 <= value <= 1):
            raise ValueError(f"Invalid {name}")
    angles = np.asarray(angles_deg, dtype=float)
    if angles.shape != (data.shape[0],) or not np.isfinite(angles).all():
        raise ValueError("One finite angle in degrees is required per projection")
    if settings.get("input_domain", "transmission") not in ("transmission", "attenuation"):
        raise ValueError("input_domain must be transmission or attenuation")
    if method not in ("consensus", "phase_correlation", "vo"):
        raise ValueError(f"Unknown geometry estimator: {method}")
    height, width = data.shape[1:]
    reference_row = (height - 1) / 2
    pixel_width = float(settings.get("pixel_width", 1.0))
    pixel_height = float(settings.get("pixel_height", 1.0))
    if not np.isfinite([pixel_width, pixel_height]).all() or min(pixel_width, pixel_height) <= 0:
        raise ValueError("Pixel pitches must be positive")
    warnings = ["Same-row conjugate matching estimates small in-plane roll only; inspect residuals."]
    invalid = ~np.isfinite(data)
    mask = settings.get("valid_mask")
    if mask is not None:
        mask = np.broadcast_to(np.asarray(mask, dtype=bool), data.shape)
        invalid |= ~mask
    if invalid.any():
        warnings.append("Invalid detector support excluded; masks can bias registration.")
    finite_data = np.where(invalid, np.nan, data)
    if method == "vo":
        # Vo's sinogram algorithm assumes a uniformly sampled half-turn, unlike
        # the conjugate-image methods. It must not consume arbitrary metadata.
        order = np.argsort(angles)
        step = np.diff(angles[order])
        if step.size < 3 or np.any(step <= 0) or not np.allclose(step, np.median(step), rtol=.02, atol=.01):
            raise ValueError("Vo requires a uniformly sampled ordered half-turn")
        if abs((angles[order][-1] - angles[order][0]) + np.median(step) - 180) > 2 * np.median(step):
            raise ValueError("Vo requires approximately 180 degrees of angular coverage")
        if invalid.any():
            raise ValueError("Vo requires finite unmasked detector support")
        tomopy = import_module("tomopy")
        attenuation = -np.log(np.maximum(data, np.finfo(np.float32).tiny)) if settings.get("input_domain", "transmission") == "transmission" else data
        center = float(tomopy.find_center_vo(attenuation[order], **dict(settings.get("vo_params") or {})))
        return {"center": center, "center_col": center, "reference_row": reference_row,
                "roll_deg": None, "slope_px_per_row": None, "rows": [], "centers": [],
                "residuals": [], "pairs": [], "pair_quality": [], "source_shape": list(data.shape),
                "estimator": "vo", "input_domain": settings.get("input_domain", "transmission"),
                "warnings": ["Vo estimates center only, not detector roll."],
                "coordinate_convention": "zero-based pixel centers"}
    unique = np.sort(np.unique(angles % 360))
    separations = np.diff(unique)
    tolerance = float(pair_tolerance_deg if pair_tolerance_deg is not None else
                      max(0.05, min(1.0, .51 * np.median(separations) if separations.size else .05)))
    if not np.isfinite(tolerance) or tolerance < 0 or tolerance >= 90:
        raise ValueError("Opposite-pair tolerance must be in [0, 90) degrees")
    pairs = _opposite_pairs(angles, tolerance, int(settings.get("max_pairs", 12)))
    if method == "phase_correlation":
        pairs = [min(pairs, key=lambda p: p[2])]
    rows, centers, quality, pair_ids, rejected = [], [], [], [], []
    bands = np.array_split(np.arange(height), min(max(1, int(row_bands)), height))
    min_quality = float(settings.get("min_quality", .25))
    expected_shift = 0.0 if center_hint is None else 2 * float(center_hint) - (width - 1)
    for pair_id, (first, second, angular_error) in enumerate(pairs):
        for band in bands:
            _cancel(cancel_event)
            # Average only complete columns, preserving support correspondence.
            profiles = []
            for index in (first, second):
                block = finite_data[index, band, :]
                counts = np.isfinite(block).sum(axis=0)
                profile = np.full(width, np.nan, dtype=np.float64)
                np.divide(np.nansum(block, axis=0), counts, out=profile, where=counts > 0)
                profiles.append(profile)
            a, b = profiles[0], profiles[1][::-1]
            valid = np.isfinite(a) & np.isfinite(b)
            if valid.sum() < max(8, width // 2):
                rejected.append({"pair": pair_id, "row": float(band.mean()), "reason": "Insufficient support"})
                continue
            # Interpolate isolated masked samples only for correlation. Returned
            # diagnostics retain the invalid-support warning.
            for profile in (a, b):
                good = np.isfinite(profile)
                profile[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), profile[good])
            try:
                shift, correlation = _profile_shift(a, b, int(settings.get("upsample_factor", 50)),
                    float(settings.get("max_shift", width / 2)), expected_shift)
                if not np.isfinite(correlation) or correlation < min_quality:
                    raise ValueError("Weak opposite-pair correlation")
            except ValueError as exc:
                rejected.append({"pair": pair_id, "row": float(band.mean()), "reason": str(exc)})
                continue
            rows.append(float(band.mean()))
            centers.append((width - 1 + shift) / 2)
            quality.append(correlation)
            pair_ids.append(pair_id)
        if progress is not None:
            progress((pair_id + 1) / len(pairs), f"Geometry pair {pair_id + 1}/{len(pairs)}")
    _cancel(cancel_event)
    if not centers:
        raise ValueError("No informative opposite-pair row bands survived registration")
    center, slope, residuals, inliers = _robust_line(rows, centers, reference_row)
    roll = float(np.degrees(np.arctan(slope * pixel_width / pixel_height)))
    # Edge signal detects a possible truncated object; it is not a proof.
    background = 1.0 if settings.get("input_domain", "transmission") == "transmission" else 0.0
    edge = np.concatenate((finite_data[..., :2].ravel(), finite_data[..., -2:].ravel()))
    truncated = bool(np.nanmedian(np.abs(edge - background)) > .02)
    if truncated:
        warnings.append("Possible object truncation/background mismatch at detector edges.")
    if np.unique(np.asarray(rows)[inliers]).size < 2:
        warnings.append("Only one informative detector row; roll is unconstrained.")
        roll = None
    return {"center": center, "center_col": center, "reference_row": reference_row,
            "roll_deg": roll, "slope_px_per_row": slope, "rows": rows, "centers": centers,
            "residuals": residuals.tolist(), "inliers": inliers.tolist(),
            "pairs": [list(pair) for pair in pairs], "pair_quality": quality,
            "measurement_pair_indices": pair_ids, "rejected_measurements": rejected,
            "source_shape": list(data.shape), "estimator": method,
            "input_domain": settings.get("input_domain", "transmission"),
            "pixel_width": pixel_width, "pixel_height": pixel_height,
            "pair_tolerance_deg": tolerance, "possible_truncation": truncated,
            "warnings": warnings, "coordinate_convention": "zero-based pixel centers",
            "roll_convention": "positive axis slope: rightward with increasing detector row"}


def correct_detector_roll(projections, roll_deg, *, center=None, order=1, crop=False,
                          pixel_width=1.0, pixel_height=1.0):
    """Resample apparent axis roll once, with explicit invalid support.

    ``roll_deg`` uses :func:`estimate_geometry`'s convention. Rotate about the
    detector's geometric midpoint, then transform the supplied center (column
    at the middle row) analytically. Positive apparent axis slope is corrected
    by a clockwise image rotation. Values outside interpolation support are
    NaN, never invented transmission/attenuation values. ``crop=True`` returns a
    conservative rectangular valid field; the geometry records its offsets.
    This is an image operation; do not apply the same roll again in LEAP's model.
    """
    data = _stack(projections, finite=False)
    if order not in (0, 1, 3):
        raise ValueError("Interpolation order must be 0, 1 or 3")
    if not np.isfinite([roll_deg, pixel_width, pixel_height]).all() or min(pixel_width, pixel_height) <= 0:
        raise ValueError("Finite roll and positive pixel pitches are required")
    height, width = data.shape[1:]
    midpoint = np.array([(height - 1) / 2, (width - 1) / 2])
    center = midpoint[1] if center is None else float(center)
    if not np.isfinite(center):
        raise ValueError("center must be finite")
    radians = np.radians(roll_deg)
    cosine, sine = np.cos(radians), np.sin(radians)
    # Output->input mapping in (row,column); handles anisotropic pitches.
    matrix = np.array([[cosine, -sine * pixel_width / pixel_height],
                       [sine * pixel_height / pixel_width, cosine]])
    offset = midpoint - matrix @ midpoint
    output = np.empty_like(data)
    support = np.ones((height, width), dtype=bool)
    for index, image in enumerate(data):
        mask = ndimage.affine_transform(np.isfinite(image).astype(np.float32), matrix,
            offset, order=1, mode="constant", cval=0, prefilter=False) >= 1 - 1e-6
        # Spline interpolation uses surrounding values. Conservatively exclude
        # support near nonfinite pixels when a cubic spline is requested.
        if order == 3:
            good = ndimage.binary_erosion(np.isfinite(image), iterations=2, border_value=0)
            mask &= ndimage.affine_transform(good.astype(np.float32), matrix,
                offset, order=1, mode="constant", cval=0, prefilter=False) >= 1 - 1e-6
        output[index] = ndimage.affine_transform(np.where(np.isfinite(image), image, 0),
            matrix, offset, order=order, mode="constant", cval=0)
        output[index, ~mask] = np.nan
        support &= mask
    # Transform the physical origin at (middle row, center column). The assumed
    # axis slope tan(roll) becomes vertical and has this column at every row.
    transformed_center = midpoint[1] + (center - midpoint[1]) * cosine
    transformed_row = midpoint[0] + (center - midpoint[1]) * sine * pixel_width / pixel_height
    y0, x0 = 0, 0
    if crop:
        # Largest centered rectangle found by trying every symmetric row crop.
        best = None
        for margin in range((height + 1) // 2):
            y1 = height - margin
            columns = np.all(support[margin:y1], axis=0)
            padded = np.r_[False, columns, False].astype(int)
            starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
            for start, end in zip(starts, ends):
                area = (y1 - margin) * (end - start)
                if best is None or area > best[0]:
                    best = (area, margin, y1, int(start), int(end))
        if best is None:
            raise ValueError("No rectangular valid field remains after roll correction")
        _, y0, y1, x0, x1 = best
        output, support = output[:, y0:y1, x0:x1], support[y0:y1, x0:x1]
    return output, {"center": float(transformed_center - x0),
        "center_col": float(transformed_center - x0), "center_row": float(transformed_row - y0),
        "roll_deg": 0.0, "applied_roll_deg": float(roll_deg), "treatment": "resampled",
        "source_shape": list(data.shape), "output_shape": list(output.shape),
        "crop_offset": [y0, x0], "valid_mask": support,
        "valid_fraction": float(np.mean(support)), "interpolation_order": order,
        "output_to_input_matrix": matrix.tolist(), "output_to_input_offset": offset.tolist(),
        "coordinate_convention": "zero-based pixel centers"}
