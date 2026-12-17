"""Normalization and transmission-correction utilities."""

from __future__ import annotations

import numpy as np
from skimage import draw

from .utils import find_center


def normalize(proj, white, dark=None):
    """Normalize projection data using a white field and optional dark field.

    Parameters
    ----------
    proj, white : array-like
        Projection and open-beam white-field data. Arrays must be broadcast-compatible.
    dark : array-like or None, optional
        Acquired dark-field data. If omitted, skip dark correction and divide
        the projection directly by the white field.

    Returns
    -------
    np.ndarray
        Transmission computed as ``(proj - dark) / (white - dark)``, or
        ``proj / white`` when dark is omitted. Arithmetic is floating point;
        nonfinite samples/references and nonpositive denominators yield NaN.
    """
    inputs = [np.asarray(proj), np.asarray(white)]
    if dark is not None:
        inputs.append(np.asarray(dark))
    dtype = np.result_type(np.float32, *(value.dtype for value in inputs))
    projection, whitefield = (value.astype(dtype, copy=False) for value in inputs[:2])
    darkfield = 0 if dark is None else inputs[2].astype(dtype, copy=False)
    numerator, denominator = np.broadcast_arrays(projection - darkfield, whitefield - darkfield)
    result = np.full(numerator.shape, np.nan, dtype=dtype)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        np.divide(numerator, denominator, out=result, where=valid)
    result[~np.isfinite(result)] = np.nan
    return result


NORMALIZATION_POLICY = {
    "version": 1,
    "invalid_denominator": "nan",
    "nonfinite_cleanup": "local_median",
    "repair_size": 5,
    "support": "original_finite_pixels_per_frame",
}


def _repair_missing(frame, repair_size, *, start=0, stop=None, row_offset=0, frame_index=0):
    """Repair a core row band using the original finite support in its halo."""
    stop = frame.shape[0] if stop is None else stop
    positions = np.argwhere(~np.isfinite(frame[start:stop]))
    radius = repair_size // 2
    replacements = []
    for row, column in positions:
        source_row = row + start
        neighborhood = frame[max(0, source_row-radius):source_row+radius+1,
                             max(0, column-radius):column+radius+1]
        supported = neighborhood[np.isfinite(neighborhood)]
        if not supported.size:
            raise ValueError(
                f"Nonfinite transmission at frame {frame_index}, detector pixel "
                f"({source_row + row_offset}, {column}) has no finite support "
                f"in {repair_size}x{repair_size} neighborhood"
            )
        replacements.append(np.median(supported))
    if positions.size:
        frame[positions[:, 0] + start, positions[:, 1]] = replacements
        positions[:, 0] += start + row_offset
    return positions


def normalize_for_processing(proj, white, dark=None, *, repair_size=5,
                             return_diagnostics=False):
    """Normalize and repair only missing transmission from local finite support.

    Neighborhoods are clipped to detector bounds and never cross frames. Only
    original finite pixels support repairs; unsupported missing regions raise
    ValueError rather than propagating interpolated values into missing areas.
    Finite transmission, including negative or very small values, is unchanged.
    Diagnostic positions are zero-based detector coordinates per frame.
    """
    if (not isinstance(repair_size, (int, np.integer)) or repair_size < 1
            or repair_size % 2 != 1):
        raise ValueError("repair_size must be a positive odd integer")
    result = normalize(proj, white, dark)
    if result.ndim not in (2, 3):
        raise ValueError("Processing normalization requires a 2D image or 3D frame stack")
    frames = result[None] if result.ndim == 2 else result
    if return_diagnostics:
        white_array = np.asarray(white, dtype=result.dtype)
        denominator = white_array if dark is None else white_array - np.asarray(dark, dtype=result.dtype)
        invalid_reference = ~np.isfinite(denominator) | (denominator <= 0)
        reference_masks = np.broadcast_to(invalid_reference, result.shape)
        reference_masks = reference_masks[None] if result.ndim == 2 else reference_masks
    diagnostics = []
    for index, frame in enumerate(frames):
        positions = _repair_missing(frame, repair_size, frame_index=index)
        if return_diagnostics:
            diagnostics.append({
                "frame": index,
                "invalid_reference_pixels": int(np.count_nonzero(reference_masks[index])),
                "repaired_nonfinite_pixels": int(len(positions)),
                "repaired_positions": positions.tolist(),
            })
    if not return_diagnostics:
        return result
    return result, {
        "invalid_reference_pixels": int(np.count_nonzero(invalid_reference)),
        "repaired_nonfinite_pixels": sum(item["repaired_nonfinite_pixels"] for item in diagnostics),
        "repair_method": "local_median",
        "repair_size": int(repair_size),
        "frames": diagnostics,
    }


def normalize_roi(proj, roi_window=None, function=None):
    """Normalize an image by the statistic measured in a rectangular ROI.

    ``roi_window`` uses ``xstart``, ``ystart``, ``xwidth``, and ``yheight`` keys.
    The selected ROI statistic is printed and the full image is divided by it.
    """
    if roi_window is None:
        roi_window = {"xstart": 0, "ystart": 0, "xwidth": 100, "yheight": 100}
    function = np.mean if function is None else function

    proj = np.asarray(proj)
    roi = proj[_window_slice(roi_window, proj.shape)]
    bkg_value = _roi_statistic(roi, function, "Projection")
    print(f"Projection normalization value: {bkg_value}")
    return proj / bkg_value


def normalize_auto_background(projection, circle_radius=850, function=None, print_figure=False):
    """Normalize a projection using background outside an automatically found sample disk."""
    function = np.mean if function is None else function
    sample_center = tuple(map(int, find_center(-projection)))

    rr, cc = draw.disk(sample_center, circle_radius, shape=projection.shape)
    mask_array = np.zeros_like(projection, dtype=bool)
    mask_array[rr, cc] = True

    rect_top = int(sample_center[0] + circle_radius * 0.63)
    rect_top = max(0, min(rect_top - 400, projection.shape[0]))
    mask_array[rect_top:, :] = True

    data_mask = np.ma.array(projection, mask=mask_array)

    if print_figure:
        from .plotting import plot_image
        plot_image(data_mask, vmin=0, vmax=1)

    bkg_value = function(data_mask)
    print(f"transmission value: {bkg_value}")
    return projection / bkg_value


def minus_log(proj):
    """Convert transmission data to attenuation with ``-log(proj)``."""
    return -np.log(proj)


def correct_image(data, dark, white):
    """Dark/white normalize an image and return attenuation."""
    return minus_log(normalize(data, white, dark))


def correct_image_hydrogen(data, dark, white):
    """Apply a fixed hydrogen-image background correction and return attenuation."""
    profilebkg = {"xstart": 0, "ystart": 10, "xwidth": 1000, "yheight": 1500}
    trans_image = normalize(data, white, dark)
    data_roi_bkg = trans_image[
        profilebkg["ystart"]:profilebkg["ystart"] + profilebkg["yheight"],
        profilebkg["xstart"]:profilebkg["xstart"] + profilebkg["xwidth"],
    ]
    bkg_value = np.mean(data_roi_bkg)
    print(f"bkg value: {bkg_value}")
    corr_trans_image = trans_image - (bkg_value - 1)
    return minus_log(corr_trans_image)


def correct_image_hydrogen2(data, dark, white, apply_correction=True):
    """Apply automatic disk-based hydrogen background correction and return attenuation."""
    trans_image = normalize(data, white, dark)
    sample_center = tuple(map(int, find_center(-trans_image)))

    circle_radius = 800
    rr, cc = draw.disk(sample_center, circle_radius, shape=trans_image.shape)
    mask_array = np.zeros_like(trans_image, dtype=bool)
    mask_array[rr, cc] = True

    rect_top = int(sample_center[0] + circle_radius * 0.63)
    rect_top = max(0, min(rect_top - 400, trans_image.shape[0]))
    mask_array[rect_top:, :] = True

    data_mask = np.ma.array(trans_image, mask=mask_array)
    bkg_value = np.mean(data_mask)
    print(f"transmission value: {bkg_value}")
    corr_trans_image = trans_image - apply_correction * (bkg_value - 1)
    return minus_log(corr_trans_image)


def normalize_dose(projection, white, window, function=None):
    """Match dark-subtracted projection/white ROI statistics on paired valid pixels.

    Pass detector counts before division by white. If a dark field is used,
    subtract it from both arguments first. The returned counts are then ready
    for division by the dark-subtracted white field.
    """
    function = np.mean if function is None else function
    projection, white = np.asarray(projection), np.asarray(white)
    if projection.shape != white.shape or projection.ndim != 2:
        raise ValueError("Dose normalization requires matching 2D projection and white images.")
    roi = _window_slice(window, projection.shape)
    valid = np.isfinite(projection[roi]) & np.isfinite(white[roi]) & (white[roi] > 0)
    proj_int = _roi_statistic(projection[roi][valid], function, "Projection")
    white_int = _roi_statistic(white[roi][valid], function, "White")
    correction = proj_int / white_int

    projection_norm = projection / correction
    projection_norm_int = function(projection_norm[roi][valid])
    print(
        f"Projection value: {proj_int}, white value: {white_int}, "
        f"correction: {correction}, normalized value: {projection_norm_int}"
    )
    return projection_norm


def _window_slice(window, shape):
    """Clip a positive pixel window to an image without negative-index wrapping."""
    if len(shape) != 2:
        raise ValueError("ROI normalization requires a 2D image.")
    values = [window[key] for key in ("xstart", "ystart", "xwidth", "yheight")]
    if any(not isinstance(value, (int, np.integer)) for value in values):
        raise ValueError("ROI coordinates must be integers.")
    x, y, width, height = values
    if width <= 0 or height <= 0:
        raise ValueError("ROI width and height must be positive.")
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(shape[1], x + width), min(shape[0], y + height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("ROI does not overlap the image.")
    return np.s_[y0:y1, x0:x1]


def _roi_statistic(values, function, label):
    finite = np.asarray(values)[np.isfinite(values)]
    if not finite.size:
        raise ValueError(f"{label} ROI has no finite pixels.")
    statistic = float(function(finite))
    if not np.isfinite(statistic) or statistic <= 0:
        raise ValueError(f"{label} ROI statistic must be positive and finite.")
    return statistic


def dose_normalize_with_roi(projection, whitefield, roi):
    """Normalize a projection to match the white-field mean in ``roi``.

    ``roi`` should be ``((row_start, row_end), (col_start, col_end))``.
    A diagnostic plot of the selected ROI is shown.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    (r0, r1), (c0, c1) = roi
    proj_roi = projection[r0:r1, c0:c1]
    white_roi = whitefield[r0:r1, c0:c1]

    mean_proj = np.mean(proj_roi)
    mean_white = np.mean(white_roi)
    print(f"Mean in ROI before normalization: projection={mean_proj:.3f}, whitefield={mean_white:.3f}")

    normalized_proj = projection * (mean_white / mean_proj)

    fig, ax = plt.subplots()
    im = ax.imshow(projection, cmap="viridis")
    rect = Rectangle((c0, r0), c1 - c0, r1 - r0, linewidth=2, edgecolor="red", facecolor="none")
    ax.add_patch(rect)
    ax.set_title("Projection with ROI")
    plt.colorbar(im, ax=ax)
    plt.show()

    mean_proj_after = np.mean(normalized_proj[r0:r1, c0:c1])
    print(f"Mean in ROI after normalization: projection={mean_proj_after:.3f}, whitefield={mean_white:.3f}")
    return normalized_proj


__all__ = [
    "normalize",
    "normalize_for_processing",
    "NORMALIZATION_POLICY",
    "normalize_roi",
    "normalize_auto_background",
    "minus_log",
    "correct_image_hydrogen2",
    "correct_image_hydrogen",
    "normalize_dose",
    "correct_image",
    "dose_normalize_with_roi",
]
