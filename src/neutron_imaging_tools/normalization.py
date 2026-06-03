"""Normalization and transmission-correction utilities."""

from __future__ import annotations

import numpy as np
from skimage import draw

from .utils import find_center


def normalize(proj, white, dark):
    """Normalize projection data using matching white and dark fields.

    Parameters
    ----------
    proj, white, dark : array-like
        Projection, open-beam white-field, and dark-field data. Arrays must be
        broadcast-compatible.

    Returns
    -------
    np.ndarray
        Transmission image or stack computed as ``(proj - dark) / (white - dark)``.
    """
    return (proj - dark) / (white - dark)


def normalize_roi(proj, roi_window=None, function=None):
    """Normalize an image by the statistic measured in a rectangular ROI.

    ``roi_window`` uses ``xstart``, ``ystart``, ``xwidth``, and ``yheight`` keys.
    The selected ROI statistic is printed and the full image is divided by it.
    """
    if roi_window is None:
        roi_window = {"xstart": 0, "ystart": 0, "xwidth": 100, "yheight": 100}
    function = np.mean if function is None else function

    roi = proj[
        roi_window["ystart"]:roi_window["ystart"] + roi_window["yheight"],
        roi_window["xstart"]:roi_window["xstart"] + roi_window["xwidth"],
    ]
    bkg_value = function(roi)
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
    """Scale a projection so its ROI intensity matches the white-field ROI intensity."""
    function = np.mean if function is None else function
    roi = np.s_[
        window["ystart"]:window["ystart"] + window["yheight"],
        window["xstart"]:window["xstart"] + window["xwidth"],
    ]
    proj_int = function(projection[roi])
    white_int = function(white[roi])
    correction = proj_int / white_int

    projection_norm = projection / correction
    projection_norm_int = function(projection_norm[roi])
    print(
        f"Projection value: {proj_int}, white value: {white_int}, "
        f"correction: {correction}, normalized value: {projection_norm_int}"
    )
    return projection_norm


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
    "normalize_roi",
    "normalize_auto_background",
    "minus_log",
    "correct_image_hydrogen2",
    "correct_image_hydrogen",
    "normalize_dose",
    "correct_image",
    "dose_normalize_with_roi",
]
