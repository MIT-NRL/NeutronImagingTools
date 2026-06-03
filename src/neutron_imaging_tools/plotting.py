"""Plotting helpers for image inspection and comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib.colors as colors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import AxesImage
from mpl_toolkits.axes_grid1 import make_axes_locatable


def plot_image(
    image: np.ndarray,
    *,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    title: Optional[str] = None,
    cmap: str = "viridis",
    save_fig: Optional[Union[str, Path]] = None,
    show_colorbar: bool = True,
    dpi: int = 500,
    **imshow_kwargs,
) -> Tuple[plt.Figure, plt.Axes, AxesImage]:
    """
    Create an interactive Matplotlib image plot with optional saving.

    Parameters
    ----------
    image : np.ndarray
        2D image data.
    vmin, vmax : float, optional
        Color scaling limits.
    title : str, optional
        Figure title.
    cmap : str
        Matplotlib colormap.
    save_fig : str or Path, optional
        Save figure to disk if provided.
        Parent directories are created automatically.
    show_colorbar : bool
        Display a colorbar.
    dpi : int
        DPI for saved figure.
    **imshow_kwargs
        Additional keyword arguments passed to `imshow`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure handle.
    ax : matplotlib.axes.Axes
        Axes handle.
    im : matplotlib.image.AxesImage
        Image artist (useful for widgets).
    """
    fig, ax = plt.subplots()

    # Normalize only if requested
    norm = None
    if vmin is not None or vmax is not None:
        norm = colors.Normalize(vmin=vmin, vmax=vmax)

    im = ax.imshow(
        image,
        cmap=cmap,
        norm=norm,
        **imshow_kwargs,
    )

    if title:
        ax.set_title(title)

    if show_colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.25)
        plt.colorbar(im, cax=cax)

    plt.tight_layout()

    if save_fig is not None:
        save_path = Path(save_fig)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi)

    # Intentionally do NOT close the figure
    plt.show()

    return fig, ax, im

def plot_image_comparison_row(
    original: np.ndarray,
    cleaned: np.ndarray,
    *,
    title: Optional[str] = None,
    cmap_main: str = "viridis",
    cmap_diff: str = "coolwarm",
    save_fig: Optional[Union[str, Path]] = None,
    dpi: int = 300,
):
    """
    Plot original, cleaned, and difference images in a 1x3 row.
    Difference is computed as (cleaned - original).
    """
    difference = cleaned - original
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    panels = (
        (original, "Original", cmap_main),
        (cleaned, "Cleaned", cmap_main),
        (difference, "Difference (cleaned - original)", cmap_diff),
    )

    for ax, (img, panel_title, cmap) in zip(axes, panels):
        im = ax.imshow(img, cmap=cmap)
        ax.set_title(panel_title)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.12)
        plt.colorbar(im, cax=cax)

    fig.tight_layout()

    if title:
        # Keep the figure title clear of subplot titles after tight_layout.
        supt = fig.suptitle(title, y=0.99)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_h = fig.bbox.height

        axes_top_px = max(ax.get_position().y1 for ax in axes) * fig_h
        panel_title_top_px = axes_top_px
        for ax in axes:
            text = ax.title
            if text is not None and text.get_text():
                panel_title_top_px = max(
                    panel_title_top_px,
                    text.get_window_extent(renderer=renderer).y1,
                )

        title_bbox = supt.get_window_extent(renderer=renderer)
        target_gap_px = 10.0
        delta_px = (panel_title_top_px + target_gap_px) - title_bbox.y0
        new_y = supt.get_position()[1] + (delta_px / fig_h)
        supt.set_y(min(0.995, max(0.0, new_y)))

    if save_fig is not None:
        save_path = Path(save_fig)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi)

    plt.show()
    return fig, axes

def plot_profiles(image: np.ndarray,
                  profiles: list,
                  save_fig: str = None,
                  vmin: float = None,
                  vmax: float = None,
                  return_profiles: bool = False):
    """
    Plot image data with arbitrary number of ROIs and their integrated profiles.

    Parameters
    ----------
    image : np.ndarray
        2D image array to be analyzed.
    profiles : list of dict
        List of dictionaries defining ROIs.
        Each dict must have:
            'xstart', 'ystart', 'xwidth', 'yheight', 'direction' ('horizontal' or 'vertical')
    save_fig : str, optional
        If provided, saves the figure to this path.
    vmin, vmax : float, optional
        Color scale limits for the image display.
    return_profiles : bool, optional
        If True, returns a list of (x, y) profile arrays for further analysis.

    Returns
    -------
    extracted_profiles : list of tuples (only if return_profiles=True)
        List of (x, y) arrays for each ROI.
    """
    if image is None:
        raise ValueError("Input 'image' must be provided as a numpy array.")
        
    if not isinstance(profiles, list) or len(profiles) == 0:
        raise ValueError("'profiles' must be a non-empty list of profile dictionaries.")
    
    n_profiles = len(profiles)
    fig, axs = plt.subplots(n_profiles + 1, 1, figsize=(6, 3 * (n_profiles + 1)),
                            gridspec_kw={'height_ratios': [0.5] + [0.25] * n_profiles})

    # Always make axs a list
    if not isinstance(axs, (list, np.ndarray)):
        axs = [axs]

    color_map = 'viridis'
    roi_colors = ['red', 'orange', 'blue', 'green', 'purple', 'cyan', 'magenta', 'yellow']

    # Plot the main image
    im = axs[0].imshow(image, cmap=color_map, norm=colors.Normalize(vmin=vmin, vmax=vmax))
    divider = make_axes_locatable(axs[0])
    cax = divider.append_axes("right", size="5%", pad=0.25)
    plt.colorbar(im, cax=cax)

    axs[0].set_title('Image with ROIs', fontweight='bold', fontsize=14)

    extracted_profiles = []

    for idx, profile in enumerate(profiles):
        if 'direction' not in profile or profile['direction'] not in ['horizontal', 'vertical']:
            raise ValueError(f"Profile {idx+1} must specify 'direction' as 'horizontal' or 'vertical'.")

        color = roi_colors[idx % len(roi_colors)]

        rect = patches.Rectangle(
            (profile['xstart'], profile['ystart']),
            profile['xwidth'], profile['yheight'],
            linewidth=1.5, edgecolor=color, facecolor='none'
        )
        axs[0].add_patch(rect)

        data_roi = image[
            profile['ystart']:profile['ystart'] + profile['yheight'],
            profile['xstart']:profile['xstart'] + profile['xwidth']
        ]

        # Integration based on direction
        if profile['direction'] == 'horizontal':
            profile_data = np.mean(data_roi, axis=0)
            x_vals = np.arange(profile_data.size)
            axs[idx + 1].plot(x_vals, profile_data, color=color)
            axs[idx + 1].set_xlabel('Horizontal pixel')
        else:  # vertical
            profile_data = np.mean(data_roi, axis=1)
            x_vals = np.arange(profile_data.size)
            axs[idx + 1].plot(x_vals, profile_data, color=color)
            axs[idx + 1].set_xlabel('Vertical pixel')

        axs[idx + 1].set_ylabel('Relative intensity')
        axs[idx + 1].set_title(f'ROI {idx + 1} ({profile["direction"].capitalize()})')
        axs[idx + 1].grid(alpha=0.3)

        # Store profiles if needed
        profile_array = np.column_stack((x_vals, profile_data))
        extracted_profiles.append(profile_array)

    axs[0].set_xlim(0, image.shape[1])
    axs[0].set_ylim(image.shape[0], 0)

    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=500)
    plt.show()

    if return_profiles:
        return extracted_profiles


def plot_image_zoomed(
    image: np.ndarray,
    vmin: float,
    vmax: float,
    xlim: list | None = None,
    ylim: list | None = None,
    norm: float = 1,
    save_fig: str | Path | None = None,
    title: str | None = None,
):
    """Plot an image with optional x/y limits and intensity normalization."""
    fig, ax = plt.subplots()
    data = image / norm
    im = ax.imshow(data, cmap="viridis", norm=colors.Normalize(vmin=vmin, vmax=vmax))

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.25)
    plt.colorbar(im, cax=cax)

    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    if ylim is not None:
        ax.set_ylim(ylim[1], ylim[0])
    if title is not None:
        ax.set_title(title, weight="bold", fontsize=14)

    plt.tight_layout()
    if save_fig is not None:
        save_path = Path(save_fig)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=500)
    plt.show()
    return fig, ax


__all__ = [
    "plot_image",
    "plot_image_comparison_row",
    "plot_profiles",
    "plot_image_zoomed",
]
