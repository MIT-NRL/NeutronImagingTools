"""Image shift and flat-field alignment utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import fourier_shift, gaussian_filter
from scipy.ndimage import shift as nd_shift


def shift_image(
    image: np.ndarray,
    shift: tuple[float, float],
    mode: str = "fourier",
    order: int = 3,
) -> np.ndarray:
    """
    Shift a 2D image by (dy, dx) while preserving dimensions.

    Parameters
    ----------
    image : np.ndarray
        2D image array (H, W).
    shift : tuple[float, float]
        (dy, dx) shift in pixels.
        Positive dy shifts downward.
        Positive dx shifts rightward.
    mode : str
        "fourier"  -> Fourier shift theorem (recommended for subpixel accuracy)
        "spatial"  -> Spline interpolation via scipy.ndimage.shift
    order : int
        Interpolation order (used only for spatial mode).
        0=nearest, 1=linear, 3=cubic (default)

    Returns
    -------
    np.ndarray
        Shifted image with same shape as input.
    """

    if image.ndim != 2:
        raise ValueError("Input must be a 2D array")

    dy, dx = shift

    if mode == "fourier":
        # Fourier shift preserves frequency content
        f = np.fft.fftn(image)
        f_shifted = fourier_shift(f, shift=(dy, dx))
        shifted = np.fft.ifftn(f_shifted).real
        return shifted.astype(image.dtype)

    elif mode == "spatial":
        from scipy.ndimage import shift as spatial_shift
        return spatial_shift(
            image,
            shift=(dy, dx),
            order=order,
            mode="nearest"
        ).astype(image.dtype)

    else:
        raise ValueError("mode must be 'fourier' or 'spatial'")

def _parabolic_subpixel_1d(fm1, f0, fp1, eps=1e-12):
    denom = (fm1 - 2.0*f0 + fp1)
    if abs(denom) < eps:
        return 0.0
    return 0.5*(fm1 - fp1) / denom

def _min_of_smoothed_center(img, yx, half=180, sigma=5.0, subpixel=True, search_radius=None):
    """
    Dark-blob center near yx=(y,x):
      - crop patch
      - Gaussian smooth
      - argmin
      - optional subpixel refinement in x and y using parabolic fit
    Returns:
      (cy, cx) in full-image coords (float),
      patch_raw, patch_smooth,
      (r0, c0) patch origin,
      (iy, ix) integer min index in patch
    """
    y0, x0 = float(yx[0]), float(yx[1])
    H, W = img.shape

    cy0, cx0 = int(round(y0)), int(round(x0))
    half_y, half_x = (half, half) if np.isscalar(half) else half
    r0 = max(0, cy0 - half_y)
    r1 = min(H, cy0 + half_y + 1)
    c0 = max(0, cx0 - half_x)
    c1 = min(W, cx0 + half_x + 1)

    patch = img[r0:r1, c0:c1].astype(np.float32, copy=False)
    patch_s = gaussian_filter(patch, sigma=sigma)

    if search_radius is None:
        search_mask = np.ones_like(patch_s, dtype=bool)
    else:
        yy, xx = np.ogrid[:patch_s.shape[0], :patch_s.shape[1]]
        seed_y = y0 - r0
        seed_x = x0 - c0
        search_mask = (yy - seed_y)**2 + (xx - seed_x)**2 <= float(search_radius)**2
        if not np.any(search_mask):
            raise ValueError("search_radius excludes the entire search window")

    patch_s_search = np.where(search_mask, patch_s, np.inf)

    iy, ix = np.unravel_index(np.argmin(patch_s_search), patch_s_search.shape)
    y = float(iy)
    x = float(ix)

    if subpixel:
        # x refine
        if 1 <= ix < patch_s.shape[1] - 1 and search_mask[iy, ix-1] and search_mask[iy, ix+1]:
            dx = _parabolic_subpixel_1d(patch_s[iy, ix-1], patch_s[iy, ix], patch_s[iy, ix+1])
        else:
            dx = 0.0
        # y refine
        if 1 <= iy < patch_s.shape[0] - 1 and search_mask[iy-1, ix] and search_mask[iy+1, ix]:
            dy = _parabolic_subpixel_1d(patch_s[iy-1, ix], patch_s[iy, ix], patch_s[iy+1, ix])
        else:
            dy = 0.0

        y += dy
        x += dx

    cy = r0 + y
    cx = c0 + x
    return (cy, cx), patch, patch_s, (r0, c0), (iy, ix)

def _robust_median_shift(shifts):
    shifts = np.asarray(shifts, dtype=float)
    if shifts.size == 0:
        return 0.0, 0.0
    return float(np.median(shifts[:, 0])), float(np.median(shifts[:, 1]))

class InteractiveFlatShiftMinSmoothed:
    """
    Interactive defect-anchored white-field shift estimator (min-of-smoothed method).

    Controls:
      - Left click on Projection panel: add a defect spot
      - Right click on Projection panel: delete nearest spot
      - 'r': reset all spots
      - 'q': quit (disconnect callbacks)

    Output:
      - tool.dy, tool.dx  (shift to apply to WHITE so it matches PROJECTION)
      - printed spot coordinates for reuse in scripted workflows
    """

    def __init__(
        self,
        projection: np.ndarray,
        white: np.ndarray,
        dark: np.ndarray | None = None,
        half: int = 180,
        smooth_sigma: float = 5.0,
        subpixel: bool = True,
        shift_image_fn=None,      # pass your Fourier shift_image(img, (dy,dx))
        eps: float = 1e-6,
        display_percentiles=(1, 99.5),
        print_spot_locations: bool = True,
    ):
        if projection.shape != white.shape:
            raise ValueError(f"projection and white must have same shape: {projection.shape} vs {white.shape}")
        if dark is not None and dark.shape != projection.shape:
            raise ValueError("dark must match projection shape")

        self.P = projection
        self.W = white
        self.D = dark

        self.half = half
        self.smooth_sigma = smooth_sigma
        self.subpixel = subpixel
        self.shift_image_fn = shift_image_fn
        self.eps = eps
        self.display_percentiles = display_percentiles
        self.print_spot_locations = print_spot_locations

        self.clicks = []          # (y,x) click locations
        self.centers_P = []       # refined centers
        self.centers_W = []
        self.shifts = []          # (dy,dx) = Pcenter - Wcenter
        self.dy, self.dx = 0.0, 0.0

        self._setup_figure()
        self._connect()
        self._redraw()

    def get_spot_locations(self):
        """
        Return current spot coordinates for reuse in non-interactive runs.

        Returns
        -------
        dict with keys:
          - clicks_yx
          - centers_projection_yx
          - centers_white_yx
          - shifts_dy_dx
        """
        return {
            "clicks_yx": [tuple(v) for v in self.clicks],
            "centers_projection_yx": [tuple(v) for v in self.centers_P],
            "centers_white_yx": [tuple(v) for v in self.centers_W],
            "shifts_dy_dx": [tuple(v) for v in self.shifts],
        }

    def _print_spot_locations(self):
        if not self.print_spot_locations:
            return
        spots = self.get_spot_locations()
        print("\nSpot locations (copy/paste):")
        print(f"spot_clicks_yx = {spots['clicks_yx']}")
        print(f"spot_centers_projection_yx = {spots['centers_projection_yx']}")
        print(f"spot_centers_white_yx = {spots['centers_white_yx']}")
        print(f"spot_shifts_dy_dx = {spots['shifts_dy_dx']}")
        print(f"white_shift_dy_dx = ({self.dy:.6f}, {self.dx:.6f})")

    def disconnect(self):
        self.fig.canvas.mpl_disconnect(self.cid_click)
        self.fig.canvas.mpl_disconnect(self.cid_key)

    def _setup_figure(self):
        self.fig, self.ax = plt.subplots(1, 4, figsize=(20, 6))
        self.axP, self.axW, self.axN0, self.axN1 = self.ax

        self.axP.set_title("Projection (click dark defects here)")
        self.axW.set_title("White field")
        self.axN0.set_title("Normalized (default)")
        self.axN1.set_title("Normalized (shifted white)")

        for a in self.ax:
            a.axis("off")

        self.imP = self.axP.imshow(self.P, cmap="gray")
        self.imW = self.axW.imshow(self.W, cmap="gray")
        self.imN0 = self.axN0.imshow(np.zeros_like(self.P), cmap="gray")
        self.imN1 = self.axN1.imshow(np.zeros_like(self.P), cmap="gray")

        self.txt = self.fig.text(0.5, 0.02, "", ha="center", va="bottom", fontsize=11)
        self.fig.tight_layout()

    def _connect(self):
        self.cid_click = self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.cid_key = self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _on_key(self, event):
        if event.key == "r":
            self.clicks.clear()
            self.centers_P.clear()
            self.centers_W.clear()
            self.shifts.clear()
            self.dy, self.dx = 0.0, 0.0
            self._print_spot_locations()
            self._redraw()
        elif event.key == "q":
            self.disconnect()
            self.txt.set_text("Disconnected (q).")
            self.fig.canvas.draw_idle()

    def _delete_nearest(self, yx):
        if len(self.clicks) == 0:
            return
        y, x = yx
        d2 = [(cy - y)**2 + (cx - x)**2 for (cy, cx) in self.clicks]
        idx = int(np.argmin(d2))
        for arr in (self.clicks, self.centers_P, self.centers_W, self.shifts):
            arr.pop(idx)
        self._update_shift()

    def _on_click(self, event):
        if event.inaxes != self.axP:
            return
        if event.xdata is None or event.ydata is None:
            return

        y, x = float(event.ydata), float(event.xdata)

        # Right click deletes nearest
        if event.button == 3:
            self._delete_nearest((y, x))
            self._print_spot_locations()
            self._redraw()
            return

        self.clicks.append((y, x))

        # Refine center in BOTH images near same click using min-of-smoothed method
        (yP, xP), _, _, _, _ = _min_of_smoothed_center(
            self.P, (y, x), half=self.half, sigma=self.smooth_sigma, subpixel=self.subpixel
        )
        (yW, xW), _, _, _, _ = _min_of_smoothed_center(
            self.W, (y, x), half=self.half, sigma=self.smooth_sigma, subpixel=self.subpixel
        )

        self.centers_P.append((yP, xP))
        self.centers_W.append((yW, xW))
        self.shifts.append((yP - yW, xP - xW))

        self._update_shift()
        self._print_spot_locations()
        self._redraw()

    def _update_shift(self):
        self.dy, self.dx = _robust_median_shift(self.shifts)

    def _shift_white(self):
        if self.shift_image_fn is not None:
            return self.shift_image_fn(self.W, (self.dy, self.dx))
        # preview fallback
        return nd_shift(self.W, shift=(self.dy, self.dx), order=3, mode="nearest")

    def _normalize(self, P, W):
        if self.D is None:
            return P / np.maximum(W, self.eps)
        return (P - self.D) / np.maximum(W - self.D, self.eps)

    def _set_clim(self, im, data):
        p0, p1 = self.display_percentiles
        vmin, vmax = np.percentile(data, (p0, p1))
        im.set_clim(vmin, vmax)

    def _redraw(self):
        # update display scaling
        self._set_clim(self.imP, self.P)
        self._set_clim(self.imW, self.W)

        N0 = self._normalize(self.P, self.W)
        Wsh = self._shift_white()
        N1 = self._normalize(self.P, Wsh)

        self.imN0.set_data(N0)
        self.imN1.set_data(N1)

        self._set_clim(self.imN0, N0)
        self._set_clim(self.imN1, N1)

        # clear old markers
        for a in (self.axP, self.axW):
            while len(a.lines) > 0:
                a.lines.pop()

        # plot markers: clicks (+) and refined centers (x)
        for (yc, xc), (yP, xP), (yW, xW) in zip(self.clicks, self.centers_P, self.centers_W):
            self.axP.plot([xc], [yc], marker="+", markersize=10, markeredgewidth=2)
            self.axP.plot([xP], [yP], marker="x", markersize=10, markeredgewidth=2)
            self.axW.plot([xW], [yW], marker="x", markersize=10, markeredgewidth=2)

        self.txt.set_text(
            f"Spots: {len(self.clicks)} | shift to apply to WHITE: dy={self.dy:+.3f}px, dx={self.dx:+.3f}px "
            f"| right-click=delete, r=reset, q=quit | method=min(Gaussian σ={self.smooth_sigma})"
        )
        self.fig.canvas.draw_idle()

def FlatShiftMinSmoothedFromCoordinates(
    projection: np.ndarray,
    white: np.ndarray,
    spot_clicks_yx,
    dark: np.ndarray | None = None,
    half: int = 180,
    search_radius: float | None = None,
    smooth_sigma: float = 5.0,
    subpixel: bool = True,
    shift_image_fn=None,   # pass your Fourier shift_image(img, (dy,dx)) if desired
    eps: float = 1e-6,
    display_percentiles=(1, 99.5),
    print_spot_locations: bool = True,
    make_figure: bool = True,
    show_figure: bool = True,
    save_fig: str | Path | None = None,
    dpi: int = 500,
):
    """
    Non-interactive version of InteractiveFlatShiftMinSmoothed.

    Parameters
    ----------
    projection, white : np.ndarray
        Input projection and white-field images (same shape).
    spot_clicks_yx : iterable[(y, x)]
        Seed coordinates for defect locations in projection.
    dark : np.ndarray, optional
        Dark image used in normalization.
    half, smooth_sigma, subpixel : tuning params
        Same min-of-smoothed controls as InteractiveFlatShiftMinSmoothed.
        ``half`` and ``smooth_sigma`` also accept (y, x) pairs for anisotropic
        detector binning.
    search_radius : float, optional
        Limit the dark-spot search to within this many pixels of each seed
        coordinate. If omitted, search the full `half` window.
    shift_image_fn : callable, optional
        Function that applies shift to white image using (dy, dx).
    eps : float
        Numerical safety floor for division.
    display_percentiles : tuple(float, float)
        Percentile limits for figure visualization.
    print_spot_locations : bool
        Print copy/paste-ready spot and shift output.
    make_figure : bool
        If True, generate the 4-panel diagnostic figure.
    show_figure : bool
        If True, display the figure.
    save_fig : str or Path, optional
        If provided, save the figure to this path.
    dpi : int
        Figure save DPI.

    Returns
    -------
    tuple(float, float)
        (dy, dx): shift to apply to the white image.
    """
    if projection.shape != white.shape:
        raise ValueError(
            f"projection and white must have same shape: {projection.shape} vs {white.shape}"
        )
    if dark is not None and dark.shape != projection.shape:
        raise ValueError("dark must match projection shape")
    if spot_clicks_yx is None:
        raise ValueError("spot_clicks_yx must be provided (list of (y, x) coordinates)")
    if search_radius is not None and search_radius <= 0:
        raise ValueError("search_radius must be positive")

    clicks = [(float(y), float(x)) for (y, x) in spot_clicks_yx]
    if len(clicks) == 0:
        raise ValueError("spot_clicks_yx must contain at least one (y, x) coordinate")

    centers_P = []
    centers_W = []
    shifts = []

    for y, x in clicks:
        (yP, xP), _, _, _, _ = _min_of_smoothed_center(
            projection,
            (y, x),
            half=half,
            sigma=smooth_sigma,
            subpixel=subpixel,
            search_radius=search_radius,
        )
        (yW, xW), _, _, _, _ = _min_of_smoothed_center(
            white,
            (y, x),
            half=half,
            sigma=smooth_sigma,
            subpixel=subpixel,
            search_radius=search_radius,
        )

        centers_P.append((yP, xP))
        centers_W.append((yW, xW))
        shifts.append((yP - yW, xP - xW))

    dy, dx = _robust_median_shift(shifts)

    if shift_image_fn is not None:
        white_shifted = shift_image_fn(white, (dy, dx))
    else:
        white_shifted = nd_shift(white, shift=(dy, dx), order=3, mode="nearest")

    if dark is None:
        norm_default = projection / np.maximum(white, eps)
        norm_shifted = projection / np.maximum(white_shifted, eps)
    else:
        norm_default = (projection - dark) / np.maximum(white - dark, eps)
        norm_shifted = (projection - dark) / np.maximum(white_shifted - dark, eps)

    fig = None
    axes = None

    if make_figure:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axP, axW = axes[0]
        axN0, axN1 = axes[1]

        axP.set_title("Projection (seeded dark defects)")
        axW.set_title("White field")
        axN0.set_title("Normalized (default)")
        axN1.set_title("Normalized (shifted white)")
        for a in axes.ravel():
            a.axis("off")

        imP = axP.imshow(projection, cmap="gray")
        imW = axW.imshow(white, cmap="gray")
        imN0 = axN0.imshow(norm_default, cmap="gray")
        imN1 = axN1.imshow(norm_shifted, cmap="gray")

        p0, p1 = display_percentiles
        for im, data in (
            (imP, projection),
            (imW, white),
            (imN0, norm_default),
            (imN1, norm_shifted),
        ):
            vmin, vmax = np.percentile(data, (p0, p1))
            im.set_clim(vmin, vmax)

        for (yc, xc), (yP, xP), (yW, xW) in zip(clicks, centers_P, centers_W):
            # Keep seeded click locations visible with "x" markers.
            axP.plot([xc], [yc], marker="x", markersize=8, markeredgewidth=2, color="cyan")
            # Refined centers from min-of-smoothed method (same convention as interactive mode).
            axP.plot([xP], [yP], marker="x", markersize=10, markeredgewidth=2, color="yellow")
            axW.plot([xW], [yW], marker="x", markersize=10, markeredgewidth=2, color="yellow")

        fig.text(
            0.5,
            0.02,
            (
                f"Spots: {len(clicks)} | shift to apply to WHITE: dy={dy:+.3f}px, dx={dx:+.3f}px "
                f"| method=min(Gaussian σ={smooth_sigma})"
            ),
            ha="center",
            va="bottom",
            fontsize=11,
        )
        fig.tight_layout()

        if save_fig is not None:
            save_path = Path(save_fig)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

        if show_figure:
            plt.show()
        else:
            plt.close(fig)

    if print_spot_locations:
        print("\nSpot locations (copy/paste):")
        print(f"spot_clicks_yx = {clicks}")
        print(f"spot_centers_projection_yx = {centers_P}")
        print(f"spot_centers_white_yx = {centers_W}")
        print(f"spot_shifts_dy_dx = {shifts}")
        print(f"white_shift_dy_dx = ({dy:.6f}, {dx:.6f})")

    return dy, dx


__all__ = [
    "shift_image",
    "InteractiveFlatShiftMinSmoothed",
    "FlatShiftMinSmoothedFromCoordinates",
]
