"""Dark-field FFT processing utilities."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from scipy import fft
from skimage.feature import peak_local_max


def subpixel_peak_2d(patch):
    """Estimate a subpixel peak offset within a small 2D patch."""
    mag = np.abs(patch)
    r, c = np.unravel_index(np.argmax(mag), mag.shape)

    def refine(vals):
        fm1, f0, fp1 = vals
        denom = fm1 - 2.0 * f0 + fp1
        if abs(denom) < 1e-12:
            return 0.0
        return 0.5 * (fm1 - fp1) / denom

    dr = refine((mag[r - 1, c], mag[r, c], mag[r + 1, c])) if 0 < r < mag.shape[0] - 1 else 0.0
    dc = refine((mag[r, c - 1], mag[r, c], mag[r, c + 1])) if 0 < c < mag.shape[1] - 1 else 0.0
    return dr, dc


@dataclass
class FFTdirectoutput:
    """Container for dark-field FFT-derived output arrays."""

    T: np.ndarray
    V: np.ndarray
    DF: np.ndarray
    DPC: np.ndarray
    fIm: np.ndarray
    fIr: np.ndarray

class DarkFieldProcessor:
    """Process grating/interferometry images into transmission, visibility, DF, and DPC outputs."""

    def __init__(self, image, reference, initial_peaks=None, window_size=None, window_type='hanning'):
        self.image = image
        self.reference = reference
        self.window_size = window_size
        self.window_type = window_type  # 'hanning', 'gaussian', or 'box'

        self.fIm = fft.fftshift(fft.fft2(self.image))
        self.fIr = fft.fftshift(fft.fft2(self.reference))
        if initial_peaks is None:
            self.peak_positions = self.find_hex_peaks()
        else:
            self.peak_positions = self.find_peaks(initial_peaks)
        self.output = None

    def find_hex_peaks(self):
        """
        Automatically find the 4 hexagonal spots: center, left, left-up (60 deg), and top-right.
        Returns a list of (row, col) tuples.
        """
        from skimage.feature import peak_local_max
        from scipy.ndimage import gaussian_filter

        fft_abs = np.abs(self.fIr)
        fft_abs_smooth = gaussian_filter(fft_abs, sigma=2)
        center = np.unravel_index(np.argmax(fft_abs), fft_abs.shape)
        peaks = [center]
        y0, x0 = center

        # Find many peaks around the center
        candidate_peaks = peak_local_max(
            fft_abs_smooth, min_distance=20, threshold_rel=0.01, num_peaks=20
        )

        print(f"Candidate peaks: {candidate_peaks}")

        # Remove the center peak if present
        candidate_peaks = [p for p in candidate_peaks if not (p[0] == y0 and p[1] == x0)]
        # Compute angles and distances
        peaks_info = []
        for y, x in candidate_peaks:
            dy = -(y - y0)  # y axis is inverted in images
            dx = x - x0
            angle = np.arctan2(dy, dx)  # radians
            dist = np.hypot(dy, dx)
            peaks_info.append({'pos': (y, x), 'angle': angle, 'dist': dist})

        # Select peaks by angle (hexagonal symmetry: 60° apart)
        def closest_peak(target_angle):
            # Find the peak closest to the target angle and at a reasonable distance
            candidates = [p for p in peaks_info if 0.5 * np.max([pi['dist'] for pi in peaks_info]) < p['dist'] < 1.5 * np.max([pi['dist'] for pi in peaks_info])]
            if not candidates:
                candidates = peaks_info
            return min(candidates, key=lambda p: abs((p['angle'] - target_angle + np.pi) % (2 * np.pi) - np.pi))['pos']

        # Angles in radians: left (π), left-up (2π/3), top-right (π/3)
        left = closest_peak(np.pi)
        left_up = closest_peak(2 * np.pi / 3)
        top_right = closest_peak(np.pi / 3)

        peaks += [left, left_up, top_right]
        return peaks

    def find_peaks(self, initial_peaks):
        refined_peaks = []
        search_radius = 10
        subpixel_window = 5  # window size for subpixel fit
        for guess in initial_peaks:
            r0, c0 = guess
            patch = self.fIr[r0 - search_radius:r0 + search_radius, c0 - search_radius:c0 + search_radius]
            peak_coords = peak_local_max(np.abs(patch), num_peaks=1)
            if peak_coords.size > 0:
                dy, dx = peak_coords[0]
                # Subpixel refinement
                r_peak = r0 - search_radius + dy
                c_peak = c0 - search_radius + dx
                # Extract small patch for subpixel fit
                sub_patch = self.fIr[r_peak - subpixel_window:r_peak + subpixel_window + 1,
                                    c_peak - subpixel_window:c_peak + subpixel_window + 1]
                if sub_patch.shape == (2*subpixel_window+1, 2*subpixel_window+1):
                    sub_dy, sub_dx = subpixel_peak_2d(sub_patch)
                    refined_r = r_peak + sub_dy
                    refined_c = c_peak + sub_dx
                    refined_peaks.append((refined_r, refined_c))
                else:
                    refined_peaks.append((r_peak, c_peak))
            else:
                refined_peaks.append(guess)  # fallback
        return refined_peaks

    def get_window(self, shape):
        if self.window_type == 'hanning':
            return np.outer(np.hanning(shape[0]), np.hanning(shape[1]))
        elif self.window_type == 'gaussian':
            y, x = np.indices(shape)
            cy, cx = shape[0] // 2, shape[1] // 2
            sigma = min(shape) / 3
            return np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
        else:  # 'box'
            return np.ones(shape)

    def calc_window_size(self):
        dists = []
        for i in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
            dists.append(np.abs(self.peak_positions[i[0]][0] - self.peak_positions[i[1]][0]))
            dists.append(np.abs(self.peak_positions[i[0]][1] - self.peak_positions[i[1]][1]))
        dists = [x for x in dists if x > 25]
        return min(dists) - 3

    def extract_spot(self, F, center):
        if self.window_size is None:
            wsh = self.calc_window_size()
        else:
            wsh = self.window_size
        ratio = self.image.shape[0] / self.image.shape[1]
        wsh0 = int(round(wsh * ratio))
        wsh1 = int(round(wsh))
        r, c = center
        r_int = int(round(r))
        c_int = int(round(c))
        patch = F[r_int - wsh0:r_int + wsh0, c_int - wsh1:c_int + wsh1]
        window = self.get_window(patch.shape)
        return fft.ifft2(patch * window)

    def compute_darkfield(
        self,
        fft_filter=None,  # None, 'threshold', or 'bandpass'
        threshold_percentile=99.5,
        bandpass_radius=40,
        bandpass_sigma=10
    ):
        """
        Compute dark field output, with optional Fourier filtering.
        fft_filter: None, 'threshold', or 'bandpass'
        threshold_percentile: percentile for threshold filter (e.g., 99.5)
        bandpass_radius: radius for bandpass filter (pixels)
        bandpass_sigma: sigma for bandpass filter (pixels)
        """
        fIr = self.fIr.copy()
        fIm = self.fIm.copy()

        # Threshold filter
        if fft_filter == 'threshold':
            abs_fIr = np.abs(fIr)
            abs_fIm = np.abs(fIm)
            thresh_Ir = np.percentile(abs_fIr, threshold_percentile)
            thresh_Im = np.percentile(abs_fIm, threshold_percentile)
            fIr = fIr * (abs_fIr > thresh_Ir)
            fIm = fIm * (abs_fIm > thresh_Im)

        # Bandpass filter
        if fft_filter == 'bandpass':
            def bandpass(F, centers, radius, sigma):
                Y, X = np.indices(F.shape)
                mask = np.zeros(F.shape, dtype=float)
                for cy, cx in centers:
                    r = np.sqrt((Y - cy)**2 + (X - cx)**2)
                    mask += np.exp(-((r - radius)**2) / (2 * sigma**2))
                mask = np.clip(mask, 0, 1)
                return F * mask

            # Use all peak positions except the center for bandpass
            centers = self.peak_positions[1:]
            fIr = bandpass(fIr, centers, bandpass_radius, bandpass_sigma)
            fIm = bandpass(fIm, centers, bandpass_radius, bandpass_sigma)

        cp = self.peak_positions
        Dr0 = self.extract_spot(fIr, cp[0])
        Drs = [self.extract_spot(fIr, cp[i]) for i in [1, 2, 3]]
        Dms = [self.extract_spot(fIm, cp[i]) for i in [1, 2, 3]]
        Dm0 = self.extract_spot(fIm, cp[0])

        T = np.abs(Dm0 / Dr0)
        V = np.stack([np.abs(Dr / Dr0) for Dr in Drs], axis=-1)
        DF = np.stack([np.abs(Dm / Dr0) / v for Dm, Dr, v in zip(Dms, Drs, V.transpose(2, 0, 1))], axis=-1)
        DPC = np.stack([
            -np.arctan2(Dm.imag, Dm.real) + np.arctan2(Dr.imag, Dr.real)
            for Dm, Dr in zip(Dms, Drs)
        ], axis=-1)

        self.output = FFTdirectoutput(T, V, DF, DPC, fIm, fIr)
        return self.output

    def plot_output(self, component='DF', channel=0, **imshow_kwargs):
        if self.output is None:
            raise RuntimeError("You must run compute_darkfield() first.")

        fig, ax = plt.subplots()
        if component == 'DF':
            ax.imshow(self.output.DF[..., channel], cmap='gray', **imshow_kwargs)
            ax.set_title(f"Dark Field Channel {channel}")
        elif component == 'T':
            ax.imshow(self.output.T, cmap='gray', **imshow_kwargs)
            ax.set_title("Transmission")
        elif component == 'V':
            ax.imshow(self.output.V[..., channel], cmap='gray', **imshow_kwargs)
            ax.set_title(f"Visibility Channel {channel}")
        elif component == 'DPC':
            ax.imshow(self.output.DPC[..., channel], cmap='gray', **imshow_kwargs)
            ax.set_title(f"DPC Channel {channel}")
        else:
            raise ValueError(f"Invalid component: {component}. Choose from 'DF', 'T', 'V', 'DPC'.")
        plt.show()

    def show_fft_windows(self):
        from matplotlib.patches import Rectangle, Ellipse

        fig, ax = plt.subplots()
        ax.imshow(np.log(np.abs(self.fIr) + 1), cmap='viridis')

        if self.window_size is None:
            wsh = self.calc_window_size()
        else:
            wsh = self.window_size

        ratio = self.image.shape[0] / self.image.shape[1]
        wsh0 = int(wsh * ratio)
        wsh1 = wsh

        # Draw windows and peak markers
        for r, c in self.peak_positions:
            if self.window_type == 'box':
                patch = Rectangle((c - wsh1, r - wsh0), 2*wsh1, 2*wsh0,
                                linewidth=1.5, edgecolor='red', facecolor='none')
            else:
                patch = Ellipse((c, r), 2*wsh1, 2*wsh0,
                                linewidth=1.5, edgecolor='cyan', facecolor='none')
            ax.add_patch(patch)
            ax.plot(c, r, 'ro')

        # Symmetric zoom around the center to show all six spots
        center_r, center_c = self.peak_positions[0]
        # Compute max distance from center to any peak
        max_dr = max([abs(r - center_r) for r, c in self.peak_positions])
        max_dc = max([abs(c - center_c) for r, c in self.peak_positions])
        margin = int(1.3 * max(wsh0, wsh1))  # Add margin for window size

        half_height = int(np.ceil(max_dr + margin))
        half_width = int(np.ceil(max_dc + margin))

        ax.set_xlim(center_c - half_width, center_c + half_width)
        ax.set_ylim(center_r + half_height, center_r - half_height)  # y axis inverted for images

        ax.set_title("Fourier domain with window overlays")
        plt.show()


__all__ = ["FFTdirectoutput", "DarkFieldProcessor"]
