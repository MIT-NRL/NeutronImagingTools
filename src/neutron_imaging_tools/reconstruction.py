"""Tomography and reconstruction-oriented helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from functools import wraps
from pathlib import Path
from typing import Any
from uuid import uuid4

import imageio.v2 as imageio
import numpy as np
import tifffile
from tqdm import tqdm

from ._leap_progress import report_iterations
from .alignment import FlatShiftMinSmoothedFromCoordinates, shift_image
from .filtering import remove_outliers
from .io import (
    _infer_tag_key_map,
    get_tiff_tags,
    import_tiff_stack,
    save_reconstructed_slices,
)
from .merging import combine_images
from .normalization import normalize_for_processing
from .utils import bin_2d_array_fast


def tomopy_center_parameter(center_col, detector_width, method):
    """Convert a zero-based detector pixel-center coordinate to TomoPy input.

    Gridrec uses the index of the pixel center. TomoPy's native ray-driven
    FBP/SIRT kernels measure distance from the detector's outer pixel edge.
    """
    center = (detector_width - 1) / 2 if center_col is None else float(center_col)
    algorithm = method.lower()
    if algorithm == "gridrec":
        return center
    if algorithm in {"fbp", "sirt"}:
        return center + 0.5
    raise ValueError(f"Unsupported TomoPy center convention for {method!r}")


@dataclass
class TomographyData:
    """Container for projection data and metadata used by reconstruction helpers."""

    projections: np.ndarray
    white_field: np.ndarray | None = None
    dark_field: np.ndarray | None = None
    angles: np.ndarray | None = None
    metadata: dict[str, Any] | None = None
    white_metadata: dict[str, Any] | None = None
    dark_metadata: dict[str, Any] | None = None
    tif_tags: dict[str, Any] | None = None
    white_shifted: np.ndarray | None = None
    white_shift: tuple[float, float] | None = None
    white_combined: np.ndarray | None = None
    dark_combined: np.ndarray | None = None


@dataclass
class LeapGeometryInfo:
    """Small summary of LEAP geometry settings estimated from projection data."""

    model: Any
    center_col: float | None = None
    tilt_degrees: float | None = None
    pixel_height: float | None = None
    pixel_width: float | None = None


@dataclass
class ReconChunkResult:
    """Result returned by ``reconstruct_leap_chunk``."""

    recon: np.ndarray
    recon_core: np.ndarray
    slice_start: int
    slice_end: int
    expanded_start: int
    expanded_end: int
    pad_before: int
    pad_after: int
    row_range: Any
    model: Any
    fbp_recon: np.ndarray | None = None
    fbp_preview: np.ndarray | None = None
    fbp_preview_slice: int | None = None


@dataclass
class LeapVolumeResult:
    """Summary returned by :func:`reconstruct_leap_volume`.

    ``volume`` is populated only when TIFF export is disabled. Disk-backed
    reconstructions return their output and manifest paths instead of holding
    the complete volume in memory.
    """

    output_dir: Path | None
    manifest_path: Path | None
    output_shape: tuple[int, int, int]
    slice_start: int
    slice_stop: int
    total_chunks: int
    completed_chunks: int
    skipped_chunks: int
    elapsed_seconds: float
    complete: bool
    volume: np.ndarray | None = None
    diagnostics_dir: Path | None = None


def load_reconstruction_config(path):
    """Load a JSON reconstruction configuration file."""
    with Path(path).open("r") as f:
        return json.load(f)


def save_reconstruction_config(config, path, *, indent=2):
    """Write a reconstruction configuration dictionary to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(config, f, indent=indent)
        f.write("\n")
    return path


def merge_config(base, overrides=None):
    """Return a recursive merge of ``base`` and ``overrides`` dictionaries."""
    result = dict(base)
    if overrides is None:
        return result

    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value
    return result


def slice_from_pair(pair, scale=1):
    """Create a Python ``slice`` from ``[start, stop]`` with optional integer scaling."""
    if pair is None:
        return slice(None)
    if len(pair) != 2:
        raise ValueError("slice pairs must contain exactly [start, stop]")

    scale = int(scale)
    if scale < 1:
        raise ValueError("scale must be >= 1")

    start, stop = pair
    start = None if start is None else int(start) // scale
    stop = None if stop is None else int(stop) // scale
    return slice(start, stop)


def crop2d_from_config(crop, binning=(1, 1)):
    """Build a 2D ``np.index_exp`` crop from dict or pair-list configuration."""
    ybin, xbin = tuple(binning)
    if crop is None:
        return np.index_exp[:, :]
    if isinstance(crop, Mapping):
        y_pair = crop.get("y")
        x_pair = crop.get("x")
    else:
        y_pair, x_pair = crop
    return np.index_exp[slice_from_pair(y_pair, ybin), slice_from_pair(x_pair, xbin)]


def crop3d_from_config(crop, binning=(1, 1)):
    """Build a 3D ``np.index_exp`` crop for ``(z, y, x)`` volumes."""
    ybin, xbin = tuple(binning)
    if crop is None:
        return np.index_exp[:, :, :]
    if isinstance(crop, Mapping):
        z_pair = crop.get("z")
        y_pair = crop.get("y")
        x_pair = crop.get("x")
    else:
        z_pair, y_pair, x_pair = crop
    return np.index_exp[
        slice_from_pair(z_pair, 1),
        slice_from_pair(y_pair, ybin),
        slice_from_pair(x_pair, xbin),
    ]


def scale_roi_yx(roi, binning=(1, 1)):
    """Scale ``[y0, x0, y1, x1]`` ROI coordinates by ``(ybin, xbin)``."""
    ybin, xbin = tuple(binning)
    y0, x0, y1, x1 = roi
    return [
        None if y0 is None else int(y0) // ybin,
        None if x0 is None else int(x0) // xbin,
        None if y1 is None else int(y1) // ybin,
        None if x1 is None else int(x1) // xbin,
    ]


def scale_points_yx(points_yx, binning=(1, 1)):
    """Scale ``(y, x)`` points by ``(ybin, xbin)`` for binned images."""
    ybin, xbin = tuple(binning)
    return [(float(y) / ybin, float(x) / xbin) for y, x in points_yx]


def odd_size_from_binning(base_size, bin_factor):
    """Scale a filter size by binning while keeping the result positive and odd."""
    scaled = base_size / float(bin_factor)
    odd = max(1, round(scaled))
    if odd % 2 == 0:
        lower = max(1, odd - 1)
        upper = odd + 1
        odd = lower if abs(lower - scaled) <= abs(upper - scaled) else upper
    return odd


def load_test_images(
    data_dir,
    *,
    file_pattern="StackTomo*.tif",
    max_images=6,
    crop_region=None,
    binning=(1, 1),
    dtype=None,
    ncore=None,
):
    """Load a small binned TIFF subset for interactive crop/filter testing."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob(file_pattern))
    if max_images is not None:
        files = files[:max_images]
    if not files:
        raise FileNotFoundError(f"No files found in '{data_dir}' matching pattern '{file_pattern}'")

    images = []
    for file in files:
        image = imageio.imread(file)
        if crop_region is not None:
            image = image[crop_region]
        image = bin_2d_array_fast(image, binning, ncore=ncore)
        if dtype is not None:
            image = image.astype(dtype, copy=False)
        images.append(image)
    return np.asarray(images)


def read_tiff_metadata(
    data_dir,
    *,
    file_pattern="StackTomo*.tif",
    skip_files=1,
    max_files=None,
    metadata_fields=None,
    show_progress=True,
):
    """Read TIFF tags and parsed metadata fields without loading image arrays."""
    data_dir = Path(data_dir)
    if skip_files < 1:
        raise ValueError("skip_files must be >= 1")

    files = sorted(data_dir.glob(file_pattern))[::skip_files]
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No files found in '{data_dir}' matching pattern '{file_pattern}'")

    explicit_rotation_fields = metadata_fields is None
    if metadata_fields is None:
        metadata_fields = {
            "angle": ["angle", "rotation", "theta"],
            "reactor_power_thm": ["reactor", "power", "thm", "thermal"],
            "reactor_power_6": ["reactor", "power", "6"],
        }

    metadata = {
        "files": files,
        "tif_tags": [],
        "tag_key_map": {},
        "matched_tag_key_per_file": [],
    }
    for field in metadata_fields:
        metadata[field] = np.full(len(files), np.nan, dtype=float)

    file_iter = tqdm(files, desc="Reading TIFF tags") if show_progress else files
    for i, file in enumerate(file_iter):
        tags = get_tiff_tags(file)
        metadata["tif_tags"].append(tags)

        if i == 0:
            metadata["tag_key_map"] = _infer_tag_key_map(tags, metadata_fields)

        file_key_map = _infer_tag_key_map(tags, metadata_fields)
        metadata["matched_tag_key_per_file"].append(file_key_map)
        for field, tag_key in file_key_map.items():
            if tag_key is not None:
                metadata[field][i] = _extract_first_float(tags.get(tag_key))
        if explicit_rotation_fields:
            from .workflow_runner import tiff_metadata
            metadata["angle"][i] = tiff_metadata(file).get("angle_deg", np.nan)

    return metadata


def load_tomography_inputs(config, *, ncore=None):
    """Load projection, white-field, and dark-field stacks from a config dictionary.

    ``skip_files`` and ``max_files`` apply only to projection files. Use
    ``white_skip_files``/``dark_skip_files`` or ``white_max_files``/``dark_max_files``
    to explicitly thin background stacks.
    """
    data_dir = Path(config["data_dir"])
    binning = tuple(config.get("binning", (1, 1)))
    crop_region = crop2d_from_config(config.get("crop"), binning=(1, 1))
    skip_files = config.get("skip_files", 1)
    max_files = config.get("max_files")
    dtype = np.dtype(config.get("dtype", "uint16"))
    file_workers = config.get("file_workers", 1)
    use_fast_binning = config.get("use_fast_binning", True)
    show_progress = config.get("show_progress", True)
    metadata_fields = config.get(
        "metadata_fields",
        {
            "angle": ["angle", "rotation", "theta"],
            "reactor_power_thm": ["reactor", "power", "thm", "thermal"],
            "reactor_power_6": ["reactor", "power", "6"],
        },
    )

    projections, metadata = import_tiff_stack(
        data_dir=data_dir,
        file_pattern=config.get("projection_pattern", "StackTomo*.tif"),
        crop_region=crop_region,
        binning=binning,
        skip_files=skip_files,
        max_files=max_files,
        dtype=dtype,
        include_tags=True,
        metadata_fields=metadata_fields,
        print_preview=config.get("print_preview", False),
        require_confirm=config.get("require_confirm", False),
        use_fast_binning=use_fast_binning,
        ncore=ncore,
        file_workers=file_workers,
        show_progress=show_progress,
    )

    white_field, white_metadata = import_tiff_stack(
        data_dir=data_dir,
        file_pattern=config.get("white_pattern", "WhiteField*.tif"),
        crop_region=crop_region,
        binning=binning,
        skip_files=config.get("white_skip_files", 1),
        max_files=config.get("white_max_files"),
        dtype=dtype,
        include_tags=False,
        metadata_fields={},
        print_preview=config.get("print_preview", False),
        require_confirm=False,
        use_fast_binning=use_fast_binning,
        ncore=ncore,
        file_workers=file_workers,
        show_progress=show_progress,
    )

    dark_field, dark_metadata = import_tiff_stack(
        data_dir=data_dir,
        file_pattern=config.get("dark_pattern", "DarkField*.tif"),
        crop_region=crop_region,
        binning=binning,
        skip_files=config.get("dark_skip_files", 1),
        max_files=config.get("dark_max_files"),
        dtype=dtype,
        include_tags=False,
        metadata_fields={},
        print_preview=config.get("print_preview", False),
        require_confirm=False,
        use_fast_binning=use_fast_binning,
        ncore=ncore,
        file_workers=file_workers,
        show_progress=show_progress,
    )

    num_proj = projections.shape[0]
    from .workflow import default_recipe, validate_recipe
    angle_request = default_recipe()
    angle_request["input"].update({key: config[key] for key in
        ("angles_deg", "angle_key", "angle_scale", "angle_offset_deg", "angle_unwrap") if key in config})
    angle_options = validate_recipe(angle_request)["input"]
    supplied = angle_options.get("angles_deg")
    if supplied is not None:
        angles = np.asarray(supplied, dtype=np.float64)
        if angles.size != num_proj:
            originals = sorted(data_dir.glob(config.get("projection_pattern", "StackTomo*.tif")))
            if angles.size != len(originals):
                raise ValueError("angles_deg must match original or selected projection count")
            angles = angles[::skip_files][:max_files]
    elif "metadata_fields" in config and "angle_key" not in config:
        # Explicit keyword metadata mappings remain available for older custom
        # beamline formats; the safe default requires complete motor labels.
        angles = np.asarray(metadata.get("angle", []), dtype=np.float64)
    else:
        from .workflow_runner import tiff_metadata
        angles = np.asarray([tiff_metadata(path, angle_options.get("angle_key", "auto")).get("angle_deg", np.nan)
                             for path in metadata["files"]], dtype=np.float64)
    if angles.shape != (num_proj,) or not np.isfinite(angles).all():
        raise ValueError("One finite recognized angle per projection is required; supply explicit angles_deg")
    if angle_options.get("angle_unwrap", False):
        angles = np.rad2deg(np.unwrap(np.deg2rad(angles)))
    angles = angles * angle_options.get("angle_scale", 1.) + angle_options.get("angle_offset_deg", 0.)
    if not np.isfinite(angles).all():
        raise ValueError("Transformed projection angles must be finite")
    angles = angles.astype(np.float32)
    metadata["angle"] = angles.copy()
    metadata["angle_selection"] = {key: angle_options.get(key, default) for key, default in
        (("angle_key", "auto"), ("angle_scale", 1.), ("angle_offset_deg", 0.), ("angle_unwrap", False))}
    first_file = metadata["files"][0]
    tif_tags_list = metadata.get("tif_tags")
    tif_tags = tif_tags_list[0] if tif_tags_list else get_tiff_tags(first_file)

    return TomographyData(
        projections=projections,
        white_field=white_field,
        dark_field=dark_field,
        angles=angles,
        metadata=metadata,
        white_metadata=white_metadata,
        dark_metadata=dark_metadata,
        tif_tags=tif_tags,
    )


def summarize_angles(angles):
    """Return basic angle-sampling statistics for a tomography scan."""
    angles = np.asarray(angles, dtype=float)
    finite_angles = angles[np.isfinite(angles)]

    summary = {
        "num_projections": int(angles.size),
        "num_finite_angles": int(finite_angles.size),
        "min_angle": None,
        "max_angle": None,
        "angle_range": None,
        "mean_step": None,
        "median_step": None,
        "min_step": None,
        "max_step": None,
        "direction": "unknown",
    }
    if finite_angles.size == 0:
        return summary

    diffs = np.diff(finite_angles)
    nonzero_diffs = diffs[np.abs(diffs) > 0]

    summary["min_angle"] = float(np.min(finite_angles))
    summary["max_angle"] = float(np.max(finite_angles))
    summary["angle_range"] = float(np.max(finite_angles) - np.min(finite_angles))
    if nonzero_diffs.size:
        summary["mean_step"] = float(np.mean(nonzero_diffs))
        summary["median_step"] = float(np.median(nonzero_diffs))
        summary["min_step"] = float(np.min(nonzero_diffs))
        summary["max_step"] = float(np.max(nonzero_diffs))
        if np.all(nonzero_diffs > 0):
            summary["direction"] = "increasing"
        elif np.all(nonzero_diffs < 0):
            summary["direction"] = "decreasing"
        else:
            summary["direction"] = "mixed"
    return summary


def print_angle_summary(angles):
    """Print a concise angle-sampling summary and return it as a dictionary."""
    summary = summarize_angles(angles)
    print("Angle summary")
    print(f"  projections:   {summary['num_projections']}")
    print(f"  finite angles: {summary['num_finite_angles']}")
    print(f"  range:         {summary['min_angle']} to {summary['max_angle']} deg")
    print(f"  span:          {summary['angle_range']} deg")
    print(f"  mean step:     {summary['mean_step']} deg")
    print(f"  median step:   {summary['median_step']} deg")
    print(f"  min/max step:  {summary['min_step']} / {summary['max_step']} deg")
    print(f"  direction:     {summary['direction']}")
    return summary


def print_tiff_metadata_summary(data, fields=("angle", "reactor_power_thm", "reactor_power_6")):
    """Print TIFF tag keys, raw first/last values, and parsed summaries for metadata fields."""
    metadata = data if isinstance(data, Mapping) else data.metadata or {}
    tags = metadata.get("tif_tags") or []
    tag_key_map = metadata.get("tag_key_map") or {}
    matched_maps = metadata.get("matched_tag_key_per_file") or []

    if not tags:
        print("No TIFF tags found in metadata.")
        return {}

    summaries = {}
    print("TIFF metadata summary")
    for field in fields:
        first_key = None
        last_key = None
        if matched_maps:
            first_key = matched_maps[0].get(field)
            last_key = matched_maps[-1].get(field)
        if first_key is None:
            first_key = tag_key_map.get(field)
        if last_key is None:
            last_key = first_key

        values = np.asarray(metadata.get(field, []), dtype=float)
        finite_values = values[np.isfinite(values)]
        first_raw = tags[0].get(first_key) if first_key is not None else None
        last_raw = tags[-1].get(last_key) if last_key is not None else None

        summary = {
            "tag_key_first": first_key,
            "tag_key_last": last_key,
            "raw_first": first_raw,
            "raw_last": last_raw,
            "num_values": int(values.size),
            "num_finite_values": int(finite_values.size),
            "min": None if finite_values.size == 0 else float(np.min(finite_values)),
            "max": None if finite_values.size == 0 else float(np.max(finite_values)),
        }

        diffs = np.diff(finite_values)
        nonzero_diffs = diffs[np.abs(diffs) > 0]
        summary["median_step"] = None if nonzero_diffs.size == 0 else float(np.median(nonzero_diffs))
        summary["mean_step"] = None if nonzero_diffs.size == 0 else float(np.mean(nonzero_diffs))
        summaries[field] = summary

        print(f"  {field}:")
        print(f"    tag key:       {first_key}")
        if last_key != first_key:
            print(f"    last tag key:  {last_key}")
        print(f"    first raw:     {first_raw}")
        print(f"    last raw:      {last_raw}")
        print(f"    finite values: {summary['num_finite_values']} / {summary['num_values']}")
        print(f"    min/max:       {summary['min']} / {summary['max']}")
        print(f"    median step:   {summary['median_step']}")
        print(f"    mean step:     {summary['mean_step']}")

    return summaries


def _sample_finite_values(array, max_values=500_000):
    """Return a bounded finite sample for diagnostic display scaling."""
    values = np.asarray(array).reshape(-1)
    stride = max(1, int(np.ceil(values.size / max_values)))
    values = values[::stride]
    return np.asarray(values[np.isfinite(values)], dtype=np.float64)


def _diagnostic_limits(arrays, *, percentiles=(0.5, 99.5), symmetric=False):
    samples = [_sample_finite_values(array) for array in arrays]
    samples = [sample for sample in samples if sample.size]
    if not samples:
        return (None, None)
    values = np.concatenate(samples)
    if symmetric:
        limit = float(np.percentile(np.abs(values), percentiles[1]))
        limit = max(limit, float(np.finfo(np.float32).eps))
        return (-limit, limit)
    lower, upper = np.percentile(values, percentiles)
    if lower == upper:
        upper = lower + float(np.finfo(np.float32).eps)
    return (float(lower), float(upper))


def _background_diagnostic_limits(
    arrays,
    *,
    sigma_width=8.0,
    percentiles=(0.5, 99.5),
):
    samples = [_sample_finite_values(array) for array in arrays]
    samples = [sample for sample in samples if sample.size]
    if not samples:
        return (None, None)
    values = np.concatenate(samples)
    center = float(np.median(values))
    sigma = 1.4826 * float(np.median(np.abs(values - center)))
    if not np.isfinite(sigma) or sigma <= np.finfo(np.float32).eps:
        return _diagnostic_limits(arrays, percentiles=percentiles)
    return (center - sigma_width * sigma, center + sigma_width * sigma)


def _diagnostic_value_at(value, index):
    values = np.asarray(value)
    if values.ndim == 0:
        return float(values)
    return float(values[min(int(index), values.size - 1)])


def _format_outlier_details(diagnostics, index=0):
    """Format filter settings and per-image correction rates for a PNG title."""
    changed = 100 * _diagnostic_value_at(
        diagnostics["changed_fraction_per_image"], index
    )
    bright = 100 * _diagnostic_value_at(
        diagnostics["bright_fraction_per_image"], index
    )
    dark = 100 * _diagnostic_value_at(
        diagnostics["dark_fraction_per_image"], index
    )
    threshold = _diagnostic_value_at(diagnostics["dif"], index)
    sigma_multiplier = diagnostics.get("sigma_multiplier")
    sigma_text = "manual" if sigma_multiplier is None else f"{sigma_multiplier:g} sigma"
    return (
        f"backend={diagnostics['backend']}, size={diagnostics['size']}, "
        f"dif={threshold:.5g} ({sigma_text}); corrected={changed:.5f}% "
        f"[bright={bright:.5f}%, dark={dark:.5f}%]"
    )


class _TomographyDiagnosticWriter:
    """Headless, opt-in PNG writer for tomography preprocessing stages."""

    def __init__(
        self,
        directory,
        *,
        projection_index,
        sinogram_row,
        percentiles=(0.5, 99.5),
        background_sigma=8.0,
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.projection_index = int(projection_index)
        self.sinogram_row = int(sinogram_row)
        self.percentiles = tuple(percentiles)
        self.background_sigma = float(background_sigma)
        self.files = []

    @staticmethod
    def _new_figure(*, figsize):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=figsize, constrained_layout=True)
        FigureCanvasAgg(figure)
        return figure

    def _save(self, figure, filename):
        output_path = self.directory / filename
        figure.savefig(output_path, dpi=200)
        figure.clear()
        self.files.append(output_path)
        return output_path

    def image(self, image, filename, *, title, cmap="gray", limits=None):
        if limits is None:
            limits = _diagnostic_limits(
                (image,),
                percentiles=self.percentiles,
            )
        figure = self._new_figure(figsize=(9, 6))
        axis = figure.subplots()
        displayed = axis.imshow(image, cmap=cmap, vmin=limits[0], vmax=limits[1])
        axis.set(title=title, xlabel="x pixel", ylabel="y pixel")
        figure.colorbar(displayed, ax=axis, label="Image value")
        return self._save(figure, filename)

    def comparison(
        self,
        before,
        after,
        filename,
        *,
        title,
        background_samples=None,
        show_mask=False,
        details=None,
        before_label="Before",
        after_label="After",
        difference_label="After - before",
        crop_bounds=None,
    ):
        before = np.asarray(before, dtype=np.float32)
        after = np.asarray(after, dtype=np.float32)
        difference = after - before
        if background_samples is None:
            image_limits = _diagnostic_limits(
                (before, after),
                percentiles=self.percentiles,
            )
        else:
            image_limits = _background_diagnostic_limits(
                background_samples,
                sigma_width=self.background_sigma,
                percentiles=self.percentiles,
            )
        difference_limits = _diagnostic_limits(
            (difference,),
            percentiles=self.percentiles,
            symmetric=True,
        )

        column_count = 4 if show_mask else 3
        figure = self._new_figure(figsize=(6 * column_count, 5.5))
        axes = figure.subplots(1, column_count, sharex=True, sharey=True)
        original_display = axes[0].imshow(
            before,
            cmap="gray",
            vmin=image_limits[0],
            vmax=image_limits[1],
        )
        axes[0].set_title(before_label)
        axes[1].imshow(
            after,
            cmap="gray",
            vmin=image_limits[0],
            vmax=image_limits[1],
        )
        axes[1].set_title(after_label)
        difference_display = axes[2].imshow(
            difference,
            cmap="coolwarm",
            vmin=difference_limits[0],
            vmax=difference_limits[1],
        )
        axes[2].set_title(difference_label)
        if show_mask:
            changed = before != after
            changed &= ~(np.isnan(before) & np.isnan(after))
            axes[3].imshow(changed, cmap="gray", vmin=0, vmax=1)
            axes[3].set_title(f"Changed pixels ({100 * changed.mean():.5f}%)")
        for axis in axes:
            axis.set_xlabel("x pixel")
        axes[0].set_ylabel("y pixel")
        if crop_bounds is not None:
            from matplotlib.patches import Rectangle

            y_start, y_stop, x_start, x_stop = crop_bounds
            for axis in axes[:2]:
                axis.add_patch(
                    Rectangle(
                        (x_start, y_start),
                        x_stop - x_start,
                        y_stop - y_start,
                        fill=False,
                        edgecolor="tab:red",
                        linewidth=1.5,
                    )
                )
        figure.colorbar(
            original_display,
            ax=axes[:2],
            label="Image value",
            shrink=0.85,
        )
        figure.colorbar(
            difference_display,
            ax=axes[2],
            label="Difference",
            shrink=0.85,
        )
        figure.suptitle(title if details is None else f"{title}\n{details}")
        return self._save(figure, filename)

    def outlier_summary(self, diagnostics, filename="03_outlier_summary.png"):
        projections = diagnostics.get("projections")
        if projections is None:
            return None
        changed = np.atleast_1d(projections["changed_fraction_per_image"])
        bright = np.atleast_1d(projections["bright_fraction_per_image"])
        dark = np.atleast_1d(projections["dark_fraction_per_image"])
        thresholds = np.broadcast_to(np.asarray(projections["dif"]), changed.shape)

        figure = self._new_figure(figsize=(11, 7))
        changed_axis, threshold_axis = figure.subplots(2, 1, sharex=True)
        indices = np.arange(changed.size)
        changed_axis.plot(indices, 100 * changed, label="all", color="black")
        changed_axis.plot(indices, 100 * bright, label="bright", alpha=0.8)
        changed_axis.plot(indices, 100 * dark, label="dark", alpha=0.8)
        changed_axis.set(ylabel="Pixels changed (%)", title="Outlier filtering by projection")
        changed_axis.legend()
        threshold_axis.plot(indices, thresholds, color="tab:purple")
        threshold_axis.set(xlabel="Projection index", ylabel="dif threshold")
        details = _format_outlier_details(projections)
        figure.suptitle(f"Outlier filtering summary\n{details}")
        return self._save(figure, filename)

    def dose_summary(
        self,
        before_signal,
        after_signal,
        filename="05_dose_normalization.png",
    ):
        before_signal = np.asarray(before_signal)
        after_signal = np.asarray(after_signal)
        with np.errstate(divide="ignore", invalid="ignore"):
            multiplier = after_signal / before_signal

        figure = self._new_figure(figsize=(11, 7))
        signal_axis, factor_axis = figure.subplots(2, 1, sharex=True)
        indices = np.arange(before_signal.size)
        signal_axis.plot(indices, before_signal, label="before")
        signal_axis.plot(indices, after_signal, label="after")
        signal_axis.set(ylabel="Mean ROI transmission", title="Dose normalization")
        signal_axis.legend()
        factor_axis.plot(indices, multiplier, color="tab:green")
        factor_axis.set(xlabel="Projection index", ylabel="Applied multiplier")
        return self._save(figure, filename)


def filter_tomography_outliers(
    data,
    *,
    size=5,
    dif="auto",
    sigma_multiplier=8.0,
    backend="auto",
    threshold_mode="shared",
    calibration_frames=8,
    ncore=None,
    fields=("white_combined", "dark_combined", "projections"),
    reference_method="mad_adaptive",
    reference_method_kwargs=None,
    return_diagnostics=False,
):
    """Combine references and selectively filter tomography outliers.

    Repeated white and dark images are combined before filtering. Projection
    angles are never merged; each projection receives an independent spatial
    filter using a shared automatically measured threshold by default. Call
    this before white-field alignment and normalization.
    """
    reference_fields = {"white_combined", "dark_combined"}
    if reference_fields.intersection(fields) and (
        data.white_combined is None or data.dark_combined is None
    ):
        data = combine_tomography_references(
            data,
            method=reference_method,
            method_kwargs=reference_method_kwargs,
        )

    updates = {}
    diagnostics = {}
    for field in fields:
        image = getattr(data, field)
        if image is not None:
            updates[field], diagnostics[field] = remove_outliers(
                image,
                size=size,
                dif=dif,
                sigma_multiplier=sigma_multiplier,
                backend=backend,
                threshold_mode=threshold_mode,
                calibration_frames=calibration_frames,
                ncore=ncore,
                return_diagnostics=True,
            )

    if "white_combined" in updates:
        updates["white_shifted"] = None
        updates["white_shift"] = None
    filtered = replace(data, **updates)
    if return_diagnostics:
        return filtered, diagnostics
    return filtered


def filter_tomography_gammas(
    data,
    *,
    size=5,
    ncore=None,
    fields=("white_combined", "dark_combined", "projections"),
    **kwargs,
):
    """Compatibility name for :func:`filter_tomography_outliers`."""
    return filter_tomography_outliers(
        data,
        size=size,
        ncore=ncore,
        fields=fields,
        **kwargs,
    )


def combine_tomography_references(
    data,
    *,
    method="mad_adaptive",
    white_method=None,
    dark_method=None,
    method_kwargs=None,
    white_method_kwargs=None,
    dark_method_kwargs=None,
):
    """Combine repeated tomography white and dark reference images.

    Tomography projections are not combined because each projection normally
    represents a different angle. Only repeated white and dark references are
    reduced. By default both references use ``mad_adaptive``; method-specific
    overrides are available when deliberately comparing unmatched processing.

    The returned ``TomographyData`` preserves the original reference stacks in
    ``white_field`` and ``dark_field`` and stores their 2-D reductions in
    ``white_combined`` and ``dark_combined``.
    """
    if data.white_field is None or data.dark_field is None:
        raise ValueError("data.white_field and data.dark_field are required")

    white_method = method if white_method is None else white_method
    dark_method = method if dark_method is None else dark_method
    white_method_kwargs = (
        method_kwargs
        if white_method_kwargs is None
        else white_method_kwargs
    )
    dark_method_kwargs = (
        method_kwargs
        if dark_method_kwargs is None
        else dark_method_kwargs
    )

    white_combined = combine_images(
        data.white_field,
        method=white_method,
        **({} if white_method_kwargs is None else white_method_kwargs),
    )
    dark_combined = combine_images(
        data.dark_field,
        method=dark_method,
        **({} if dark_method_kwargs is None else dark_method_kwargs),
    )
    return replace(
        data,
        white_combined=np.asarray(white_combined, dtype=np.float32),
        dark_combined=np.asarray(dark_combined, dtype=np.float32),
        white_shifted=None,
        white_shift=None,
    )


def align_whitefield_from_points(
    data,
    spot_clicks_yx,
    *,
    projection_index=0,
    coordinates_are_binned=True,
    binning=(1, 1),
    save_fig=None,
    white_method="mad_adaptive",
    white_method_kwargs=None,
    **alignment_kwargs,
):
    """Estimate and apply a shift to the combined white-field image.

    If :func:`combine_tomography_references` has already been called, its
    ``white_combined`` result is used directly. Otherwise the white-field stack
    is combined here with ``white_method`` before alignment.
    """
    if data.white_field is None:
        raise ValueError("data.white_field is required for white-field alignment")

    spots = spot_clicks_yx if coordinates_are_binned else scale_points_yx(spot_clicks_yx, binning)
    white_combined = data.white_combined
    if white_combined is None:
        white_combined = combine_images(
            data.white_field,
            method=white_method,
            **({} if white_method_kwargs is None else white_method_kwargs),
        )
    dy, dx = FlatShiftMinSmoothedFromCoordinates(
        data.projections[projection_index],
        white_combined,
        spot_clicks_yx=spots,
        shift_image_fn=shift_image,
        save_fig=save_fig,
        **alignment_kwargs,
    )
    white_shifted = shift_image(white_combined, shift=(dy, dx))
    return replace(
        data,
        white_combined=np.asarray(white_combined, dtype=np.float32),
        white_shifted=white_shifted,
        white_shift=(dy, dx),
    )


def normalize_white_dark(
    data,
    *,
    method="mad_adaptive",
    white_method=None,
    dark_method=None,
    method_kwargs=None,
    white_method_kwargs=None,
    dark_method_kwargs=None,
    averaging=None,
    ncore=None,
):
    """Combine references and normalize tomography projections.

    The default applies matched ``mad_adaptive`` merging to repeated white and
    dark fields. A previously aligned ``white_shifted`` image takes precedence.
    ``averaging`` is retained as a compatibility alias for older calls using
    ``"mean"`` or ``"median"``; ``ncore`` is accepted but no longer needed.
    """
    if data.white_field is None or data.dark_field is None:
        raise ValueError("data.white_field and data.dark_field are required")

    if averaging is not None:
        method = averaging
        previous_shift = data.white_shift
        had_shifted_white = data.white_shifted is not None
        data = combine_tomography_references(data, method=method)
        if had_shifted_white and previous_shift is not None:
            data = replace(
                data,
                white_shifted=shift_image(
                    data.white_combined,
                    shift=previous_shift,
                ),
                white_shift=previous_shift,
            )

    white_method = method if white_method is None else white_method
    dark_method = method if dark_method is None else dark_method
    white_method_kwargs = (
        method_kwargs
        if white_method_kwargs is None
        else white_method_kwargs
    )
    dark_method_kwargs = (
        method_kwargs
        if dark_method_kwargs is None
        else dark_method_kwargs
    )

    white_combined = data.white_combined
    if white_combined is None:
        white_combined = combine_images(
            data.white_field,
            method=white_method,
            **({} if white_method_kwargs is None else white_method_kwargs),
        )

    dark_combined = data.dark_combined
    if dark_combined is None:
        dark_combined = combine_images(
            data.dark_field,
            method=dark_method,
            **({} if dark_method_kwargs is None else dark_method_kwargs),
        )

    data = replace(
        data,
        white_combined=np.asarray(white_combined, dtype=np.float32),
        dark_combined=np.asarray(dark_combined, dtype=np.float32),
    )

    white = data.white_shifted
    if white is None:
        white = data.white_combined
    dark = data.dark_combined

    projections = normalize_for_processing(
        np.asarray(data.projections, dtype=np.float32),
        np.asarray(white, dtype=np.float32),
        np.asarray(dark, dtype=np.float32),
    )
    return replace(data, projections=np.asarray(projections, dtype=np.float32))


def normalize_beam_roi(data, roi, *, binning=(1, 1), roi_is_binned=False, ncore=None):
    """Normalize projection intensity fluctuations using a TomoPy ROI.

    Requires the optional ``tomopy`` Conda package.
    """
    try:
        import tomopy as tp
    except ImportError as exc:
        raise ImportError(
            "normalize_beam_roi requires tomopy. Install it with "
            "'conda install -c conda-forge tomopy'."
        ) from exc

    scaled_roi = list(roi) if roi_is_binned else scale_roi_yx(roi, binning)
    projections = tp.normalize_roi(data.projections, roi=scaled_roi, ncore=ncore)
    return replace(data, projections=projections)


def remove_tomography_stripes(
    projections,
    *,
    snr=1.5,
    la_size=241,
    sm_size=31,
    ncore=None,
    binning=(1, 1),
    sizes_are_binned=False,
    **kwargs,
):
    """Apply TomoPy ``remove_all_stripe`` with optional binning-scaled window sizes.

    Requires the optional ``tomopy`` Conda package.
    """
    try:
        import tomopy as tp
    except ImportError as exc:
        raise ImportError(
            "remove_tomography_stripes requires tomopy. Install it with "
            "'conda install -c conda-forge tomopy'."
        ) from exc

    _, xbin = tuple(binning)
    if not sizes_are_binned:
        la_size = odd_size_from_binning(la_size, xbin)
        sm_size = odd_size_from_binning(sm_size, xbin)

    return tp.remove_all_stripe(
        projections,
        snr=snr,
        la_size=la_size,
        sm_size=sm_size,
        ncore=ncore,
        **kwargs,
    )


def linearize_projections(projections, *, ncore=None):
    """Convert transmission projections to attenuation projections with TomoPy.

    Requires the optional ``tomopy`` Conda package.
    """
    try:
        import tomopy as tp
    except ImportError as exc:
        raise ImportError(
            "linearize_projections requires tomopy. Install it with "
            "'conda install -c conda-forge tomopy'."
        ) from exc
    return tp.minus_log(projections, ncore=ncore)


def preprocess_for_reconstruction(
    data,
    *,
    stripe_kwargs=None,
    beam_roi=None,
    beam_roi_is_binned=False,
    binning=(1, 1),
    ncore=None,
    diagnostics_dir=None,
    diagnostic_projection_index=None,
    diagnostic_sinogram_row=None,
    diagnostic_coordinates_are_binned=False,
    diagnostic_percentiles=(0.5, 99.5),
    diagnostic_background_sigma=8.0,
    return_diagnostics=False,
):
    """Run beam normalization, stripe removal, and ``minus_log``.

    Diagnostic PNG export is disabled unless ``diagnostics_dir`` is provided.
    When enabled, figures are rendered headlessly and include dose-normalization
    trends, background-enhanced before/after panels, stripe-removal sinograms,
    and final attenuation previews. Diagnostic spatial coordinates are assumed
    to refer to the unbinned detector unless
    ``diagnostic_coordinates_are_binned=True``.
    """
    projections = np.asarray(data.projections)
    projection_index = (
        projections.shape[0] // 2
        if diagnostic_projection_index is None
        else int(diagnostic_projection_index)
    )
    if not 0 <= projection_index < projections.shape[0]:
        raise IndexError("diagnostic_projection_index is outside the projection stack")

    ybin, _ = tuple(binning)
    if diagnostic_sinogram_row is None:
        sinogram_row = projections.shape[1] // 2
    else:
        sinogram_row = int(diagnostic_sinogram_row)
        if not diagnostic_coordinates_are_binned:
            sinogram_row //= ybin
    if not 0 <= sinogram_row < projections.shape[1]:
        raise IndexError("diagnostic_sinogram_row is outside the projection height")

    writer = None
    if diagnostics_dir is not None:
        writer = _TomographyDiagnosticWriter(
            diagnostics_dir,
            projection_index=projection_index,
            sinogram_row=sinogram_row,
            percentiles=diagnostic_percentiles,
            background_sigma=diagnostic_background_sigma,
        )

    scaled_roi = None
    if beam_roi is not None:
        scaled_roi = (
            list(beam_roi)
            if beam_roi_is_binned
            else scale_roi_yx(beam_roi, binning)
        )
        if writer is not None:
            y_start, x_start, y_stop, x_stop = scaled_roi
            before_dose_projection = data.projections[projection_index].copy()
            before_dose_sinogram = data.projections[:, sinogram_row, :].copy()
            before_dose_background = _sample_finite_values(
                data.projections[:, y_start:y_stop, x_start:x_stop]
            )
            before_dose_signal = np.nanmean(
                data.projections[:, y_start:y_stop, x_start:x_stop],
                axis=(1, 2),
            )
        data = normalize_beam_roi(
            data,
            beam_roi,
            binning=binning,
            roi_is_binned=beam_roi_is_binned,
            ncore=ncore,
        )
        if writer is not None:
            after_dose_background = _sample_finite_values(
                data.projections[:, y_start:y_stop, x_start:x_stop]
            )
            after_dose_signal = np.nanmean(
                data.projections[:, y_start:y_stop, x_start:x_stop],
                axis=(1, 2),
            )
            writer.comparison(
                before_dose_projection,
                data.projections[projection_index],
                "05_dose_normalization_projection.png",
                title=f"Projection {projection_index}: dose normalization",
                background_samples=(
                    before_dose_background,
                    after_dose_background,
                ),
            )
            writer.comparison(
                before_dose_sinogram,
                data.projections[:, sinogram_row, :],
                "05_dose_normalization_sinogram.png",
                title=f"Sinogram row {sinogram_row}: dose normalization",
                background_samples=(
                    _sample_finite_values(before_dose_sinogram[:, x_start:x_stop]),
                    _sample_finite_values(
                        data.projections[:, sinogram_row, x_start:x_stop]
                    ),
                ),
            )
            writer.dose_summary(before_dose_signal, after_dose_signal)

    stripe_kwargs = {} if stripe_kwargs is None else dict(stripe_kwargs)
    before_stripe_background_projection = None
    before_stripe_background_sinogram = None
    if writer is not None:
        before_stripe_projection = data.projections[projection_index].copy()
        before_stripe_sinogram = data.projections[:, sinogram_row, :].copy()
        if scaled_roi is not None:
            y_start, x_start, y_stop, x_stop = scaled_roi
            before_stripe_background_projection = _sample_finite_values(
                data.projections[
                    projection_index,
                    y_start:y_stop,
                    x_start:x_stop,
                ]
            )
            before_stripe_background_sinogram = _sample_finite_values(
                data.projections[:, sinogram_row, x_start:x_stop]
            )
    projections = remove_tomography_stripes(
        data.projections,
        binning=binning,
        ncore=ncore,
        **stripe_kwargs,
    )
    if writer is not None:
        background_projection_samples = None
        background_sinogram_samples = None
        if scaled_roi is not None:
            y_start, x_start, y_stop, x_stop = scaled_roi
            background_projection_samples = (
                before_stripe_background_projection,
                _sample_finite_values(
                    projections[projection_index, y_start:y_stop, x_start:x_stop]
                ),
            )
            background_sinogram_samples = (
                before_stripe_background_sinogram,
                _sample_finite_values(projections[:, sinogram_row, x_start:x_stop]),
            )
        writer.comparison(
            before_stripe_projection,
            projections[projection_index],
            "06_stripe_removal_projection.png",
            title=f"Projection {projection_index}: stripe removal",
            background_samples=background_projection_samples,
        )
        writer.comparison(
            before_stripe_sinogram,
            projections[:, sinogram_row, :],
            "06_stripe_removal_sinogram.png",
            title=f"Sinogram row {sinogram_row}: stripe removal",
            background_samples=background_sinogram_samples,
        )

    projections = linearize_projections(projections, ncore=ncore)
    data = replace(data, projections=projections)
    if writer is not None:
        writer.image(
            projections[projection_index],
            "07_attenuation_projection.png",
            title=f"Projection {projection_index}: attenuation",
        )
        writer.image(
            projections[:, sinogram_row, :],
            "07_attenuation_sinogram.png",
            title=f"Sinogram row {sinogram_row}: attenuation",
        )

    if return_diagnostics:
        diagnostics = {
            "projection_index": projection_index,
            "sinogram_row": sinogram_row,
            "files": [] if writer is None else [str(path) for path in writer.files],
        }
        return data, diagnostics
    return data


def prepare_tomography_data(
    data,
    *,
    reference_method="mad_adaptive",
    reference_method_kwargs=None,
    outlier_kwargs=None,
    outlier_fields=("white_combined", "dark_combined", "projections"),
    white_shift_points=None,
    white_shift_kwargs=None,
    beam_roi=None,
    beam_roi_is_binned=False,
    stripe_kwargs=None,
    binning=(1, 1),
    ncore=None,
    diagnostics_dir=None,
    diagnostic_projection_index=None,
    diagnostic_sinogram_row=None,
    diagnostic_coordinates_are_binned=False,
    diagnostic_percentiles=(0.5, 99.5),
    diagnostic_background_sigma=8.0,
    return_diagnostics=False,
):
    """Run the standard raw-to-attenuation tomography preparation pipeline.

    The processing order is reference merging, symmetric raw outlier removal,
    optional white-field alignment, white/dark normalization, optional dose
    normalization, stripe removal, then ``minus_log``. White-field alignment
    is disabled unless ``white_shift_points`` is supplied.

    Set ``diagnostics_dir`` to export headless PNG checkpoints. The default is
    ``None``, which performs no plotting and introduces no diagnostic copies.
    When ``return_diagnostics=True``, return ``(data, diagnostics)`` with the
    outlier statistics and paths of any exported figures.
    """
    projections = np.asarray(data.projections)
    projection_index = (
        projections.shape[0] // 2
        if diagnostic_projection_index is None
        else int(diagnostic_projection_index)
    )
    if not 0 <= projection_index < projections.shape[0]:
        raise IndexError("diagnostic_projection_index is outside the projection stack")

    ybin, _ = tuple(binning)
    if diagnostic_sinogram_row is None:
        sinogram_row = projections.shape[1] // 2
    else:
        sinogram_row = int(diagnostic_sinogram_row)
        if not diagnostic_coordinates_are_binned:
            sinogram_row //= ybin
    if not 0 <= sinogram_row < projections.shape[1]:
        raise IndexError("diagnostic_sinogram_row is outside the projection height")

    writer = None
    if diagnostics_dir is not None:
        writer = _TomographyDiagnosticWriter(
            diagnostics_dir,
            projection_index=projection_index,
            sinogram_row=sinogram_row,
            percentiles=diagnostic_percentiles,
            background_sigma=diagnostic_background_sigma,
        )
        writer.image(
            projections[projection_index],
            "01_raw_projection.png",
            title=f"Raw projection {projection_index}",
        )

    data = combine_tomography_references(
        data,
        method=reference_method,
        method_kwargs=reference_method_kwargs,
    )
    if writer is not None:
        writer.image(
            data.white_combined,
            "02_merged_white_field.png",
            title=f"Merged white field ({reference_method})",
        )
        writer.image(
            data.dark_combined,
            "02_merged_dark_field.png",
            title=f"Merged dark field ({reference_method})",
        )

    outlier_options = {} if outlier_kwargs is None else dict(outlier_kwargs)
    outlier_options.pop("return_diagnostics", None)
    outlier_options.setdefault("ncore", ncore)
    need_outlier_diagnostics = writer is not None or return_diagnostics
    unfiltered = data if writer is not None else None
    outlier_result = filter_tomography_outliers(
        data,
        fields=outlier_fields,
        return_diagnostics=need_outlier_diagnostics,
        **outlier_options,
    )
    if need_outlier_diagnostics:
        data, outlier_diagnostics = outlier_result
    else:
        data = outlier_result
        outlier_diagnostics = None
    if writer is not None:
        if "projections" in outlier_diagnostics:
            writer.comparison(
                unfiltered.projections[projection_index],
                data.projections[projection_index],
                "03_outliers_projection_selected.png",
                title=f"Projection {projection_index}: outlier removal",
                show_mask=True,
                details=_format_outlier_details(
                    outlier_diagnostics["projections"],
                    projection_index,
                ),
            )
            changed_fraction = np.atleast_1d(
                outlier_diagnostics["projections"]["changed_fraction_per_image"]
            )
            worst_index = int(np.argmax(changed_fraction))
            writer.comparison(
                unfiltered.projections[worst_index],
                data.projections[worst_index],
                "03_outliers_projection_most_changed.png",
                title=(
                    f"Projection {worst_index}: most outlier corrections "
                    f"({100 * changed_fraction[worst_index]:.5f}%)"
                ),
                show_mask=True,
                details=_format_outlier_details(
                    outlier_diagnostics["projections"],
                    worst_index,
                ),
            )
        if "white_combined" in outlier_diagnostics:
            writer.comparison(
                unfiltered.white_combined,
                data.white_combined,
                "03_outliers_white_field.png",
                title="Merged white field: outlier removal",
                show_mask=True,
                details=_format_outlier_details(
                    outlier_diagnostics["white_combined"]
                ),
            )
        if "dark_combined" in outlier_diagnostics:
            writer.comparison(
                unfiltered.dark_combined,
                data.dark_combined,
                "03_outliers_dark_field.png",
                title="Merged dark field: outlier removal",
                show_mask=True,
                details=_format_outlier_details(
                    outlier_diagnostics["dark_combined"]
                ),
            )
        writer.outlier_summary(outlier_diagnostics)
        del unfiltered

    if white_shift_points is not None:
        unshifted_white = data.white_combined
        shift_options = {} if white_shift_kwargs is None else dict(white_shift_kwargs)
        shift_options.setdefault("projection_index", projection_index)
        shift_options.setdefault("coordinates_are_binned", False)
        shift_options.setdefault("binning", binning)
        data = align_whitefield_from_points(
            data,
            white_shift_points,
            **shift_options,
        )
        if writer is not None:
            writer.comparison(
                unshifted_white,
                data.white_shifted,
                "03_white_field_alignment.png",
                title=(
                    "White-field alignment "
                    f"(dy={data.white_shift[0]:.3f}, dx={data.white_shift[1]:.3f})"
                ),
            )

    data = normalize_white_dark(data)
    normalized_residual_diagnostics = None
    if writer is not None:
        writer.image(
            data.projections[projection_index],
            "04_white_dark_normalized.png",
            title=f"Projection {projection_index}: white/dark normalized",
            limits=(0.0, 1.2),
        )
        residual_options = {
            key: outlier_options[key]
            for key in ("size", "sigma_multiplier", "backend", "ncore")
            if key in outlier_options
        }
        residual_candidate, normalized_residual_diagnostics = remove_outliers(
            data.projections[projection_index],
            dif="auto",
            return_diagnostics=True,
            **residual_options,
        )
        writer.comparison(
            data.projections[projection_index],
            residual_candidate,
            "04_normalized_residual_outlier_check.png",
            title=(
                f"Projection {projection_index}: residual outlier candidates "
                "(diagnostic only)"
            ),
            show_mask=True,
            details=_format_outlier_details(normalized_residual_diagnostics),
        )

    data, preprocessing_diagnostics = preprocess_for_reconstruction(
        data,
        stripe_kwargs=stripe_kwargs,
        beam_roi=beam_roi,
        beam_roi_is_binned=beam_roi_is_binned,
        binning=binning,
        ncore=ncore,
        diagnostics_dir=diagnostics_dir,
        diagnostic_projection_index=projection_index,
        diagnostic_sinogram_row=sinogram_row,
        diagnostic_coordinates_are_binned=True,
        diagnostic_percentiles=diagnostic_percentiles,
        diagnostic_background_sigma=diagnostic_background_sigma,
        return_diagnostics=True,
    )

    if return_diagnostics:
        diagnostic_files = [] if writer is None else [str(path) for path in writer.files]
        diagnostic_files.extend(preprocessing_diagnostics["files"])
        diagnostics = {
            "outliers": outlier_diagnostics,
            "normalized_residual_check": normalized_residual_diagnostics,
            "preprocessing": preprocessing_diagnostics,
            "projection_index": projection_index,
            "sinogram_row": sinogram_row,
            "files": diagnostic_files,
        }
        return data, diagnostics
    return data


def _extract_first_float(value):
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    pattern = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    text = str(value).strip()
    if ":" in text:
        matches = re.findall(pattern, text.rsplit(":", 1)[-1])
        if matches:
            return float(matches[-1])
    matches = re.findall(pattern, text)
    return float(matches[-1]) if matches else np.nan


def pixel_size_from_tiff_tags(tif_tags, *, ybin=1, xbin=1, tag="65040", unit_scale=1 / 1000):
    """Extract binned ``(pixel_height, pixel_width)`` in mm from TIFF tags."""
    if tif_tags is None:
        raise ValueError("tif_tags are required to infer pixel size")

    raw = None
    for key, value in tif_tags.items():
        if str(key) == str(tag):
            raw = value
            break
    if raw is None:
        raise KeyError(f"Could not find TIFF pixel-size tag {tag!r}")

    base = _extract_first_float(raw)
    if not np.isfinite(base):
        raise ValueError(f"Could not parse a numeric pixel size from tag {tag!r}: {raw!r}")
    return float(base) * ybin * unit_scale, float(base) * xbin * unit_scale


def create_leap_model(
    projections,
    angles,
    *,
    pixel_height,
    pixel_width,
    geometry="parallel",
    center_row=None,
    center_col=None,
    conebeam_kwargs=None,
):
    """Create a LEAP tomographic model from projection shape and angles.

    Requires the optional LEAP ``leapctype`` binding.
    """
    try:
        import leapctype as leap
    except ImportError as exc:
        raise ImportError(
            "create_leap_model requires the optional LEAP 'leapctype' binding. "
            "Install LEAP using https://leapct.readthedocs.io/en/latest/install.html."
        ) from exc

    if len(projections.shape) != 3 or min(projections.shape) < 1:
        raise ValueError("Expected nonempty (angle,row,column) projections")
    num_angles, num_rows, num_cols = projections.shape
    center_row = 0.5 * (num_rows - 1) if center_row is None else center_row
    center_col = 0.5 * (num_cols - 1) if center_col is None else center_col
    phis = np.asarray(angles, dtype=np.float32)
    if phis.shape != (num_angles,) or not np.isfinite(phis).all():
        raise ValueError("One finite angle in degrees is required per projection")
    if not np.isfinite([pixel_height, pixel_width, center_row, center_col]).all() or min(pixel_height, pixel_width) <= 0:
        raise ValueError("Finite centers and positive finite pixel pitches are required")

    model = leap.tomographicModels()
    if geometry == "parallel":
        model.set_parallelbeam(
            numAngles=num_angles,
            numRows=num_rows,
            numCols=num_cols,
            pixelHeight=float(pixel_height),
            pixelWidth=float(pixel_width),
            centerRow=center_row,
            centerCol=center_col,
            phis=phis,
        )
    elif geometry == "cone":
        conebeam_kwargs = {} if conebeam_kwargs is None else dict(conebeam_kwargs)
        model.set_conebeam(
            numAngles=num_angles,
            numRows=num_rows,
            numCols=num_cols,
            pixelHeight=float(pixel_height),
            pixelWidth=float(pixel_width),
            centerRow=center_row,
            centerCol=center_col,
            phis=phis,
            **conebeam_kwargs,
        )
    else:
        raise ValueError("geometry must be 'parallel' or 'cone'")

    return model


def create_leap_model_from_data(data, *, binning=(1, 1), pixel_size_tag="65040", unit_scale=1 / 1000, **kwargs):
    """Create a LEAP model from ``TomographyData`` and TIFF pixel-size metadata."""
    ybin, xbin = tuple(binning)
    pixel_height, pixel_width = pixel_size_from_tiff_tags(
        data.tif_tags,
        ybin=ybin,
        xbin=xbin,
        tag=pixel_size_tag,
        unit_scale=unit_scale,
    )
    model = create_leap_model(
        data.projections,
        data.angles,
        pixel_height=pixel_height,
        pixel_width=pixel_width,
        **kwargs,
    )
    return LeapGeometryInfo(
        model=model,
        pixel_height=pixel_height,
        pixel_width=pixel_width,
    )


def estimate_leap_center_and_tilt(model, projections, *, estimate_center=True, estimate_tilt=True):
    """Estimate LEAP center column and detector tilt from processed projections."""
    center_col = None
    tilt_degrees = None

    if estimate_center:
        model.set_centerCol(0.0)
        model.find_centerCol(projections)
        center_col = float(model.get_centerCol())

    model.set_default_volume()
    if estimate_tilt:
        tilt_degrees = float(model.estimate_tilt(projections))

    return center_col, tilt_degrees


def apply_leap_center_and_tilt(model, *, center_col=None, tilt_degrees=None):
    """Apply fixed center column and detector tilt to a LEAP model."""
    if center_col is not None:
        model.set_centerCol(float(center_col))

    model.set_default_volume()

    if tilt_degrees is not None:
        if hasattr(model, "convert_to_modularbeam"):
            model.convert_to_modularbeam()
        else:
            model.convert_parallelbeam_to_modularbeam()
        model.rotate_detector(float(tilt_degrees))

    return model


def prepare_leap_geometry(
    data,
    *,
    binning=(1, 1),
    estimate_center=True,
    estimate_tilt=True,
    center_col=None,
    tilt_degrees=None,
    diagnostics_dir=None,
    diagnostic_slice_index=None,
    diagnostic_percentiles=(0.5, 99.5),
    **model_kwargs,
):
    """Create a LEAP model, optionally estimate geometry, then apply it.

    When ``diagnostics_dir`` is provided, save one headless comparison of an
    FBP slice with the final center but no detector tilt and the same slice
    after tilt correction. Only the two 2-D preview slices are retained.
    """
    info = create_leap_model_from_data(data, binning=binning, **model_kwargs)
    estimated_center, estimated_tilt = estimate_leap_center_and_tilt(
        info.model,
        data.projections,
        estimate_center=estimate_center and center_col is None,
        estimate_tilt=estimate_tilt and tilt_degrees is None,
    )
    center_col = estimated_center if center_col is None else center_col
    tilt_degrees = estimated_tilt if tilt_degrees is None else tilt_degrees
    if diagnostics_dir is None:
        apply_leap_center_and_tilt(
            info.model,
            center_col=center_col,
            tilt_degrees=tilt_degrees,
        )
    else:
        apply_leap_center_and_tilt(
            info.model,
            center_col=center_col,
            tilt_degrees=None,
        )
        total_slices = int(np.asarray(info.model.z_samples()).size)
        slice_index = (
            total_slices // 2
            if diagnostic_slice_index is None
            else int(diagnostic_slice_index)
        )
        if not 0 <= slice_index < total_slices:
            raise IndexError("diagnostic_slice_index is outside the LEAP volume")
        before_tilt = np.squeeze(
            reconstruct_leap_preview_slice(
                info.model,
                data.projections,
                slice_index=slice_index,
            )
        ).copy()
        if tilt_degrees is not None:
            apply_leap_center_and_tilt(
                info.model,
                center_col=center_col,
                tilt_degrees=tilt_degrees,
            )
            after_tilt = np.squeeze(
                reconstruct_leap_preview_slice(
                    info.model,
                    data.projections,
                    slice_index=slice_index,
                )
            ).copy()
        else:
            after_tilt = before_tilt.copy()

        writer = _TomographyDiagnosticWriter(
            diagnostics_dir,
            projection_index=0,
            sinogram_row=0,
            percentiles=diagnostic_percentiles,
        )
        center_text = "None" if center_col is None else f"{center_col:.4f}"
        tilt_text = "None" if tilt_degrees is None else f"{tilt_degrees:.5f} deg"
        writer.comparison(
            before_tilt,
            after_tilt,
            "08_geometry_tilt_comparison.png",
            title=f"Geometry diagnostic, z={slice_index}",
            details=f"center={center_text}, tilt={tilt_text}",
            before_label="Center corrected, no tilt",
            after_label="Center and tilt corrected",
            difference_label="Tilt corrected - no tilt",
        )
    return replace(info, center_col=center_col, tilt_degrees=tilt_degrees)


def reconstruct_leap_preview_slice(model, projections, *, slice_index, coord="z"):
    """Reconstruct a single LEAP FBP preview slice."""
    return model.FBP_slice(projections, islice=int(slice_index), coord=coord)


def compute_chunk_layout(total_slices, *, target_chunks=None, chunk_size=None):
    """Compute ``(chunk_size, num_chunks)`` for chunked reconstruction."""
    if chunk_size is None:
        if target_chunks is None:
            raise ValueError("Provide either chunk_size or target_chunks")
        chunk_size = max(1, int(total_slices) // int(target_chunks))
    chunk_size = int(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    num_chunks = (int(total_slices) + chunk_size - 1) // chunk_size
    return chunk_size, num_chunks


def _resolve_leap_filters(filters, model):
    """Resolve and validate LEAP filters for the model used by an iteration."""
    if filters is None:
        return None

    resolved = filters(model) if callable(filters) else filters
    if resolved is None:
        return None
    if not hasattr(resolved, "count") or not hasattr(resolved, "beta"):
        raise TypeError(
            "filters must be a LEAP filterSequence, None, or a callable "
            "that accepts the active LEAP model and returns a filterSequence"
        )

    for regularizer in getattr(resolved, "filters", ()):
        bound_model = getattr(regularizer, "leapct", None)
        if bound_model is not None and bound_model is not model:
            raise ValueError(
                "A LEAP regularization filter is bound to a different model. "
                "For chunk reconstruction, pass a factory such as "
                "filters=lambda chunk_model: make_filters(chunk_model)."
            )

    return resolved


def _reference_weights(model, projections, noise):
    """Approximate inverse log-variance normalized to 1 at open beam.

    a is dark variance relative to open-beam shot variance. The shared
    dark estimate contributes (1-T)^2, since it enters both differences.
    Use LEAP's usual smoothed transmission and bound temporary storage.
    """
    a, whites, darks = noise
    c, d = (1 + a) / whites, a / darks
    weights = np.array(projections, dtype=np.float32, order="C", copy=True)
    model.BlurFilter2D(weights, 3.0)
    model.expNeg(weights)
    for view in weights:
        denominator = view + a + c * view**2 + d * (1 - view)**2
        np.maximum(denominator, np.finfo(np.float32).tiny, out=denominator)
        view[:] = (1 + a + c) * view**2 / denominator
        if not np.isfinite(view).all():
            raise ValueError("Nonfinite reference weights. Check the attenuation data.")
    return weights


def run_leap_iterative_method(
    model,
    proj_chunk,
    recon_chunk,
    *,
    method,
    num_iter,
    filters=None,
    preconditioner="SQS",
    num_subsets=1,
    num_tv=1,
    mask=None,
    **kwargs,
):
    """Run a supported LEAP iterative method on an initialized reconstruction.

    ``filters`` may be a LEAP ``filterSequence`` or a callable that accepts
    ``model`` and returns one. The callable form ensures that regularizers are
    bound to the cropped model created for chunk reconstruction.
    """
    method = method.upper()
    if method in ("NONE", "FBP"):
        return recon_chunk
    if method == "RWLS":
        filters = _resolve_leap_filters(filters, model)
        return model.RWLS(
            proj_chunk,
            recon_chunk,
            int(num_iter),
            filters,
            preconditioner=preconditioner,
            **kwargs,
        )
    if method == "SIRT":
        if filters is not None:
            raise ValueError(
                "SIRT does not accept regularization filters; use ASDPOCS "
                "for filtered SART/SIRT-style reconstruction"
            )
        return model.SIRT(proj_chunk, f=recon_chunk, numIter=int(num_iter), mask=mask, **kwargs)
    if method == "MLTR":
        filters = _resolve_leap_filters(filters, model)
        return model.MLTR(
            proj_chunk,
            recon_chunk,
            int(num_iter),
            numSubsets=int(num_subsets),
            filters=filters,
            **kwargs,
        )
    if method == "ASDPOCS":
        filters = _resolve_leap_filters(filters, model)
        return model.ASDPOCS(
            proj_chunk,
            f=recon_chunk,
            numIter=int(num_iter),
            numSubsets=int(num_subsets),
            numTV=int(num_tv),
            filters=filters,
            **kwargs,
        )
    raise ValueError("method must be one of 'FBP', 'RWLS', 'SIRT', 'MLTR', or 'ASDPOCS'")


def reconstruct_leap_chunk(
    model,
    projections,
    *,
    slice_start,
    chunk_size,
    pad_each=10,
    iterative_method=None,
    num_iter=0,
    filters=None,
    preconditioner="SQS",
    keep_fbp=False,
    projector_batch=None,
    rwls_noise=None,
    fbp_preview_slice=None,
    host_memory_budget_gb=None,
    progress=None,
    cancel_event=None,
    **iterative_kwargs,
):
    """Reconstruct one padded z chunk with FBP and optional refinement.

    ``filters`` may be an existing LEAP ``filterSequence`` or, preferably for
    chunked reconstruction, a callable ``filters(chunk_model)`` that constructs
    and returns a sequence bound to the internal cropped LEAP model.
    ``fbp_preview_slice`` retains only one requested global 2-D FBP slice for
    diagnostics, avoiding the full-volume copy made by ``keep_fbp=True``.
    ``host_memory_budget_gb`` bounds host working memory before the detector
    crop and volume allocations, using this slab's actual detector row support.
    With projector_batch set, one solver owns the entire padded slab in RAM.
    LEAP can split the GPU projection work without restarting the optimizer.
    ``progress`` receives a fraction and message at each phase and at the
    start of each iteration reported by LEAP. ``cancel_event`` is checked
    between phases and at iteration boundaries where LEAP can safely stop.
    Requires the optional LEAP ``leapctype`` binding.
    """
    try:
        import leapctype as leap
    except ImportError as exc:
        raise ImportError(
            "reconstruct_leap_chunk requires the optional LEAP 'leapctype' binding. "
            "Install LEAP using https://leapct.readthedocs.io/en/latest/install.html."
        ) from exc

    z = model.z_samples()
    total_slices = z.size
    for name, value, minimum in (("slice_start", slice_start, 0), ("chunk_size", chunk_size, 1), ("pad_each", pad_each, 0), ("num_iter", num_iter, 0)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if slice_start >= total_slices:
        raise ValueError("Requested chunk has no slices")
    method = "FBP" if iterative_method is None else iterative_method.upper()
    if method not in ("NONE", "FBP", "RWLS", "SIRT", "MLTR", "ASDPOCS"):
        raise ValueError("Unsupported iterative_method")
    refine = method not in ("NONE", "FBP") and num_iter > 0

    def check_canceled():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Reconstruction canceled")

    def update(fraction, message):
        check_canceled()
        if progress is not None:
            progress(fraction, message)
            check_canceled()

    update(0.0, "Preparing LEAP reconstruction slab")
    slice_start = int(slice_start)
    slice_end = min(total_slices - 1, slice_start + int(chunk_size) - 1)
    num_z = slice_end - slice_start + 1
    if num_z <= 0:
        raise ValueError("Requested chunk has no slices")

    pad_each = int(pad_each)
    pad_before = min(pad_each, slice_start)
    pad_after = min(pad_each, (total_slices - 1) - slice_end)
    expanded_start = slice_start - pad_before
    expanded_end = slice_end + pad_after
    num_z_expanded = expanded_end - expanded_start + 1

    chunk_model = leap.tomographicModels()
    chunk_model.copy_parameters(model)
    if projector_batch is not None:
        if not isinstance(projector_batch, int) or isinstance(projector_batch, bool) or projector_batch < 1:
            raise ValueError("projector_batch must be a positive integer")
        if not refine:
            raise ValueError("A projector batch requires an iterative solve")
        limit = getattr(chunk_model, "set_maxSlicesForChunking", None)
        if limit is None or not limit(projector_batch):
            raise RuntimeError("LEAP cannot set the requested GPU projector batch size")
    # Native parallel-beam geometry requires numZ == numRows in LEAP. A
    # mathematically equivalent modular model permits arbitrary padded slabs.
    if chunk_model.get_geometry() == "PARALLEL":
        chunk_model.convert_to_modularbeam()
    chunk_model.set_numZ(num_z_expanded)
    chunk_model.set_offsetZ(chunk_model.get_offsetZ() + z[expanded_start] - chunk_model.get_z0())

    row_range = chunk_model.rowRangeNeededForBackprojection()
    poses = getattr(model,"_rigid_poses",None)
    if poses is not None:
        # Bound vertical support lost to the difference between tilted and
        # nominal rays. Include the diagonal of the square transverse grid.
        angle = np.deg2rad(np.max(np.abs(poses[:,3])))
        radial = model.get_voxelWidth()*np.hypot(model.get_numX(),model.get_numY())/2
        extra = int(np.ceil((np.sin(angle)*radial+(1-np.cos(angle))*np.max(np.abs(z)))
                            / model.get_pixelHeight()))+2
        row_range = np.array([max(0,int(row_range[0])-extra),
                              min(projections.shape[1]-1,int(row_range[1])+extra)],dtype=np.int32)
    if host_memory_budget_gb is not None:
        from .preparation_memory import GIB, preparation_available_bytes

        detector_rows = int(row_range[1]) - int(row_range[0]) + 1
        projection_bytes = 4 * projections.shape[0] * detector_rows * projections.shape[2]
        volume_bytes = 4 * num_z_expanded * chunk_model.get_numY() * chunk_model.get_numX()
        projection_copies, volume_copies = (4, 6) if refine else (3, 3)
        working_bytes = projection_copies * projection_bytes + volume_copies * volume_bytes
        if projector_batch is not None:
            from .preparation_memory import shared_leap_bytes

            working_bytes = shared_leap_bytes(
                method, volume_bytes, projection_bytes, regularized=filters is not None
            )
        available = preparation_available_bytes(host_memory_budget_gb)
        if working_bytes > available:
            raise MemoryError(
                f"LEAP reconstruction needs about {working_bytes / GIB:.2f} GiB of additional host RAM "
                f"for {num_z_expanded} padded slices and {detector_rows} detector rows, "
                f"with {available / GIB:.2f} GiB available. Reduce the slab size or padding, "
                "increase binning, or allocate more RAM."
            )
    # LEAP cropRows resets numZ/offsetZ for parallel/fan geometries. Preserve
    # the requested physical slab after cropping detector support.
    slab_offset = chunk_model.get_offsetZ()
    proj_chunk = chunk_model.cropProjections(row_range, None, projections)
    chunk_model.set_numZ(num_z_expanded)
    chunk_model.set_offsetZ(slab_offset)

    update(0.05, "Initializing with LEAP FBP" if refine else "Running LEAP FBP")
    recon_chunk = chunk_model.allocate_volume()
    if poses is None:
        recon_chunk = chunk_model.FBP(proj_chunk, recon_chunk)
    else:
        from .rigid_geometry import rigid_fbp
        recon_chunk = rigid_fbp(chunk_model,proj_chunk,recon_chunk,poses)
    check_canceled()
    fbp_recon = recon_chunk.copy() if keep_fbp else None
    fbp_preview = None
    if fbp_preview_slice is not None:
        fbp_preview_slice = int(fbp_preview_slice)
        if not slice_start <= fbp_preview_slice <= slice_end:
            raise IndexError("fbp_preview_slice must be inside the unpadded chunk")
        preview_local_index = fbp_preview_slice - expanded_start
        fbp_preview = np.asarray(
            recon_chunk[preview_local_index],
            dtype=np.float32,
        ).copy()

    if refine:
        update(0.15, f"Starting LEAP {method} ({num_iter} iterations)")

        if rwls_noise is not None:
            if method != "RWLS" or "W" in iterative_kwargs:
                raise ValueError("Reference weights require RWLS without explicit W")
            iterative_kwargs["W"] = _reference_weights(chunk_model, proj_chunk, rwls_noise)
            check_canceled()

        def solve():
            return run_leap_iterative_method(
                chunk_model,
                proj_chunk,
                recon_chunk,
                method=method,
                num_iter=num_iter,
                filters=filters,
                preconditioner=preconditioner,
                **iterative_kwargs,
            )

        if progress is not None or cancel_event is not None:
            # Let solvers finish when they may have in-place input changes or
            # subset geometry to restore after the loop.
            can_stop = method in ("RWLS", "SIRT") or (
                method == "ASDPOCS" and int(iterative_kwargs.get("num_subsets", 1)) <= 1
            )

            def iteration(step):
                if can_stop:
                    check_canceled()
                if progress is not None:
                    progress(0.15 + 0.85 * (step - 1) / num_iter,
                             f"LEAP {method} iteration {step}/{num_iter}")
                if can_stop:
                    check_canceled()

            with report_iterations(leap, chunk_model, method, num_iter, iteration):
                recon_chunk = solve()
        else:
            recon_chunk = solve()
        check_canceled()

    pad_end = recon_chunk.shape[0] - pad_after if pad_after > 0 else recon_chunk.shape[0]
    recon_core = recon_chunk[pad_before:pad_end]
    update(1.0, f"LEAP {method if refine else 'FBP'} complete")

    return ReconChunkResult(
        recon=recon_chunk,
        recon_core=recon_core,
        slice_start=slice_start,
        slice_end=slice_end,
        expanded_start=expanded_start,
        expanded_end=expanded_end,
        pad_before=pad_before,
        pad_after=pad_after,
        row_range=row_range,
        model=chunk_model,
        fbp_recon=fbp_recon,
        fbp_preview=fbp_preview,
        fbp_preview_slice=fbp_preview_slice,
    )


def crop_reconstruction_volume(recon, crop, *, binning=(1, 1)):
    """Apply a config-style ``(z, y, x)`` crop to a reconstruction volume."""
    return recon[crop3d_from_config(crop, binning=binning)]


def save_reconstruction_chunk(
    recon,
    *,
    output_dir,
    base_filename="recon",
    start_index=0,
    crop=None,
    binning=(1, 1),
    save_confirm=False,
):
    """Optionally crop and save a reconstruction chunk as numbered TIFF slices."""
    recon_to_save = crop_reconstruction_volume(recon, crop, binning=binning) if crop is not None else recon
    save_reconstructed_slices(
        recon_to_save,
        output_dir=output_dir,
        base_filename=base_filename,
        save_confirm=save_confirm,
        start_index=start_index,
    )
    return recon_to_save


_LEAP_VOLUME_MANIFEST_SCHEMA = 1
_PREPROCESSED_TOMOGRAPHY_CACHE_SCHEMA = 2


def _utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def _format_elapsed_time(seconds):
    """Format a non-negative duration for human-readable progress messages."""
    return str(timedelta(seconds=max(0, round(float(seconds)))))


def _manifest_value(value):
    """Convert common reconstruction settings to stable JSON values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _manifest_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_manifest_value(item) for item in value]
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return {
            "shape": list(contiguous.shape),
            "dtype": str(contiguous.dtype),
            "sha256": hashlib.sha256(contiguous.view(np.uint8)).hexdigest(),
        }
    return repr(value)


def tomography_input_signature(config):
    """Return a content identity for the TIFF inputs selected by *config*.

    The signature contains the effective loader options plus each selected file's
    absolute path, size, modification time, and streamed SHA-256 digest. This
    requires reading selected sources when validating a reusable cache.
    """
    data_dir = Path(config["data_dir"])
    stack_options = (
        ("projections", "projection_pattern", "skip_files", "max_files"),
        ("white_fields", "white_pattern", "white_skip_files", "white_max_files"),
        ("dark_fields", "dark_pattern", "dark_skip_files", "dark_max_files"),
    )
    default_patterns = {
        "projection_pattern": "StackTomo*.tif",
        "white_pattern": "WhiteField*.tif",
        "dark_pattern": "DarkField*.tif",
    }
    selected_files = {}
    for name, pattern_key, skip_key, max_key in stack_options:
        skip = int(config.get(skip_key, 1))
        if skip < 1:
            raise ValueError(f"{skip_key} must be >= 1")
        paths = sorted(data_dir.glob(config.get(pattern_key, default_patterns[pattern_key])))
        paths = paths[::skip]
        max_files = config.get(max_key)
        if max_files is not None:
            paths = paths[: int(max_files)]
        entries = []
        for path in paths:
            stat = path.stat()
            checksum = _file_sha256(path)
            after = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Source changed while hashing: {path}")
            entries.append(
                {
                    "path": str(path.resolve()),
                    "size": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                    "sha256": checksum,
                }
            )
        selected_files[name] = entries

    loader_options = {
        key: config.get(key)
        for key in (
            "data_dir",
            "projection_pattern",
            "white_pattern",
            "dark_pattern",
            "crop",
            "binning",
            "skip_files",
            "max_files",
            "white_skip_files",
            "white_max_files",
            "dark_skip_files",
            "dark_max_files",
            "dtype",
            "use_fast_binning",
            "angles_deg", "angle_key", "angle_scale", "angle_offset_deg", "angle_unwrap",
        )
        if key in config
    }
    return {"loader_options": _manifest_value(loader_options), "files": selected_files}


def _preprocessed_cache_paths(cache_path):
    cache_path = Path(cache_path)
    if cache_path.suffix != ".npy":
        raise ValueError("cache_path must end in '.npy'")
    return (
        cache_path,
        Path(f"{cache_path}.angles.npy"),
        Path(f"{cache_path}.json"),
    )


def _cache_configuration_hash(metadata, cache_dtype):
    configuration = {
        "metadata": _manifest_value(metadata or {}),
        "cache_dtype": str(np.dtype(cache_dtype)),
    }
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    return configuration, hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_preprocessed_tomography_cache(cache_path, *, metadata=None, cache_dtype=np.float32):
    """Load a validated, memory-mapped preprocessed projection cache.

    ``metadata`` must describe both the raw inputs and every setting that can
    affect preprocessing.  A missing cache returns ``None``.  A partial or
    incompatible cache raises instead of silently reconstructing with stale
    projections.
    """
    projections_path, angles_path, manifest_path = _preprocessed_cache_paths(cache_path)
    paths = (projections_path, angles_path, manifest_path)
    existing = [path.exists() for path in paths]
    if not any(existing):
        return None
    if not all(existing):
        raise RuntimeError(
            "Preprocessed tomography cache is incomplete; remove its partial files "
            "or choose a new cache path."
        )

    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != _PREPROCESSED_TOMOGRAPHY_CACHE_SCHEMA:
        raise ValueError("Unsupported preprocessed tomography cache schema; rebuild legacy caches to record payload checksums")
    configuration, expected_hash = _cache_configuration_hash(metadata, cache_dtype)
    if manifest.get("configuration_hash") != expected_hash:
        raise ValueError(
            "Preprocessed tomography cache does not match the selected inputs or "
            "preprocessing settings. Use a new cache path or overwrite the cache."
        )
    if _cache_configuration_hash(manifest.get("configuration", {}).get("metadata"), cache_dtype)[1] != expected_hash:
        raise ValueError("Preprocessed tomography cache configuration was modified")
    for key, path in (("projections_sha256", projections_path), ("angles_sha256", angles_path)):
        if manifest.get(key) != _file_sha256(path):
            raise ValueError("Preprocessed tomography cache payload checksum mismatch")

    projections = np.load(projections_path, mmap_mode="r")
    angles = np.load(angles_path, mmap_mode="r")
    expected_shape = tuple(manifest.get("projection_shape", ()))
    if tuple(projections.shape) != expected_shape or str(projections.dtype) != manifest.get("projection_dtype"):
        raise RuntimeError("Preprocessed tomography cache projection array failed validation")
    if str(projections.dtype) != str(np.dtype(cache_dtype)):
        raise RuntimeError("Preprocessed tomography cache dtype failed validation")
    if tuple(angles.shape) != tuple(manifest.get("angles_shape", ())):
        raise RuntimeError("Preprocessed tomography cache angle array failed validation")

    return TomographyData(
        projections=projections,
        angles=angles,
        tif_tags=manifest.get("tif_tags"),
        white_shift=tuple(manifest["white_shift"]) if manifest.get("white_shift") else None,
        metadata={"preprocessed_cache": str(projections_path), "configuration": configuration},
    )


def save_preprocessed_tomography_cache(
    data,
    cache_path,
    *,
    metadata=None,
    cache_dtype=np.float32,
    overwrite=False,
):
    """Atomically save final attenuation projections for fast reconstruction resume.

    The cache consists of a float32 ``.npy`` projection stack, a small angles
    array, and a JSON compatibility manifest.  The manifest is written last,
    so an interrupted save can never be mistaken for a completed cache.
    """
    projections_path, angles_path, manifest_path = _preprocessed_cache_paths(cache_path)
    paths = (projections_path, angles_path, manifest_path)
    if any(path.exists() for path in paths) and not overwrite:
        raise FileExistsError(
            "Preprocessed tomography cache already exists. Set overwrite=True to replace it."
        )
    # Invalidate an old manifest before replacing any data file. This ensures
    # that a preempted overwrite is always detected as incomplete on resume.
    projections_path.parent.mkdir(parents=True, exist_ok=True)
    configuration, configuration_hash = _cache_configuration_hash(metadata, cache_dtype)
    projections = np.ascontiguousarray(data.projections, dtype=cache_dtype)
    angles = np.ascontiguousarray(
        np.asarray(data.angles if data.angles is not None else [], dtype=np.float32)
    )
    if projections.ndim != 3 or min(projections.shape) < 1 or not np.isfinite(projections).all():
        raise ValueError("data.projections must be a finite nonempty (angle,row,column) stack")
    if angles.ndim != 1 or angles.size != projections.shape[0] or not np.isfinite(angles).all():
        raise ValueError("data.angles must contain one angle per projection")
    if overwrite:
        manifest_path.unlink(missing_ok=True)

    token = uuid4().hex
    temporary_paths = [
        projections_path.with_name(f".{projections_path.name}.{token}.partial.npy"),
        angles_path.with_name(f".{angles_path.name}.{token}.partial.npy"),
        manifest_path.with_name(f".{manifest_path.name}.{token}.partial"),
    ]
    try:
        np.save(temporary_paths[0], projections)
        np.save(temporary_paths[1], angles)
        manifest = {
            "schema_version": _PREPROCESSED_TOMOGRAPHY_CACHE_SCHEMA,
            "created_at": _utc_timestamp(),
            "configuration": configuration,
            "configuration_hash": configuration_hash,
            "projection_shape": list(projections.shape),
            "projection_dtype": str(projections.dtype),
            "angles_shape": list(angles.shape),
            "projections_sha256": _file_sha256(temporary_paths[0]),
            "angles_sha256": _file_sha256(temporary_paths[1]),
            "tif_tags": _manifest_value(data.tif_tags),
            "white_shift": _manifest_value(data.white_shift),
        }
        with temporary_paths[2].open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_paths[0], projections_path)
        os.replace(temporary_paths[1], angles_path)
        os.replace(temporary_paths[2], manifest_path)
    finally:
        for temporary_path in temporary_paths:
            if temporary_path.exists():
                temporary_path.unlink()
    return projections_path


def _leap_model_manifest(model):
    """Collect stable scalar LEAP geometry values when the API exposes them."""
    getters = (
        "get_geometry",
        "get_numAngles",
        "get_numRows",
        "get_numCols",
        "get_pixelHeight",
        "get_pixelWidth",
        "get_centerRow",
        "get_centerCol",
        "get_numX",
        "get_numY",
        "get_numZ",
        "get_voxelWidth",
        "get_voxelHeight",
        "get_offsetX",
        "get_offsetY",
        "get_offsetZ",
        "get_tiltAngle",
        "get_numTVneighbors",
        "get_angles",
        "get_sourcePositions",
        "get_moduleCenters",
        "get_rowVectors",
        "get_colVectors",
    )
    signature = {}
    for getter_name in getters:
        getter = getattr(model, getter_name, None)
        if getter is None:
            continue
        try:
            signature[getter_name[4:]] = _manifest_value(getter())
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            # LEAP geometry variants do not necessarily implement every getter.
            continue

    z_samples = np.asarray(model.z_samples())
    signature["z_samples"] = {
        "count": int(z_samples.size),
        "first": float(z_samples[0]) if z_samples.size else None,
        "last": float(z_samples[-1]) if z_samples.size else None,
    }
    return signature


def _leap_filter_manifest(filters, model):
    """Describe a LEAP filter sequence without serializing its bound model."""
    if filters is None:
        return None

    resolved = filters(model) if callable(filters) else filters
    if resolved is None:
        return None

    description = {
        "factory": (
            f"{getattr(filters, '__module__', '')}."
            f"{getattr(filters, '__qualname__', getattr(filters, '__name__', 'callable'))}"
            if callable(filters)
            else None
        ),
        "sequence_class": type(resolved).__name__,
        "beta": _manifest_value(getattr(resolved, "beta", None)),
        "filters": [],
    }
    parameter_names = (
        "delta",
        "p",
        "weight",
        "FWHM",
        "threshold",
        "windowSize",
        "spatialFWHM",
        "intensityFWHM",
        "scale",
        "r",
        "epsilon",
    )
    for regularizer in getattr(resolved, "filters", ()):
        parameters = {
            name: _manifest_value(getattr(regularizer, name))
            for name in parameter_names
            if hasattr(regularizer, name)
        }
        prior = getattr(regularizer, "f_0", None)
        if prior is not None:
            parameters["f_0"] = _manifest_value(np.asarray(prior))
        description["filters"].append(
            {"class": type(regularizer).__name__, "parameters": parameters}
        )
    return description


def _normalize_volume_slice(value, size, *, name):
    if isinstance(value, slice):
        selected = value
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        selected = slice(value[0], value[1])
    else:
        raise TypeError(f"{name} must be a slice or a (start, stop) pair")

    start, stop, step = selected.indices(int(size))
    if step != 1:
        raise ValueError(f"{name} must have a step of 1")
    if start >= stop:
        raise ValueError(f"{name} selects no values")
    return start, stop


def _atomic_json_write(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary_path.replace(path)


def _atomic_tiff_write(image, path):
    path = Path(path)
    temporary_path = path.with_name(f".{path.stem}.tmp{path.suffix}")
    if temporary_path.exists():
        temporary_path.unlink()
    tifffile.imwrite(temporary_path, np.asarray(image, dtype=np.float32))
    temporary_path.replace(path)


def _valid_tiff_slice(path, expected_shape):
    path = Path(path)
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            return (
                tuple(series.shape) == tuple(expected_shape)
                and np.dtype(series.dtype) == np.dtype(np.float32)
            )
    except (IndexError, OSError, TypeError, ValueError, tifffile.TiffFileError):
        return False


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _projection_sha256(projections):
    """Hash lazy CPU/GPU stacks without materializing the complete acquisition."""
    digest = hashlib.sha256()
    for index in range(projections.shape[0]):
        block = projections[index:index + 1]
        if hasattr(block, "detach"):
            block = block.detach().cpu().numpy()
        digest.update(np.ascontiguousarray(block).tobytes())
    return digest.hexdigest()


def _locked_volume(function):
    @wraps(function)
    def locked(*args, **kwargs):
        if kwargs.get("export_tiff", True) and kwargs.get("output_dir") is not None:
            from .workflow_runner import _run_lock
            with _run_lock(kwargs["output_dir"]):
                return function(*args, **kwargs)
        return function(*args, **kwargs)
    return locked


def _valid_diagnostic_png(path):
    path = Path(path)
    return path.is_file() and path.stat().st_size > 0


def _reconstruction_difference_metrics(fbp, iterative, crop_bounds):
    fbp = np.asarray(fbp, dtype=np.float32)
    iterative = np.asarray(iterative, dtype=np.float32)

    def summarize(first, second):
        difference = np.asarray(second - first, dtype=np.float64)
        finite = difference[np.isfinite(difference)]
        if not finite.size:
            return {"mae": None, "rmse": None, "p99_abs": None}
        absolute = np.abs(finite)
        return {
            "mae": float(np.mean(absolute)),
            "rmse": float(np.sqrt(np.mean(finite**2))),
            "p99_abs": float(np.percentile(absolute, 99.0)),
        }

    y_start, y_stop, x_start, x_stop = crop_bounds
    return {
        "full": summarize(fbp, iterative),
        "export_crop": summarize(
            fbp[y_start:y_stop, x_start:x_stop],
            iterative[y_start:y_stop, x_start:x_stop],
        ),
    }


def _format_reconstruction_details(
    *,
    record,
    metrics,
    iterative_method,
    num_iter,
    filter_manifest,
):
    def metric_text(value):
        return "n/a" if value is None else f"{value:.4g}"

    method = (
        "FBP only"
        if iterative_method is None or int(num_iter) <= 0
        else f"FBP -> {str(iterative_method).upper()} ({int(num_iter)} iterations)"
    )
    if filter_manifest is None:
        filter_text = "filters=none"
    else:
        filter_names = ", ".join(
            item["class"] for item in filter_manifest.get("filters", ())
        )
        filter_text = (
            f"filters={filter_names or filter_manifest.get('sequence_class', 'sequence')}, "
            f"beta={filter_manifest.get('beta')}"
        )
    full = metrics["full"]
    cropped = metrics["export_crop"]
    return (
        f"{method}; {filter_text}; core=[{record['core_start']}, "
        f"{record['core_stop']}), padding={record['pad_before']}/{record['pad_after']}\n"
        f"difference full: MAE={metric_text(full['mae'])}, "
        f"RMSE={metric_text(full['rmse'])}, P99={metric_text(full['p99_abs'])}; "
        f"crop: MAE={metric_text(cropped['mae'])}, "
        f"RMSE={metric_text(cropped['rmse'])}, "
        f"P99={metric_text(cropped['p99_abs'])}"
    )


def _mean_absolute_slice_difference(first, second):
    difference = np.asarray(second, dtype=np.float64) - np.asarray(
        first,
        dtype=np.float64,
    )
    finite = difference[np.isfinite(difference)]
    return None if not finite.size else float(np.mean(np.abs(finite)))


def _save_chunk_boundary_diagnostics(
    *,
    chunk_records,
    slice_start,
    slice_stop,
    load_slice,
    writer,
):
    """Save a screening metric for discontinuities at retained chunk boundaries."""
    boundaries = []
    for _left, right in pairwise(chunk_records):
        boundary = int(right["keep_start"])
        if boundary <= slice_start or boundary >= slice_stop:
            continue
        boundary_mae = _mean_absolute_slice_difference(
            load_slice(boundary - 1),
            load_slice(boundary),
        )
        neighboring_mae = []
        if boundary - 2 >= slice_start:
            neighboring_mae.append(
                _mean_absolute_slice_difference(
                    load_slice(boundary - 2),
                    load_slice(boundary - 1),
                )
            )
        if boundary + 1 < slice_stop:
            neighboring_mae.append(
                _mean_absolute_slice_difference(
                    load_slice(boundary),
                    load_slice(boundary + 1),
                )
            )
        neighboring_mae = [value for value in neighboring_mae if value is not None]
        baseline_mae = (
            None if not neighboring_mae else float(np.median(neighboring_mae))
        )
        ratio = None
        if (
            boundary_mae is not None
            and baseline_mae is not None
            and baseline_mae > np.finfo(np.float32).eps
        ):
            ratio = float(boundary_mae / baseline_mae)
        boundaries.append(
            {
                "slice_before": boundary - 1,
                "slice_after": boundary,
                "boundary_mae": boundary_mae,
                "neighbor_baseline_mae": baseline_mae,
                "boundary_to_neighbor_ratio": ratio,
                "screening_warning": ratio is not None and ratio > 2.0,
            }
        )

    payload = {
        "description": (
            "Mean absolute change across each chunk boundary relative to the "
            "median change of adjacent within-chunk slice pairs. Ratios above "
            "2 are screening warnings, not proof of a padding artifact."
        ),
        "boundaries": boundaries,
    }
    _atomic_json_write(payload, writer.directory / "chunk_boundary_continuity.json")

    finite_records = [
        record
        for record in boundaries
        if record["boundary_to_neighbor_ratio"] is not None
    ]
    if finite_records:
        figure = writer._new_figure(figsize=(11, 5.5))
        axis = figure.subplots()
        x_values = [record["slice_after"] for record in finite_records]
        ratios = [record["boundary_to_neighbor_ratio"] for record in finite_records]
        axis.plot(x_values, ratios, marker="o", color="tab:blue")
        axis.axhline(2.0, color="tab:red", linestyle="--", label="screening threshold")
        axis.set(
            xlabel="First global slice of next chunk",
            ylabel="Boundary / neighboring MAE",
            title="Chunk-boundary continuity screening",
        )
        axis.legend()
        writer._save(figure, "chunk_boundary_continuity.png")
    return payload


@_locked_volume
def reconstruct_leap_volume(
    model,
    projections,
    *,
    output_dir=None,
    base_filename="recon",
    z_range=None,
    xy_crop=None,
    chunk_size=50,
    pad_each=10,
    iterative_method=None,
    num_iter=0,
    filters=None,
    preconditioner="SQS",
    export_tiff=True,
    resume=True,
    overwrite=False,
    manifest_path=None,
    manifest_metadata=None,
    progress=True,
    diagnostics_dir=None,
    diagnostic_percentiles=(0.5, 99.5),
    **iterative_kwargs,
):
    """Reconstruct a complete LEAP volume in restartable padded chunks.

    TIFF export is enabled by default so the complete volume never needs to be
    resident in memory. A JSON manifest is updated atomically after every
    chunk. On a resumed run, validated completed chunks are skipped and a
    chunk interrupted during reconstruction or saving is repeated in full.

    Parameters
    ----------
    model : leapctype.tomographicModels
        Configured full-volume LEAP model.
    projections : numpy.ndarray or torch.Tensor
        Projection data accepted by LEAP.
    output_dir : path-like, optional
        TIFF destination. Required when ``export_tiff=True``.
    base_filename : str
        Prefix for numbered TIFFs and the default manifest filename.
    z_range : tuple[int, int] or slice, optional
        Half-open global reconstruction slice range. Defaults to every slice.
    xy_crop : tuple[slice, slice] or tuple[pair, pair], optional
        Half-open ``(y, x)`` crop applied after reconstruction. Defaults to the
        complete reconstructed plane.
    chunk_size, pad_each : int
        Retained z slices per chunk and extra reconstructed slices per side.
    iterative_method, num_iter, filters, preconditioner
        Passed to :func:`reconstruct_leap_chunk`. A callable filter factory is
        recommended because every chunk owns a cropped LEAP model.
    export_tiff : bool
        Save float32 TIFF slices when true (default). When false, return the
        complete cropped volume in ``LeapVolumeResult.volume``; resume is not
        available for an in-memory result.
    resume : bool
        Resume a compatible manifest and skip its validated completed chunks.
    overwrite : bool
        Start a new run even if a manifest or expected TIFFs already exists.
        Mutually exclusive with ``resume=True``.
    manifest_path : path-like, optional
        Override ``<output_dir>/<base_filename>_progress.json``.
    manifest_metadata : mapping, optional
        Additional stable provenance included in compatibility checks, such
        as input filenames or preprocessing settings.
    progress : bool
        Display a chunk-level tqdm progress bar.
    diagnostics_dir : path-like, optional
        When supplied, save one headless FBP/iterative/difference PNG for the
        middle retained slice of every chunk. Only that 2-D FBP slice is copied.
        Diagnostics are disabled by default. A resumed chunk is considered
        complete only when both its TIFF outputs and diagnostic PNG are valid.
    diagnostic_percentiles : tuple[float, float]
        Robust shared display percentiles for FBP and iterative panels.

    Returns
    -------
    LeapVolumeResult
        Run summary and, only for ``export_tiff=False``, the reconstructed
        volume.
    """
    if resume and overwrite:
        raise ValueError("resume=True and overwrite=True are mutually exclusive")

    projections_shape = tuple(int(value) for value in projections.shape)
    total_slices = int(np.asarray(model.z_samples()).size)
    if total_slices < 1:
        raise ValueError("The LEAP model has no reconstruction slices")

    chunk_size = int(chunk_size)
    pad_each = int(pad_each)
    num_iter = int(num_iter)
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if pad_each < 0:
        raise ValueError("pad_each must be >= 0")
    if num_iter < 0:
        raise ValueError("num_iter must be >= 0")

    if z_range is None:
        slice_start, slice_stop = 0, total_slices
    else:
        slice_start, slice_stop = _normalize_volume_slice(
            z_range, total_slices, name="z_range"
        )

    size_y = int(model.get_numY())
    size_x = int(model.get_numX())
    if xy_crop is None:
        y_start, y_stop = 0, size_y
        x_start, x_stop = 0, size_x
    else:
        if not isinstance(xy_crop, (tuple, list)) or len(xy_crop) != 2:
            raise TypeError("xy_crop must contain exactly (y, x) slices")
        y_start, y_stop = _normalize_volume_slice(
            xy_crop[0], size_y, name="xy_crop[0]"
        )
        x_start, x_stop = _normalize_volume_slice(
            xy_crop[1], size_x, name="xy_crop[1]"
        )

    diagnostics_path = None
    diagnostic_writer = None
    if diagnostics_dir is not None:
        diagnostics_path = Path(diagnostics_dir) / "reconstruction"
        diagnostic_writer = _TomographyDiagnosticWriter(
            diagnostics_path,
            projection_index=0,
            sinogram_row=0,
            percentiles=diagnostic_percentiles,
        )

    output_shape = (
        slice_stop - slice_start,
        y_stop - y_start,
        x_stop - x_start,
    )
    first_chunk_index = slice_start // chunk_size
    last_chunk_index = (slice_stop - 1) // chunk_size
    chunk_records = []
    for chunk_index in range(first_chunk_index, last_chunk_index + 1):
        core_start = chunk_index * chunk_size
        core_stop = min(total_slices, core_start + chunk_size)
        keep_start = max(slice_start, core_start)
        keep_stop = min(slice_stop, core_stop)
        preview_slice = (keep_start + keep_stop - 1) // 2
        chunk_records.append(
            {
                "index": chunk_index,
                "core_start": core_start,
                "core_stop": core_stop,
                "keep_start": keep_start,
                "keep_stop": keep_stop,
                "status": "pending",
                "elapsed_seconds": None,
                "error": None,
                "diagnostic_file": (
                    f"chunk_{chunk_index:04d}_z_{preview_slice:04d}.png"
                    if diagnostic_writer is not None
                    else None
                ),
                "diagnostic_metrics": None,
                "files": [
                    f"{base_filename}_{index:04d}.tif"
                    for index in range(keep_start, keep_stop)
                ],
            }
        )

    filter_manifest = _leap_filter_manifest(filters, model)
    configuration = {
        "base_filename": str(base_filename),
        "projection_shape": list(projections_shape),
        "projection_dtype": str(getattr(projections, "dtype", "unknown")),
        "projection_sha256": _projection_sha256(projections) if export_tiff else None,
        "model": _leap_model_manifest(model),
        "z_range": [slice_start, slice_stop],
        "xy_crop": {"y": [y_start, y_stop], "x": [x_start, x_stop]},
        "output_shape": list(output_shape),
        "index_origin": [slice_start, y_start, x_start],
        "voxel_spacing_mm": [
            float(model.get_voxelHeight()) if hasattr(model, "get_voxelHeight") else None,
            float(model.get_voxelWidth()) if hasattr(model, "get_voxelWidth") else None,
            float(model.get_voxelWidth()) if hasattr(model, "get_voxelWidth") else None,
        ],
        "output_dtype": "float32",
        "chunk_size": chunk_size,
        "pad_each": pad_each,
        "iterative_method": (
            None if iterative_method is None else str(iterative_method).upper()
        ),
        "num_iter": num_iter,
        "preconditioner": preconditioner,
        "filters": filter_manifest,
        "iterative_kwargs": _manifest_value(iterative_kwargs),
        "metadata": _manifest_value(manifest_metadata or {}),
    }
    configuration_json = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    configuration_hash = hashlib.sha256(configuration_json.encode("utf-8")).hexdigest()

    start_time = time.perf_counter()
    volume = None
    output_path = None
    progress_path = None
    manifest = None
    skipped_chunks = 0

    if export_tiff:
        if output_dir is None:
            raise ValueError("output_dir is required when export_tiff=True")
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        progress_path = (
            Path(manifest_path)
            if manifest_path is not None
            else output_path / f"{base_filename}_progress.json"
        )

        expected_paths = [
            output_path / filename
            for record in chunk_records
            for filename in record["files"]
        ]
        if progress_path.exists() and not overwrite:
            if not resume:
                raise FileExistsError(
                    f"Manifest already exists: {progress_path}. "
                    "Use resume=True or overwrite=True."
                )
            with progress_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
            if manifest.get("schema_version") != _LEAP_VOLUME_MANIFEST_SCHEMA:
                raise ValueError("Unsupported reconstruction manifest schema")
            if manifest.get("configuration_hash") != configuration_hash:
                raise ValueError(
                    "Existing reconstruction manifest does not match the current "
                    "geometry, crop, chunk, iterative, or filter settings"
                )
            stored_configuration = json.dumps(manifest.get("configuration"), sort_keys=True, separators=(",", ":"))
            if hashlib.sha256(stored_configuration.encode("utf-8")).hexdigest() != configuration_hash:
                raise ValueError("Existing reconstruction manifest configuration was modified")
            if len(manifest.get("chunks", ())) != len(chunk_records):
                raise ValueError("Existing reconstruction manifest has an invalid chunk plan")
            for expected, recorded in zip(chunk_records, manifest["chunks"]):
                if any(recorded.get(key) != expected[key] for key in ("index", "core_start", "core_stop", "keep_start", "keep_stop", "files")):
                    raise ValueError("Existing reconstruction manifest has an invalid chunk plan")
            chunk_records = manifest["chunks"]
        else:
            existing_outputs = [path for path in expected_paths if path.exists()]
            if existing_outputs and not overwrite:
                raise FileExistsError(
                    "Expected reconstruction TIFFs already exist without a compatible "
                    "manifest. Use overwrite=True or choose another output directory."
                )
            now = _utc_timestamp()
            manifest = {
                "schema_version": _LEAP_VOLUME_MANIFEST_SCHEMA,
                "status": "running",
                "configuration_hash": configuration_hash,
                "configuration": configuration,
                "created_at": now,
                "updated_at": now,
                "completed_at": None,
                "elapsed_seconds": 0.0,
                "chunks": chunk_records,
            }
            _atomic_json_write(manifest, progress_path)

        expected_slice_shape = (output_shape[1], output_shape[2])
        manifest["status"] = "running"
        manifest["completed_at"] = None
        for record in chunk_records:
            preview_slice = (record["keep_start"] + record["keep_stop"] - 1) // 2
            record["diagnostic_file"] = (
                f"chunk_{record['index']:04d}_z_{preview_slice:04d}.png"
                if diagnostic_writer is not None
                else None
            )
            record.setdefault("diagnostic_metrics", None)
            files_are_valid = all(
                _valid_tiff_slice(output_path / filename, expected_slice_shape)
                and record.get("file_sha256", {}).get(filename) == _file_sha256(output_path / filename)
                for filename in record["files"]
            )
            diagnostic_is_valid = (
                diagnostic_writer is None
                or _valid_diagnostic_png(
                    diagnostics_path / record["diagnostic_file"]
                )
            )
            if (
                record.get("status") == "complete"
                and files_are_valid
                and diagnostic_is_valid
            ):
                skipped_chunks += 1
            else:
                record["status"] = "pending"
                record["elapsed_seconds"] = None
                record["error"] = None
        manifest["updated_at"] = _utc_timestamp()
        _atomic_json_write(manifest, progress_path)
    else:
        volume = np.empty(output_shape, dtype=np.float32)

    pending_records = [
        record for record in chunk_records if record.get("status") != "complete"
    ]
    iterator = tqdm(
        pending_records,
        total=len(chunk_records),
        initial=skipped_chunks,
        desc="Reconstructing LEAP volume",
        unit="chunk",
        disable=not progress,
    )

    for record in iterator:
        chunk_started = time.perf_counter()
        if manifest is not None:
            record["status"] = "running"
            record["error"] = None
            manifest["updated_at"] = _utc_timestamp()
            _atomic_json_write(manifest, progress_path)

        try:
            preview_slice = (record["keep_start"] + record["keep_stop"] - 1) // 2
            chunk_result = reconstruct_leap_chunk(
                model,
                projections,
                slice_start=record["core_start"],
                chunk_size=chunk_size,
                pad_each=pad_each,
                iterative_method=iterative_method,
                num_iter=num_iter,
                filters=filters,
                preconditioner=preconditioner,
                keep_fbp=False,
                fbp_preview_slice=(
                    preview_slice if diagnostic_writer is not None else None
                ),
                **iterative_kwargs,
            )
            local_start = record["keep_start"] - chunk_result.slice_start
            local_stop = record["keep_stop"] - chunk_result.slice_start
            cropped_chunk = np.asarray(
                chunk_result.recon_core[
                    local_start:local_stop,
                    y_start:y_stop,
                    x_start:x_stop,
                ],
                dtype=np.float32,
            )

            expected_chunk_shape = (
                record["keep_stop"] - record["keep_start"],
                output_shape[1],
                output_shape[2],
            )
            if tuple(cropped_chunk.shape) != expected_chunk_shape:
                raise RuntimeError(
                    f"Chunk {record['index']} produced shape {cropped_chunk.shape}; "
                    f"expected {expected_chunk_shape}"
                )
            if not np.isfinite(cropped_chunk).all():
                raise ValueError(f"Chunk {record['index']} produced nonfinite attenuation coefficients")

            if diagnostic_writer is not None:
                if chunk_result.fbp_preview is None:
                    raise RuntimeError("Chunk reconstruction did not return its FBP preview")
                preview_core_index = preview_slice - chunk_result.slice_start
                iterative_preview = np.asarray(
                    chunk_result.recon_core[preview_core_index],
                    dtype=np.float32,
                )
                crop_bounds = (y_start, y_stop, x_start, x_stop)
                diagnostic_metrics = _reconstruction_difference_metrics(
                    chunk_result.fbp_preview,
                    iterative_preview,
                    crop_bounds,
                )
                record["pad_before"] = chunk_result.pad_before
                record["pad_after"] = chunk_result.pad_after
                record["expanded_start"] = chunk_result.expanded_start
                record["expanded_end"] = chunk_result.expanded_end
                record["diagnostic_metrics"] = diagnostic_metrics
                diagnostic_writer.comparison(
                    chunk_result.fbp_preview,
                    iterative_preview,
                    record["diagnostic_file"],
                    title=(
                        f"Chunk {record['index']}: middle core slice "
                        f"z={preview_slice}"
                    ),
                    details=_format_reconstruction_details(
                        record=record,
                        metrics=diagnostic_metrics,
                        iterative_method=iterative_method,
                        num_iter=num_iter,
                        filter_manifest=filter_manifest,
                    ),
                    before_label="FBP",
                    after_label="Iterative result",
                    difference_label="Iterative - FBP",
                    crop_bounds=crop_bounds,
                )

            if export_tiff:
                for local_index, filename in enumerate(record["files"]):
                    _atomic_tiff_write(cropped_chunk[local_index], output_path / filename)
                if not all(
                    _valid_tiff_slice(output_path / filename, expected_chunk_shape[1:])
                    for filename in record["files"]
                ):
                    raise OSError(f"TIFF validation failed for chunk {record['index']}")
                record["file_sha256"] = {filename: _file_sha256(output_path / filename) for filename in record["files"]}
            else:
                destination_start = record["keep_start"] - slice_start
                destination_stop = record["keep_stop"] - slice_start
                volume[destination_start:destination_stop] = cropped_chunk

            record["status"] = "complete"
            record["elapsed_seconds"] = time.perf_counter() - chunk_started
            record["error"] = None
            if manifest is not None:
                manifest["elapsed_seconds"] = float(
                    manifest.get("elapsed_seconds", 0.0)
                ) + record["elapsed_seconds"]
                manifest["updated_at"] = _utc_timestamp()
                _atomic_json_write(manifest, progress_path)

            completed_chunks_now = sum(
                item.get("status") == "complete" for item in chunk_records
            )
            remaining_chunks = len(chunk_records) - completed_chunks_now
            invocation_elapsed = time.perf_counter() - start_time
            reconstructed_this_invocation = completed_chunks_now - skipped_chunks
            average_chunk_seconds = (
                invocation_elapsed / reconstructed_this_invocation
                if reconstructed_this_invocation > 0
                else 0.0
            )
            remaining_seconds = average_chunk_seconds * remaining_chunks
            print(
                "Reconstruction progress: "
                f"{completed_chunks_now}/{len(chunk_records)} chunks complete "
                f"({remaining_chunks} remaining); z=[{record['keep_start']}, "
                f"{record['keep_stop']})",
                flush=True,
            )
            print(
                "Timing: "
                f"last chunk {_format_elapsed_time(record['elapsed_seconds'])}; "
                f"utilized {_format_elapsed_time(invocation_elapsed)}; "
                f"average/chunk {_format_elapsed_time(average_chunk_seconds)}; "
                f"estimated remaining {_format_elapsed_time(remaining_seconds)}",
                flush=True,
            )
            if remaining_chunks:
                estimated_finish = datetime.now(timezone.utc) + timedelta(
                    seconds=remaining_seconds
                )
                print(
                    f"Estimated finish (UTC): {estimated_finish.isoformat()}",
                    flush=True,
                )
        except BaseException as exc:
            record["status"] = "failed"
            record["elapsed_seconds"] = time.perf_counter() - chunk_started
            record["error"] = f"{type(exc).__name__}: {exc}"
            if manifest is not None:
                manifest["status"] = "interrupted"
                manifest["updated_at"] = _utc_timestamp()
                _atomic_json_write(manifest, progress_path)
            raise

    elapsed_seconds = time.perf_counter() - start_time
    completed_chunks = sum(
        record.get("status") == "complete" for record in chunk_records
    )
    complete = completed_chunks == len(chunk_records)
    if manifest is not None:
        manifest["status"] = "complete" if complete else "interrupted"
        manifest["updated_at"] = _utc_timestamp()
        manifest["completed_at"] = _utc_timestamp() if complete else None
        _atomic_json_write(manifest, progress_path)

    if complete and diagnostic_writer is not None:
        if export_tiff:
            def load_diagnostic_slice(index):
                return tifffile.imread(
                    output_path / f"{base_filename}_{int(index):04d}.tif"
                )
        else:
            def load_diagnostic_slice(index):
                return volume[int(index) - slice_start]

        boundary_diagnostics = _save_chunk_boundary_diagnostics(
            chunk_records=chunk_records,
            slice_start=slice_start,
            slice_stop=slice_stop,
            load_slice=load_diagnostic_slice,
            writer=diagnostic_writer,
        )
        if manifest is not None:
            manifest["boundary_diagnostics"] = boundary_diagnostics
            manifest["updated_at"] = _utc_timestamp()
            _atomic_json_write(manifest, progress_path)

    return LeapVolumeResult(
        output_dir=output_path,
        manifest_path=progress_path,
        output_shape=output_shape,
        slice_start=slice_start,
        slice_stop=slice_stop,
        total_chunks=len(chunk_records),
        completed_chunks=completed_chunks,
        skipped_chunks=skipped_chunks,
        elapsed_seconds=elapsed_seconds,
        complete=complete,
        volume=volume,
        diagnostics_dir=diagnostics_path,
    )


def bin_reconstruction_volume_3d(input_dir, output_dir, binning=(2, 2, 2), file_pattern="*.tif", base_filename="binned"):
    """
    Bin a stack of reconstructed TIFF images in 3D (z, y, x).

    Parameters
    ----------
    input_dir : str or Path
        Directory containing the original reconstruction TIFF images.
    output_dir : str or Path
        Directory where binned TIFF images will be written.
    binning : tuple[int, int, int]
        Binning factors as ``(z_bin, y_bin, x_bin)``.
    file_pattern : str
        Glob pattern used to select input TIFF files.
    base_filename : str
        Base filename used when saving binned TIFF slices.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    file_list = sorted(input_dir.glob(file_pattern))
    total_files = len(file_list)
    z_bin, y_bin, x_bin = binning

    if total_files == 0:
        print(f"No files found in {input_dir} matching pattern '{file_pattern}'.")
        return

    sample_image = imageio.imread(file_list[0])
    height, width = sample_image.shape
    dtype = sample_image.dtype

    cropped_height = height - (height % y_bin)
    cropped_width = width - (width % x_bin)
    total_images = total_files
    total_voxels = total_images * cropped_height * cropped_width

    new_z = total_images // z_bin
    new_y = cropped_height // y_bin
    new_x = cropped_width // x_bin
    new_voxels = new_z * new_y * new_x

    total_input_size_gb = (total_voxels * sample_image.itemsize) / (1024**3)
    total_output_size_gb = (new_voxels * sample_image.itemsize) / (1024**3)

    print(f"\nInput directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Original volume shape: ({total_images}, {height}, {width})")
    print(f"Effective cropped shape: ({total_images}, {cropped_height}, {cropped_width})")
    print(f"Binning factors (z, y, x): {binning}")
    print(f"New volume shape after binning: ({new_z}, {new_y}, {new_x})")
    print(f"Estimated total input size: {total_input_size_gb:.2f} GB")
    print(f"Estimated total output size: {total_output_size_gb:.2f} GB\n")

    confirm = input("Proceed with binning and saving? (y/n): ")
    if confirm.lower() != "y":
        print("Operation cancelled.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = z_bin
    n_chunks = total_files // chunk_size
    output_index = 0

    for chunk_idx in tqdm(range(n_chunks), desc="Binning 3D volume"):
        chunk_files = file_list[chunk_idx * chunk_size:(chunk_idx + 1) * chunk_size]
        stack = np.stack([imageio.imread(f) for f in chunk_files], axis=0)
        stack = stack[:, :cropped_height, :cropped_width]
        binned_stack = stack.mean(axis=0).reshape((new_y, y_bin, new_x, x_bin)).mean(axis=(1, 3))

        output_file = output_dir / f"{base_filename}_{output_index:04d}.tif"
        imageio.imwrite(output_file, binned_stack.astype(dtype))
        output_index += 1

    print(f"\nBinning complete. {output_index} files saved to {output_dir}.")


__all__ = [
    "LeapGeometryInfo",
    "LeapVolumeResult",
    "ReconChunkResult",
    "TomographyData",
    "align_whitefield_from_points",
    "apply_leap_center_and_tilt",
    "bin_reconstruction_volume_3d",
    "combine_tomography_references",
    "compute_chunk_layout",
    "create_leap_model",
    "create_leap_model_from_data",
    "crop2d_from_config",
    "crop3d_from_config",
    "crop_reconstruction_volume",
    "estimate_leap_center_and_tilt",
    "filter_tomography_gammas",
    "filter_tomography_outliers",
    "linearize_projections",
    "load_preprocessed_tomography_cache",
    "load_reconstruction_config",
    "load_test_images",
    "load_tomography_inputs",
    "merge_config",
    "normalize_beam_roi",
    "normalize_white_dark",
    "odd_size_from_binning",
    "pixel_size_from_tiff_tags",
    "prepare_leap_geometry",
    "prepare_tomography_data",
    "preprocess_for_reconstruction",
    "print_angle_summary",
    "print_tiff_metadata_summary",
    "read_tiff_metadata",
    "reconstruct_leap_chunk",
    "reconstruct_leap_preview_slice",
    "reconstruct_leap_volume",
    "remove_tomography_stripes",
    "run_leap_iterative_method",
    "save_reconstructed_slices",
    "save_reconstruction_chunk",
    "save_reconstruction_config",
    "save_preprocessed_tomography_cache",
    "scale_points_yx",
    "scale_roi_yx",
    "slice_from_pair",
    "summarize_angles",
    "tomography_input_signature",
]
