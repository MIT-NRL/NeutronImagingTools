"""TIFF input/output helpers."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import tifffile
import tifffile as tiff
from tifffile.tifffile import TIFF
from tqdm import tqdm

from .utils import bin_2d_array, bin_2d_array_fast



def read_tiff_image(
    path, *, crop_region=None, binning=(1, 1), use_fast_binning=True,
    ncore=1, dtype=np.float32, max_decode_bytes=None, allow_rgb=False,
    minimum_shape=None,
):
    """Read one detector image, cropping before binning and casting last.

    Uncompressed TIFFs are mapped read-only in their native dtype. For TIFFs
    requiring decoding, ``max_decode_bytes`` bounds the uncompressed first
    series allocation (before cropping). ``dtype=None`` preserves the native
    dtype when no binning or RGB conversion is needed. ``minimum_shape``
    validates detector rows/columns before mapping or decoding.
    """
    if max_decode_bytes is not None and max_decode_bytes < 0:
        raise ValueError("max_decode_bytes must be >= 0")
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        shape, axes = tuple(series.shape), series.axes
        rgb = tif.pages[0].photometric == tifffile.PHOTOMETRIC.RGB
        # Validate metadata before mapping or allocating decoded image data.
        detector_shape, detector_axes = shape, axes
        while (len(detector_shape) > 2 and detector_shape[0] == 1
               and detector_axes[0] not in "YXS"):
            detector_shape, detector_axes = detector_shape[1:], detector_axes[1:]
        if rgb:
            valid = (allow_rgb and len(detector_shape) == 3
                     and "S" in detector_axes
                     and detector_shape[detector_axes.index("S")] >= 3)
        else:
            valid = len(detector_shape) == 2
        if not valid:
            raise ValueError(f"Expected a 2D TIFF image, got {shape} from {path}.")
        if minimum_shape is not None:
            required = tuple(minimum_shape)
            if len(required) != 2 or any(int(size) != size or size < 0 for size in required):
                raise ValueError("minimum_shape must contain two nonnegative integers")
            spatial_shape = tuple(
                size for size, axis in zip(detector_shape, detector_axes) if axis != "S"
            ) if rgb else detector_shape
            if any(actual < minimum for actual, minimum in zip(spatial_shape, required)):
                raise ValueError(
                    f"TIFF detector shape {spatial_shape} is smaller than required "
                    f"minimum_shape={required}: {path}"
                )
        try:
            image = tifffile.memmap(path, series=0, mode="r")
        except (ValueError, TypeError, OSError):
            decode_bytes = int(np.prod(shape, dtype=object)) * series.dtype.itemsize
            if max_decode_bytes is not None and decode_bytes > max_decode_bytes:
                raise MemoryError(
                    f"TIFF decode requires {decode_bytes} bytes, exceeding "
                    f"max_decode_bytes={max_decode_bytes}: {path}"
                )
            image = series.asarray(maxworkers=max(1, int(ncore or 1)))
    while image.ndim > len(detector_shape):
        image = image[0]
    if rgb:
        sample_axis = detector_axes.index("S")
        image = np.median(np.take(image, range(3), axis=sample_axis), axis=sample_axis)
    if crop_region is not None:
        image = image[crop_region]
    if image.ndim != 2:
        raise ValueError(f"Crop must preserve a 2D image, got {image.shape}.")
    if use_fast_binning:
        image = bin_2d_array_fast(image, binning, ncore=ncore)
    else:
        image = bin_2d_array(image, binning)
    return np.ascontiguousarray(image, dtype=dtype)


def get_tiff_tags(file):
    """Return TIFF tags from the first page of ``file`` as a name-to-value dict."""
    tif_tags = {}
    with tifffile.TiffFile(file) as tif:
        for tag in tif.pages[0].tags.values():
            name, value = tag.name, tag.value
            tif_tags[name] = value
    return tif_tags

def _extract_first_float(value):
    """
    Extract numeric value from a TIFF tag payload.

    Preference order:
      1) numeric found in the last ':' segment (matches old split(':')[-1] behavior)
      2) otherwise, last numeric token in the full string
    Returns NaN if no number is found.
    """
    import re

    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    pattern = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    s = str(value).strip()

    # Prefer trailing payload after last ":" when available.
    if ":" in s:
        tail = s.rsplit(":", 1)[-1]
        matches_tail = re.findall(pattern, tail)
        if matches_tail:
            return float(matches_tail[-1])

    matches = re.findall(pattern, s)
    return float(matches[-1]) if matches else np.nan

def _normalize_text(value):
    import re

    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()

def _infer_tag_key_map(first_tags, metadata_fields):
    """
    Infer which TIFF tag key corresponds to each metadata field.

    `metadata_fields` format:
    {
      "angle": ["angle", "rotation", "theta"],
      "reactor_power_thm": ["reactor", "thermal", "thm"]
    }
    """
    key_map = {field: None for field in metadata_fields}
    tag_items = list(first_tags.items())

    # Score every (field, tag) pair by keyword matches.
    # Then assign tags greedily so one tag is not reused for multiple fields.
    scores = []
    for field, keywords in metadata_fields.items():
        keywords_norm = [k for k in (_normalize_text(k) for k in keywords) if k]
        for tag_key, tag_val in tag_items:
            haystack = _normalize_text(f"{tag_key} {tag_val}")

            matched = 0
            bonus = 0
            for kw in keywords_norm:
                if kw in haystack:
                    matched += 1
                    # Reward exact token matches ("6" should match token 6, etc.)
                    if f" {kw} " in f" {haystack} ":
                        bonus += 1

            if matched > 0:
                # Sort priority: most matched keywords, then exact-token bonus
                scores.append((field, tag_key, matched, bonus))

    # Highest score first
    scores.sort(key=lambda x: (x[2], x[3]), reverse=True)

    used_tags = set()
    for field, tag_key, matched, _bonus in scores:
        if key_map[field] is not None:
            continue
        if tag_key in used_tags:
            continue
        key_map[field] = tag_key
        used_tags.add(tag_key)

    return key_map

def import_tiff_stack(
    data_dir,
    file_pattern="*.tif",
    crop_region=None,
    binning=(1, 1),
    use_fast_binning=True,
    ncore=None,
    file_workers=1,
    skip_files=1,
    max_files=None,
    dtype=np.uint16,
    include_tags=True,
    metadata_fields=None,
    print_preview=False,
    require_confirm=False,
    show_progress=True,
):
    """
    Generic TIFF stack importer for projections/white fields/backgrounds.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing files.
    file_pattern : str
        Glob pattern (e.g. "StackTomo*.tif", "WhiteField*.tif").
    crop_region : slice/tuple, optional
        Region applied as image[crop_region]. If None, full image is used.
    binning : tuple[int, int]
        Binning factors passed to bin_2d_array.
    use_fast_binning : bool
        If True, use bin_2d_array_fast (Numba-accelerated with fallback).
        If False, use bin_2d_array.
    ncore : int or None
        Number of CPU threads used by bin_2d_array_fast when enabled.
    file_workers : int
        Number of threads for file-level parallel loading/binning.
        Use 1 for sequential behavior.
    skip_files : int
        Keep every Nth file.
    max_files : int or None
        Max number of selected files after skipping.
    dtype : numpy dtype
        Output dtype for image stack.
    include_tags : bool
        Collect all TIFF tags for each file.
    metadata_fields : dict or None
        Dict of metadata field -> list of keywords used to find matching tags.
        Matching is text-based and does not rely on fixed numeric tag IDs.
    print_preview : bool
        Print selected file path info, stack shape, and size before loading.
    require_confirm : bool
        If True, asks user to confirm before loading.
    show_progress : bool
        Display the TIFF-loading tqdm progress bar. Defaults to True.

    Returns
    -------
    stack : np.ndarray
        Loaded stack with shape (N, H, W).
    metadata : dict
        Includes: files, tif_tags (optional), tag_key_map (first-file preview),
        matched_tag_key_per_file, and one array per metadata field.
    """
    data_dir = Path(data_dir)
    if skip_files < 1:
        raise ValueError("skip_files must be >= 1")
    if file_workers < 1:
        raise ValueError("file_workers must be >= 1")

    files = sorted(data_dir.glob(file_pattern))[::skip_files]
    if max_files is not None:
        files = files[:max_files]

    if len(files) == 0:
        raise FileNotFoundError(
            f"No files found in '{data_dir}' matching pattern '{file_pattern}'"
        )

    sample_proc = read_tiff_image(
        files[0], crop_region=crop_region, binning=binning,
        use_fast_binning=use_fast_binning, ncore=ncore, dtype=None,
    )

    num_files = len(files)
    stack_shape = (num_files,) + sample_proc.shape
    stack = np.zeros(stack_shape, dtype=dtype)

    metadata = {"files": files, "tag_key_map": {}}
    if include_tags:
        metadata["tif_tags"] = []

    if metadata_fields is None:
        metadata_fields = {
            "angle": ["angle", "rotation", "theta"],
            "reactor_power_thm": ["reactor", "thermal", "thm"],
            "reactor_power_6": ["reactor", "power", "6"],
        }

    first_tags = get_tiff_tags(files[0]) if (include_tags or metadata_fields) else {}
    if metadata_fields:
        # Preview mapping from first file for visibility, but extraction below
        # re-matches tags on each file to avoid dependence on fixed tag IDs.
        metadata["tag_key_map"] = _infer_tag_key_map(first_tags, metadata_fields)
        metadata["matched_tag_key_per_file"] = []
        for field in metadata_fields:
            metadata[field] = np.full(num_files, np.nan, dtype=float)

    if print_preview:
        total_input_bytes = sum(f.stat().st_size for f in files)
        print(f"Pattern: {file_pattern}")
        print(f"Directory: {data_dir}")
        print(f"Files selected: {num_files}")
        print(f"First file: {files[0]}")
        print(f"Last file: {files[-1]}")
        print(f"Output stack shape: {stack_shape}, dtype={np.dtype(dtype)}")
        print(f"Estimated output stack size: {stack.nbytes / (1024**3):.3f} GB")
        print(f"Total input file size: {total_input_bytes / (1024**3):.3f} GB")
        if metadata_fields:
            print(f"Inferred tag key map: {metadata['tag_key_map']}")

    if require_confirm:
        proceed = input("Proceed with import? (y/n): ").strip().lower()
        if proceed != "y":
            print("Import cancelled.")
            return None, metadata

    def _process_one(index_file):
        i, file = index_file
        # Avoid oversubscription when using file-level threads.
        local_ncore = 1 if file_workers > 1 else ncore
        binned = read_tiff_image(
            file, crop_region=crop_region, binning=binning,
            use_fast_binning=use_fast_binning, ncore=local_ncore, dtype=None,
        )

        tags = None
        if include_tags or metadata_fields:
            tags = get_tiff_tags(file)
        return i, binned, tags

    file_iter = list(enumerate(files))
    if file_workers == 1:
        results_iter = map(_process_one, file_iter)
    else:
        executor = ThreadPoolExecutor(max_workers=file_workers)
        results_iter = executor.map(_process_one, file_iter)

    try:
        for i, binned, tags in tqdm(
            results_iter,
            total=num_files,
            disable=not show_progress,
        ):
            stack[i, :, :] = binned.astype(dtype, copy=False)

            if include_tags:
                metadata["tif_tags"].append(tags)

            if metadata_fields:
                file_key_map = _infer_tag_key_map(tags, metadata_fields)
                metadata["matched_tag_key_per_file"].append(file_key_map)

                for field, tag_key in file_key_map.items():
                    if tag_key is None:
                        continue
                    metadata[field][i] = _extract_first_float(tags.get(tag_key))
    finally:
        if file_workers != 1:
            executor.shutdown(wait=True)

    return stack, metadata


STRUCTURAL_TAGS = {
    "ImageWidth",
    "ImageLength",
    "BitsPerSample",
    "Compression",
    "PhotometricInterpretation",
    "SamplesPerPixel",
    "RowsPerStrip",
    "StripByteCounts",
    "StripOffsets",
    "PlanarConfiguration",
    "SampleFormat",
}


def save_tiff(
    image: np.ndarray,
    filename: str | Path,
    *,
    tif_tags: dict[str, Any] | None = None,
    create_dir: bool = True,
    overwrite: bool = True,
) -> Path:
    """
    Save a NumPy array as a TIFF file, optionally preserving EPICS areaDetector tags.

    Parameters
    ----------
    image : np.ndarray
        Image data (2D).
    filename : str or Path
        Output file path.
    tif_tags : dict[str, Any], optional
        TIFF tags as returned by `get_tiff_tags`.
    create_dir : bool
        Create parent directory if needed.
    overwrite : bool
        Allow overwriting an existing file.

    Returns
    -------
    Path
        Path to written TIFF.
    """
    filename = Path(filename)

    if filename.suffix.lower() not in {".tif", ".tiff"}:
        filename = filename.with_suffix(".tif")

    if create_dir:
        filename.parent.mkdir(parents=True, exist_ok=True)

    if filename.exists() and not overwrite:
        raise FileExistsError(filename)

    extratags = []

    if tif_tags:
        for name, value in tif_tags.items():
            if name in STRUCTURAL_TAGS:
                continue

            tag = TIFF.TAGS.get(name)

            if tag is None:
                # Unknown/private tag, name may be numeric
                try:
                    code = int(name)
                except ValueError:
                    continue
            
            elif isinstance(tag, int):
                # TIFF.TAGS maps some names directly to integer codes
                code = tag
            
            else:
                # Full TiffTag object
                code = tag.code

            # Infer TIFF dtype
            if isinstance(value, str):
                dtype = "s"
                count = 1
            elif isinstance(value, float):
                dtype = "d"
                count = 1
            elif isinstance(value, int):
                dtype = "i"
                count = 1
            elif isinstance(value, (tuple, list, np.ndarray)):
                count = len(value)
                if all(isinstance(v, int) for v in value):
                    dtype = "i"
                elif all(isinstance(v, float) for v in value):
                    dtype = "d"
                else:
                    continue
            else:
                continue

            extratags.append((code, dtype, count, value, False))

    tiff.imwrite(
        filename,
        image,
        dtype=image.dtype,
        extratags=extratags if extratags else None,
    )

    return filename

def save_reconstructed_slices(recon, output_dir, base_filename="recon", save_confirm=True, start_index=0):
    """
    Save the reconstructed slices as TIFF files using imageio with a continuous index.

    Parameters:
    recon (numpy.ndarray): The reconstructed volume.
    output_dir (str): Directory to save TIFF files.
    base_filename (str): Base name for each TIFF file.
    save_confirm (bool): Prompt before saving.
    start_index (int): Starting index for file naming (for continuous indexing).
    """
    total_size_gb = recon.nbytes / (1024 ** 3)
    print(f"Total size of the reconstructed volume: {total_size_gb:.2f} GB")

    os.makedirs(output_dir, exist_ok=True)
    example_output_file = os.path.join(output_dir, f'{base_filename}_{start_index:04d}.tif')
    print(f'Example of the full path to the first saved file: {example_output_file}')

    if save_confirm:
        confirm = input("Do you want to proceed with saving the reconstructed slices? (y/n): ")
        if confirm.lower() != 'y':
            print("Export canceled.")
            return

    for i in tqdm(range(recon.shape[0]), desc="Saving slices"):
        output_file = os.path.join(output_dir, f'{base_filename}_{start_index + i:04d}.tif')
        imageio.imwrite(output_file, recon[i].astype(np.float32))


__all__ = [
    'read_tiff_image',
    "get_tiff_tags",
    "import_tiff_stack",
    "save_reconstructed_slices",
    "save_tiff",
]
