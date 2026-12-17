"""Radiography import, grouping, and processing workflows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

from .alignment import shift_image
from .filtering import remove_gammas
from .io import _extract_first_float, _infer_tag_key_map, get_tiff_tags
from .merging import combine_images
from .normalization import minus_log, normalize_for_processing, normalize_auto_background, normalize_dose, normalize_roi
from .utils import bin_2d_array, bin_2d_array_fast


def _parse_uid_indexed_tiff_stem(stem):
    """
    Parse stems like ``ScanName_ab12cd34_0007``.

    Returns
    -------
    dict or None
        {
            "scan_name": str,
            "uid": str,
            "image_index": int,
        }
        Returns None when the stem does not match the expected pattern.
    """
    import re

    match = re.match(r"^(?P<scan_name>.+)_(?P<uid>[0-9a-fA-F]{8})_(?P<image_index>\d+)$", str(stem))
    if match is None:
        return None

    parsed = match.groupdict()
    parsed["uid"] = parsed["uid"].lower()
    parsed["image_index"] = int(parsed["image_index"])
    return parsed

def _natural_sort_key(value):
    """
    Return a natural-sort key so strings like 20 come before 120.
    """
    import re

    parts = re.split(r"(\d+)", str(value))
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)

def _build_grouped_tiff_key(
    file,
    data_dir,
    group_by="name_uid",
    include_parent_folder=False,
    parsed_name=None,
):
    if parsed_name is None:
        parsed_name = _parse_uid_indexed_tiff_stem(file.stem)

    if parsed_name is None:
        scan_name = file.stem
        uid = None
    else:
        scan_name = parsed_name["scan_name"]
        uid = parsed_name["uid"]

    if group_by == "name_uid":
        key = scan_name if uid is None else f"{scan_name}_{uid}"
    elif group_by == "name":
        key = scan_name
    elif group_by == "uid":
        key = uid if uid is not None else file.stem
    elif group_by == "stem":
        key = file.stem
    else:
        raise ValueError("group_by must be 'name_uid', 'name', 'uid', or 'stem'")

    if include_parent_folder:
        relative_parent = file.parent.relative_to(data_dir)
        if str(relative_parent) != ".":
            key = f"{relative_parent.as_posix()}/{key}"

    return key

def _matches_grouped_tiff_patterns(file, data_dir, parsed_name=None, patterns=None):
    import fnmatch

    if not patterns:
        return False

    if isinstance(patterns, str):
        patterns = [patterns]

    scan_name = file.stem if parsed_name is None else parsed_name["scan_name"]
    candidates = [
        str(scan_name),
        str(file.stem),
        file.name,
        file.relative_to(data_dir).as_posix(),
    ]
    candidates = [candidate.lower() for candidate in candidates]

    for pattern in patterns:
        pattern_lower = str(pattern).lower()
        for candidate in candidates:
            if fnmatch.fnmatch(candidate, pattern_lower):
                return True
    return False

def import_radiography_tiff_groups(
    data_dir,
    file_pattern="*.tif",
    recursive=False,
    crop_region=None,
    binning=(1, 1),
    use_fast_binning=True,
    ncore=None,
    file_workers=1,
    skip_files=1,
    max_files=None,
    dtype=None,
    include_tags=True,
    metadata_fields=None,
    group_by="name_uid",
    include_parent_folder=None,
    include_name_patterns=None,
    exclude_name_patterns=("WhiteField*", "DarkField*"),
    group_key_func=None,
    stack_images=True,
    print_preview=False,
    require_confirm=False,
):
    """
    Import radiography TIFF files into grouped exposure series.

    This is designed for datasets where each exposure filename follows a pattern
    such as ``SampleName_ab12cd34_0000.tif``. The 8-character UID lets repeated
    scans keep the same scan name without overwriting previous files.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing TIFF files.
    file_pattern : str, default "*.tif"
        Glob pattern used to find files.
    recursive : bool, default False
        If True, search subdirectories with ``rglob``.
    crop_region : slice/tuple, optional
        Region applied as ``image[crop_region]``.
    binning : tuple[int, int], default (1, 1)
        Binning factors passed to ``bin_2d_array`` or ``bin_2d_array_fast``.
    use_fast_binning : bool, default True
        If True, use ``bin_2d_array_fast`` when available.
    ncore : int or None, optional
        CPU threads used by ``bin_2d_array_fast``.
    file_workers : int, default 1
        Number of file-level worker threads.
    skip_files : int, default 1
        Keep every Nth file after sorting.
    max_files : int or None, optional
        Maximum number of files to keep after skipping.
    dtype : numpy dtype or None, optional
        Output dtype for imported images. If None, preserve the processed dtype.
    include_tags : bool, default True
        Collect TIFF tags for every file.
    metadata_fields : dict or None, optional
        Dict mapping field name to text keywords used to infer the matching TIFF
        tag on each file. Matching does not depend on fixed numeric tag IDs.
    group_by : {"name_uid", "name", "uid", "stem"}, default "name_uid"
        Grouping rule for files after parsing the stem.
    include_parent_folder : bool or None, optional
        If True, prefix group keys with the relative parent directory.
        If None, defaults to ``recursive``.
    include_name_patterns : str or list[str] or None, optional
        Optional wildcard pattern or list of patterns used to keep only matching
        scan names, stems, filenames, or relative paths.
    exclude_name_patterns : str or list[str] or None, optional
        Wildcard patterns used to skip files before grouping. By default,
        ``WhiteField*`` and ``DarkField*`` are excluded.
    group_key_func : callable or None, optional
        Optional custom grouping function called as
        ``group_key_func(file=file, parsed_name=parsed_name, data_dir=data_dir)``.
    stack_images : bool, default True
        If True, convert each group's image list to an array with shape
        ``(N, H, W)``.
    print_preview : bool, default False
        Print file and grouping summary before import.
    require_confirm : bool, default False
        If True, asks the user to confirm before loading.

    Returns
    -------
    dict
        Dictionary keyed by group name. Each group contains:
        ``scan_name``, ``images``, ``files``, ``uids``, ``image_index``,
        ``tif_tags`` (optional), and one list/array per requested metadata field.
    """
    data_dir = Path(data_dir)
    if not isinstance(skip_files, (int, np.integer)) or skip_files < 1:
        raise ValueError("skip_files must be >= 1")
    if not isinstance(file_workers, (int, np.integer)) or file_workers < 1:
        raise ValueError("file_workers must be >= 1")
    if max_files is not None and (not isinstance(max_files, (int, np.integer)) or max_files < 1):
        raise ValueError("max_files must be a positive integer or None")

    if include_parent_folder is None:
        include_parent_folder = recursive

    finder = data_dir.rglob if recursive else data_dir.glob
    candidate_files = sorted(
        (file for file in finder(file_pattern) if file.is_file()),
        key=lambda file: _natural_sort_key(file.relative_to(data_dir).as_posix()),
    )[::skip_files]
    files = []
    skipped_files = []
    for file in candidate_files:
        parsed_name = _parse_uid_indexed_tiff_stem(file.stem)

        if include_name_patterns and not _matches_grouped_tiff_patterns(
            file,
            data_dir,
            parsed_name=parsed_name,
            patterns=include_name_patterns,
        ):
            skipped_files.append(file)
            continue

        if exclude_name_patterns and _matches_grouped_tiff_patterns(
            file,
            data_dir,
            parsed_name=parsed_name,
            patterns=exclude_name_patterns,
        ):
            skipped_files.append(file)
            continue

        files.append(file)

    if max_files is not None:
        files = files[:max_files]

    if len(files) == 0:
        raise FileNotFoundError(
            f"No files found in '{data_dir}' matching pattern '{file_pattern}'"
        )

    if metadata_fields is None:
        metadata_fields = {
            "exposure_time": ["acquire", "exposure", "time"],
            "reactor_power": ["reactor", "thermal", "power", "thm"],
        }

    group_preview = {}
    for file in files:
        parsed_name = _parse_uid_indexed_tiff_stem(file.stem)
        if group_key_func is not None:
            group_key = group_key_func(file=file, parsed_name=parsed_name, data_dir=data_dir)
        else:
            group_key = _build_grouped_tiff_key(
                file,
                data_dir,
                group_by=group_by,
                include_parent_folder=include_parent_folder,
                parsed_name=parsed_name,
            )

        if group_key not in group_preview:
            group_preview[group_key] = 0
        group_preview[group_key] += 1

    sample = imageio.imread(files[0])
    sample_proc = sample[crop_region] if crop_region is not None else sample
    if use_fast_binning:
        sample_proc = bin_2d_array_fast(sample_proc, binning, ncore=ncore)
    else:
        sample_proc = bin_2d_array(sample_proc, binning)

    if print_preview:
        total_input_bytes = sum(f.stat().st_size for f in files)
        print(f"Pattern: {file_pattern}")
        print(f"Directory: {data_dir}")
        print(f"Recursive: {recursive}")
        print(f"Files selected: {len(files)}")
        print(f"Files skipped by filters: {len(skipped_files)}")
        print(f"Groups inferred: {len(group_preview)}")
        print(f"First file: {files[0]}")
        print(f"Last file: {files[-1]}")
        print(f"Processed image shape: {sample_proc.shape}")
        print(f"Total input file size: {total_input_bytes / (1024**3):.3f} GB")
        if include_name_patterns:
            print(f"Include patterns: {include_name_patterns}")
        if exclude_name_patterns:
            print(f"Exclude patterns: {exclude_name_patterns}")
        for group_key, count in sorted(group_preview.items(), key=lambda item: _natural_sort_key(item[0])):
            print(f"  {group_key}: {count} file(s)")

    if require_confirm:
        proceed = input("Proceed with import? (y/n): ").strip().lower()
        if proceed != "y":
            print("Import cancelled.")
            return {}

    bin_fn = bin_2d_array_fast if use_fast_binning else bin_2d_array

    def _process_one(index_file):
        i, file = index_file
        parsed_name = _parse_uid_indexed_tiff_stem(file.stem)

        image = imageio.imread(file)
        image = image[crop_region] if crop_region is not None else image
        if use_fast_binning:
            local_ncore = 1 if file_workers > 1 else ncore
            image = bin_fn(image, binning, ncore=local_ncore)
        else:
            image = bin_fn(image, binning)

        if dtype is not None:
            image = image.astype(dtype, copy=False)

        tags = None
        file_key_map = None
        extracted_metadata = {}
        if include_tags or metadata_fields:
            tags = get_tiff_tags(file)

        if metadata_fields:
            file_key_map = _infer_tag_key_map(tags, metadata_fields)
            for field, tag_key in file_key_map.items():
                extracted_metadata[field] = np.nan if tag_key is None else _extract_first_float(tags.get(tag_key))

        if group_key_func is not None:
            group_key = group_key_func(file=file, parsed_name=parsed_name, data_dir=data_dir)
        else:
            group_key = _build_grouped_tiff_key(
                file,
                data_dir,
                group_by=group_by,
                include_parent_folder=include_parent_folder,
                parsed_name=parsed_name,
            )

        return {
            "position": i,
            "group_key": group_key,
            "file": file,
            "parsed_name": parsed_name,
            "image": image,
            "tags": tags,
            "file_key_map": file_key_map,
            "extracted_metadata": extracted_metadata,
        }

    grouped_data = {}
    file_iter = list(enumerate(files))
    if file_workers == 1:
        results_iter = map(_process_one, file_iter)
    else:
        executor = ThreadPoolExecutor(max_workers=file_workers)
        results_iter = executor.map(_process_one, file_iter)

    try:
        for result in tqdm(results_iter, total=len(files)):
            file = result["file"]
            parsed_name = result["parsed_name"]
            group_key = result["group_key"]

            if group_key not in grouped_data:
                grouped_data[group_key] = {
                    "group_key": group_key,
                    "scan_name": file.stem if parsed_name is None else parsed_name["scan_name"],
                    "images": [],
                    "files": [],
                    "import_position": [],
                    "uids": [],
                    "image_index": [],
                    "relative_parent": file.parent.relative_to(data_dir).as_posix(),
                }
                if include_tags:
                    grouped_data[group_key]["tif_tags"] = []
                if metadata_fields:
                    grouped_data[group_key]["matched_tag_key_per_file"] = []
                    for field in metadata_fields:
                        grouped_data[group_key][field] = []

            entry = grouped_data[group_key]
            entry["images"].append(result["image"])
            entry["files"].append(file)
            entry["import_position"].append(result["position"])
            entry["uids"].append(None if parsed_name is None else parsed_name["uid"])
            entry["image_index"].append(None if parsed_name is None else parsed_name["image_index"])

            if include_tags:
                entry["tif_tags"].append(result["tags"])
            if metadata_fields:
                entry["matched_tag_key_per_file"].append(result["file_key_map"])
                for field in metadata_fields:
                    entry[field].append(result["extracted_metadata"].get(field, np.nan))
    finally:
        if file_workers != 1:
            executor.shutdown(wait=True)

    for group_key, entry in grouped_data.items():
        sort_order = sorted(
            range(len(entry["files"])),
            key=lambda idx: entry["import_position"][idx],
        )

        entry["images"] = [entry["images"][idx] for idx in sort_order]
        entry["files"] = [entry["files"][idx] for idx in sort_order]
        entry["import_position"] = [entry["import_position"][idx] for idx in sort_order]
        entry["uids"] = [entry["uids"][idx] for idx in sort_order]
        entry["image_index"] = [entry["image_index"][idx] for idx in sort_order]
        entry["unique_uids"] = sorted({uid for uid in entry["uids"] if uid is not None})
        entry["n_images"] = len(entry["files"])

        if include_tags:
            entry["tif_tags"] = [entry["tif_tags"][idx] for idx in sort_order]

        if metadata_fields:
            entry["matched_tag_key_per_file"] = [
                entry["matched_tag_key_per_file"][idx] for idx in sort_order
            ]
            for field in metadata_fields:
                entry[field] = np.asarray([entry[field][idx] for idx in sort_order], dtype=float)

        if stack_images:
            entry["images"] = np.stack(entry["images"], axis=0)

    return grouped_data

def _extract_group_images(image_data, label="image_data"):
    """
    Normalize supported image inputs into a 2D image or 3D stack.
    """
    if isinstance(image_data, dict):
        if "images" in image_data:
            image_data = image_data["images"]
        elif "Image" in image_data:
            image_data = image_data["Image"]
        else:
            raise ValueError(f"{label} dict must contain 'images' or 'Image'")

    if isinstance(image_data, list):
        if len(image_data) == 0:
            raise ValueError(f"{label} image list is empty")
        image_data = np.stack(image_data, axis=0)

    image_array = np.asarray(image_data)
    if image_array.ndim not in (2, 3) or any(length == 0 for length in image_array.shape):
        raise ValueError(f"{label} must be a 2D image, 3D stack, or group dict")
    return image_array

def _combine_radiography_stack(
    image_data,
    combine="mad_adaptive",
    combine_kwargs=None,
):
    """
    Combine a 3D image stack into a single 2D image.
    """
    image_array = _extract_group_images(image_data)
    if image_array.ndim == 2:
        return image_array

    combine_kwargs = {} if combine_kwargs is None else dict(combine_kwargs)
    return combine_images(
        image_array,
        method=combine,
        axis=0,
        **combine_kwargs,
    )

def _apply_gamma_filter(image, size=5, ncore=None, gamma_kwargs=None):
    """
    Apply selective gamma/zinger filtering.
    """
    gamma_kwargs = {} if gamma_kwargs is None else dict(gamma_kwargs)
    if "size" not in gamma_kwargs:
        gamma_kwargs["size"] = size
    if "ncore" not in gamma_kwargs:
        gamma_kwargs["ncore"] = ncore
    invalid = ~np.isfinite(image)
    filtered = remove_gammas(image, **gamma_kwargs)
    if np.any(invalid):
        filtered = np.asarray(filtered, dtype=np.float32)
        filtered[invalid] = np.nan
    return filtered

def _prepare_radiography_reference(
    reference,
    *,
    reference_name="reference",
    combine="mad_adaptive",
    combine_kwargs=None,
    gamma_filter=True,
    gamma_stage="after_combine",
    gamma_size=5,
    gamma_ncore=None,
    gamma_kwargs=None,
    shift=None,
):
    """
    Prepare white or dark reference data from a single image, stack, or group dict.
    """
    if reference is None:
        return None

    if gamma_stage not in ("before_combine", "after_combine"):
        raise ValueError(f"{reference_name} gamma_stage must be 'before_combine' or 'after_combine'")

    reference_data = _extract_group_images(reference, label=reference_name)
    if gamma_filter and gamma_stage == "before_combine":
        reference_data = _apply_gamma_filter(
            reference_data,
            size=gamma_size,
            ncore=gamma_ncore,
            gamma_kwargs=gamma_kwargs,
        )

    reference_image = _combine_radiography_stack(
        reference_data,
        combine=combine,
        combine_kwargs=combine_kwargs,
    )

    if gamma_filter and gamma_stage == "after_combine":
        reference_image = _apply_gamma_filter(
            reference_image,
            size=gamma_size,
            ncore=gamma_ncore,
            gamma_kwargs=gamma_kwargs,
        )

    reference_image = np.asarray(reference_image, dtype=np.float32)
    if shift is not None:
        reference_image = shift_image(reference_image, shift=shift)

    return reference_image

def process_radiography_groups(
    grouped_data,
    *,
    combine="mad_adaptive",
    combine_kwargs=None,
    gamma_filter=True,
    gamma_stage="after_combine",
    gamma_size=5,
    gamma_ncore=None,
    gamma_kwargs=None,
    white=None,
    dark=None,
    white_combine=None,
    dark_combine=None,
    white_combine_kwargs=None,
    dark_combine_kwargs=None,
    filter_white=None,
    filter_dark=None,
    white_gamma_stage="after_combine",
    dark_gamma_stage="after_combine",
    white_gamma_kwargs=None,
    dark_gamma_kwargs=None,
    white_shift=None,
    roi_norm_window=None,
    roi_norm_function=None,
    dose_norm_window=None,
    dose_norm_function=None,
    auto_background=False,
    auto_background_kwargs=None,
    return_combined=True,
    return_transmission=False,
    return_attenuation=False,
    minus_log_clip_min=1e-12,
    show_progress=True,
    print_progress=False,
):
    """
    Process grouped radiography exposures into combined, transmission, and/or attenuation images.

    Parameters
    ----------
    grouped_data : dict
        Output of ``import_radiography_tiff_groups`` or a similarly structured dict.
    combine : {"mad_adaptive", "mad", "median", "mean"} or callable, default "mad_adaptive"
        Temporal combination method used for each exposure stack. The robust
        methods reject transient artifacts without spatially averaging output
        pixels. ``mad_adaptive`` also protects temporally unstable edges.
    combine_kwargs : dict or None, optional
        Options forwarded to the sample-stack combination method.
    gamma_filter : bool, default True
        If True, selectively replace sample outliers. The default automatic
        threshold is eight robust noise standard deviations.
    gamma_stage : {"before_combine", "after_combine"}, default "after_combine"
        Whether gamma filtering is applied to each exposure before combining or
        to the combined image afterward.
    gamma_size : int, default 5
        Median window size used by gamma removal.
    gamma_ncore : int or None, optional
        Number of cores forwarded to gamma filtering when supported.
    gamma_kwargs : dict or None, optional
        Additional keyword arguments forwarded to ``remove_gammas`` for the sample images.
    white, dark : np.ndarray, list, or dict, optional
        White and dark references as a single 2D image, 3D stack, or importer group dict.
        If both are omitted, normalization is skipped. With a white reference
        and no dark reference, transmission is sample / white and processing
        metadata records that dark correction was omitted.
    white_combine, dark_combine : str or callable or None, default None
        Combination methods for white and dark stacks. ``None`` inherits
        ``combine``, ensuring sample, white, and dark use matched processing.
    white_combine_kwargs, dark_combine_kwargs : dict or None, optional
        Reference-specific combination options. ``None`` inherits
        ``combine_kwargs``.
    filter_white, filter_dark : bool or None, default None
        Filter white/dark references after merging. ``None`` inherits
        ``gamma_filter`` so the full raw-field pipeline remains matched.
    white_gamma_stage, dark_gamma_stage : {"before_combine", "after_combine"}
        Gamma-filter stage for white and dark references.
    white_gamma_kwargs, dark_gamma_kwargs : dict or None, optional
        Additional keyword arguments forwarded to ``remove_gammas`` for the
        white and dark references.
    white_shift : tuple[float, float] or None, optional
        Optional ``(dy, dx)`` shift applied to the white image before normalization.
    roi_norm_window : dict or None, optional
        If provided, apply ``normalize_roi`` to the transmission image.
    roi_norm_function : callable or None, optional
        Function passed to ``normalize_roi``.
    dose_norm_window : dict or None, optional
        If provided, match ROI statistics of dark-subtracted sample and white
        counts before white normalization. The ROI must contain open beam.
    dose_norm_function : callable or None, optional
        Function passed to ``normalize_dose``.
    auto_background : bool, default False
        If True, apply ``normalize_auto_background`` after other transmission normalization steps.
    auto_background_kwargs : dict or None, optional
        Keyword arguments forwarded to ``normalize_auto_background``.
    return_combined : bool, default True
        Include the combined image for each group.
    return_transmission : bool, default False
        Include the transmission image for each group.
    return_attenuation : bool, default False
        Include the attenuation image for each group.
    minus_log_clip_min : float or None, default 1e-12
        Lower clip value applied before ``-log`` to avoid invalid values.
    show_progress : bool, default True
        Show a ``tqdm`` progress bar while processing groups.
    print_progress : bool, default False
        Print one-line progress information for each group.

    Returns
    -------
    dict
        Per-group processed images and copied metadata, including
        ``processing.dark_correction_applied`` and the normalization formula.
    """
    if gamma_stage not in ("before_combine", "after_combine"):
        raise ValueError("gamma_stage must be 'before_combine' or 'after_combine'")
    if minus_log_clip_min is not None and (
        not np.isfinite(minus_log_clip_min) or minus_log_clip_min <= 0
    ):
        raise ValueError("minus_log_clip_min must be positive and finite, or None")

    if not isinstance(grouped_data, dict) or len(grouped_data) == 0:
        raise ValueError("grouped_data must be a non-empty dict from import_radiography_tiff_groups")

    need_transmission = (
        return_transmission
        or return_attenuation
        or roi_norm_window is not None
        or dose_norm_window is not None
        or auto_background
    )

    white_combine = combine if white_combine is None else white_combine
    dark_combine = combine if dark_combine is None else dark_combine
    filter_white = gamma_filter if filter_white is None else filter_white
    filter_dark = gamma_filter if filter_dark is None else filter_dark
    white_combine_kwargs = (
        combine_kwargs
        if white_combine_kwargs is None
        else white_combine_kwargs
    )
    dark_combine_kwargs = (
        combine_kwargs
        if dark_combine_kwargs is None
        else dark_combine_kwargs
    )

    white_image = _prepare_radiography_reference(
        white,
        reference_name="white",
        combine=white_combine,
        combine_kwargs=white_combine_kwargs,
        gamma_filter=filter_white,
        gamma_stage=white_gamma_stage,
        gamma_size=gamma_size,
        gamma_ncore=gamma_ncore,
        gamma_kwargs=white_gamma_kwargs if white_gamma_kwargs is not None else gamma_kwargs,
        shift=white_shift,
    )
    dark_image = _prepare_radiography_reference(
        dark,
        reference_name="dark",
        combine=dark_combine,
        combine_kwargs=dark_combine_kwargs,
        gamma_filter=filter_dark,
        gamma_stage=dark_gamma_stage,
        gamma_size=gamma_size,
        gamma_ncore=gamma_ncore,
        gamma_kwargs=dark_gamma_kwargs if dark_gamma_kwargs is not None else gamma_kwargs,
        shift=None,
    )

    if need_transmission and white_image is None:
        raise ValueError(
            "white must be provided when requesting transmission/attenuation output or additional normalization steps"
        )

    if white_image is not None and dark_image is not None and white_image.shape != dark_image.shape:
        raise ValueError(
            f"white and dark must have matching shapes: {white_image.shape} vs {dark_image.shape}"
        )

    auto_background_kwargs = {} if auto_background_kwargs is None else dict(auto_background_kwargs)
    processed = {}
    group_iter = grouped_data.items()
    if show_progress:
        group_iter = tqdm(
            group_iter,
            total=len(grouped_data),
            desc="Processing radiography",
        )

    for group_key, group in group_iter:
        image_stack = _extract_group_images(group, label=f"group '{group_key}'")
        n_input_images = image_stack.shape[0] if image_stack.ndim == 3 else 1

        if gamma_filter and gamma_stage == "before_combine":
            image_stack = _apply_gamma_filter(
                image_stack,
                size=gamma_size,
                ncore=gamma_ncore,
                gamma_kwargs=gamma_kwargs,
            )

        combined_image = _combine_radiography_stack(
            image_stack,
            combine=combine,
            combine_kwargs=combine_kwargs,
        )
        combined_image = np.asarray(combined_image, dtype=np.float32)

        if gamma_filter and gamma_stage == "after_combine":
            combined_image = np.asarray(
                _apply_gamma_filter(
                    combined_image,
                    size=gamma_size,
                    ncore=gamma_ncore,
                    gamma_kwargs=gamma_kwargs,
                ),
                dtype=np.float32,
            )

        entry = {
            "group_key": group_key,
            "scan_name": group.get("scan_name", group_key),
            "files": group.get("files"),
            "uids": group.get("uids"),
            "unique_uids": group.get("unique_uids"),
            "image_index": group.get("image_index"),
            "n_images": group.get("n_images", n_input_images),
            "processing": {
                "combine": combine if not callable(combine) else getattr(combine, "__name__", "callable"),
                "white_combine": white_combine if not callable(white_combine) else getattr(white_combine, "__name__", "callable"),
                "dark_combine": dark_combine if not callable(dark_combine) else getattr(dark_combine, "__name__", "callable"),
                "gamma_filter": gamma_filter,
                "gamma_stage": gamma_stage,
                "gamma_size": gamma_size,
                "filter_white": filter_white,
                "filter_dark": filter_dark,
                "normalized": bool(need_transmission),
                "dark_correction_applied": bool(need_transmission and dark_image is not None),
                "normalization_formula": (
                    "(sample - dark) / (white - dark)"
                    if dark_image is not None else "sample / white"
                ) if need_transmission else None,
                "dose_normalization": dose_norm_window is not None,
                "dose_norm_window": dose_norm_window,
                "dose_formula": "statistic(sample - dark) / statistic(white - dark)" if dose_norm_window is not None else None,
            },
        }

        if "tif_tags" in group:
            entry["tif_tags"] = group["tif_tags"]
        if "matched_tag_key_per_file" in group:
            entry["matched_tag_key_per_file"] = group["matched_tag_key_per_file"]

        for metadata_key, metadata_value in group.items():
            if metadata_key in entry:
                continue
            if metadata_key in {
                "images",
                "Image",
                "group_key",
                "scan_name",
                "files",
                "uids",
                "unique_uids",
                "image_index",
                "n_images",
                "tif_tags",
                "matched_tag_key_per_file",
                "processing",
            }:
                continue
            entry[metadata_key] = metadata_value

        if return_combined:
            entry["combined_image"] = combined_image

        if need_transmission:
            if white_image.shape != combined_image.shape:
                raise ValueError(
                    f"white image shape {white_image.shape} does not match combined group shape {combined_image.shape} for group '{group_key}'"
                )
            if dark_image is not None and dark_image.shape != combined_image.shape:
                raise ValueError(
                    f"dark image shape {dark_image.shape} does not match combined group shape {combined_image.shape} for group '{group_key}'"
                )

            if dose_norm_window is not None:
                corrected_sample = combined_image if dark_image is None else combined_image - dark_image
                corrected_white = white_image if dark_image is None else white_image - dark_image
                corrected_sample = normalize_dose(
                    corrected_sample,
                    corrected_white,
                    dose_norm_window,
                    function=dose_norm_function,
                )
                transmission = normalize_for_processing(corrected_sample, corrected_white)
            else:
                transmission = normalize_for_processing(combined_image, white_image, dark_image)

            if roi_norm_window is not None:
                transmission = normalize_roi(
                    transmission,
                    roi_window=roi_norm_window,
                    function=roi_norm_function,
                )

            if auto_background:
                transmission = normalize_auto_background(transmission, **auto_background_kwargs)

            transmission = np.asarray(transmission, dtype=np.float32)

            if return_transmission:
                entry["transmission"] = transmission

            if return_attenuation:
                attenuation_input = transmission
                if minus_log_clip_min is not None:
                    attenuation_input = np.where(
                        np.isfinite(attenuation_input),
                        np.clip(attenuation_input.astype(np.float64), minus_log_clip_min, None), np.nan,
                    )
                entry["attenuation"] = np.asarray(minus_log(attenuation_input), dtype=np.float32)

        processed[group_key] = entry

        if print_progress:
            print(
                f"{group_key}: n_images={group.get('n_images', '?')}, "
                f"combined_shape={combined_image.shape}, normalized={need_transmission}"
            )

    return processed


__all__ = ["import_radiography_tiff_groups", "process_radiography_groups"]
