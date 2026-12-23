"""Streaming TIFF -> lossless checkpoints -> LEAP reconstruction.

Stages are immutable. Resume verifies scientific settings and source fingerprints;
use another run directory to branch incompatible settings. TIFF sources are never
written. Arrays use (angle,row,column) and volumes use (z,y,x), zero-based centers.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import ExitStack, contextmanager
from functools import wraps
import inspect
import threading
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import platform
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
import uuid
from contextlib import nullcontext

import numpy as np
import tifffile

PROJECTION_CHUNK_ROWS = 256
PREPARED_ATTENUATION = "attenuation-prepared"
ATTENUATION_FLOOR = 1e-6

from .locking import lock_writer
from .normalization import NORMALIZATION_POLICY, _repair_missing, normalize, normalize_for_processing
from .preparation_memory import (
    MIB,
    NORMALIZATION_ROWS,
    REFERENCE_ROWS,
    REPAIR_POSITION_BYTES,
    check_preparation_memory,
    preparation_available_bytes,
    preparation_working_bytes,
)

from .workflow import (
    StageStore,
    canonical_json,
    load_recipe,
    plane_checkpoint_spec,
    save_recipe,
    slab_checkpoint_spec,
    volume_checkpoint_spec,
    validate_recipe,
    source_identity,
    outlier_options,
    preparation_settings,
    ANGLE_FIELDS,
    RAW_FILTER_SCOPE,
    TIFF_READER,
)


def _cancel(event):
    if event is not None and event.is_set():
        raise CancelledError("Processing canceled; completed stages remain reusable")


def _emit(progress, fraction, message):
    if progress is not None:
        progress(float(fraction), str(message))


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


_held_runs = threading.local()


@contextmanager
def _run_lock(run_dir):
    """Serialize checkpoint and status writes, including across local/Slurm workers."""
    path = Path(run_dir).expanduser().resolve()
    held = getattr(_held_runs, "paths", set())
    if path in held:
        yield
        return
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".workflow.lock").open("a+") as stream:
        try:
            lock_writer(stream)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another workflow is writing run directory {path}"
            ) from exc
        _held_runs.paths = held | {path}
        try:
            yield
        finally:
            _held_runs.paths = held


def _locked_run(function):
    signature = inspect.signature(function)

    @wraps(function)
    def locked(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        run_dir = Path(bound.arguments["run_dir"]).expanduser().resolve()
        bound.arguments["run_dir"] = run_dir
        with _run_lock(run_dir):
            return function(*bound.args, **bound.kwargs)

    return locked


_BUDGET = threading.local()


def _budgeted(function):
    """Respect caller caps and the actual allocation for local or Slurm workers."""
    signature = inspect.signature(function)

    @wraps(function)
    def bounded(*args, **kwargs):
        from .resources import resolve_local_resources, resource_context

        bound = signature.bind(*args, **kwargs)
        recipe = validate_recipe(bound.arguments["recipe"])
        previous = getattr(_BUDGET, "active", None)
        if previous is None:
            # Every decorated stage checks additional bytes immediately before
            # its allocations. Keep the process cap separate from headroom.
            effective = resolve_local_resources(recipe["execution"], process_cap=True)
        else:
            effective = dict(recipe["execution"])
            for key in ("cpus", "memory_gb"):
                effective[key] = min(effective[key], previous[key])
        recipe["execution"].update(effective)
        bound.arguments["recipe"] = recipe
        with resource_context(effective) if previous is None else nullcontext():
            _BUDGET.active = effective
            try:
                return function(*bound.args, **bound.kwargs)
            finally:
                _BUDGET.active = previous

    return bounded


def _active_cpus():
    active = getattr(_BUDGET, "active", None) or {}
    return int(active.get("cpus") or os.cpu_count() or 1)


def _frame_workers(per_worker_bytes, budget_gb, count, *, worker_cap=32):
    """Concurrent frame workers within the CPU budget and current memory headroom.

    Each worker holds one frame's working set. A quarter of the headroom stays
    free for checkpoint codec buffers, the GUI and file-cache pressure.
    """
    headroom = preparation_available_bytes(budget_gb) * 3 // 4
    by_memory = max(1, headroom // max(1, int(per_worker_bytes)))
    return int(max(1, min(_active_cpus(), by_memory, count, worker_cap)))


def _ordered_parallel(function, items, workers, cancel_event):
    """Yield ``function(item)`` in input order with a bounded number in flight.

    Frames are independent, so threads overlap TIFF reads, NumPy arithmetic,
    OpenCV/SciPy filters and Zstd/CRC compression, which release the GIL.
    Results are yielded in order, so diagnostics remain deterministic.
    """
    from concurrent.futures import ThreadPoolExecutor

    items = list(items)
    if workers <= 1 or len(items) <= 1:
        for item in items:
            _cancel(cancel_event)
            yield function(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        iterator = enumerate(items)

        def submit():
            position, item = next(iterator, (None, None))
            if position is not None:
                pending[position] = pool.submit(function, item)

        try:
            for _ in range(workers + 1):
                submit()
            index = 0
            while pending:
                _cancel(cancel_event)
                result = pending.pop(index).result()
                index += 1
                submit()
                yield result
        finally:
            for future in pending.values():
                future.cancel()


def _check_working_memory(estimated_bytes, budget_gb, operation):
    """Reject predictable oversized buffers before reading the acquisition."""
    available = preparation_available_bytes(budget_gb)
    if estimated_bytes > available:
        gib = 1024**3
        raise MemoryError(
            f"{operation} needs about {estimated_bytes / gib:.2f} GiB of additional "
            f"working RAM with {available / gib:.2f} GiB available under a {budget_gb} GiB "
            "process cap. Increase the allocation or use stronger binning/cropping."
        )


def tiff_metadata(path, angle_key=None):
    """Use known motor labels or an explicitly selected numeric TIFF field."""
    from .tiff_fields import is_selector, selected_field

    custom = is_selector(angle_key)
    if not custom and angle_key not in (None, "auto", *ANGLE_FIELDS):
        raise ValueError(f"Unsupported angle_key: {angle_key!r}")
    result = {"angle_fields": {}}
    with tifffile.TiffFile(path) as image:
        result["shape"] = list(image.pages[0].shape)
        tags = image.pages[0].tags
        strings = [str(t.value) for t in tags.values() if isinstance(t.value, str)]
        for names, key in [((name,), name) for name in ANGLE_FIELDS] + [
            ((r"DetectorPixelSize",), "pixel_size_um")
        ]:
            for name in names:
                found = None
                for value in strings:
                    match = re.search(
                        r"(?<!\w)"
                        + name
                        + r"[\"']?\s*[:=]\s*[\"']?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                        value,
                    )
                    if match:
                        found = float(match.group(1))
                        break
                if found is not None and np.isfinite(found):
                    if key in ANGLE_FIELDS:
                        result["angle_fields"][key] = found
                    else:
                        result[key] = found
                    break
        if custom:
            field = selected_field(image.pages[0], angle_key)
            if field is not None:
                result["angle_fields"][angle_key] = field.number
        # Preserve the original auto priority before considering readbacks or
        # additional rotation stages. Explicit selection never falls back.
        priority = (
            "SampleTheta1_VAL",
            "SampleTheta_VAL",
            "RotationAngle",
            "SampleTheta1_RVAL",
            "SampleTheta2_VAL",
            "SampleTheta2_RVAL",
            "SampleTheta_RVAL",
            "SampleTheta3_VAL",
            "SampleTheta3_RVAL",
        )
        selected = (
            next((key for key in priority if key in result["angle_fields"]), None)
            if angle_key in (None, "auto")
            else angle_key
        )
        if selected in result["angle_fields"]:
            result.update(
                angle_deg=result["angle_fields"][selected], angle_key=selected
            )
    return result


def discover_dataset(folder):
    folder = Path(folder).expanduser()
    sources = {"projections": [], "white": [], "dark": []}

    def sort_key(path):
        return [
            int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", str(path))
        ]

    files = sorted(
        (
            p
            for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
        ),
        key=sort_key,
    )
    for path in files:
        label = path.name.lower()
        role = (
            "white"
            if any(
                v in label
                for v in ("whitefield", "white_field", "openbeam", "flatfield")
            )
            else "dark"
            if any(v in label for v in ("darkfield", "dark_field"))
            else "projections"
        )
        sources[role].append(str(path.resolve()))
    first = sources["projections"][:1] or sources["white"][:1]
    metadata = tiff_metadata(first[0]) if first else {}
    return {
        "sources": sources,
        "shape": metadata.get("shape"),
        "pixel_size_mm": metadata.get("pixel_size_um", 0) / 1000 or None,
    }


def _fingerprints(files):
    # Compare a cheap snapshot before and after processing, independent of the
    # durable SHA-256 identities recorded in stage manifests.
    snapshots = []
    for value in files:
        path = Path(value).expanduser().resolve()
        info = path.stat()
        snapshots.append((path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return snapshots


def _selected(recipe):
    source = recipe["input"]["projection_files"]
    indices = list(range(0, len(source), recipe["loading"]["stride"]))
    maximum = recipe["loading"]["max_projections"]
    if maximum is not None:
        indices = indices[:maximum]
    if not indices:
        raise ValueError("Select projection TIFF files before processing")
    return [source[i] for i in indices], indices


def _geometry(recipe, shape):
    crop = recipe["loading"]["crop"] or [0, shape[0], 0, shape[1]]
    y0, y1, x0, x1 = crop
    if y1 > shape[0] or x1 > shape[1]:
        raise ValueError(f"Crop {crop} exceeds detector shape {shape}")
    by, bx = recipe["loading"]["binning"]
    height, width = (y1 - y0) // by, (x1 - x0) // bx
    if min(height, width) < 2:
        raise ValueError("Binning/crop leaves fewer than two detector pixels")
    return (y0, y0 + height * by, x0, x0 + width * bx), (height, width)


def _read(path, crop, bins, row_slice=None, *, col_slice=None, ncore=1):
    """Use NIT's shared native-dtype reader and accelerated binning."""
    from .io import read_tiff_image

    y0, y1, x0, x1 = crop
    by, bx = bins
    start, stop = (0, (y1 - y0) // by) if row_slice is None else row_slice
    left, right = (0, (x1 - x0) // bx) if col_slice is None else col_slice
    return read_tiff_image(
        path,
        crop_region=(slice(y0 + start * by, y0 + stop * by),
                     slice(x0 + left * bx, x0 + right * bx)),
        binning=tuple(bins),
        ncore=ncore,
        dtype=np.float32,
        max_decode_bytes=512 * 1024**2,
        minimum_shape=(y1, x1),
    )


def _angles(recipe, files, indices, *, cancel_event=None):
    supplied = recipe["input"].get("angles_deg")
    if supplied is not None:
        if len(supplied) == len(recipe["input"]["projection_files"]):
            values = np.asarray(supplied, dtype=np.float64)[indices]
        elif len(supplied) == len(files):
            values = np.asarray(supplied, dtype=np.float64)
        else:
            raise ValueError(
                "angles_deg must match original or selected projection count"
            )
        origin = "explicit recipe angles_deg"
    else:
        values = []
        selected_keys = []
        for path in files:
            _cancel(cancel_event)
            metadata = tiff_metadata(
                path, angle_key=recipe["input"].get("angle_key", "auto")
            )
            if "angle_deg" not in metadata:
                raise ValueError(
                    f"No recognized angle metadata in {path}; supply explicit angles_deg"
                )
            values.append(metadata["angle_deg"])
            selected_keys.append(metadata["angle_key"])
        values = np.asarray(values, dtype=np.float64)
        origin = "TIFF explicit SampleTheta1_VAL/SampleTheta_VAL/RotationAngle"
        if any(
            key in recipe["input"]
            for key in ("angle_key", "angle_scale", "angle_offset_deg")
        ):
            origin = "TIFF fields " + ",".join(dict.fromkeys(selected_keys))
    scale = recipe["input"].get("angle_scale", 1.0)
    offset = recipe["input"].get("angle_offset_deg", 0.0)
    if recipe["input"].get("angle_unwrap", False):
        values = np.rad2deg(np.unwrap(np.deg2rad(values)))
    values = values * scale + offset
    if not np.isfinite(values).all():
        raise ValueError("Transformed projection angles must be finite")
    if any(
        key in recipe["input"]
        for key in ("angle_key", "angle_scale", "angle_offset_deg", "angle_unwrap")
    ):
        origin += f"; angle_key={recipe['input'].get('angle_key', 'auto')}; scale={scale}; offset_deg={offset}"
        if recipe["input"].get("angle_unwrap", False):
            origin += "; unwrap=True"
    if values.size < 3 or np.unique(np.round(values, 6)).size < 3:
        raise ValueError(
            "Tomography requires at least three distinct projection angles"
        )
    if np.unique(np.round(values, 6)).size != values.size:
        raise ValueError(
            "Repeated projection angles must be averaged or selected before tomography"
        )
    differences = np.diff(values)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError(
            "Projection angles must be ordered monotonically; reorder files or unwrap angles_deg"
        )
    return values, origin


def _stage_settings(recorded):
    return {
        key: value
        for key, value in recorded.items()
        if key not in (
            "filter_diagnostics", "filter_calibration", "normalization_diagnostics",
            "white_alignment_result", "raw_filter_checkpoint", "flat_correction_checkpoint",
            "undosed_normalization_checkpoint",
        )
    }


def _stage_matches(name, recorded, metadata, run_dir):
    settings = _stage_settings(recorded)
    if name == "references" and "white_source_count" not in settings:
        # Old reference manifests hash white and dark files as a single list.
        # Recover their role boundary only from the original frozen settings.
        for filename in ("preparation-request.json", "prepared-recipe.json"):
            path = run_dir / filename
            if path.is_file():
                inputs = load_recipe(path)["input"]
                paths = [str(Path(item).expanduser().resolve())
                         for item in inputs["white_files"] + inputs["dark_files"]]
                if paths == [item["path"] for item in settings["sources"]]:
                    settings["white_source_count"] = len(inputs["white_files"])
                break
    return canonical_json(settings) == canonical_json(metadata)


def _preparation_reuse_sources(run_dir):
    """Only branch siblings from the same reserved preparation output tree."""
    run_dir = Path(run_dir)
    root = run_dir
    if run_dir.parent.name == "variants" and re.fullmatch(r"[0-9a-f]{16}", run_dir.name):
        parent = run_dir.parent.parent
        if any((parent / name).is_file() for name in ("prepared-recipe.json", "preparation-request.json")):
            root = parent
    return tuple(
        path for path in (root, *sorted((root / "variants").glob("[0-9a-f]" * 16)))
        if path != run_dir and not path.is_symlink() and (path / "checkpoints").is_dir()
        and not (path / "checkpoints").is_symlink()
    )


def _inherit_preparation_stage(store, name, metadata, parent, siblings):
    parent_identity = store._parent_identity(parent)
    for run_dir in siblings:
        if not (run_dir / "checkpoints" / name / "complete.json").is_file():
            continue
        try:
            # Checkpoints are immutable after publication. Serialize with a
            # sibling's writer/cleanup while obtaining hardlinks to its files.
            with _run_lock(run_dir):
                older = StageStore(run_dir / "checkpoints")
                original = older.stage_path(name)
                if original.is_symlink():
                    continue
                manifest = older.manifest(name)
                if manifest["parent"] != parent_identity or not _stage_matches(
                    name, manifest["metadata"], metadata, run_dir
                ):
                    continue
                older.open_stage(name, verify_data=True)
                expected = {"complete.json", "zarr.json", *manifest["arrays"]}

                def ignore_unrelated(directory, names):
                    if any((Path(directory) / child).is_symlink() for child in names):
                        raise ValueError("Linked files cannot be inherited from a checkpoint.")
                    return set(names) - expected if Path(directory) == original else ()

                with TemporaryDirectory(prefix=f".{name}.inherit-", dir=store.root) as temp:
                    staging = Path(temp) / name
                    shutil.copytree(original, staging, copy_function=os.link, ignore=ignore_unrelated)
                    staging.rename(store.stage_path(name))
        except (OSError, ValueError, RuntimeError, KeyError):
            continue  # A busy branch, corrupt stage, or unsupported hardlinks can be recomputed.
        return store.open_stage(name, expected_metadata=manifest["metadata"], parent=parent)
    return None


def _existing(store, name, metadata, parent, resume, *, siblings=()):
    if not store.stage_path(name).exists():
        if resume and getattr(store, "ram_source", None) is not None:
            cached = store.ram_source.transfer(store, name, metadata, parent)
            if cached is not None:
                return cached
        return _inherit_preparation_stage(store, name, metadata, parent, siblings) if resume and siblings else None
    if not resume:
        raise FileExistsError(
            f"Checkpoint {name} exists; enable resume or choose another run directory"
        )
    manifest = store.manifest(name)
    if parent is None and manifest["parent"] is not None:
        raise ValueError(f"Stage {name!r} parent identity mismatch")
    recorded = manifest["metadata"]
    # Measured outputs are recorded in the committed identity, but cannot be
    # recomputed on resume without reading and filtering the acquisition again.
    if not _stage_matches(name, recorded, metadata, store.root.parent):
        raise ValueError(f"Stage {name!r} settings/source identity mismatch")
    return store.open_stage(
        name, expected_metadata=recorded, parent=parent, verify_data=True
    )


def _undosed_normalization(store, flat_metadata, parent, siblings, locks):
    """Keep a matching sibling's undosed transmission available during reuse."""
    expected_parent = store.manifest(parent)["identity"]
    for run_dir in siblings:
        path = run_dir / "checkpoints" / "normalized"
        if path.is_symlink() or not (path / "complete.json").is_file():
            continue
        try:
            with ExitStack() as donor_lock:
                donor_lock.enter_context(_run_lock(run_dir))
                donor = StageStore(path.parent)
                manifest = donor.manifest("normalized")
                settings = _stage_settings(manifest["metadata"])
                if manifest["parent"] != expected_parent or settings.pop("dose_roi", None) is not None:
                    continue
                settings.pop("angles_deg", None)
                settings.pop("angle_source", None)
                if canonical_json(settings) != canonical_json(flat_metadata):
                    continue
                group = donor.open_stage("normalized", verify_data=True)
                locks.enter_context(donor_lock.pop_all())
                return group
        except (OSError, ValueError, RuntimeError, KeyError):
            continue  # A busy or incomplete donor can be recomputed.
    return None


def _writer(store, name, specs, metadata, parent, cancel):
    return store.create_stage(name, specs, metadata, parent=parent, cancel_event=cancel)


def _calibrate_filter(get_frame, count, shape, options, cancel_event):
    """Calibrate shared noise once from distributed frames and bounded full rows."""
    from .filtering import estimate_outlier_threshold

    if options["dif"] != "auto" or options["threshold_mode"] != "shared":
        return options["dif"], None
    indices = np.unique(np.linspace(0, count - 1, min(count, 8), dtype=int))
    height, width = shape
    rows_per_frame = max(1, 1_000_000 // len(indices) // width)
    row_step = max(1, (height + rows_per_frame - 1) // rows_per_frame)
    sampled = []
    for index in indices:
        _cancel(cancel_event)
        sampled.append(
            np.asarray(get_frame(int(index))[::row_step, :], np.float32).copy()
        )
    dif, info = estimate_outlier_threshold(
        np.stack(sampled),
        size=options["size"],
        sigma_multiplier=options["threshold"],
        return_diagnostics=True,
    )
    info.update(
        frame_indices=indices.tolist(), row_step=row_step, acquisition_frame_count=count
    )
    return dif, json.loads(canonical_json(info))


def _filter_frame(frame, options, dif, ncore):
    from .filtering import remove_outliers

    return remove_outliers(
        frame,
        size=options["size"],
        dif=dif,
        sigma_multiplier=options["threshold"],
        backend=options["backend"],
        symmetric=options["symmetric"],
        threshold_mode=options["threshold_mode"],
        ncore=ncore,
        preserve_dtype=False,
        return_diagnostics=True,
    )


def _filter_metadata(writer, diagnostics, calibration):
    writer.metadata["filter_diagnostics"] = json.loads(canonical_json(diagnostics))
    if calibration is not None:
        writer.metadata["filter_calibration"] = calibration
    writer.group.attrs["metadata"] = writer.metadata


def _merged_reference_tiles(paths, crop, bins, shape, method, reference_params, cancel_event, *, workers=None):
    """Merge references with the same global noise calibration in runs and previews."""
    from .merging import combine_images

    h, _ = shape
    merge_options = dict(reference_params)
    if (
        method == "mad_adaptive"
        and len(paths) > 1
        and merge_options.get("noise_factor") is None
    ):
        ratios = []
        stride = merge_options.get("noise_sample_stride", 8)
        for start in range(0, h, REFERENCE_ROWS):
            _cancel(cancel_event)
            stop = min(h, start + REFERENCE_ROWS)
            sampled = np.stack(
                [
                    _read(p, crop, bins, (start, stop))[
                        (-start) % stride :: stride, ::stride
                    ]
                    for p in paths
                ]
            )
            median = np.median(sampled, axis=0)
            mad = 1.4826 * np.median(np.abs(sampled - median), axis=0)
            ratio = mad / np.sqrt(np.maximum(np.abs(median), 1.0))
            ratios.extend(ratio[np.isfinite(ratio) & (ratio > 0)].tolist())
        merge_options["noise_factor"] = (
            float(np.median(ratios)) if ratios else 1.0
        )
    # Halo includes both local variance and adaptive edge dilation.
    halo = max(
        merge_options.get("local_window", 5) // 2,
        merge_options.get("edge_guard_size", 11) // 2 + 1,
    )
    def tile(start):
        _cancel(cancel_event)
        stop = min(h, start + REFERENCE_ROWS)
        lo, hi = max(0, start - halo), min(h, stop + halo)
        stack = np.stack([_read(p, crop, bins, (lo, hi)) for p in paths])
        result = combine_images(
            stack,
            method=method,
            **merge_options,
        )
        return start, stop, np.asarray(result[start - lo : stop - lo], np.float32)

    # Tiles are independent row bands; callers size ``workers`` from memory.
    workers = workers if workers is not None else 1
    yield from _ordered_parallel(tile, range(0, h, REFERENCE_ROWS), workers, cancel_event)


def _dose_correct(transmission, info, roi):
    if roi is not None:
        y0, y1, x0, x1 = roi
        dose = float(np.median(transmission[y0:y1, x0:x1]))
        if not np.isfinite(dose) or dose <= 0:
            raise ValueError("Dose normalization ROI has invalid transmission")
        transmission /= dose
        info["dose_roi_median"] = dose
        info["dose_multiplier"] = 1.0 / dose
    if not np.isfinite(transmission).all():
        raise ValueError("Nonfinite normalized projection")
    return transmission, info


def _normalized_frame(raw, white, dark, roi):
    """Apply production white/dark normalization and open-beam dose correction."""
    transmission, info = normalize_for_processing(raw, white, dark, return_diagnostics=True)
    return _dose_correct(transmission, info, roi)


def _reference_normalized_frame(raw, refs, roi, cancel_event, *, max_repair_positions=None):
    """Normalize one projection using bounded reference bands and exact repair."""
    height, width = raw.shape
    transmission = np.empty((height, width), np.float32)
    repair_size = NORMALIZATION_POLICY["repair_size"]
    radius = repair_size // 2
    repaired_positions = []
    invalid_reference_pixels = 0
    for start in range(0, height, NORMALIZATION_ROWS):
        _cancel(cancel_event)
        stop = min(height, start + NORMALIZATION_ROWS)
        lo, hi = max(0, start - radius), min(height, stop + radius)
        core = slice(start - lo, stop - lo)
        white = np.asarray(refs["white"][lo:hi])
        dark = np.asarray(refs["dark"][lo:hi])
        denominator = white[core] - dark[core]
        invalid_reference_pixels += int(np.count_nonzero(
            ~np.isfinite(denominator) | (denominator <= 0)
        ))
        band = normalize(raw[lo:hi], white, dark)
        positions = _repair_missing(
            band, repair_size, start=core.start, stop=core.stop, row_offset=lo
        )
        if max_repair_positions is not None and (
            len(repaired_positions) + len(positions) > max_repair_positions
        ):
            raise MemoryError(
                "The available memory for normalization repair coordinates is exhausted. "
                "Increase the allocation or use stronger binning/cropping."
            )
        repaired_positions.extend(positions.tolist())
        transmission[start:stop] = band[core]
    frame_info = {
        "frame": 0,
        "invalid_reference_pixels": invalid_reference_pixels,
        "repaired_nonfinite_pixels": len(repaired_positions),
        "repaired_positions": repaired_positions,
    }
    info = {
        "invalid_reference_pixels": invalid_reference_pixels,
        "repaired_nonfinite_pixels": len(repaired_positions),
        "repair_method": "local_median",
        "repair_size": repair_size,
        "frames": [frame_info],
    }
    return _dose_correct(transmission, info, roi)


def _check_reference_support(refs, height, raw_filter, cancel_event):
    for start in range(0, height, NORMALIZATION_ROWS):
        _cancel(cancel_event)
        rows = slice(start, min(height, start + NORMALIZATION_ROWS))
        denominator = np.asarray(refs["white"][rows]) - np.asarray(refs["dark"][rows])
        if (np.isfinite(denominator) & (denominator > 0)).any():
            return
    raise ValueError(
        f"{int(np.prod(refs['white'].shape))} flat-dark pixels remain invalid "
        + ("after matched pre-normalization filtering" if raw_filter
           else "(pre-normalization filtering is disabled)")
        + "; inspect reference fields and detector support before reconstruction"
    )


def register_white(projection, white, alignment, points, loaded_half, loaded_sigma, bins):
    """Apply the same registration to a preview and its saved reference."""
    if alignment["method"] == "defect_minimum" and not alignment.get("tilt"):
        aligned, delta = _aligned_white(projection, white, alignment, points, loaded_half, loaded_sigma)
        return aligned, delta, {}
    from .registration import register

    if alignment.get("tilt") and bins[0] != bins[1]:
        raise ValueError("Use equal X and Y binning to measure white-field tilt.")
    options = dict(alignment, half=max(loaded_half), smooth_sigma=max(loaded_sigma))
    if options["method"] == "defect_minimum":
        options["method"] = "minimum"
    aligned, result = register(white, projection, np.floor(points).astype(int).tolist(), options)
    return aligned, np.asarray(result["white_shift_yx_pixels"]), result


def _aligned_white(projection, white, alignment, points, loaded_half, loaded_sigma):
    from .alignment import FlatShiftMinSmoothedFromCoordinates, shift_image

    if not np.isfinite(projection).all() or not np.isfinite(white).all():
        raise ValueError("white_alignment requires finite projection and white images")
    dy_dx = np.asarray(FlatShiftMinSmoothedFromCoordinates(
        projection, white, points, half=loaded_half,
        smooth_sigma=loaded_sigma, subpixel=alignment["subpixel"],
        print_spot_locations=False, make_figure=False, show_figure=False,
    ), dtype=float)
    if not np.isfinite(dy_dx).all():
        raise ValueError("white_alignment measured a nonfinite shift")
    aligned = np.asarray(shift_image(white, tuple(dy_dx), mode=alignment["shift_mode"]), np.float32)
    return aligned, dy_dx


def _stripe_block_plan(chunk_rows, workers, row_workspace, row_storage, available):
    """Size worker scratch and the shared row block together."""
    row_bytes = row_workspace + row_storage
    headroom = max(row_bytes, available * 3 // 4)
    for workers in range(min(workers, chunk_rows, headroom // row_bytes), 0, -1):
        rows = min(chunk_rows, (headroom - workers * row_workspace) // row_storage)
        blocks = (chunk_rows + rows - 1) // rows
        if chunk_rows // blocks >= workers:
            return workers, rows


def _stripe_blocks(height, chunk_rows, rows):
    """Keep blocks inside a storage chunk and balance small tails."""
    for start in range(0, height, chunk_rows):
        length = min(chunk_rows, height - start)
        count = (length + rows - 1) // rows
        size, extra = divmod(length, count)
        for index in range(count):
            stop = start + size + (index < extra)
            yield start, stop
            start = stop


def _write_striped_rows(writer, group, settings, budget_gb, progress, cancel_event):
    from threadpoolctl import threadpool_limits

    from .advanced import _stack, _stripe_rows

    data = group["projections"]
    count, height, width = data.shape
    method = settings["ring_method"]
    gpu = method == "vo_gpu"
    native_bm3d = method in ("bm3d", "fourier_svd")
    one_row = preparation_working_bytes(
        "striped", (height, width), angle_count=count, stripe_method=method
    )
    if native_bm3d:
        from ._bm3d_worker import worker_overhead_bytes

        one_row += worker_overhead_bytes(4 * count * width)
    block_bytes_per_row = (16 if gpu else 4) * count * width
    available = check_preparation_memory(
        one_row + block_bytes_per_row, budget_gb, "ring correction of one detector row",
    )
    if gpu:
        from .gpu_stripe import cuda_backend

        cuda_backend()
    # Stripe methods need every angle of a row. Read chunk-aligned row blocks
    # so each compressed chunk is decoded and encoded once when RAM permits.
    chunk_rows = min(height, data.chunks[1])
    cpus = _active_cpus()
    workers, rows = _stripe_block_plan(
        chunk_rows, 1 if gpu or native_bm3d else cpus,
        one_row, block_bytes_per_row, available,
    )
    params = settings["ring_params"]
    interval = max(1, height // 100)
    # Many BLAS calls inside CPU Vo are small fits. Each row worker gets one
    # native thread so running several rows does not multiply the CPU budget.
    with threadpool_limits(limits=1) if method == "vo" or workers > 1 else nullcontext():
        for start, stop in _stripe_blocks(height, chunk_rows, rows):
            _cancel(cancel_event)
            block_workers = min(workers, stop - start)
            if gpu:
                execution = "CUDA GPU"
            elif native_bm3d:
                execution = f"BM3DORNL · {cpus} CPU budget"
            else:
                execution = f"{block_workers} workers"
            _emit(progress, 0.55 + 0.3 * start / height,
                  f"Ring correction rows {start + 1}–{stop}/{height} · {execution}")
            block = _stack(data[:, start:stop, :])

            def correct(row):
                _stripe_rows(block[:, row:row + 1, :], method, params, cancel_event=cancel_event)

            def report(done):
                completed = start + done
                if completed % interval == 0 or completed == stop:
                    _emit(progress, 0.55 + 0.3 * completed / height,
                          f"Ring correction {completed}/{height} detector rows · {execution}")

            if block_workers == 1:
                _stripe_rows(block, method, params, cancel_event=cancel_event, report=report)
            else:
                for done, _ in enumerate(_ordered_parallel(
                    correct, range(stop - start), block_workers, cancel_event
                ), start=1):
                    report(done)
            writer.write_block("projections", (slice(None), slice(start, stop), slice(None)), block)
            del block


@_locked_run
@_budgeted
def prepare_recipe(recipe, *, run_dir, through="preprocessed", resume=True, progress=None, cancel_event=None,
                   ram_store=None, ram_source=None):
    """Prepare bounded-memory transmission, optionally stopping at a committed checkpoint."""
    from .advanced import preprocess_projections
    from .checkpoint_retention import read_retention

    recipe = validate_recipe(recipe)
    if through not in ("merged", "references", "references_aligned", "raw_filtered", "flat_corrected", "normalized", "filtered", "striped", "transmission", "preprocessed"):
        raise ValueError(f"Unknown tomography preparation boundary: {through}")
    prep = recipe["preparation"]
    raw_options = outlier_options(prep["outliers"])
    if through == "raw_filtered" and not raw_options["enabled"]:
        raise ValueError("Enable raw outlier filtering before processing filtered projections")
    retention = read_retention(run_dir)
    if retention is not None:
        if through != "preprocessed":
            raise ValueError("Earlier preparation arrays were cleared. Choose a new output folder to process this step again.")
        if not resume:
            raise FileExistsError("This run has a retained final preparation. Enable resume or choose another run directory.")
        prepared = load_recipe(Path(run_dir) / "prepared-recipe.json")
        if canonical_json(preparation_settings(prepared)) != canonical_json(preparation_settings(recipe)):
            raise ValueError("Preparation settings changed. Prepare the new settings in another run directory.")
        store = StageStore(Path(run_dir) / "checkpoints")
        _cancel(cancel_event)
        prepared_group = store.open_stage("preprocessed", verify_data=True)
        _prepared_attenuation(store, recipe, prepared_group, resume, progress, cancel_event)
        summary = json.loads((Path(run_dir) / "dataset.json").read_text(encoding="utf-8"))
        summary.update(stages=store.list_stages(), intermediates_cleared=True,
                       completed_stage="preprocessed", through=through)
        _emit(progress, 1, "Retained final transmission checkpoint verified")
        return summary
    files, indices = _selected(recipe)
    white_files, dark_files = (
        recipe["input"]["white_files"],
        recipe["input"]["dark_files"],
    )
    if not white_files:
        raise ValueError("Tomography requires white fields for normalization.")
    if not dark_files:
        _emit(progress, 0, "White-only normalization · no dark correction")
    store = ram_store if ram_store is not None else StageStore(Path(run_dir) / "checkpoints")
    if ram_source is not None:
        store.ram_source = ram_source
        store.ram_callbacks = progress, cancel_event
    siblings = _preparation_reuse_sources(run_dir) if resume and ram_store is None else ()
    shape = tiff_metadata(files[0])["shape"]
    crop, (h, w) = _geometry(recipe, shape)
    bins = recipe["loading"]["binning"]
    budget_gb = recipe["execution"]["memory_gb"]

    def check_step(stage, operation, *, reads_tiff=False, **options):
        estimate = preparation_working_bytes(
            stage, (h, w), source_shape=shape if reads_tiff else None, **options
        )
        check_preparation_memory(estimate, budget_gb, operation)

    alignment = None if through == "merged" else prep.get("white_alignment")
    if through == "references_aligned" and alignment is None:
        raise ValueError("Enable white-field alignment before saving aligned references")
    references_only = through in ("merged", "references", "references_aligned", "raw_filtered")
    needs_projection_payloads = through not in ("merged", "references") or alignment is not None
    needs_angles = not references_only and through != "flat_corrected"
    angles, angle_origin = _angles(recipe, files, indices) if needs_angles else (None, None)
    if needs_angles and prep["dose_roi"] is not None:
        y0, y1, x0, x1 = prep["dose_roi"]
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
            raise ValueError("dose_roi uses loaded detector coordinates [y0,y1,x0,x1]")

    def summary(completed_stage):
        _cancel(cancel_event)
        result = {
            "run_dir": str(Path(run_dir).resolve()),
            "shape": [len(files), h, w],
            "angles_deg": [] if angles is None else angles.tolist(),
            "pixel_size_mm": recipe["geometry"]["pixel_size_mm"],
            "pixel_height_mm": recipe["geometry"].get("pixel_height_mm", recipe["geometry"]["pixel_size_mm"]),
            "stages": store.list_stages(),
            "source_identity_mode": "sha256",
            "completed_stage": completed_stage,
            "through": through,
        }
        if alignment is not None:
            manifest = store.manifest("references_aligned")
            result["white_alignment"] = {
                "config": alignment, **alignment_result,
                "checkpoint": str(store.stage_path("references_aligned")),
                "parent_identity": manifest["parent"], "identity": manifest["identity"],
            }
        return result

    def finish_step(completed_stage):
        result = summary(completed_stage)
        _emit(progress, 1, f"Checkpoint ready · {completed_stage}")
        return result

    _cancel(cancel_event)
    reference_files = white_files + dark_files
    input_files = (files if needs_projection_payloads else []) + reference_files
    fingerprints = _fingerprints(input_files)
    reference_fingerprints = fingerprints[-len(reference_files):]
    _emit(progress, 0, "Hashing raw source files for reproducibility")
    hashes = []
    progress_every = max(1, len(input_files) // 60)
    for index, file in enumerate(input_files, start=1):
        hashes.extend(source_identity([file], cancel_event=cancel_event)["files"])
        if index % progress_every == 0 or index == len(input_files):
            _emit(progress, 0.05 * index / len(input_files), f"Hashed source {index} of {len(input_files)}")
    source_meta = {
        "reader": TIFF_READER,
        "identity_mode": "sha256",
        "sources": hashes,
        "crop": list(crop),
        "binning": bins,
        "source_shape": shape,
    }
    ref_meta = {
        **source_meta,
        "sources": hashes[-len(reference_files):],
        "white_source_count": len(white_files),
        "reference_method": recipe["preparation"]["reference_method"],
        "axes": ["row", "column"],
    }
    if not dark_files:
        ref_meta["dark_correction_applied"] = False
        ref_meta["dark_reference"] = "zero offset (no dark files)"
    if prep["reference_params"]:
        ref_meta["reference_params"] = prep["reference_params"]
    reference_specs = {
        role: {"shape": (h, w), "dtype": "float32", "chunks": (min(REFERENCE_ROWS, h), w)}
        for role in ("white", "dark")
    }
    refs = _existing(store, "references", ref_meta, None, resume, siblings=siblings)
    if refs is None:
        reference_options = prep["reference_params"]
        reference_count = max(len(white_files), len(dark_files))
        check_step(
            "references", "reference merging", reads_tiff=True,
            reference_count=reference_count,
            reference_halo=max(reference_options.get("local_window", 5) // 2,
                               reference_options.get("edge_guard_size", 11) // 2 + 1),
            reference_stride=reference_options.get("noise_sample_stride", 8),
            reference_calibration=prep["reference_method"] == "mad_adaptive"
                                  and reference_options.get("noise_factor") is None
                                  and reference_count > 1,
        )
        writer = _writer(
            store,
            "references",
            reference_specs,
            ref_meta,
            None,
            cancel_event,
        )
        try:
            for role, paths in [("white", white_files), ("dark", dark_files)]:
                if role == "dark" and not paths:
                    # Maintain the checkpoint layout for row-wise normalization and alignment.
                    for start in range(0, h, REFERENCE_ROWS):
                        _cancel(cancel_event)
                        stop = min(h, start + REFERENCE_ROWS)
                        writer.write_block(role, (slice(start, stop), slice(None)),
                                           np.zeros((stop - start, w), np.float32))
                    continue
                halo = max(reference_options.get("local_window", 5) // 2,
                           reference_options.get("edge_guard_size", 11) // 2 + 1)
                tile_bytes = (min(h, REFERENCE_ROWS + 2 * halo) * w
                              * (28 * len(paths) + 104) + 8 * MIB)
                for start, stop, result in _merged_reference_tiles(
                    paths, crop, bins, (h, w), prep["reference_method"],
                    prep["reference_params"], cancel_event,
                    workers=_frame_workers(tile_bytes, budget_gb, -(-h // REFERENCE_ROWS)),
                ):
                    writer.write_block(
                        role,
                        (slice(start, stop), slice(None)),
                        result,
                    )
                    _emit(
                        progress,
                        0.15 * (start + 1) / h,
                        f"Merging {role} fields: rows {start}:{stop}",
                    )
            if _fingerprints(reference_files) != reference_fingerprints:
                raise RuntimeError("Reference files changed during preparation")
            writer.finalize()
        except BaseException:
            writer.abort()
            raise
        refs = store.open_stage("references")
    if through == "merged":
        return finish_step("references")
    normalized_options = outlier_options(prep["normalized_outliers"])
    reference_parent = "references"
    if raw_options["enabled"]:
        # Merge first, then apply the same selective spatial filter to every
        # field used in normalization. Auto thresholds belong to each role's
        # own noise scale; dark fields must not inherit a projection threshold.
        reference_metadata = {
            **({"dark_correction_applied": False} if not dark_files else {}),
            "outliers": raw_options,
            "raw_filter_scope": RAW_FILTER_SCOPE,
            "domain": "raw_counts",
            "axes": ["row", "column"],
        }
        filtered_refs = _existing(
            store, "references_filtered", reference_metadata, "references", resume, siblings=siblings
        )
        if filtered_refs is None:
            check_step("reference_filter", "raw outlier filtering of merged references")
            writer = _writer(
                store,
                "references_filtered",
                reference_specs,
                reference_metadata,
                "references",
                cancel_event,
            )
            try:
                diagnostics, calibrations = {}, {}
                for role in ("white", "dark"):
                    _cancel(cancel_event)
                    plane = np.asarray(refs[role])
                    if role == "dark" and not dark_files:
                        writer.write_block(role, Ellipsis, plane)
                        continue
                    dif, calibration = _calibrate_filter(
                        lambda _i: plane, 1, (h, w), raw_options, cancel_event
                    )
                    filtered, info = _filter_frame(
                        plane, raw_options, dif, recipe["execution"]["cpus"]
                    )
                    # Outlier removal does not supply missing reference measurements.
                    filtered[~np.isfinite(plane)] = np.nan
                    writer.write_block(role, Ellipsis, np.asarray(filtered, np.float32))
                    del filtered, plane
                    diagnostics[role], calibrations[role] = info, calibration
                    _emit(
                        progress,
                        0.15,
                        f"Filtered merged {role} reference before normalization",
                    )
                _filter_metadata(writer, diagnostics, calibrations)
                writer.finalize()
            except BaseException:
                writer.abort()
                raise
            filtered_refs = store.open_stage("references_filtered")
        refs = filtered_refs
        reference_parent = "references_filtered"

    # Stripe filtering can write one row band at a time. Keep its physical
    # write unit aligned here and use flat keys to avoid per-band directories.
    projection_rows = min(h, PROJECTION_CHUNK_ROWS)
    projection_spec = plane_checkpoint_spec(
        (len(files), h, w), "float32", (1, projection_rows, w), max_shard_rows=projection_rows,
    )
    ncore = recipe["execution"]["cpus"]
    raw_group = None
    raw_metadata = {
        **source_meta,
        "sources": hashes[:len(files)],
        "outliers": raw_options,
        "raw_filter_scope": RAW_FILTER_SCOPE,
        "domain": "raw_counts",
        "axes": ["angle", "row", "column"],
    }

    def find_raw_filtered():
        if raw_options["enabled"]:
            return _existing(store, "raw_filtered", raw_metadata, None, resume,
                             siblings=siblings if through != "references" else ())
        return None

    if through == "raw_filtered" or (alignment is not None and not store.stage_path("references_aligned").exists()):
        raw_group = find_raw_filtered()
        if raw_group is None and through == "raw_filtered":
            check_step("raw_filter", "raw projection outlier filtering", reads_tiff=True)
            dif, calibration = _calibrate_filter(
                lambda i: _read(files[i], crop, bins, ncore=ncore),
                len(files), (h, w), raw_options, cancel_event,
            )
            writer = _writer(store, "raw_filtered", {"projections": projection_spec},
                             raw_metadata, None, cancel_event)
            try:
                diagnostics = []
                workers = _frame_workers(
                    preparation_working_bytes("raw_filter", (h, w), source_shape=shape),
                    budget_gb, len(files),
                )
                inner = max(1, ncore // workers)
                read_cores = ncore if workers == 1 else 1

                def filter_one(i):
                    raw, info = _filter_frame(_read(files[i], crop, bins, ncore=read_cores),
                                              raw_options, dif, inner)
                    writer.write_block("projections", (i, slice(None), slice(None)), raw)
                    return info

                for i, info in enumerate(_ordered_parallel(
                        filter_one, range(len(files)), workers, cancel_event)):
                    diagnostics.append(info)
                    _emit(progress, 0.15 + 0.4 * (i + 1) / len(files),
                          f"Filtered raw projection {i + 1}/{len(files)} · {workers} workers")
                if fingerprints != _fingerprints(input_files):
                    raise RuntimeError("Input files changed during raw outlier filtering")
                _filter_metadata(writer, diagnostics, calibration)
                writer.finalize()
            except BaseException:
                writer.abort()
                raise
            raw_group = store.open_stage("raw_filtered")

    raw_dif, raw_calibration = None, None
    raw_calibrated = False
    alignment_result = None
    if alignment is not None:
        points = np.asarray(alignment["points_yx"], dtype=float).reshape(-1, 2) / np.asarray(bins)
        if alignment["projection_index"] >= len(files):
            raise ValueError("white_alignment.projection_index exceeds selected projections")
        if np.any(points >= np.asarray((h, w))):
            raise ValueError("white_alignment points must lie inside the post-crop loaded detector")
        loaded_half = [max(1, int(np.ceil(alignment["half"] / b))) for b in bins]
        loaded_sigma = [alignment["smooth_sigma"] / b for b in bins]
        alignment_metadata = {
            **({"dark_correction_applied": False} if not dark_files else {}),
            "white_alignment": alignment,
            "projection_sources": hashes[:len(files)],
            "projection_outliers": raw_options,
            "coordinate_convention": "native_post_crop_yx",
            "points_yx_loaded": points.tolist(),
            "half_yx_loaded": loaded_half,
            "smooth_sigma_yx_loaded": loaded_sigma,
            "axes": ["row", "column"],
        }
        aligned = _existing(store, "references_aligned", alignment_metadata, reference_parent, resume, siblings=siblings)
        if aligned is None:
            _cancel(cancel_event)
            check_step("white_alignment", "white alignment", reads_tiff=raw_group is None)
            if raw_options["enabled"] and raw_group is None:
                check_step("raw_filter", "raw outlier filtering for alignment", reads_tiff=True)
            index = alignment["projection_index"]
            if raw_group is not None:
                projection = np.asarray(raw_group["projections"][index])
                raw_calibration = raw_group.attrs["metadata"].get("filter_calibration")
            else:
                if raw_options["enabled"]:
                    raw_dif, raw_calibration = _calibrate_filter(
                        lambda i: _read(files[i], crop, bins, ncore=ncore),
                        len(files), (h, w), raw_options, cancel_event,
                    )
                    raw_calibrated = True
                projection = _read(files[index], crop, bins, ncore=ncore)
                if raw_options["enabled"]:
                    projection, _ = _filter_frame(projection, raw_options, raw_dif, ncore)
            white_plane = np.asarray(refs["white"])
            white_aligned, dy_dx, registration = register_white(
                projection, white_plane, alignment, points, loaded_half, loaded_sigma, bins,
            )
            alignment_result = {
                **registration,
                "dy_dx_loaded": dy_dx.tolist(),
                "dy_dx_native": (dy_dx * bins).tolist(),
                "projection_index": index, "projection_source": hashes[index],
                "raw_filter_calibration": raw_calibration,
                "shifted_role": "white", "dark_shifted": False,
            }
            if raw_group is not None:
                alignment_result["raw_filter_checkpoint"] = raw_group.attrs["identity"]
            if fingerprints != _fingerprints(input_files):
                raise RuntimeError("Input files changed during white alignment")
            store.write_stage("references_aligned", {
                "white": white_aligned,
                "dark": np.asarray(refs["dark"]),
            }, {**alignment_metadata, "white_alignment_result": alignment_result},
                parent=reference_parent, cancel_event=cancel_event)
            del projection, white_plane, white_aligned
            aligned = store.open_stage("references_aligned")
        alignment_result = aligned.attrs["metadata"]["white_alignment_result"]
        refs, reference_parent = aligned, "references_aligned"
        _emit(progress, 0.15, "Aligned white reference before normalization")
    if references_only:
        return finish_step("raw_filtered" if through == "raw_filtered" else reference_parent)
    flat_metadata = {
        **source_meta,
        "outliers": raw_options if raw_options["enabled"] else prep["outliers"],
        "normalization": "(sample-dark)/(white-dark)" if dark_files else "sample/white",
        "normalization_policy": NORMALIZATION_POLICY,
        "axes": ["angle", "row", "column"],
    }
    if raw_options["enabled"]:
        flat_metadata["filter_domain"] = "raw_counts"
        flat_metadata["raw_filter_scope"] = RAW_FILTER_SCOPE
    correcting_flat = through == "flat_corrected"
    stage = "flat_corrected" if correcting_flat else "normalized"
    metadata = dict(flat_metadata)
    specs = {"projections": projection_spec}
    if not correcting_flat:
        metadata.update(angles_deg=angles.tolist(), angle_source=angle_origin, dose_roi=prep["dose_roi"])
        specs["angles_deg"] = {"shape": angles.shape, "dtype": "float64"}
    group = _existing(store, stage, metadata, reference_parent, resume, siblings=siblings)
    if group is None:
        with ExitStack() as donor_locks:
            flat_group = None if correcting_flat else _existing(
                store, "flat_corrected", flat_metadata, reference_parent, resume, siblings=siblings
            )
            provenance_key = "flat_correction_checkpoint"
            if flat_group is None and prep["dose_roi"] is not None and siblings:
                flat_group = _undosed_normalization(store, flat_metadata, reference_parent, siblings, donor_locks)
                provenance_key = "undosed_normalization_checkpoint"
            if flat_group is not None:
                flat_provenance = flat_group.attrs["metadata"]
                metadata[provenance_key] = flat_group.attrs["identity"]
                diagnostics = flat_provenance.get("filter_diagnostics", [])
                raw_calibration = flat_provenance.get("filter_calibration")
            elif raw_group is None:
                raw_group = find_raw_filtered()
            if flat_group is None and raw_group is not None:
                raw_provenance = raw_group.attrs["metadata"]
                diagnostics = raw_provenance["filter_diagnostics"]
                raw_calibration = raw_provenance.get("filter_calibration")
                metadata["raw_filter_checkpoint"] = raw_group.attrs["identity"]
            roi = None if correcting_flat else prep["dose_roi"]
            if flat_group is not None:
                stage_estimate = preparation_working_bytes("dose_checkpoint", (h, w), dose_roi=roi)
                operation = ("dose correction from saved transmission" if roi else
                             "copying saved transmission before dose correction")
            else:
                stage_estimate = preparation_working_bytes(
                    stage, (h, w), source_shape=shape if raw_group is None else None, dose_roi=roi
                )
                operation = "reference normalization and dose correction" if roi else "reference normalization"
            if flat_group is None and raw_group is None and raw_options["enabled"]:
                stage_estimate = max(stage_estimate, preparation_working_bytes(
                    "raw_filter", (h, w), source_shape=shape
                ))
            check_preparation_memory(stage_estimate, budget_gb, operation)
            if flat_group is None:
                _check_reference_support(refs, h, raw_options["enabled"], cancel_event)
            if flat_group is None and raw_group is None:
                diagnostics = []
                if raw_options["enabled"] and not raw_calibrated:
                    raw_dif, raw_calibration = _calibrate_filter(
                        lambda i: _read(files[i], crop, bins, ncore=ncore),
                        len(files), (h, w), raw_options, cancel_event,
                    )
            normalization_diagnostics = []
            writer = _writer(store, stage, specs, metadata, reference_parent, cancel_event)
            try:
                if not correcting_flat:
                    writer.write_block("angles_deg", Ellipsis, angles)
                # Hold the merged references in memory once (2 planes) rather than
                # re-decoding Zarr row bands for every projection.
                if flat_group is None:
                    check_preparation_memory(stage_estimate + 8 * h * w, budget_gb,
                                             "holding merged references for " + operation)
                    plane_refs = {role: np.asarray(refs[role]) for role in ("white", "dark")}
                workers = _frame_workers(stage_estimate, budget_gb, len(files))
                inner = max(1, ncore // workers)
                read_cores = ncore if workers == 1 else 1
                available = check_preparation_memory(stage_estimate * workers, budget_gb, operation)
                repair_cap = max(0, available - stage_estimate * workers) // REPAIR_POSITION_BYTES // workers

                def normalize_one(i):
                    filter_info = None
                    if flat_group is not None:
                        transmission, normalization_info = _dose_correct(
                            np.asarray(flat_group["projections"][i]),
                            dict(flat_provenance["normalization_diagnostics"][i]), roi,
                        )
                    else:
                        raw = (np.asarray(raw_group["projections"][i]) if raw_group is not None
                               else _read(files[i], crop, bins, ncore=read_cores))
                        if raw_options["enabled"] and raw_group is None:
                            raw, filter_info = _filter_frame(raw, raw_options, raw_dif, inner)
                        transmission, normalization_info = _reference_normalized_frame(
                            raw, plane_refs, roi, cancel_event, max_repair_positions=repair_cap,
                        )
                        del raw
                    writer.write_block(
                        "projections",
                        (i, slice(None), slice(None)),
                        np.asarray(transmission, np.float32),
                    )
                    return filter_info, normalization_info

                for i, (filter_info, normalization_info) in enumerate(_ordered_parallel(
                        normalize_one, range(len(files)), workers, cancel_event)):
                    if filter_info is not None:
                        diagnostics.append(filter_info)
                    normalization_info["source_index"] = i
                    normalization_info["source_path"] = str(files[i])
                    normalization_diagnostics.append(normalization_info)
                    _emit(
                        progress,
                        0.15 + 0.4 * (i + 1) / len(files),
                        f"{'Flat corrected' if correcting_flat else 'Normalized'} {i + 1}/{len(files)}"
                        f" · {workers} workers",
                    )
                if fingerprints != _fingerprints(files + white_files + dark_files):
                    raise RuntimeError("Input files changed during normalization")
                # Stage hashing and Zarr metadata encoding can buffer the position
                # lists alongside their already-resident Python representation.
                repaired_count = sum(info["repaired_nonfinite_pixels"] for info in normalization_diagnostics)
                check_preparation_memory(
                    2 * REPAIR_POSITION_BYTES * repaired_count, budget_gb,
                    "saving transmission repair diagnostics",
                )
                writer.metadata["normalization_diagnostics"] = normalization_diagnostics
                writer.group.attrs["metadata"] = writer.metadata
                if raw_options["enabled"]:
                    _filter_metadata(writer, diagnostics, raw_calibration)
                writer.finalize()
            except BaseException:
                writer.abort()
                raise
            group = store.open_stage(stage)
    if through in ("flat_corrected", "normalized"):
        return finish_step(stage)
    preprocessing_parent = "normalized"
    if normalized_options["enabled"]:
        filter_metadata = {
            "outliers": normalized_options,
            "domain": "transmission",
            "axes": ["angle", "row", "column"],
        }
        filtered = _existing(store, "filtered", filter_metadata, "normalized", resume, siblings=siblings)
        if filtered is None:
            check_step("transmission_filter", "normalized projection outlier filtering")
            dif, calibration = _calibrate_filter(
                lambda i: np.asarray(group["projections"][i]),
                len(files),
                (h, w),
                normalized_options,
                cancel_event,
            )
            writer = _writer(
                store, "filtered", specs, filter_metadata, "normalized", cancel_event
            )
            diagnostics = []
            try:
                writer.write_block("angles_deg", Ellipsis, angles)
                workers = _frame_workers(
                    preparation_working_bytes("transmission_filter", (h, w)), budget_gb, len(files)
                )
                inner = max(1, recipe["execution"]["cpus"] // workers)

                def filter_one(i):
                    plane, info = _filter_frame(
                        np.asarray(group["projections"][i]), normalized_options, dif, inner,
                    )
                    writer.write_block("projections", (i, slice(None), slice(None)), plane)
                    return info

                for i, info in enumerate(_ordered_parallel(
                        filter_one, range(len(files)), workers, cancel_event)):
                    diagnostics.append(info)
                    _emit(
                        progress,
                        0.55 + 0.05 * (i + 1) / len(files),
                        f"Filtered transmission {i + 1}/{len(files)} · {workers} workers",
                    )
                _filter_metadata(writer, diagnostics, calibration)
                writer.finalize()
            except BaseException:
                writer.abort()
                raise
            filtered = store.open_stage("filtered")
        group = filtered
        preprocessing_parent = "filtered"
    if through == "filtered":
        return finish_step(preprocessing_parent)
    settings = {
        "ring_method": prep["ring_method"],
        "ring_params": prep["ring"],
        "denoise_method": prep["denoise"],
        "denoise_params": prep["denoise_params"],
    }
    if through == "striped" and settings["ring_method"] == "none":
        return finish_step(preprocessing_parent)
    striped_metadata = {
        "settings": {**settings, "denoise_method": "none", "denoise_params": {}},
        "axes": ["angle", "row", "column"],
        "domain": "transmission",
    }
    # A full run still saves one final stack when no separate striping step was
    # requested. Keep compatibility with fused preprocessed checkpoints.
    final_path = store.stage_path("preprocessed")
    striped_path = store.stage_path("striped")
    use_striped = (striped_path.exists() or (
        ram_source is not None and "striped" in ram_source.stages and not final_path.exists()
    )) and (
        not final_path.exists()
        or store.manifest("preprocessed")["parent"] == store.manifest("striped")["identity"]
    )
    if through == "striped" or use_striped or (not final_path.exists() and siblings):
        striped = _existing(store, "striped", striped_metadata, preprocessing_parent, resume, siblings=siblings)
        if striped is None and through == "striped":
            writer = _writer(store, "striped", specs, striped_metadata, preprocessing_parent, cancel_event)
            try:
                writer.write_block("angles_deg", Ellipsis, angles)
                _write_striped_rows(writer, group, settings, budget_gb, progress, cancel_event)
                _emit(progress, 0.86, "Verifying striped checkpoint")
                writer.finalize()
            except BaseException:
                writer.abort()
                raise
        if through == "striped":
            return finish_step("striped")
        if striped is not None:
            group = striped
            preprocessing_parent = "striped"
    filter_rings = preprocessing_parent != "striped" and settings["ring_method"] != "none"
    metadata = {
        "settings": settings,
        "axes": ["angle", "row", "column"],
        "domain": "transmission",
    }
    preprocessed = _existing(
        store, "preprocessed", metadata, preprocessing_parent, resume
    )
    if preprocessed is None:
        denoise_method = settings["denoise_method"]
        if not filter_rings or denoise_method != "none":
            check_step("preprocessed", "saving prepared projections" if denoise_method == "none"
                       else f"{denoise_method} projection denoising",
                       denoise_method=denoise_method)
        writer = _writer(
            store, "preprocessed", specs, metadata, preprocessing_parent, cancel_event
        )
        try:
            writer.write_block("angles_deg", Ellipsis, angles)
            if filter_rings:
                _write_striped_rows(writer, group, settings, budget_gb, progress, cancel_event)
            if not filter_rings or denoise_method != "none":
                # A projection pass writes each compressed chunk once. Row
                # strips would repeatedly decompress/recompress the same chunk
                # even when no stripe algorithm has been selected.
                per_frame = preparation_working_bytes(
                    "preprocessed", (h, w), denoise_method=denoise_method
                )
                # BM3D controls its own Rayon threads or CUDA workspace.
                workers = 1 if denoise_method in ("bm3d_cpu", "bm3d_gpu") else _frame_workers(
                    per_frame, budget_gb, len(files), worker_cap=len(files),
                )
                execution = (f"{_active_cpus()} Rayon threads" if denoise_method == "bm3d_cpu"
                             else "1 CUDA GPU" if denoise_method == "bm3d_gpu"
                             else f"{workers} workers")
                frame_budget_mb = preparation_available_bytes(budget_gb) / MIB / workers
                denoise_settings = {
                    "ring_method": "none",
                    "denoise_method": denoise_method,
                    "denoise_params": settings["denoise_params"],
                    "denoise_memory_budget_mb": frame_budget_mb,
                    "planned_headroom": True,
                }
                input_array = (writer.arrays if filter_rings else group)["projections"]
                label = "Denoising" if denoise_method != "none" else "Saving prepared"
                start, end = (0.85, 0.98) if filter_rings else (0.55, 0.85)

                def finish_one(i):
                    data = np.asarray(input_array[i : i + 1])
                    if denoise_method != "none":
                        data, _ = preprocess_projections(
                            data, denoise_settings, cancel_event=cancel_event
                        )
                    writer.write_block(
                        "projections", (slice(i, i + 1), slice(None), slice(None)), data
                    )

                for i, _ in enumerate(_ordered_parallel(
                        finish_one, range(len(files)), workers, cancel_event)):
                    _emit(
                        progress,
                        start + (end - start) * (i + 1) / len(files),
                        f"{label} projection {i + 1}/{len(files)} · {execution}",
                    )
            _emit(progress, 0.98, "Verifying prepared checkpoint")
            writer.finalize()
        except BaseException:
            writer.abort()
            raise
        preprocessed = store.open_stage("preprocessed")
    if ram_store is not None or through == "transmission":
        return finish_step("preprocessed")
    _prepared_attenuation(
        store, recipe, preprocessed, resume,
        lambda fraction, message: _emit(progress, 0.98 + 0.01 * fraction, message),
        cancel_event,
    )
    save_recipe(recipe, Path(run_dir) / "prepared-recipe.json")
    result = summary("preprocessed")
    _atomic_json(Path(run_dir) / "dataset.json", result)
    _emit(progress, 1, "Prepared transmission and attenuation checkpoints saved")
    return result


def _resamples_projections(recipe):
    geo = recipe["geometry"]
    return "rigid_alignment" not in geo and geo["correction"] == "resample" and abs(geo["roll_deg"]) > 1e-12


def _geometry_attenuation_name(recipe):
    return (
        "attenuation-"
        + hashlib.sha256(canonical_json(recipe["geometry"]).encode()).hexdigest()[:16]
    )


def _attenuation_name(recipe):
    if _resamples_projections(recipe) or {"motion_shift_px","rigid_alignment"} & recipe["geometry"].keys():
        return _geometry_attenuation_name(recipe)
    return PREPARED_ATTENUATION


def _prune_geometry_attenuation(store, keep_name):
    """Remove superseded projection caches while preserving volume provenance."""
    if not re.fullmatch(r"attenuation-[0-9a-f]{16}", keep_name):
        raise ValueError("Select a committed geometry attenuation checkpoint.")
    if store.root.is_symlink():
        raise ValueError("Geometry caches must be stored directly in this checkpoint directory.")
    parent = store.manifest("preprocessed")["identity"]
    keep = store.manifest(keep_name)
    if keep["parent"] != parent or "projections" not in keep["arrays"]:
        raise ValueError("Selected geometry cache does not match the prepared dataset.")
    stages = store.list_stages()
    referenced = {stage["parent"] for stage in stages}
    removed = []
    for parked in store.root.glob(".deleting-geometry-attenuation-*"):
        if (re.fullmatch(r"\.deleting-geometry-attenuation-[0-9a-f]{16}", parked.name)
                and parked.is_dir() and not parked.is_symlink()):
            shutil.rmtree(parked)
    for stage in stages:
        name = stage["name"]
        if (name == keep_name or not re.fullmatch(r"attenuation-[0-9a-f]{16}", name)
                or stage["parent"] != parent or stage["identity"] in referenced
                or "projections" not in stage["arrays"]):
            continue
        try:
            _remove_geometry_attenuation(store, stage)
        except ValueError:
            continue
        removed.append(name)
    return removed


def _remove_geometry_attenuation(store, stage):
    name = stage["name"]
    path = store.directory_path(name)
    expected = set(stage["arrays"]) | {"complete.json", "zarr.json"}
    if (Path(stage["path"]) != path or path.is_symlink() or not path.is_dir()
            or any(entry.name not in expected or entry.is_symlink() for entry in path.iterdir())):
        raise ValueError("The geometry cache contains unexpected files or links.")
    parked = store.root / f".deleting-geometry-{name}"
    if parked.exists() or parked.is_symlink():
        raise ValueError("An earlier deletion of this geometry cache is still present.")
    path.rename(parked)
    shutil.rmtree(parked)


@_locked_run
def delete_geometry_attenuation(run_dir, name):
    """Delete one geometry-specific cache if no saved checkpoint depends on it."""
    if not re.fullmatch(r"attenuation-[0-9a-f]{16}", name):
        raise ValueError("Select a geometry-specific attenuation cache.")
    store = StageStore(run_dir / "checkpoints")
    if store.root.is_symlink():
        raise ValueError("Geometry caches must be stored directly in this checkpoint directory.")
    stage = store.manifest(name)
    if (stage["parent"] != store.manifest("preprocessed")["identity"]
            or "projections" not in stage["arrays"]):
        raise ValueError("The geometry cache does not match the prepared dataset.")
    if any(entry["parent"] == stage["identity"] for entry in store.list_stages()):
        raise ValueError("A saved reconstruction or slab still requires this geometry cache.")
    _remove_geometry_attenuation(store, {**stage, "name": name, "path": str(store.stage_path(name))})


@_locked_run
def prune_geometry_attenuation(run_dir, keep_name):
    """Keep the selected correction and any caches required by saved volumes or slabs."""
    store = StageStore(run_dir / "checkpoints")
    store.open_stage(keep_name, parent="preprocessed")
    return _prune_geometry_attenuation(store, keep_name)


def _attenuation_info(recipe, group):
    """Bind the current reconstruction geometry to its attenuation data."""
    metadata = group.attrs["metadata"]
    if "effective_geometry" in metadata:
        return {"geometry": metadata["effective_geometry"], "crop_offset": metadata["crop_offset"]}
    geometry = dict(recipe["geometry"])
    if geometry["center"] is None:
        geometry["center"] = (group["projections"].shape[2] - 1) / 2
    return {"geometry": geometry, "crop_offset": [0, 0]}


def _prepared_attenuation(store, recipe, source, resume, progress, cancel_event):
    shape = list(source["projections"].shape)
    metadata = {
        "minus_log_floor": ATTENUATION_FLOOR,
        "domain": "attenuation",
        "axes": ["angle", "row", "column"],
        "source_shape": shape,
        "output_shape": shape,
    }
    _cancel(cancel_event)
    if store.stage_path(PREPARED_ATTENUATION).exists():
        if not resume:
            raise FileExistsError(f"Checkpoint {PREPARED_ATTENUATION} exists; enable resume")
        return store.open_stage(
            PREPARED_ATTENUATION, expected_metadata=metadata, parent="preprocessed",
            verify_data=True,
        )
    # Older preparations acquire the same checkpoint on the first use.
    return _write_attenuation(
        store, PREPARED_ATTENUATION, source, metadata, recipe["execution"]["memory_gb"],
        progress, cancel_event,
    )


@_locked_run
@_budgeted
def attenuation_stage(
    recipe, run_dir, *, resume=True, progress=None, cancel_event=None, verify_transmission=True
):
    """Open prepared attenuation, or create a deskewed transmission-derived checkpoint."""
    from .advanced import correct_detector_roll

    _cancel(cancel_event)
    recipe = validate_recipe(recipe)
    prepared = load_recipe(Path(run_dir) / "prepared-recipe.json")
    prepared_settings = preparation_settings(prepared)
    for section, value in preparation_settings(recipe).items():
        if canonical_json(prepared_settings[section]) != canonical_json(value):
            raise ValueError(
                f"{section} changed after preparation; prepare the dataset before reconstructing"
            )
    store = StageStore(Path(run_dir) / "checkpoints")
    resample = _resamples_projections(recipe)
    name = _attenuation_name(recipe)
    cached = store.stage_path(name).exists()
    fit = recipe["geometry"].get("rigid_alignment")
    if fit:
        _emit(progress, 0, "Opening rigid alignment..." if cached else "Registering detector images...")
    elif "motion_shift_px" in recipe["geometry"]:
        _emit(progress, 0, "Opening motion correction..." if cached else "Applying horizontal motion correction...")
    elif cached:
        _emit(progress, 0, "Opening saved deskewed attenuation checkpoint…" if resample
              else "Opening saved attenuation checkpoint…")
    elif resample:
        _emit(progress, 0, "Preparing deskewed attenuation for the selected roll…")
    else:
        _emit(progress, 0, "Building the missing prepared attenuation checkpoint…")
    source = store.open_stage(
        "preprocessed",
        verify_data=verify_transmission or resample or (fit is not None and not cached) or not store.stage_path(PREPARED_ATTENUATION).exists(),
    )
    shifts = recipe["geometry"].get("motion_shift_px")
    if not resample and shifts is None and not fit:
        return _prepared_attenuation(
            store, recipe, source, resume, progress, cancel_event
        )

    n, h, w = source["projections"].shape
    geo = dict(recipe["geometry"])
    geo["center"] = (w - 1) / 2 if geo["center"] is None else geo["center"]
    metadata = {
        "geometry": geo,
        "minus_log_floor": ATTENUATION_FLOOR,
        "domain": "attenuation",
        "axes": ["angle", "row", "column"],
        "source_shape": [n, h, w],
    }
    if fit:
        from .rigid_geometry import check_source
        check_source(fit,source,geo)
    if cached:
        recorded = store.manifest(name)["metadata"]
        for key in ("effective_geometry", "crop_offset", "output_shape"):
            metadata[key] = recorded[key]
        group = _existing(store, name, metadata, "preprocessed", resume)
        _prune_geometry_attenuation(store, name)
        return group

    budget_gb = recipe["execution"]["memory_gb"]
    _check_working_memory(h * w * 48, budget_gb, "Attenuation resampling")

    if fit:
        metadata.update(effective_geometry={**geo,"roll_deg":0.}, crop_offset=[0,0], output_shape=[n,h,w])
        return _write_attenuation(store,name,source,metadata,budget_gb,progress,cancel_event)

    if shifts is not None:
        if len(shifts) != n or max(map(abs, shifts)) >= w:
            raise ValueError("Expected one horizontal shift per projection, smaller than detector width")
        if not resample:
            metadata.update(effective_geometry=geo, crop_offset=[0, 0], output_shape=[n, h, w])
            return _write_attenuation(
                store, name, source, metadata, budget_gb, progress, cancel_event
            )

    def deskew(plane):
        return correct_detector_roll(
            plane,
            geo["roll_deg"],
            center=geo["center"],
            crop=True,
            pixel_width=geo["pixel_size_mm"],
            pixel_height=geo.get("pixel_height_mm", geo["pixel_size_mm"]),
        )

    probe, info = deskew(np.ones((1, h, w), np.float32))
    outshape = probe.shape[1:]
    del probe
    transformed = {**geo, "center": info["center"], "roll_deg": 0.0, "center_row": info["center_row"]}
    metadata.update(
        effective_geometry=transformed,
        crop_offset=info["crop_offset"],
        output_shape=[n, *outshape],
    )
    return _write_attenuation(
        store, name, source, metadata, budget_gb, progress, cancel_event, deskew=deskew
    )


def _write_attenuation(store, name, source, metadata, budget_gb, progress, cancel_event, *, deskew=None):
    data = source["projections"]
    n, h, w = data.shape
    _, out_height, out_width = metadata["output_shape"]
    fit = metadata.get("geometry", {}).get("rigid_alignment")
    workspace = h*w*48 if deskew is not None or fit else preparation_working_bytes("attenuation", (h, w))
    if deskew is None:
        _check_working_memory(workspace, budget_gb, "Attenuation preparation")
    specs = {
        "projections": plane_checkpoint_spec(
            (n, out_height, out_width), "float32", (1, min(64, out_height), min(512, out_width)),
        ),
        "angles_deg": {"shape": (n,), "dtype": "float64"},
    }
    writer = _writer(store, name, specs, metadata, "preprocessed", cancel_event)
    try:
        angles = np.asarray(source["angles_deg"])
        if fit:
            angles = angles + np.asarray(fit["poses"])[:,2]
        writer.write_block("angles_deg", Ellipsis, angles)
        workers = _frame_workers(workspace, budget_gb, n)

        def convert(i):
            _cancel(cancel_event)
            plane = np.asarray(data[i : i + 1])
            if fit:
                from .rigid_geometry import register_detector
                plane = register_detector(plane[0],fit,i)[None]
            shifts = metadata.get("geometry", {}).get("motion_shift_px")
            if shifts is not None:
                # Positive displacement moves features right. Fill exposed detector
                # edges with open beam before the usual roll and log operations.
                import cv2
                transform = np.array([[1, 0, shifts[i]], [0, 1, 0]], dtype=np.float32)
                plane = cv2.warpAffine(
                    plane[0], transform, (w, h), flags=cv2.INTER_LINEAR, borderValue=1.0
                )[None]
            if deskew is not None:
                plane, info = deskew(plane)
                if (plane.shape[1:] != (out_height, out_width)
                        or info["crop_offset"] != metadata["crop_offset"]):
                    raise ValueError(
                        "Interpolation support differs between projections"
                    )
            if not np.isfinite(plane).all():
                raise ValueError(
                    "Nonfinite transmission cannot be reconstructed; inspect detector support"
                )
            clipped = int(np.count_nonzero(plane < ATTENUATION_FLOOR))
            attenuation = -np.log(np.maximum(plane, ATTENUATION_FLOOR))
            writer.write_block(
                "projections",
                (slice(i, i + 1), slice(None), slice(None)),
                np.asarray(attenuation, np.float32),
            )
            return clipped

        clipped = 0
        operation = "Deskewing and calculating attenuation" if deskew is not None else "Attenuation conversion"
        for i, count in enumerate(_ordered_parallel(convert, range(n), workers, cancel_event)):
            clipped += count
            _emit(progress, (i + 1) / n, f"{operation} {i + 1}/{n} · {workers} workers")
        _atomic_json(
            store.root.parent / (name + ("-geometry.json" if deskew is not None else ".json")),
            {
                **({"geometry": metadata["effective_geometry"],
                    "crop_offset": metadata["crop_offset"]} if deskew is not None else {}),
                "source_shape": metadata["source_shape"],
                "shape": metadata["output_shape"],
                "clipped_pixels": clipped,
            },
        )
        writer.finalize()
    except BaseException:
        writer.abort()
        raise
    group = store.open_stage(name)
    if name != PREPARED_ATTENUATION:
        _prune_geometry_attenuation(store, name)
    return group


def _leap_setup(recipe, run_dir, group):
    from .reconstruction import create_leap_model, apply_leap_center_and_tilt

    info = _attenuation_info(recipe, group)
    geo = info["geometry"]
    h, w = group["projections"].shape[1:]
    center_col, center_row = geo["center"], geo.get("center_row", (h - 1) / 2)
    if abs(geo["roll_deg"]) > 1e-12:
        # LEAP rotates detector vectors around its fixed module midpoint.
        # Our apparent center is measured on the native middle detector row.
        displacement = center_col - (w - 1) / 2
        angle = np.deg2rad(geo["roll_deg"])
        center_col = (w - 1) / 2 + displacement * np.cos(angle)
        center_row += (
            displacement
            * np.sin(angle)
            * geo["pixel_size_mm"]
            / geo.get("pixel_height_mm", geo["pixel_size_mm"])
        )
    model = create_leap_model(
        group["projections"],
        np.asarray(geo["rigid_alignment"]["angles_deg"] if "rigid_alignment" in geo else group["angles_deg"]),
        pixel_height=geo.get("pixel_height_mm", geo["pixel_size_mm"]),
        pixel_width=geo["pixel_size_mm"],
        center_col=center_col,
        center_row=center_row,
    )
    apply_leap_center_and_tilt(
        model,
        center_col=center_col,
        tilt_degrees=geo["roll_deg"] if abs(geo["roll_deg"]) > 1e-12 else None,
    )
    if "rigid_alignment" in geo:
        model._rigid_poses = np.asarray(geo["rigid_alignment"]["poses"],float)
    return model, info


def _rwls_noise(recipe):
    ratio = recipe["reconstruction"].get("rwls_noise_ratio")
    if ratio is None:
        return None
    sources = recipe["input"]
    return ratio, len(sources["white_files"]), len(sources["dark_files"])


def _filters(recipe):
    settings = recipe["reconstruction"]["regularization"]
    if not settings and recipe["reconstruction"]["method"].upper() != "RWLS + TV":
        return None

    def factory(model):
        from leap_filter_sequence import filterSequence, TV

        sequence = filterSequence(float(settings.get("beta", 1e2)))
        sequence.append(TV(model, delta=float(settings.get("delta", 0.01))))
        return sequence

    return factory


@_locked_run
@_budgeted
def preview_recipe(recipe, run_dir, rows, *, progress=None, cancel_event=None, contiguous=False):
    """Reconstruct selected rows or one contiguous preview slab."""
    recipe = validate_recipe(recipe)
    if len(rows) == 0 or any(
        not isinstance(r, (int, np.integer)) or isinstance(r, bool) for r in rows
    ):
        raise ValueError("Preview rows must be a nonempty list of integer indices")
    if contiguous and list(rows) != list(range(rows[0], rows[0] + len(rows))):
        raise ValueError("Preview slab must contain consecutive rows in order")
    backend = recipe["reconstruction"]["backend"].lower()
    geometry = recipe["geometry"]
    fit = geometry.get("rigid_alignment")
    if backend == "tomopy" and fit and np.any(np.asarray(fit["poses"])[:,3]):
        raise ValueError("TomoPy cannot model out-of-plane tilt. Fit with pitch disabled or use LEAP.")
    if backend == "tomopy" and not fit and geometry["correction"] != "resample" and abs(geometry["roll_deg"]) > 1e-12:
        raise ValueError("For a nonzero roll in TomoPy trials, select Resample projections on the Geometry tab.")
    group = attenuation_stage(
        recipe, run_dir, progress=lambda fraction, message: _emit(progress, 0.10 * fraction, message),
        cancel_event=cancel_event, verify_transmission=False
    )
    info = _attenuation_info(recipe, group)
    offset = info["crop_offset"][0]
    actual_rows = [int(r) - offset for r in rows]
    if min(actual_rows) < 0 or max(actual_rows) >= group["projections"].shape[1]:
        raise ValueError(
            "Requested preview row lies outside valid deskewed detector support"
        )
    if backend == "leap":
        from .reconstruction import reconstruct_leap_chunk

        model, info = _leap_setup(recipe, run_dir, group)
        method = recipe["reconstruction"]["method"].upper().split(" +")[0]
        images = []
        blocks = [(actual_rows[0], len(rows))] if contiguous else [
            (row, 1) for row in actual_rows
        ]
        for row, count in blocks:
            _cancel(cancel_event)
            started = len(images)
            result = reconstruct_leap_chunk(
                model,
                group["projections"],
                slice_start=row,
                chunk_size=count,
                pad_each=recipe["reconstruction"]["pad_each"],
                iterative_method=method,
                num_iter=recipe["reconstruction"]["num_iter"] if method != "FBP" else 0,
                filters=_filters(recipe),
                rwls_noise=_rwls_noise(recipe),
                preconditioner=recipe["reconstruction"].get("preconditioner", "SQS"),
                host_memory_budget_gb=recipe["execution"]["memory_gb"],
                progress=lambda fraction, message: _emit(
                    progress, 0.10 + 0.90 * (started + count * fraction) / len(rows), message
                ),
                cancel_event=cancel_event,
            )
            # Keep the requested slices and release the padding and backend workspace.
            core = np.array(result.recon_core, np.float32, copy=True)
            if core.ndim != 3 or len(core) != count or not np.isfinite(core).all():
                raise ValueError("LEAP returned an invalid preview slab")
            images.extend(core)
            del result
            _emit(
                progress, 0.10 + 0.90 * len(images) / len(rows),
                f"Reconstructed {len(images)}/{len(rows)} slices"
            )
    elif backend == "tomopy":
        import tomopy

        from .reconstruction import tomopy_center_parameter

        n, _, width = group["projections"].shape
        budget_gb = recipe["execution"]["memory_gb"]
        output_bytes = 4 * len(rows) * width**2
        workspace = 4 * (5 * width**2 + 4 * n * width)
        available = check_preparation_memory(output_bytes + workspace, budget_gb,
                                             "TomoPy trial reconstruction")
        batch_size = min(len(rows), recipe["execution"]["cpus"],
                         (available - output_bytes) // workspace)
        angles = np.deg2rad(np.asarray(group["angles_deg"]))
        algorithm = recipe["reconstruction"]["method"].lower()
        native_center = tomopy_center_parameter(
            info["geometry"]["center"], group["projections"].shape[2], algorithm
        )
        options = {"algorithm": algorithm, "center": native_center}
        if algorithm not in ("fbp", "gridrec"):
            options["num_iter"] = recipe["reconstruction"]["num_iter"]
        images = []
        projections = group["projections"]
        for start in range(0, len(rows), batch_size):
            _cancel(cancel_event)
            batch = actual_rows[start:start + batch_size]
            data = np.empty((len(batch), n, width), dtype=np.float32)
            for i, row in enumerate(batch):
                _cancel(cancel_event)
                data[i] = projections[:, row, :]
            batch_options = dict(options)
            if algorithm == "gridrec":
                # Gridrec leaves some border pixels alone. Its default
                # uninitialized array exposes data from earlier allocations.
                batch_options["init_recon"] = np.zeros((len(batch), width, width), dtype=np.float32)
            result = tomopy.recon(data, angles, sinogram_order=True, ncore=len(batch), **batch_options)
            images.extend(np.asarray(result, dtype=np.float32))
            _cancel(cancel_event)
            _emit(progress, 0.10 + 0.90 * len(images) / len(rows),
                  f"Reconstructed {len(images)}/{len(rows)} detector rows")
    else:
        raise NotImplementedError(
            "TomoCuPy execution adapter is not installed; use LEAP or a supported TomoPy method"
        )
    return {
        "images": images,
        "rows": list(rows),
        "geometry": info["geometry"],
        "backend": backend,
        "method": recipe["reconstruction"]["method"],
        "recipe": recipe,
    }


@_locked_run
@_budgeted
def reconstruct_recipe(
    recipe, run_dir, *, resume=True, progress=None, cancel_event=None, checkpoint=None
):
    _cancel(cancel_event)
    recipe = validate_recipe(recipe)
    if recipe["reconstruction"]["backend"].lower() != "leap":
        raise NotImplementedError(
            "Volume execution currently supports LEAP; TomoPy is available for slice trials"
        )
    group = attenuation_stage(
        recipe, run_dir, resume=resume,
        progress=lambda fraction, message: _emit(progress, 0.1 * fraction, message),
        cancel_event=cancel_event,
    )
    store = StageStore(Path(run_dir) / "checkpoints")
    model, _ = _leap_setup(recipe, run_dir, group)
    volume_shape = (model.get_numZ(), model.get_numY(), model.get_numX())
    start, stop = recipe["reconstruction"]["z_range"] or [0, volume_shape[0]]
    if not 0 <= start < stop <= volume_shape[0]:
        raise ValueError("Reconstruction z_range exceeds reconstructed height")
    y0, y1, x0, x1 = recipe["reconstruction"].get("xy_crop", (0, volume_shape[1], 0, volume_shape[2]))
    if y1 > volume_shape[1] or x1 > volume_shape[2]:
        raise ValueError("Reconstruction xy_crop exceeds the reconstructed transverse grid")
    info = _attenuation_info(recipe, group)
    effective = info["geometry"]
    voxel_width = (
        float(model.get_voxelWidth())
        if hasattr(model, "get_voxelWidth")
        else effective["pixel_size_mm"]
    )
    voxel_height = (
        float(model.get_voxelHeight())
        if hasattr(model, "get_voxelHeight")
        else effective.get("pixel_height_mm", effective["pixel_size_mm"])
    )
    metadata = {
        "geometry": recipe["geometry"],
        "reconstruction": recipe["reconstruction"],
        "axes": ["z", "y", "x"],
        "units": "inverse_mm"
        if recipe["reconstruction"]["backend"].lower() == "leap"
        else "inverse_pixel",
        "voxel_spacing_mm": [voxel_height, voxel_width, voxel_width],
        "index_origin": [start, y0, x0],
        "source_detector_crop_offset": info["crop_offset"],
    }
    if all(
        hasattr(model, getter) for getter in ("z_samples", "y_samples", "x_samples")
    ):
        metadata["world_origin_mm"] = [
            float(model.z_samples()[start]),
            float(model.y_samples()[y0]),
            float(model.x_samples()[x0]),
        ]
    name = (
        "reconstruction-"
        + hashlib.sha256(canonical_json(metadata).encode()).hexdigest()[:16]
    )
    parent = _attenuation_name(recipe)
    chunk_prefix = f"chunk-{name.removeprefix('reconstruction-')}-"
    if resume and parent == PREPARED_ATTENUATION:
        # Completed volumes and slabs from earlier versions name the
        # geometry-specific copy of the same native attenuation as their parent.
        previous = name if store.stage_path(name).exists() else next(
            (path.name for path in sorted(store.root.glob(chunk_prefix + "*"))
             if (path / "complete.json").is_file()), None,
        )
        legacy = _geometry_attenuation_name(recipe)
        if previous is not None and (store.stage_path(legacy) / "complete.json").is_file():
            if store.manifest(previous)["parent"] == store.manifest(legacy)["identity"]:
                group = store.open_stage(legacy, parent="preprocessed", verify_data=True)
                parent = legacy
    if _existing(store, name, metadata, parent, resume) is not None:
        return {"run_dir": str(run_dir), "stage": name, "resumed": True}
    from .reconstruction import reconstruct_leap_chunk

    shape = (stop - start, y1 - y0, x1 - x0)
    spec = volume_checkpoint_spec(shape, "float32")
    writer = store.create_stage(
        name, {"volume": spec}, metadata, parent=parent, cancel_event=cancel_event, archive=True,
    )
    depth = spec["chunks"][0]
    written = 0
    pending = None
    try:
        recon = recipe["reconstruction"]
        batch = recon["chunk_size"]
        mode = recon.get("chunk_mode", "independent")
        # Checkpoint one complete solve. Never resume partway through a shared
        # optimization or add padding between its GPU projector jobs.
        chunk = {"independent": batch, "grouped": 4 * batch, "global": stop - start}[mode]
        method = recon["method"].upper().split(" +")[0]
        for z in range(start, stop, chunk):
            _cancel(cancel_event)
            size = min(chunk, stop - z)
            chunk_name = f"{chunk_prefix}{z:07d}"
            chunk_metadata = {**metadata, "z_start": z, "z_stop": z + size}
            cached = _existing(store, chunk_name, chunk_metadata, parent, resume)
            if cached is None:
                result = reconstruct_leap_chunk(
                    model,
                    group["projections"],
                    slice_start=z,
                    chunk_size=size,
                    projector_batch=batch if mode != "independent" else None,
                    rwls_noise=_rwls_noise(recipe),
                    pad_each=recon["pad_each"],
                    iterative_method=method,
                    num_iter=recipe["reconstruction"]["num_iter"]
                    if method != "FBP"
                    else 0,
                    filters=_filters(recipe),
                    preconditioner=recipe["reconstruction"].get(
                        "preconditioner", "SQS"
                    ),
                    host_memory_budget_gb=recipe["execution"]["memory_gb"],
                    progress=lambda fraction, message: _emit(
                        progress, 0.1 + 0.89 * (z - start + size * 0.95 * fraction) / (stop - start),
                        f"Slices {z}:{z + size} · {message}",
                    ),
                    cancel_event=cancel_event,
                )
                core = np.asarray(result.recon_core, np.float32)
                if core.shape != (size, *volume_shape[1:]):
                    raise ValueError(
                        f"LEAP returned invalid chunk at z={z}: {core.shape}"
                    )
                volume = core[:, y0:y1, x0:x1]
                if not np.isfinite(volume).all():
                    raise ValueError(f"LEAP returned nonfinite voxels at z={z}")
                del result, core
                with store.create_stage(
                    chunk_name,
                    {"volume": slab_checkpoint_spec(volume.shape, volume.dtype)},
                    chunk_metadata,
                    parent=parent,
                    cancel_event=cancel_event,
                ) as slab_writer:
                    slab_writer.write_block("volume", Ellipsis, volume)
                    slab_writer.finalize()
            else:
                volume = np.asarray(cached["volume"])
            # Reconstruction slabs can end between storage chunks. Buffer only
            # that boundary so a ZIP shard is written once even after resuming.
            if pending is not None:
                count = min(depth - len(pending), len(volume))
                pending = np.concatenate((pending, volume[:count]), axis=0)
                volume = volume[count:]
                if len(pending) == depth:
                    writer.write_block("volume", slice(written, written + depth), pending)
                    written += depth
                    pending = None
            aligned = len(volume) // depth * depth
            if aligned:
                writer.write_block("volume", slice(written, written + aligned), volume[:aligned])
                written += aligned
            if aligned < len(volume):
                pending = volume[aligned:].copy()
            del volume
            if checkpoint is not None:
                checkpoint(chunk_name, z, z + size)
            _emit(
                progress,
                0.1 + 0.89 * (z - start + size) / (stop - start),
                f"Reconstructed slices {z}:{z + size}",
            )
        if pending is not None:
            writer.write_block("volume", slice(written, shape[0]), pending)
        _emit(progress, 0.99, "Finalizing reconstructed volume")
        writer.finalize()
        _emit(progress, 1.0, "Reconstructed volume saved")
    except BaseException:
        writer.abort()
        raise
    return {
        "run_dir": str(Path(run_dir).resolve()),
        "stage": name,
        "shape": list(shape),
        "z_range": [start, stop],
        "backend": "leap",
        "method": recipe["reconstruction"]["method"],
    }


@_locked_run
def run_recipe(
    recipe_or_path,
    *,
    run_dir,
    until="reconstruct",
    resume=True,
    progress=None,
    cancel_event=None,
    checkpoint=None,
):
    """Shared local/Slurm entry point. Each attempt keeps its immutable request."""
    recipe = (
        load_recipe(recipe_or_path)
        if isinstance(recipe_or_path, (str, Path))
        else validate_recipe(recipe_or_path)
    )
    if until not in ("prepare", "reconstruct"):
        raise ValueError("until must be prepare or reconstruct")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    attempt = (
        run_dir
        / "requests"
        / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}.json"
    )
    save_recipe(recipe, attempt)
    versions = {}
    for package in (
        "neutron-imaging-tools",
        "numpy",
        "scipy",
        "zarr",
        "tomopy",
        "algotom",
        "bm3dornl",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    _atomic_json(
        attempt.with_suffix(".environment.json"),
        {
            "python": platform.python_version(),
            "packages": versions,
            "implementation_sha256": sources,
            "platform": platform.platform(),
        },
    )
    status_path = run_dir / "run-status.json"
    last_status = float("-inf")

    def report(fraction, message):
        nonlocal last_status
        now = monotonic()
        if now - last_status >= 0.5:
            _atomic_json(
                status_path,
                {
                    "state": "running",
                    "fraction": fraction,
                    "message": message,
                    "recipe": str(attempt),
                },
            )
            last_status = now
        _emit(progress, fraction, message)

    try:
        summary = prepare_recipe(
            recipe,
            run_dir=run_dir,
            resume=resume,
            progress=(lambda fraction, message: report(0.1 * fraction, message))
            if until == "reconstruct" else report,
            cancel_event=cancel_event,
        )
        if until == "reconstruct":
            _cancel(cancel_event)
            summary = reconstruct_recipe(
                recipe,
                run_dir,
                resume=resume,
                progress=lambda fraction, message: report(0.1 + 0.9 * fraction, message),
                cancel_event=cancel_event,
                **({"checkpoint": checkpoint} if checkpoint is not None else {}),
            )
        _cancel(cancel_event)
        _atomic_json(
            status_path,
            {"state": "completed", "summary": summary, "recipe": str(attempt)},
        )
        return summary
    except BaseException as exc:
        _atomic_json(
            status_path,
            {
                "state": "canceled"
                if isinstance(exc, (CancelledError, InterruptedError))
                else "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "recipe": str(attempt),
            },
        )
        raise
