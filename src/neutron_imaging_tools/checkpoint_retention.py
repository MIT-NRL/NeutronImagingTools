"""Retain one completed preparation while releasing its upstream array payloads."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from .workflow import STAGE_SCHEMA, StageStore, _identity, load_recipe, preparation_settings


_INTERMEDIATES = (
    "references", "references_filtered", "raw_filtered", "references_aligned",
    "flat_corrected", "normalized", "filtered", "striped",
)
_MARKER = "retained-preparation.json"


def _parked_stage(store, name):
    return store.root / f".clearing-preparation-{name}"


def _valid_final_parent(final, last_parent, stages):
    # A standalone comparison may have created a striped checkpoint after
    # an existing fused preparation had already committed its final arrays.
    return final["parent"] == last_parent or (
        "striped" in stages and final["parent"] == stages["striped"]["parent"]
    )


def _validate_lineage(stages, final):
    if not {"references", "normalized"} <= stages.keys() or stages.keys() - set(_INTERMEDIATES):
        raise ValueError("Unexpected retained preparation lineage")
    parent = None
    for name in _INTERMEDIATES:
        if name not in stages:
            continue
        manifest = stages[name]
        payload = {key: manifest[key] for key in ("schema", "metadata", "parent", "arrays")}
        if (
            manifest["schema"] != STAGE_SCHEMA
            or manifest["complete"] is not True
            or manifest["identity"] != _identity(payload)
            or manifest["parent"] != (None if name == "raw_filtered" else parent)
        ):
            raise ValueError(f"Unexpected retained manifest for {name}")
        # Optional raw and pre-dose stacks can also be created after a fused run.
        if name not in ("raw_filtered", "flat_corrected"):
            parent = manifest["identity"]
        metadata = manifest["metadata"]
        alignment = metadata.get("white_alignment_result", {})
        for producer, identity in (
            ("raw_filtered", metadata.get("raw_filter_checkpoint", alignment.get("raw_filter_checkpoint"))),
            ("flat_corrected", metadata.get("flat_correction_checkpoint")),
        ):
            if identity is not None and producer in stages and identity != stages[producer]["identity"]:
                raise ValueError(f"Unexpected {producer} input identity for {name}")
    if not _valid_final_parent(final, parent, stages):
        raise ValueError("Final preparation has an incompatible parent checkpoint")


def read_retention(run_dir, store=None, recipe=None):
    """Read and validate the recorded lineage for a final-only preparation."""
    run_dir = Path(run_dir)
    marker = run_dir / _MARKER
    if not marker.is_file():
        return None
    store = store if store is not None else StageStore(run_dir / "checkpoints")
    recipe = recipe if recipe is not None else load_recipe(run_dir / "prepared-recipe.json")
    final = store.manifest("preprocessed")
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        if (
            record["version"] != 1
            or record["identity"] != _identity({k: v for k, v in record.items() if k != "identity"})
            or record["preparation_identity"] != _identity(preparation_settings(recipe))
            or record["final_identity"] != final["identity"]
        ):
            raise ValueError("Retention metadata does not match this final checkpoint and recipe")
        _validate_lineage(record["stages"], final)
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Invalid final-only preparation record") from exc
    return record


def _tree_sizes(path, *, excluded=(), cancel_event=None):
    """Measure allocated bytes without following links or counting other branches."""
    if path.is_symlink() or not path.exists():
        return 0, 0
    if path.is_file():
        info = path.stat()
        size = getattr(info, "st_blocks", (info.st_size + 511) // 512) * 512
        return size, size if info.st_nlink == 1 else 0
    from .workflow_runner import _cancel

    total = 0
    exclusive = 0
    for directory, dirs, files in os.walk(path, followlinks=False):
        _cancel(cancel_event)
        directory = Path(directory)
        if directory == path:
            dirs[:] = [name for name in dirs if name not in excluded]
        for name in files:
            item = directory / name
            try:
                stat = item.lstat()
            except FileNotFoundError:
                continue  # An in-progress stage can commit while sizing.
            if not item.is_symlink():
                size = getattr(stat, "st_blocks", (stat.st_size + 511) // 512) * 512
                total += size
                if stat.st_nlink == 1:
                    exclusive += size
    return total, exclusive


def preparation_storage(run_dir, *, cancel_event=None):
    """Measure the current run branch without opening projection payloads."""
    run_dir = Path(run_dir).expanduser().resolve()
    root = run_dir / "checkpoints"
    entries = {}
    pending = 0
    intermediate_bytes = 0
    reclaimable = 0
    retained = None
    complete = False
    if root.is_dir() and not root.is_symlink():
        store = StageStore(root)
        try:
            complete = (run_dir / "prepared-recipe.json").is_file() and bool(store.manifest("preprocessed"))
        except ValueError:
            pass
        retained = read_retention(run_dir, store) if complete else None
        allowed = retained["stages"] if retained else _INTERMEDIATES
        for path in sorted(root.iterdir()):
            archived = path.is_file() and path.name.endswith(".zarr.zip")
            if path.is_symlink() or not (path.is_dir() or archived):
                continue
            allocated, exclusive = _tree_sizes(path, cancel_event=cancel_event)
            parked = retained and any(path == _parked_stage(store, name) for name in allowed)
            if parked:
                pending += allocated
            if complete and (path.name in allowed or parked):
                intermediate_bytes += allocated
                reclaimable += exclusive
            name = path.name.removesuffix(".zarr.zip") if archived else path.name
            entries[name] = entries.get(name, 0) + allocated
    checkpoint_bytes = sum(entries.values())
    other_bytes, _ = _tree_sizes(run_dir, excluded=("variants", "checkpoints"), cancel_event=cancel_event)
    total = checkpoint_bytes + other_bytes
    return {
        "total_bytes": total,
        "checkpoint_bytes": checkpoint_bytes,
        "intermediate_bytes": intermediate_bytes,
        "reclaimable_bytes": reclaimable,
        "retained_bytes": max(0, total - intermediate_bytes),
        "pending_bytes": pending,
        "stages": entries,
        "cleared": retained is not None and intermediate_bytes == 0,
        "clearable": complete and intermediate_bytes > 0,
    }


def keep_final_preparation(run_dir, *, progress=None, cancel_event=None):
    """Commit the final-only policy and discard exactly the named upstream stages.

    The marker stores the original manifests before any payload is moved. Each
    move is atomic. A canceled or interrupted deletion can resume without
    rebuilding earlier stages, and has the same valid reconstruction inputs.
    """
    from .workflow_runner import _cancel, _emit, _run_lock

    run_dir = Path(run_dir).expanduser().resolve()
    if not (run_dir / "prepared-recipe.json").is_file() or not (run_dir / "dataset.json").is_file():
        raise ValueError("Complete the tomography preparation before clearing intermediates.")
    with _run_lock(run_dir):
        _cancel(cancel_event)
        root = run_dir / "checkpoints"
        if root.is_symlink() or not root.is_dir():
            raise ValueError("The preparation checkpoint directory must be local to this run.")
        store = StageStore(root)
        final = store.manifest("preprocessed")
        if store.stage_path("preprocessed").is_symlink():
            raise ValueError("The final preparation checkpoint cannot be a linked directory.")
        recipe = load_recipe(run_dir / "prepared-recipe.json")
        record = read_retention(run_dir, store, recipe)
        if record is None:
            stages = {}
            for name in _INTERMEDIATES:
                stage_path = store.stage_path(name)
                if stage_path.is_symlink() or _parked_stage(store, name).exists():
                    raise ValueError(f"Unexpected linked or pending checkpoint for {name}")
                if stage_path.exists():
                    manifest = store.manifest(name)
                    expected = set(manifest["arrays"]) | {"complete.json", "zarr.json"}
                    extra = {path.name for path in stage_path.iterdir()} - expected
                    if extra:
                        raise ValueError(f"Checkpoint {name} also contains unrelated files: {', '.join(sorted(extra))}")
                    stages[name] = manifest
            _validate_lineage(stages, final)
            _emit(progress, 0, "Verifying the final preparation checksum")
            store.open_stage("preprocessed", verify_data=True)
            _cancel(cancel_event)
            record = {
                "version": 1,
                "final_identity": final["identity"],
                "preparation_identity": _identity(preparation_settings(recipe)),
                "stages": stages,
            }
            record["identity"] = _identity(record)
            # Persist provenance before removing any arrays. Flushing only the
            # temporary file would leave the directory rename vulnerable.
            stream = NamedTemporaryFile(mode="w", dir=run_dir, encoding="utf-8", delete=False)
            temporary = Path(stream.name)
            try:
                with stream:
                    json.dump(record, stream, indent=2, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, run_dir / _MARKER)
                if hasattr(os, "O_DIRECTORY"):
                    descriptor = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
            finally:
                temporary.unlink(missing_ok=True)
        else:
            # A retry still requires an intact final payload.
            store.open_stage("preprocessed", verify_data=True)

        for index, (name, manifest) in enumerate(record["stages"].items(), 1):
            _cancel(cancel_event)
            path = store.stage_path(name)
            parked = _parked_stage(store, name)
            if path.is_symlink() or parked.is_symlink():
                raise ValueError(f"Refusing to clear a linked checkpoint for {name}.")
            if path.exists():
                if parked.exists() or store.manifest(name)["identity"] != manifest["identity"]:
                    raise ValueError(f"Checkpoint {name} changed after retention was recorded.")
                path.rename(parked)
            if parked.exists():
                shutil.rmtree(parked)
            _emit(progress, index / len(record["stages"]), f"Cleared {name}")
        return preparation_storage(run_dir, cancel_event=cancel_event)


def _scan_branches(run_dir):
    """Find preparation variants for the same acquisition in the reserved output tree."""
    from .workflow_runner import _preparation_reuse_sources

    recipe = load_recipe(run_dir / "prepared-recipe.json")
    projections = recipe["input"]["projection_files"]
    branches = [run_dir]
    for branch in _preparation_reuse_sources(run_dir):
        request = next((branch / name for name in ("prepared-recipe.json", "preparation-request.json")
                        if (branch / name).is_file()), None)
        if request is None:
            continue
        try:
            previous = load_recipe(request)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if previous["input"]["projection_files"] == projections:
            branches.append(branch)
    return branches


def _intermediate_paths(branch):
    """List the named upstream payloads, including interrupted cleanup."""
    store = StageStore(branch / "checkpoints")
    if store.root.is_symlink():
        return
    for name in _INTERMEDIATES:
        for path in (store.directory_path(name), _parked_stage(store, name)):
            if path.is_dir() and not path.is_symlink():
                yield path


def scan_preparation_storage(run_dir, *, cancel_event=None):
    """Measure unique cache allocations and space recoverable across the scan."""
    from .workflow_runner import _cancel

    run_dir = Path(run_dir).expanduser().resolve()
    report = preparation_storage(run_dir, cancel_event=cancel_event)
    if not (run_dir / "prepared-recipe.json").is_file():
        return report
    # Count every directory entry for an inode before deciding whether deleting
    # the planned paths will remove its last hard link.
    allocations = {}
    branches = []
    for branch in _scan_branches(run_dir):
        paths = list(_intermediate_paths(branch))
        if paths:
            branches.append(str(branch))
        for path in paths:
            for directory, _, names in os.walk(path, followlinks=False):
                _cancel(cancel_event)
                for name in names:
                    item = Path(directory) / name
                    try:
                        info = item.lstat()
                    except FileNotFoundError:
                        continue
                    if item.is_symlink():
                        continue
                    key = (info.st_dev, info.st_ino)
                    size = getattr(info, "st_blocks", (info.st_size + 511) // 512) * 512
                    entry = allocations.setdefault(key, [size, info.st_nlink, 0])
                    entry[2] += 1
    report["scan"] = {
        "branches": branches,
        "intermediate_bytes": sum(size for size, _, _ in allocations.values()),
        "reclaimable_bytes": sum(size for size, links, count in allocations.values() if links == count),
        "clearable": bool(branches),
    }
    return report


def _partial_cleanup_plan(branch):
    """Validate disposable checkpoints in a branch without a final preparation."""
    store = StageStore(branch / "checkpoints")
    if store.stage_path("preprocessed").exists() or (branch / "dataset.json").exists():
        raise ValueError(f"Cannot clear incomplete preparation metadata in {branch}")
    disposable = []
    for name in reversed(_INTERMEDIATES):
        path = store.directory_path(name)
        parked = _parked_stage(store, name)
        if path.is_symlink() or parked.is_symlink() or store.archive_path(name).exists():
            raise ValueError(f"Unexpected linked or archived checkpoint for {name} in {branch}")
        if path.exists():
            manifest = store.manifest(name)
            expected = set(manifest["arrays"]) | {"complete.json", "zarr.json"}
            if (parked.exists() or any(entry.name not in expected or entry.is_symlink()
                                       for entry in path.iterdir())):
                raise ValueError(f"Unexpected checkpoint contents for {name} in {branch}")
            disposable.append((path, parked, manifest["identity"]))
        elif parked.exists():
            disposable.append((path, parked, None))
    identities = {identity for _, _, identity in disposable if identity is not None}
    if any(stage["name"] not in _INTERMEDIATES and stage["parent"] in identities
           for stage in store.list_stages()):
        raise ValueError(f"A saved result still depends on preprocessing in {branch}")
    return disposable


def keep_final_scan(run_dir, *, progress=None, cancel_event=None):
    """Release all scan intermediates and retain each committed final dataset."""
    from contextlib import ExitStack
    from .workflow_runner import _cancel, _emit, _run_lock

    run_dir = Path(run_dir).expanduser().resolve()
    branches = _scan_branches(run_dir)
    with ExitStack() as locks:
        # Acquire all locks before deleting anything so a running sibling cannot
        # lose an input. Reuse the existing final-only provenance commit.
        for branch in sorted(branches):
            locks.enter_context(_run_lock(branch))
        complete = []
        partial = []
        for branch in branches:
            _cancel(cancel_event)
            if not list(_intermediate_paths(branch)):
                continue
            if (branch / "prepared-recipe.json").is_file():
                complete.append(branch)
            else:
                partial.extend(_partial_cleanup_plan(branch))
        total = len(complete) + len(partial)
        for index, branch in enumerate(complete):
            keep_final_preparation(
                branch, cancel_event=cancel_event,
                progress=lambda fraction, message, index=index: _emit(
                    progress, (index + fraction) / total, message),
            )
        for index, (path, parked, _) in enumerate(partial, len(complete)):
            _cancel(cancel_event)
            if path.exists():
                path.rename(parked)
            if parked.exists():
                shutil.rmtree(parked)
            _emit(progress, (index + 1) / total, f"Cleared {path.name} from {path.parent.parent.name}")
        return scan_preparation_storage(run_dir, cancel_event=cancel_event)
