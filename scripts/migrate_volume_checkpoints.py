"""Repack completed reconstruction, crop, and postprocessing checkpoints."""

import argparse
import json
import os
import shutil
import stat
from contextlib import closing
from math import prod
from pathlib import Path
from time import monotonic
from zipfile import ZIP_STORED, ZipFile

import zarr
from zarr.codecs import Crc32cCodec, ZstdCodec
from zarr.storage import ZipStore

from neutron_imaging_tools.workflow import (
    StageStore,
    _array_hash,
    volume_checkpoint_spec,
)
from neutron_imaging_tools.workflow_runner import _run_lock


VOLUME_PREFIXES = ("reconstruction-", "volume-crop-", "volume-postprocessed-")
ARCHIVE_SUFFIX = ".zarr.zip"
READ_BUDGET = 64 * 1024**2


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _gigabytes(size):
    return f"{size / 1024**3:,.2f} GiB"


def _inventory(directory, array):
    """Count only recognized Zarr files and refuse to discard extra material."""
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != {
        "zarr.json", "complete.json", "volume",
    }:
        raise ValueError(f"Unexpected checkpoint contents: {directory}")
    metadata = [directory / name for name in ("zarr.json", "complete.json", "volume/zarr.json")]
    if any(path.is_symlink() or not path.is_file() for path in metadata):
        raise ValueError(f"Unexpected metadata files in {directory}")
    root = directory / "volume"
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Unexpected array directory: {root}")
    encoding = array.metadata.to_dict()["chunk_key_encoding"]
    separator = encoding["configuration"]["separator"]
    if encoding["name"] not in ("default", "v2") or separator not in ("/", "."):
        raise ValueError(f"Unexpected chunk key encoding in {root}: {encoding}")
    prefix = ("c",) if encoding["name"] == "default" else ()
    counts = [-(-n // c) for n, c in zip(array.shape, array.shards or array.chunks)]

    def check(key, is_dir):
        parts = tuple(key.split(separator))
        indices = parts[len(prefix):]
        if (
            parts[:len(prefix)] != prefix
            or (is_dir and separator != "/")
            or (is_dir and len(indices) >= len(counts))
            or (not is_dir and len(indices) != len(counts))
            or any(not value.isascii() or not value.isdecimal()
                   or str(int(value)) != value or int(value) >= limit
                   for value, limit in zip(indices, counts))
        ):
            raise ValueError(f"Unexpected Zarr entry: {root / key}")

    files, dirs = len(metadata), 2
    size = sum(path.stat().st_size for path in metadata)
    for path, subdirs, names in os.walk(root, followlinks=False):
        for name in subdirs:
            item = Path(path) / name
            if item.is_symlink():
                raise ValueError(f"Unexpected directory link: {item}")
            check(item.relative_to(root).as_posix(), True)
            dirs += 1
        for name in names:
            item = Path(path) / name
            if item == metadata[-1]:
                continue
            info = item.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Unexpected chunk file: {item}")
            check(item.relative_to(root).as_posix(), False)
            files += 1
            size += info.st_size
    return files + dirs, size


def _read_directory(directory):
    group = zarr.open_group(str(directory), mode="r", zarr_format=3)
    return group, group["volume"]


def _write_archive(path, original, group, array, record):
    spec = volume_checkpoint_spec(array.shape, array.dtype)
    chunks, shards = spec["chunks"], spec["shards"]
    depth, shard_rows, shard_columns = shards or chunks
    ny, nx = array.shape[1:]
    columns = shard_columns * max(1, READ_BUDGET // (depth * shard_rows * shard_columns * array.dtype.itemsize))
    rows = shard_rows * max(1, READ_BUDGET // (depth * shard_rows * min(nx, columns) * array.dtype.itemsize))
    with ZipStore(path, mode="x", compression=ZIP_STORED, allowZip64=True) as zip_store:
        target = zarr.create_group(store=zip_store, zarr_format=3, attributes=dict(group.attrs))
        output = target.create_array(
            "volume", shape=array.shape, dtype=array.dtype, chunks=chunks, shards=shards,
            dimension_names=array.metadata.dimension_names,
            attributes=dict(array.attrs), fill_value=array.fill_value,
            chunk_key_encoding=spec["chunk_key_encoding"],
            compressors=[ZstdCodec(level=3), Crc32cCodec()],
            config={"write_empty_chunks": True},
        )
        for z in range(0, array.shape[0], depth):
            for y in range(0, ny, rows):
                for x in range(0, nx, columns):
                    block = (slice(z, z + depth), slice(y, y + rows), slice(x, x + columns))
                    output[block] = array[block]
            done = min(z + depth, array.shape[0])
            if done % (32 * depth) == 0 or done == array.shape[0]:
                print(f"  Wrote {done:,}/{array.shape[0]:,} slices to the archive", flush=True)
    with ZipFile(path, "a", compression=ZIP_STORED, allowZip64=True) as zipped:
        zipped.writestr("complete.json", record)
        zipped.writestr("storage.json", json.dumps({"volume": {"chunks": chunks, "shards": shards}}) + "\n")
    info = (original / "complete.json").stat()
    path.chmod(stat.S_IMODE(info.st_mode))
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    _sync(path)


def _verify_archive(store, name, record=None):
    path = store.archive_path(name)
    if path.is_symlink():
        raise ValueError(f"Unexpected archive link: {path}")
    with ZipFile(path) as zipped:
        if record is not None and zipped.read("complete.json") != record:
            raise ValueError(f"Archive completion record changed: {name}")
    group = store.open_stage(name, verify_data=True)
    with closing(group.store):
        array = group["volume"]
        spec = volume_checkpoint_spec(array.shape, array.dtype)
        if (array.chunks, array.shards) != (spec["chunks"], spec["shards"]):
            raise ValueError(f"Unexpected archive layout: {name}")


def _migrate(store, name, apply):
    original, archive = store.directory_path(name), store.archive_path(name)
    work = store.root / f".{name}.volume-archive-work"
    retired = work / "original"
    if any(path.is_symlink() for path in (original, archive, work, retired)):
        raise ValueError(f"Unexpected checkpoint link: {name}")
    if original.exists():
        record = (original / "complete.json").read_bytes()
        manifest = json.loads(record)
        group, array = _read_directory(original)
        entries, size = _inventory(original, array)
        if set(manifest["arrays"]) != {"volume"} or array.ndim != 3:
            raise ValueError(f"Not a completed volume checkpoint: {name}")
        spec = volume_checkpoint_spec(array.shape, array.dtype)
        print(f"{name}: {entries:,} entries, {_gigabytes(size)} stored, "
              f"{_gigabytes(prod(array.shape) * array.dtype.itemsize)} raw, "
              f"new chunks {spec['chunks']}, shards {spec['shards']}", flush=True)
    elif archive.is_file():
        record = None
        print(f"{name}: archive already present ({_gigabytes(archive.stat().st_size)})", flush=True)
    else:
        raise FileNotFoundError(f"Checkpoint does not exist: {name}")
    if not apply:
        return

    start = monotonic()
    if retired.exists() and original.exists():
        raise ValueError(f"Two original checkpoint directories exist: {name}")
    if archive.exists():
        print(f"  Verifying existing archive for {name}", flush=True)
        _verify_archive(store, name, record)
        if original.exists() and _array_hash(array) != manifest["arrays"]["volume"]["sha256"]:
            raise ValueError(f"Original checksum mismatch: {name}")
    else:
        store.open_stage(name)  # Check original completion identity and its Zarr metadata.
        work.mkdir(exist_ok=True)
        staged = StageStore(work)
        candidate = staged.archive_path(name)
        candidate.unlink(missing_ok=True)
        try:
            _write_archive(candidate, original, group, array, record)
            print(f"  Verifying the complete voxel checksum for {name}", flush=True)
            _verify_archive(staged, name, record)
            os.link(candidate, archive)  # Publish the verified inode without overwriting another file.
            _sync(store.root)
        finally:
            candidate.unlink(missing_ok=True)

    # The published file and already verified candidate are the same inode.
    # Confirm the ordinary StageStore lookup follows the archive before retiring the directory.
    with closing(store.open_stage(name).store):
        if store.stage_path(name) != archive:
            raise ValueError(f"Archive not selected by checkpoint lookup: {name}")
    if original.exists():
        work.mkdir(exist_ok=True)
        original.rename(retired)
        _sync(work)
        _sync(store.root)
    if retired.exists():
        shutil.rmtree(retired)
        _sync(work)
    if work.exists():
        # After an interruption, a temporary hard link may remain alongside the archive.
        (work / archive.name).unlink(missing_ok=True)
        work.rmdir()
        _sync(store.root)
    print(f"  Verified and published {archive.name} ({_gigabytes(archive.stat().st_size)}) "
          f"in {monotonic() - start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("stages", nargs="*", help="Logical checkpoint names")
    parser.add_argument("--apply", action="store_true", help="Publish archives and retire verified directories")
    args = parser.parse_args()
    run = args.run_directory.expanduser().resolve(strict=True)
    checkpoints = run / "checkpoints"
    if checkpoints.is_symlink() or not checkpoints.is_dir():
        parser.error(f"Expected a checkpoint directory at {checkpoints}")
    if args.apply and not args.stages:
        parser.error("Supply the checkpoint names to migrate with --apply")
    store = StageStore(checkpoints)
    names = args.stages or sorted({path.name.removesuffix(ARCHIVE_SUFFIX)
                                  for path in checkpoints.iterdir()})
    names = [name for name in names if name.startswith(VOLUME_PREFIXES)] if not args.stages else names
    if any(not name.startswith(VOLUME_PREFIXES) for name in names):
        parser.error("Choose reconstruction, volume crop, or volume postprocessing checkpoints")
    print(f"Filesystem available: {_gigabytes(shutil.disk_usage(checkpoints).free)}; "
          "one temporary archive per checkpoint (user quotas may differ)", flush=True)
    if args.apply:
        with _run_lock(run):
            for name in names:
                _migrate(store, name, True)
    else:
        for name in names:
            _migrate(store, name, False)


if __name__ == "__main__":
    main()
