"""Transient full-scan stages with the same validation and hashes as disk stages."""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from .workflow import StageStore, StageWriter, _check_cancel, canonical_json


class _MemoryWriter(StageWriter):
    def _create_group(self, zarr):
        return zarr.open_group(store=zarr.storage.MemoryStore(), mode="w", zarr_format=3)

    def _publish(self, manifest):
        _check_cancel(self.cancel_event)
        self.store.add(self.name, (manifest, self.group, self.store.specs[self.name]))
        self._closed = True
        return self.path


class RamPreparation(StageStore):
    """Private run directory for the lock and stage markers. Arrays live in RAM."""

    def __init__(self):
        self._temp = TemporaryDirectory(prefix="tomography-ram-")
        super().__init__(Path(self._temp.name) / "checkpoints")
        self.stages = {}
        self.specs = {}

    def add(self, name, entry):
        self.stage_path(name).mkdir()
        self.stages[name] = entry

    def create_stage(self, name, arrays, metadata, parent=None, cancel_event=None, *, archive=False):
        from .workflow_runner import check_preparation_memory, _BUDGET
        size = sum(int(np.prod(spec["shape"])) * np.dtype(spec["dtype"]).itemsize
                   for spec in arrays.values())
        check_preparation_memory(size, _BUDGET.active["memory_gb"], f"RAM checkpoint {name}")
        self.specs[name] = arrays
        return _MemoryWriter(self, name, arrays, metadata, parent, cancel_event)

    def manifest(self, name):
        return self.stages[name][0]

    def open_stage(self, name, *, verify_data=False, expected_metadata=None, parent=None):
        manifest, group, _ = self.stages[name]
        if parent is not None and manifest["parent"] != self._parent_identity(parent):
            raise ValueError(f"RAM stage {name} parent mismatch")
        if expected_metadata is not None and canonical_json(expected_metadata) != canonical_json(manifest["metadata"]):
            raise ValueError(f"RAM stage {name} settings mismatch")
        return group

    def transfer(self, destination, name, metadata, parent):
        """Only inherit a stage after the runner checks current TIFFs and upstream stages."""
        from .workflow_runner import _stage_matches
        if name not in self.stages:
            return None
        manifest, group, specs = self.stages[name]
        if (manifest["parent"] != destination._parent_identity(parent)
                or not _stage_matches(name, manifest["metadata"], metadata, self.root.parent)):
            return None
        if isinstance(destination, RamPreparation):
            destination.add(name, self.stages[name])
            return group
        progress, cancel = destination.ram_callbacks
        writer = destination.create_stage(name, specs, manifest["metadata"], parent, cancel)
        try:
            for key in specs:
                array = group[key]
                if array.ndim < 3:
                    writer.write_block(key, Ellipsis, array[:])
                    continue
                for i in range(array.shape[0]):
                    _check_cancel(cancel)
                    if progress:
                        progress(0.05, f"Saving RAM {name} · projection {i + 1}/{array.shape[0]}")
                    writer.write_block(key, (i, slice(None), slice(None)), array[i])
            writer.finalize()
        except BaseException:
            writer.abort()
            raise
        if destination.manifest(name)["identity"] != manifest["identity"]:
            raise ValueError(f"RAM checkpoint {name} changed during transfer")
        return destination.open_stage(name)
