import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile

from neutron_imaging_tools import reconstruction


class FakeLeapModel:
    def __init__(self, num_z=7, num_y=4, num_x=5):
        self._num_z = int(num_z)
        self._num_y = int(num_y)
        self._num_x = int(num_x)
        self._offset_z = 0.0
        self._geometry = "PARALLEL"
        self._num_rows = int(num_z)

    def z_samples(self):
        return np.arange(self._num_z, dtype=np.float32)

    def get_numX(self):
        return self._num_x

    def get_numY(self):
        return self._num_y

    def get_numZ(self):
        return self._num_z

    def get_numTVneighbors(self):
        return 26

    def copy_parameters(self, other):
        self._num_z = other._num_z
        self._num_y = other._num_y
        self._num_x = other._num_x
        self._offset_z = other._offset_z
        self._geometry = other._geometry
        self._num_rows = other._num_rows

    def get_geometry(self):
        return self._geometry

    def convert_to_modularbeam(self):
        self._geometry = "MODULAR"

    def set_numZ(self, num_z):
        self._num_z = int(num_z)

    def get_offsetZ(self):
        return self._offset_z

    def set_offsetZ(self, offset_z):
        self._offset_z = float(offset_z)

    def get_z0(self):
        return 0.0

    def rowRangeNeededForBackprojection(self):
        return (0, 1)

    def cropProjections(self, row_range, col_range, projections):
        self._num_rows = row_range[1] - row_range[0] + 1
        # Model LEAP's geometry reset during cropRows, which must not move the
        # requested physical reconstruction slab or expand its volume again.
        self._num_z = self._num_rows
        self._offset_z = -1000.0
        return projections[:, row_range[0]:row_range[1] + 1].copy()

    def allocate_volume(self):
        if self._geometry == "PARALLEL" and self._num_z != self._num_rows:
            raise ValueError("Native PARALLEL requires numZ == numRows")
        return np.zeros(
            (self._num_z, self._num_y, self._num_x), dtype=np.float32
        )

    def FBP(self, projections, reconstruction):
        values = self._offset_z + np.arange(self._num_z, dtype=np.float32)
        reconstruction[:] = values[:, None, None]
        return reconstruction


class LeapVolumeReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeLeapModel()
        self.projections = np.zeros((3, 7, 5), dtype=np.float32)
        self.fake_leap = SimpleNamespace(tomographicModels=FakeLeapModel)

    def run_export(self, output_dir, **overrides):
        settings = {
            "output_dir": output_dir,
            "base_filename": "volume",
            "z_range": (1, 6),
            "xy_crop": (slice(1, 4), slice(1, 5)),
            "chunk_size": 2,
            "pad_each": 1,
            "progress": False,
        }
        settings.update(overrides)
        with patch.dict(sys.modules, {"leapctype": self.fake_leap}):
            return reconstruction.reconstruct_leap_volume(
                self.model,
                self.projections,
                **settings,
            )

    def test_chunk_preserves_physical_slab_after_crop_and_parallel_conversion(self):
        with patch.dict(sys.modules, {"leapctype": self.fake_leap}):
            result = reconstruction.reconstruct_leap_chunk(
                self.model, self.projections, slice_start=3, chunk_size=2, pad_each=1,
            )
        self.assertEqual(result.model.get_geometry(), "MODULAR")
        self.assertEqual(result.model.get_numZ(), 4)
        self.assertEqual(result.model.get_offsetZ(), 2.0)
        np.testing.assert_array_equal(result.recon[:, 0, 0], [2, 3, 4, 5])
        np.testing.assert_array_equal(result.recon_core[:, 0, 0], [3, 4])
        self.assertEqual(self.model.get_geometry(), "PARALLEL")
        self.assertEqual(self.model.get_numZ(), 7)
        self.assertEqual(self.model.get_offsetZ(), 0.0)

    def test_chunk_host_budget_accounts_for_all_required_detector_rows(self):
        with patch.dict(sys.modules, {"leapctype": self.fake_leap}), patch(
            "neutron_imaging_tools.preparation_memory.preparation_available_bytes", return_value=500
        ), patch.object(FakeLeapModel, "cropProjections") as crop:
            with self.assertRaisesRegex(MemoryError, "1 padded slices and 2 detector rows"):
                reconstruction.reconstruct_leap_chunk(
                    self.model, self.projections, slice_start=3, chunk_size=1, pad_each=0,
                    host_memory_budget_gb=1,
                )
        crop.assert_not_called()

    def test_fbp_host_budget_is_smaller_than_iterative_budget(self):
        options = dict(slice_start=3, chunk_size=1, pad_each=0, host_memory_budget_gb=1)
        with patch.dict(sys.modules, {"leapctype": self.fake_leap}), patch(
            "neutron_imaging_tools.preparation_memory.preparation_available_bytes", return_value=800
        ):
            result = reconstruction.reconstruct_leap_chunk(
                self.model, self.projections, **options,
            )
            self.assertEqual(result.recon_core.shape, (1, 4, 5))
            with self.assertRaises(MemoryError):
                reconstruction.reconstruct_leap_chunk(
                    self.model, self.projections, iterative_method="RWLS", num_iter=1, **options,
                )

    def test_exports_cropped_float32_slices_and_complete_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_export(directory)

            self.assertTrue(result.complete)
            self.assertEqual(result.output_shape, (5, 3, 4))
            self.assertEqual(result.total_chunks, 3)
            self.assertEqual(result.completed_chunks, 3)
            self.assertEqual(result.skipped_chunks, 0)
            self.assertIsNone(result.volume)

            output_dir = Path(directory)
            files = sorted(output_dir.glob("volume_[0-9][0-9][0-9][0-9].tif"))
            self.assertEqual([path.name for path in files], [
                "volume_0001.tif",
                "volume_0002.tif",
                "volume_0003.tif",
                "volume_0004.tif",
                "volume_0005.tif",
            ])
            for global_index, path in enumerate(files, start=1):
                image = tifffile.imread(path)
                self.assertEqual(image.shape, (3, 4))
                self.assertEqual(image.dtype, np.float32)
                np.testing.assert_array_equal(image, float(global_index))

            with result.manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
            self.assertEqual(manifest["status"], "complete")
            self.assertTrue(all(
                chunk["status"] == "complete" for chunk in manifest["chunks"]
            ))

    def test_resume_skips_valid_completed_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_export(directory)

            with patch.object(
                reconstruction,
                "reconstruct_leap_chunk",
                side_effect=AssertionError("completed chunks must be skipped"),
            ):
                resumed = self.run_export(directory)

            self.assertTrue(resumed.complete)
            self.assertEqual(resumed.skipped_chunks, 3)
            self.assertEqual(resumed.completed_chunks, 3)

    def test_resume_repeats_chunk_with_invalid_tiff(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_export(directory)
            invalid_path = Path(directory) / "volume_0003.tif"
            invalid_path.write_bytes(b"incomplete")

            original = reconstruction.reconstruct_leap_chunk
            resumed_calls = 0

            def count_resumed_chunks(*args, **kwargs):
                nonlocal resumed_calls
                resumed_calls += 1
                return original(*args, **kwargs)

            with patch.object(
                reconstruction,
                "reconstruct_leap_chunk",
                side_effect=count_resumed_chunks,
            ):
                resumed = self.run_export(directory)

            self.assertTrue(resumed.complete)
            self.assertEqual(resumed.skipped_chunks, 2)
            self.assertEqual(resumed_calls, 1)
            self.assertEqual(tifffile.imread(invalid_path).shape, (3, 4))

    def test_chunk_diagnostics_retain_only_middle_fbp_slices(self):
        with tempfile.TemporaryDirectory() as directory:
            diagnostics_dir = Path(directory) / "diagnostics"
            original = reconstruction.reconstruct_leap_chunk
            captured_results = []

            def capture_chunk_results(*args, **kwargs):
                self.assertFalse(kwargs["keep_fbp"])
                self.assertIsNotNone(kwargs["fbp_preview_slice"])
                result = original(*args, **kwargs)
                captured_results.append(result)
                return result

            with patch.object(
                reconstruction,
                "reconstruct_leap_chunk",
                side_effect=capture_chunk_results,
            ):
                result = self.run_export(
                    directory,
                    diagnostics_dir=diagnostics_dir,
                )

            diagnostic_files = sorted(
                (diagnostics_dir / "reconstruction").glob("chunk_????_z_*.png")
            )
            self.assertEqual(len(diagnostic_files), 3)
            self.assertEqual(result.diagnostics_dir, diagnostics_dir / "reconstruction")
            self.assertTrue(all(item.fbp_recon is None for item in captured_results))
            self.assertTrue(all(item.fbp_preview.ndim == 2 for item in captured_results))

            with result.manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
            self.assertTrue(all(
                chunk["diagnostic_metrics"] is not None
                for chunk in manifest["chunks"]
            ))
            self.assertTrue(all(
                chunk["diagnostic_metrics"]["full"]["rmse"] == 0.0
                for chunk in manifest["chunks"]
            ))
            boundary_path = (
                diagnostics_dir
                / "reconstruction"
                / "chunk_boundary_continuity.json"
            )
            with boundary_path.open("r", encoding="utf-8") as stream:
                boundary_diagnostics = json.load(stream)
            self.assertEqual(len(boundary_diagnostics["boundaries"]), 2)
            self.assertTrue(all(
                boundary["boundary_to_neighbor_ratio"] == 1.0
                for boundary in boundary_diagnostics["boundaries"]
            ))
            self.assertTrue(
                (
                    diagnostics_dir
                    / "reconstruction"
                    / "chunk_boundary_continuity.png"
                ).is_file()
            )

    def test_resume_repeats_only_chunk_with_missing_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            diagnostics_dir = Path(directory) / "diagnostics"
            first = self.run_export(directory, diagnostics_dir=diagnostics_dir)
            with first.manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
            missing_name = manifest["chunks"][1]["diagnostic_file"]
            (diagnostics_dir / "reconstruction" / missing_name).unlink()

            original = reconstruction.reconstruct_leap_chunk
            resumed_calls = 0

            def count_resumed_chunks(*args, **kwargs):
                nonlocal resumed_calls
                resumed_calls += 1
                return original(*args, **kwargs)

            with patch.object(
                reconstruction,
                "reconstruct_leap_chunk",
                side_effect=count_resumed_chunks,
            ):
                resumed = self.run_export(
                    directory,
                    diagnostics_dir=diagnostics_dir,
                )

            self.assertTrue(resumed.complete)
            self.assertEqual(resumed.skipped_chunks, 2)
            self.assertEqual(resumed_calls, 1)

    def test_resume_repeats_failed_chunk_and_continues(self):
        with tempfile.TemporaryDirectory() as directory:
            original = reconstruction.reconstruct_leap_chunk
            first_run_calls = 0

            def interrupt_second_chunk(*args, **kwargs):
                nonlocal first_run_calls
                first_run_calls += 1
                if first_run_calls == 2:
                    raise KeyboardInterrupt("simulated interruption")
                return original(*args, **kwargs)

            with patch.object(
                reconstruction,
                "reconstruct_leap_chunk",
                side_effect=interrupt_second_chunk,
            ), self.assertRaises(KeyboardInterrupt):
                self.run_export(directory)

            manifest_path = Path(directory) / "volume_progress.json"
            with manifest_path.open("r", encoding="utf-8") as stream:
                interrupted = json.load(stream)
            self.assertEqual(interrupted["status"], "interrupted")
            self.assertEqual(
                [chunk["status"] for chunk in interrupted["chunks"]],
                ["complete", "failed", "pending"],
            )

            resumed_calls = 0

            def count_resumed_chunks(*args, **kwargs):
                nonlocal resumed_calls
                resumed_calls += 1
                return original(*args, **kwargs)

            with patch.object(
                reconstruction,
                "reconstruct_leap_chunk",
                side_effect=count_resumed_chunks,
            ):
                resumed = self.run_export(directory)

            self.assertTrue(resumed.complete)
            self.assertEqual(resumed.skipped_chunks, 1)
            self.assertEqual(resumed_calls, 2)

    def test_resume_rejects_changed_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_export(directory)

            with self.assertRaisesRegex(ValueError, "does not match"):
                self.run_export(directory, pad_each=2)

    def test_resume_rejects_changed_projection_values(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_export(directory)
            self.projections[0, 0, 0] = 1
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.run_export(directory)

    def test_resume_recomputes_same_shape_tiff_with_modified_values(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_export(directory)
            path = Path(directory) / "volume_0003.tif"
            image = tifffile.imread(path)
            image[0, 0] += 100
            tifffile.imwrite(path, image)
            resumed = self.run_export(directory)
            self.assertEqual(resumed.skipped_chunks, 2)
            self.assertEqual(tifffile.imread(path)[0, 0], 3.)

    def test_resume_rejects_modified_chunk_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_export(directory)
            manifest = json.loads(result.manifest_path.read_text())
            manifest["chunks"][0]["keep_start"] += 1
            result.manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "invalid chunk plan"):
                self.run_export(directory)

    def test_export_disabled_returns_cropped_volume(self):
        with patch.dict(sys.modules, {"leapctype": self.fake_leap}):
            result = reconstruction.reconstruct_leap_volume(
                self.model,
                self.projections,
                z_range=(1, 6),
                xy_crop=(slice(1, 4), slice(1, 5)),
                chunk_size=2,
                pad_each=1,
                export_tiff=False,
                progress=False,
            )

        self.assertTrue(result.complete)
        self.assertIsNone(result.output_dir)
        self.assertIsNone(result.manifest_path)
        self.assertEqual(result.volume.shape, (5, 3, 4))
        for local_index, global_index in enumerate(range(1, 6)):
            np.testing.assert_array_equal(
                result.volume[local_index], float(global_index)
            )


if __name__ == "__main__":
    unittest.main()
