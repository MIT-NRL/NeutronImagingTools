import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from neutron_imaging_tools import reconstruction
from neutron_imaging_tools.reconstruction import (
    reconstruct_leap_chunk,
    run_leap_iterative_method,
)


class FakeFilterSequence:
    def __init__(self, model, beta=0.1):
        self.beta = beta
        self.filters = [SimpleNamespace(leapct=model)]

    def count(self):
        return len(self.filters)


class FakeLeapModel:
    def __init__(self, num_z=7):
        self._num_z = num_z
        self._offset_z = 0.0
        self.received_filters = None
        self.center_col = 0.0
        self.tilt_degrees = 0.0
        self.converted = False

    def z_samples(self):
        return np.arange(self._num_z, dtype=np.float32)

    def copy_parameters(self, other):
        self._num_z = other._num_z
        self._offset_z = other._offset_z

    def set_numZ(self, num_z):
        self._num_z = int(num_z)

    def set_centerCol(self, center_col):
        self.center_col = float(center_col)

    def set_default_volume(self):
        return None

    def convert_to_modularbeam(self):
        self.converted = True

    def rotate_detector(self, tilt_degrees):
        self.tilt_degrees = float(tilt_degrees)

    def FBP_slice(self, projections, islice, coord):
        return np.full((4, 4), self.tilt_degrees, dtype=np.float32)

    def get_offsetZ(self):
        return self._offset_z

    def set_offsetZ(self, offset_z):
        self._offset_z = float(offset_z)

    def get_z0(self):
        return 0.0

    def rowRangeNeededForBackprojection(self):
        return (0, 1)

    def cropProjections(self, row_range, col_range, projections):
        return projections.copy()

    def allocate_volume(self):
        return np.zeros((self._num_z, 4, 4), dtype=np.float32)

    def FBP(self, projections, reconstruction):
        reconstruction.fill(1.0)
        return reconstruction

    def RWLS(
        self,
        projections,
        reconstruction,
        num_iter,
        filters,
        *,
        preconditioner=None,
        **kwargs,
    ):
        self.received_filters = filters
        reconstruction += 2.0
        return reconstruction

    def MLTR(
        self,
        projections,
        reconstruction,
        num_iter,
        *,
        numSubsets=1,
        filters=None,
        **kwargs,
    ):
        self.received_filters = filters
        return reconstruction

    def ASDPOCS(
        self,
        projections,
        *,
        f,
        numIter,
        numSubsets,
        numTV,
        filters=None,
        **kwargs,
    ):
        self.received_filters = filters
        return f

    def SIRT(self, projections, *, f, numIter, mask=None, **kwargs):
        return f


def recording_filter_factory(seen_models):
    def make_filters(active_model):
        seen_models.append(active_model)
        return FakeFilterSequence(active_model)

    return make_filters


class LeapFilterFactoryTests(unittest.TestCase):
    def test_iterative_filter_factory_receives_active_model(self):
        for method in ("RWLS", "MLTR", "ASDPOCS"):
            with self.subTest(method=method):
                model = FakeLeapModel()
                seen_models = []
                make_filters = recording_filter_factory(seen_models)

                reconstruction = np.zeros((3, 4, 4), dtype=np.float32)
                run_leap_iterative_method(
                    model,
                    np.zeros((5, 3, 4), dtype=np.float32),
                    reconstruction,
                    method=method,
                    num_iter=1,
                    filters=make_filters,
                )

                self.assertEqual(seen_models, [model])
                self.assertIs(
                    model.received_filters.filters[0].leapct,
                    model,
                )

    def test_chunk_filter_factory_binds_to_internal_cropped_model(self):
        fake_leap = SimpleNamespace(tomographicModels=FakeLeapModel)

        parent_model = FakeLeapModel(num_z=7)
        seen_models = []

        def make_filters(chunk_model):
            seen_models.append(chunk_model)
            return FakeFilterSequence(chunk_model)

        with patch.dict(sys.modules, {"leapctype": fake_leap}):
            result = reconstruct_leap_chunk(
                parent_model,
                np.zeros((5, 7, 4), dtype=np.float32),
                slice_start=2,
                chunk_size=1,
                pad_each=1,
                iterative_method="RWLS",
                num_iter=1,
                filters=make_filters,
                keep_fbp=True,
            )

        self.assertEqual(seen_models, [result.model])
        self.assertIsNot(result.model, parent_model)
        self.assertIs(
            result.model.received_filters.filters[0].leapct,
            result.model,
        )
        self.assertEqual(result.recon.shape, (3, 4, 4))
        self.assertEqual(result.recon_core.shape, (1, 4, 4))
        np.testing.assert_array_equal(result.fbp_recon, 1.0)
        np.testing.assert_array_equal(result.recon, 3.0)

    def test_chunk_can_retain_one_fbp_preview_without_copying_volume(self):
        fake_leap = SimpleNamespace(tomographicModels=FakeLeapModel)
        parent_model = FakeLeapModel(num_z=7)

        with patch.dict(sys.modules, {"leapctype": fake_leap}):
            result = reconstruct_leap_chunk(
                parent_model,
                np.zeros((5, 7, 4), dtype=np.float32),
                slice_start=2,
                chunk_size=3,
                pad_each=1,
                iterative_method="RWLS",
                num_iter=1,
                fbp_preview_slice=3,
            )

        self.assertIsNone(result.fbp_recon)
        self.assertEqual(result.fbp_preview.shape, (4, 4))
        self.assertEqual(result.fbp_preview_slice, 3)
        np.testing.assert_array_equal(result.fbp_preview, 1.0)
        np.testing.assert_array_equal(result.recon, 3.0)

    def test_prebuilt_filter_bound_to_different_model_is_rejected(self):
        active_model = FakeLeapModel()
        other_model = FakeLeapModel()

        with self.assertRaisesRegex(ValueError, "bound to a different model"):
            run_leap_iterative_method(
                active_model,
                np.zeros((5, 3, 4), dtype=np.float32),
                np.zeros((3, 4, 4), dtype=np.float32),
                method="RWLS",
                num_iter=1,
                filters=FakeFilterSequence(other_model),
            )

    def test_geometry_diagnostic_isolates_tilt_on_one_slice(self):
        model = FakeLeapModel(num_z=7)
        info = reconstruction.LeapGeometryInfo(model=model)
        data = SimpleNamespace(projections=np.zeros((5, 7, 4), dtype=np.float32))

        with tempfile.TemporaryDirectory() as directory, patch.object(
            reconstruction,
            "create_leap_model_from_data",
            return_value=info,
        ), patch.object(
            reconstruction,
            "estimate_leap_center_and_tilt",
            return_value=(2.5, 1.25),
        ):
            result = reconstruction.prepare_leap_geometry(
                data,
                diagnostics_dir=directory,
            )

            diagnostic_path = Path(directory) / "08_geometry_tilt_comparison.png"
            self.assertTrue(diagnostic_path.is_file())
            self.assertGreater(diagnostic_path.stat().st_size, 0)

        self.assertIs(result.model, model)
        self.assertEqual(result.center_col, 2.5)
        self.assertEqual(result.tilt_degrees, 1.25)
        self.assertTrue(model.converted)
        self.assertEqual(model.tilt_degrees, 1.25)

    def test_fbp_does_not_evaluate_filter_factory(self):
        def fail_if_called(model):
            raise AssertionError("FBP must not construct iterative filters")

        reconstruction = np.zeros((3, 4, 4), dtype=np.float32)
        returned = run_leap_iterative_method(
            FakeLeapModel(),
            np.zeros((5, 3, 4), dtype=np.float32),
            reconstruction,
            method="FBP",
            num_iter=1,
            filters=fail_if_called,
        )

        self.assertIs(returned, reconstruction)

    def test_sirt_rejects_unused_regularization_filters(self):
        with self.assertRaisesRegex(ValueError, "SIRT does not accept"):
            run_leap_iterative_method(
                FakeLeapModel(),
                np.zeros((5, 3, 4), dtype=np.float32),
                np.zeros((3, 4, 4), dtype=np.float32),
                method="SIRT",
                num_iter=1,
                filters=lambda model: FakeFilterSequence(model),
            )


class PreprocessedTomographyCacheTests(unittest.TestCase):
    def test_cache_round_trip_is_memory_mapped_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "prepared.npy"
            data = reconstruction.TomographyData(
                projections=np.arange(24, dtype=np.float64).reshape(2, 3, 4),
                angles=np.array([0.0, 180.0], dtype=np.float32),
                tif_tags={"65040": "pixel size: 0.1"},
                white_shift=(1.5, -2.0),
            )
            metadata = {"inputs": {"scan": "example"}, "stripe": {"snr": 1.5}}

            written = reconstruction.save_preprocessed_tomography_cache(
                data,
                cache_path,
                metadata=metadata,
            )
            loaded = reconstruction.load_preprocessed_tomography_cache(
                cache_path,
                metadata=metadata,
            )

            self.assertEqual(written, cache_path)
            self.assertIsInstance(loaded.projections, np.memmap)
            self.assertEqual(loaded.projections.dtype, np.float32)
            np.testing.assert_array_equal(loaded.projections, data.projections)
            np.testing.assert_array_equal(loaded.angles, data.angles)
            self.assertEqual(loaded.white_shift, (1.5, -2.0))
            self.assertEqual(loaded.tif_tags["65040"], "pixel size: 0.1")

            with self.assertRaisesRegex(ValueError, "does not match"):
                reconstruction.load_preprocessed_tomography_cache(
                    cache_path,
                    metadata={"inputs": {"scan": "different"}},
                )

    def test_input_signature_tracks_selected_file_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            for filename in ("StackTomo000.tif", "StackTomo001.tif", "WhiteField.tif"):
                (data_dir / filename).write_bytes(b"test")
            config = {
                "data_dir": data_dir,
                "projection_pattern": "StackTomo*.tif",
                "white_pattern": "WhiteField*.tif",
                "dark_pattern": "DarkField*.tif",
                "skip_files": 2,
            }
            signature = reconstruction.tomography_input_signature(config)

            self.assertEqual(len(signature["files"]["projections"]), 1)
            self.assertEqual(len(signature["files"]["white_fields"]), 1)
            self.assertEqual(signature["files"]["dark_fields"], [])


if __name__ == "__main__":
    unittest.main()
