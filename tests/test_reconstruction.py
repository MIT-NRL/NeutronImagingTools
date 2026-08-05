import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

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

    def z_samples(self):
        return np.arange(self._num_z, dtype=np.float32)

    def copy_parameters(self, other):
        self._num_z = other._num_z
        self._offset_z = other._offset_z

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


if __name__ == "__main__":
    unittest.main()
