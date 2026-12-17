"""Radiography may omit an acquired dark reference without inventing provenance."""

import unittest

import numpy as np

from neutron_imaging_tools.normalization import normalize
from neutron_imaging_tools.radiography import process_radiography_groups


class OptionalDarkTests(unittest.TestCase):
    def test_dose_normalization_uses_counts_before_white_division(self):
        shape = (7, 9)
        white = np.full(shape, 110., dtype=np.float32)
        dark = np.full(shape, 10., dtype=np.float32)
        sample = np.full(shape, 35., dtype=np.float32)
        sample[:2, :2] = [[60, 110], [60, 110]]
        white[:2, :2] = [[110, 210], [110, 210]]
        result = process_radiography_groups(
            {"sample": {"images": sample}}, white=white, dark=dark,
            gamma_filter=False, return_transmission=True, return_attenuation=True,
            dose_norm_window={"xstart": 0, "ystart": 0, "xwidth": 2, "yheight": 2},
            show_progress=False,
        )["sample"]
        np.testing.assert_allclose(result["transmission"][:2, :2], 1.)
        np.testing.assert_allclose(result["transmission"][2:, 2:], .5)
        np.testing.assert_allclose(result["attenuation"][2:, 2:], -np.log(.5))
        self.assertTrue(result["processing"]["dose_normalization"])

    def test_before_combine_filters_single_2d_image_and_references(self):
        shape = (9, 11)
        sample = np.full(shape, 50., dtype=np.float32)
        white = np.full(shape, 100., dtype=np.float32)
        sample[4, 4], white[6, 6] = 500, 1000
        result = process_radiography_groups(
            {"sample": {"images": sample}}, white=white,
            gamma_stage="before_combine", white_gamma_stage="before_combine",
            gamma_kwargs={"size": 3, "dif": 100, "backend": "scipy"},
            return_transmission=True, show_progress=False,
        )["sample"]
        np.testing.assert_allclose(result["transmission"], .5)

    def test_invalid_detector_pixels_are_locally_repaired_before_attenuation(self):
        sample = np.full((9, 11), 50., dtype=np.float32)
        white = np.full(sample.shape, 100., dtype=np.float32)
        sample[2, 2] = -np.inf
        white[4, 4] = np.nan
        result = process_radiography_groups(
            {"sample": {"images": sample}}, white=white,
            return_transmission=True, return_attenuation=True, show_progress=False,
        )["sample"]
        np.testing.assert_allclose(result["transmission"], .5)
        np.testing.assert_allclose(result["attenuation"], -np.log(.5))

    def test_normalize_omitted_dark_and_supplied_dark(self):
        projection = np.array([[30.0, 60.0]])
        white = np.array([[100.0, 120.0]])
        dark = np.array([[10.0, 20.0]])
        np.testing.assert_allclose(normalize(projection, white), projection / white)
        np.testing.assert_allclose(normalize(projection, white, None), projection / white)
        np.testing.assert_allclose(
            normalize(projection, white, dark), (projection - dark) / (white - dark),
        )

    def test_radiography_omitted_dark_matches_supplied_zero_with_clear_metadata(self):
        shape = (7, 9)
        groups = {"sample": {"images": np.full((3, *shape), 50.0)}}
        options = {
            "white": np.full((3, *shape), 100.0),
            "return_transmission": True,
            "return_attenuation": True,
            "show_progress": False,
        }
        omitted = process_radiography_groups(groups, **options)["sample"]
        supplied = process_radiography_groups(
            groups, dark=np.zeros((3, *shape)), **options,
        )["sample"]
        np.testing.assert_allclose(omitted["transmission"], 0.5)
        np.testing.assert_allclose(omitted["attenuation"], -np.log(0.5))
        np.testing.assert_array_equal(omitted["transmission"], supplied["transmission"])
        for key in ("combine", "white_combine", "dark_combine"):
            self.assertEqual(omitted["processing"][key], "mad_adaptive")
        self.assertFalse(omitted["processing"]["dark_correction_applied"])
        self.assertEqual(omitted["processing"]["normalization_formula"], "sample / white")
        self.assertTrue(supplied["processing"]["dark_correction_applied"])
        self.assertEqual(
            supplied["processing"]["normalization_formula"],
            "(sample - dark) / (white - dark)",
        )

    def test_radiography_acquired_dark_is_subtracted(self):
        shape = (7, 9)
        result = process_radiography_groups(
            {"sample": {"images": np.full((3, *shape), 60.0)}},
            white=np.full((3, *shape), 110.0),
            dark=np.full((3, *shape), 10.0),
            return_transmission=True, show_progress=False,
        )["sample"]
        np.testing.assert_allclose(result["transmission"], 0.5)
        self.assertTrue(result["processing"]["dark_correction_applied"])

    def test_combined_only_output_does_not_claim_dark_correction(self):
        result = process_radiography_groups(
            {"sample": {"images": np.full((2, 7, 9), 50.0)}},
            dark=np.full((7, 9), 10.0), show_progress=False,
        )["sample"]
        self.assertFalse(result["processing"]["dark_correction_applied"])
        self.assertIsNone(result["processing"]["normalization_formula"])


if __name__ == "__main__":
    unittest.main()
