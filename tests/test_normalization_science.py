"""Detector-count normalization and dose correction use safe floating arithmetic."""

import numpy as np
import pytest

from neutron_imaging_tools.normalization import normalize, normalize_dose, normalize_roi


def test_unsigned_dark_subtraction_cannot_wrap_and_bad_references_are_nan():
    sample = np.array([[5, 20, 40, 10]], dtype=np.uint16)
    white = np.array([[100, 10, 5, 110]], dtype=np.uint16)
    dark = np.full(sample.shape, 10, dtype=np.uint16)
    result = normalize(sample, white, dark)
    np.testing.assert_allclose(result[0, [0, 3]], [-5 / 90, 0])
    assert np.isnan(result[0, 1:3]).all()
    assert np.issubdtype(result.dtype, np.floating)


def test_nonfinite_inputs_and_zero_or_negative_denominators_remain_missing():
    result = normalize([[np.inf, 5, 5, 5, 1e-12]], [[100, np.nan, 0, -1, 2e-12]])
    assert np.isnan(result[0, :4]).all()
    assert result[0, 4] == .5


def test_normalize_accepts_lists_and_broadcasts_dark_without_unsigned_wrap():
    np.testing.assert_allclose(normalize([[5, 25]], [100, 100], [10, 10]), [[-5/90, 15/90]])


def test_dose_uses_paired_finite_positive_white_pixels():
    projection = np.array([[50., 100.], [999., 999.]])
    white = np.array([[100., 200.], [np.nan, -1.]])
    window = {"xstart": 0, "ystart": 0, "xwidth": 2, "yheight": 2}
    result = normalize_dose(projection, white, window)
    np.testing.assert_allclose(result[:1], [[100, 200]])


def test_roi_clips_negative_start_without_wrapping_and_rejects_empty_or_zero():
    image = np.array([[2., 4., 50.], [6., 8., 50.]])
    window = {"xstart": -1, "ystart": -1, "xwidth": 3, "yheight": 3}
    np.testing.assert_allclose(normalize_roi(image, window), image / 5.)
    with pytest.raises(ValueError, match="overlap"):
        normalize_roi(image, {**window, "xstart": 20})
    with pytest.raises(ValueError, match="positive"):
        normalize_roi(np.zeros((2, 2)), window)


def test_processing_repairs_only_missing_with_original_local_support():
    from neutron_imaging_tools.normalization import normalize_for_processing
    sample = np.arange(49, dtype=np.float32).reshape(7, 7) - 5
    white = np.full((7, 7), 10, dtype=np.float32)
    white[3, 3:5] = [0, -1]
    baseline = normalize(sample, white)
    repaired, info = normalize_for_processing(sample, white, return_diagnostics=True)
    valid = np.isfinite(baseline)
    np.testing.assert_array_equal(repaired[valid], baseline[valid])
    for row, col in [(3, 3), (3, 4)]:
        local = baseline[row-2:row+3, col-2:col+3]
        assert repaired[row, col] == np.median(local[np.isfinite(local)])
    assert info['invalid_reference_pixels'] == 2
    assert info['repaired_nonfinite_pixels'] == 2
    assert info['frames'][0]['repaired_positions'] == [[3, 3], [3, 4]]


def test_processing_rejects_unsupported_missing_regions_without_cascading():
    from neutron_imaging_tools.normalization import normalize_for_processing
    white = np.ones((9, 9))
    white[1:8, 1:8] = 0
    with pytest.raises(ValueError, match='no finite support'):
        normalize_for_processing(np.ones_like(white), white)
    with pytest.raises(ValueError, match='no finite support'):
        normalize_for_processing(np.ones((3, 3)), np.zeros((3, 3)))


def test_processing_never_mixes_frames():
    from neutron_imaging_tools.normalization import normalize_for_processing
    samples = np.stack([np.ones((5, 5)), np.full((5, 5), 9.)])
    white = np.ones((5, 5))
    white[2, 2] = 0
    result = normalize_for_processing(samples, white)
    assert result[0, 2, 2] == 1
    assert result[1, 2, 2] == 9
