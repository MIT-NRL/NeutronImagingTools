import numpy as np
import pytest

from neutron_imaging_tools.filtering import (
    estimate_outlier_threshold,
    remove_outliers,
)


def test_automatic_threshold_reports_robust_noise_scale():
    rng = np.random.default_rng(4)
    stack = rng.normal(1000.0, 3.0, (5, 41, 43)).astype(np.float32)
    stack[0, 20, 20] += 1000.0

    threshold, diagnostics = estimate_outlier_threshold(
        stack,
        sigma_multiplier=8.0,
        return_diagnostics=True,
    )

    assert threshold > 0
    assert diagnostics["noise_sigma"] > 0
    assert threshold == 8.0 * diagnostics["noise_sigma"]
    assert diagnostics["frame_indices"].size == 5


def test_one_pass_filter_removes_bright_and_dark_outliers_only():
    edge = np.full((25, 27), 100.0, dtype=np.float32)
    edge[:, 14:] = 500.0
    corrupted = edge.copy()
    corrupted[8, 6] = 1000.0
    corrupted[18, 20] = -500.0

    filtered, diagnostics = remove_outliers(
        corrupted,
        dif=100.0,
        backend="scipy",
        return_diagnostics=True,
    )

    np.testing.assert_array_equal(filtered, edge)
    assert diagnostics["changed_fraction_per_image"][0] == 2 / edge.size
    assert diagnostics["bright_fraction_per_image"][0] == 1 / edge.size
    assert diagnostics["dark_fraction_per_image"][0] == 1 / edge.size


def test_stack_filter_does_not_mix_projection_angles():
    stack = np.stack(
        [np.full((17, 19), value, dtype=np.float32) for value in (10, 20, 30)]
    )
    stack[0, 8, 8] = 1000.0
    stack[1, 9, 9] = -1000.0

    filtered = remove_outliers(stack, dif=100.0, backend="scipy")

    np.testing.assert_array_equal(filtered[0], 10.0)
    np.testing.assert_array_equal(filtered[1], 20.0)
    np.testing.assert_array_equal(filtered[2], 30.0)


def test_opencv_and_scipy_match_for_interior_sparse_outliers():
    pytest.importorskip("cv2", reason="OpenCV is an optional filtering backend")

    rng = np.random.default_rng(11)
    image = rng.normal(1000.0, 2.0, (101, 103)).astype(np.float32)
    image[30, 40] += 500.0
    image[70, 80] -= 500.0

    opencv = remove_outliers(image, dif=50.0, backend="opencv")
    scipy = remove_outliers(image, dif=50.0, backend="scipy")

    np.testing.assert_array_equal(opencv[2:-2, 2:-2], scipy[2:-2, 2:-2])


def test_auto_threshold_removes_a_persistent_detector_pixel():
    image = np.full((31, 33), 5000.0, dtype=np.float32)
    image[15, 16] = 1000.0

    filtered, diagnostics = remove_outliers(
        image,
        dif="auto",
        return_diagnostics=True,
    )

    np.testing.assert_array_equal(filtered, 5000.0)
    assert diagnostics["changed_fraction"] == 1 / image.size
