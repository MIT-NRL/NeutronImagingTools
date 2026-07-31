import numpy as np

from neutron_imaging_tools.merging import (
    combine_images,
    mad_adaptive_average,
    mad_average,
)


def test_named_methods_and_single_image():
    stack = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)

    np.testing.assert_allclose(
        combine_images(stack, method="mean"),
        np.mean(stack, axis=0),
    )
    np.testing.assert_allclose(
        combine_images(stack, method="median"),
        np.median(stack, axis=0),
    )

    image = stack[0]
    np.testing.assert_array_equal(
        combine_images(image, method="mad_adaptive"),
        image,
    )


def test_mad_rejects_a_transient_outlier():
    rng = np.random.default_rng(17)
    yy, xx = np.indices((21, 23), dtype=np.float32)
    clean = 1000.0 + 2.0 * yy + 3.0 * xx
    stack = clean + rng.normal(0.0, 0.25, (7, *clean.shape)).astype(np.float32)
    stack[1, 10, 12] += 5000.0

    arithmetic_mean = np.mean(stack, axis=0)
    combined, diagnostics = mad_average(
        stack,
        clip_sigma=8.0,
        return_diagnostics=True,
    )

    assert abs(combined[10, 12] - clean[10, 12]) < 1.0
    assert abs(arithmetic_mean[10, 12] - clean[10, 12]) > 500.0
    assert diagnostics["accepted_count"][10, 12] == 6


def test_robust_windows_do_not_spatially_blur_a_registered_edge():
    edge = np.zeros((25, 25), dtype=np.float32)
    edge[:, 12:] = 1000.0
    stack = np.repeat(edge[None, ...], 5, axis=0)

    np.testing.assert_allclose(mad_average(stack), edge, atol=1e-5)
    np.testing.assert_allclose(mad_adaptive_average(stack), edge, atol=1e-5)


def test_adaptive_edge_guard_uses_the_temporal_median():
    yy, xx = np.indices((31, 31), dtype=np.float32)
    base = 100.0 + 900.0 / (1.0 + np.exp(-(xx - 15.0)))
    offsets = np.array([-0.2, -0.1, 0.0, 0.1, 0.2], dtype=np.float32)
    stack = np.stack([base + offset for offset in offsets])

    combined, diagnostics = mad_adaptive_average(
        stack,
        edge_threshold_sigma=0.01,
        instability_ratio=0.01,
        return_diagnostics=True,
    )

    guard = diagnostics["edge_guard_mask"]
    assert np.any(guard)
    np.testing.assert_array_equal(
        combined[guard],
        diagnostics["temporal_median"][guard],
    )


def test_unknown_method_has_a_clear_error():
    stack = np.ones((3, 5, 5), dtype=np.float32)
    try:
        combine_images(stack, method="local_sd_weighted")
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("Unknown method should raise ValueError")

    assert "mad" in message
    assert "mad_adaptive" in message
