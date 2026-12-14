"""Known-coordinate phantoms exercise intensity, orientation and geometry signs."""

from concurrent.futures import CancelledError
import threading

import numpy as np
import pytest
from scipy import ndimage

from neutron_imaging_tools import advanced


def projections(width=96, height=45, center=None, slope=0.0):
    """Analytic parallel projections of three unequal Gaussian cylinders."""
    center = (width - 1) / 2 if center is None else center
    angles = np.arange(0, 360, 30, dtype=float)
    x = np.arange(width)[None, :]
    axis = center + slope * (np.arange(height)[:, None] - (height - 1) / 2)
    result = []
    for theta in np.radians(angles):
        attenuation = np.zeros((height, width))
        for cx, cy, sigma, amplitude in [(-12, 7, 3, .7), (9, -5, 5, .35), (2, 11, 2, .2)]:
            position = axis + cx * np.cos(theta) + cy * np.sin(theta)
            attenuation += amplitude * np.exp(-.5 * ((x - position) / sigma) ** 2)
        result.append(np.exp(-attenuation))
    return np.asarray(result, dtype=np.float32), angles


@pytest.mark.parametrize("width", [95, 96])
@pytest.mark.parametrize("offset", [-4.3, 0, 3.2])
def test_opposite_pair_pixel_center_convention(width, offset):
    expected = (width - 1) / 2 + offset
    data, angles = projections(width=width, center=expected)
    result = advanced.estimate_geometry(data, angles, method="phase_correlation")
    assert result["center"] == pytest.approx(expected, abs=.06)
    assert result["roll_deg"] == pytest.approx(0, abs=.02)


@pytest.mark.parametrize("slope", [-.08, .08])
def test_consensus_fits_signed_roll_and_physical_pitch(slope):
    data, angles = projections(center=49.2, slope=slope)
    result = advanced.estimate_geometry(data, angles, row_bands=9,
                                        pixel_width=2, pixel_height=1)
    assert result["center_col"] == pytest.approx(49.2, abs=.08)
    assert result["roll_deg"] == pytest.approx(np.degrees(np.arctan(slope * 2)), abs=.2)
    assert len(result["pairs"]) == 6
    assert len(result["residuals"]) == 54
    assert np.all(result["inliers"])


@pytest.mark.parametrize("roll", [-3, 3])
def test_independently_rotated_detector_images_recover_roll(roll):
    data, angles = projections(height=81, center=49.2)
    rotated = np.stack([ndimage.rotate(image, roll, reshape=False, order=1,
                                       mode="constant", cval=1) for image in data])
    result = advanced.estimate_geometry(rotated, angles, row_bands=9)
    assert result["center"] == pytest.approx(49.2, abs=.1)
    assert result["roll_deg"] == pytest.approx(roll, abs=.1)


def test_geometry_rejects_missing_opposites_and_constant_data():
    data, angles = projections()
    with pytest.raises(ValueError, match="180-degree"):
        advanced.estimate_geometry(data[:6], angles[:6])
    with pytest.raises(ValueError, match="informative"):
        advanced.estimate_geometry(np.ones_like(data), angles)


def test_consensus_clips_a_corrupted_pair_band():
    data, angles = projections(center=45.8, slope=.06)
    # Deliberate detector-local shift in one conjugate observation.
    data[6, :5] = ndimage.shift(data[6, :5], (0, 9), order=1, mode="constant", cval=1)
    result = advanced.estimate_geometry(data, angles, row_bands=9)
    assert result["center"] == pytest.approx(45.8, abs=.1)
    assert result["slope_px_per_row"] == pytest.approx(.06, abs=.005)
    assert not all(result["inliers"])


def test_geometry_masks_and_attenuation_domain():
    data, angles = projections(center=48.6)
    data[..., 0] = np.nan
    result = advanced.estimate_geometry(data, angles)
    assert result["center"] == pytest.approx(48.6, abs=.1)
    assert any("Invalid detector support" in text for text in result["warnings"])
    data, angles = projections(center=46.2)
    result = advanced.estimate_geometry(-np.log(data), angles, input_domain="attenuation")
    assert result["center"] == pytest.approx(46.2, abs=.1)


@pytest.mark.parametrize("roll", [-5, 5])
def test_resampling_straightens_axis_and_transforms_center(roll):
    height, width = 89, 100
    y, x = np.indices((height, width))
    expected_center = 52.3
    axis = expected_center + np.tan(np.radians(roll)) * (y - (height - 1) / 2)
    image = np.exp(-.5 * ((x - axis) / 2) ** 2).astype(np.float32)
    corrected, geometry = advanced.correct_detector_roll(image[None], roll, center=expected_center)
    expected_transformed = (width-1)/2 + (expected_center-(width-1)/2)*np.cos(np.radians(roll))
    assert geometry["center_col"] == pytest.approx(expected_transformed)
    assert np.isnan(corrected).any()
    assert not geometry["valid_mask"].all()
    centroids = []
    for profile in corrected[0, 10:-10]:
        valid = np.isfinite(profile)
        centroids.append(np.sum(x[0, valid] * profile[valid]) / np.sum(profile[valid]))
    assert np.mean(centroids) == pytest.approx(expected_transformed, abs=.03)
    assert np.ptp(centroids) < .04
    cropped, cropped_geometry = advanced.correct_detector_roll(image[None], roll,
        center=expected_center, crop=True)
    assert np.isfinite(cropped).all()
    assert cropped_geometry["valid_mask"].all()
    assert cropped_geometry["center_col"] == pytest.approx(
        expected_transformed - cropped_geometry["crop_offset"][1])


def test_zero_roll_preserves_exact_intensities_and_pixels():
    data, _ = projections()
    corrected, geometry = advanced.correct_detector_roll(data, 0)
    np.testing.assert_array_equal(corrected, data)
    assert geometry["valid_mask"].all()


@pytest.mark.parametrize("options", [{"pitch_deg": 2}, {"row_bands": 0},
    {"upsample_factor": 0}, {"max_pairs": 1.5}, {"pair_tolerance_deg": float("nan")},
    {"center_hint": float("inf")}, {"min_quality": 2}])
def test_geometry_rejects_unsupported_or_invalid_estimation_options(options):
    data, angles = projections()
    with pytest.raises(ValueError):
        advanced.estimate_geometry(data, angles, **options)


def test_resampling_anisotropic_pitch_straightens_axis():
    height, width = 80, 101
    roll, pixel_width, pixel_height = 6, 2, 1
    y, x = np.indices((height, width))
    slope = np.tan(np.radians(roll)) * pixel_height / pixel_width
    data = np.exp(-.5 * ((x - 50 - slope * (y - 39.5)) / 2) ** 2)[None]
    corrected, _ = advanced.correct_detector_roll(data, roll, pixel_width=pixel_width,
                                                   pixel_height=pixel_height)
    mid = corrected[0, 10:-10]
    weights = np.nan_to_num(mid)
    centroids = (weights * x[0]).sum(axis=1) / weights.sum(axis=1)
    assert np.ptp(centroids) < .04


def test_noop_is_copy_preserves_transmission_and_cancellation():
    data, _ = projections()
    output, diagnostics = advanced.preprocess_projections(data, {})
    np.testing.assert_array_equal(output, data)
    assert output is not data
    assert output.dtype == np.float32
    assert diagnostics["difference_rms"] == 0
    event = threading.Event()
    event.set()
    with pytest.raises(CancelledError):
        advanced.preprocess_projections(data, {}, cancel_event=event)


def test_sorting_removes_persistent_detector_stripe_without_scaling():
    data = np.full((20, 3, 25), 2.5, dtype=np.float32)
    data[:, :, 10] += .3
    output, diagnostics = advanced.preprocess_projections(data,
        {"ring_method": "sorting", "ring_params": {"size": 5}})
    np.testing.assert_allclose(output, 2.5)
    assert diagnostics["domain"] == "transmission"
    np.testing.assert_allclose(data[:, :, 10], 2.8)


@pytest.mark.parametrize("method", ["median", "bilateral", "nlm"])
def test_denoisers_preserve_constant_intensity_above_one(method):
    data = np.full((2, 16, 17), 2.3, dtype=np.float32)
    output, _ = advanced.preprocess_projections(data, {"denoise_method": method})
    np.testing.assert_allclose(output, data, atol=1e-5)


def test_optional_backend_operates_on_angle_column_sinograms(monkeypatch):
    calls = []

    def backend(sino, **params):
        calls.append((sino.shape, params))
        return sino + .01

    monkeypatch.setattr(advanced, "_backend", lambda method: backend)
    data = np.full((7, 3, 11), .7, dtype=np.float32)
    result, _ = advanced.preprocess_projections(data,
        {"ring_method": "bm3d", "ring_params": {"sigma_random": .02}})
    assert calls == [((7, 11), {"sigma_random": .02})] * 3
    np.testing.assert_allclose(result, .71)


def test_missing_backend_fails_explicitly(monkeypatch):
    def unavailable(name):
        raise ImportError("missing optional dependency")

    monkeypatch.setattr(advanced, "import_module", unavailable)
    capabilities = advanced.advanced_capabilities()
    assert capabilities["sorting"]["available"]
    assert not capabilities["bm3d"]["available"]
    with pytest.raises(ImportError, match="bm3d"):
        advanced.preprocess_projections(np.ones((3, 4, 5)), {"ring_method": "bm3d"})


@pytest.mark.parametrize("method,params", [
    ("fourier_wavelet", {"level": 2, "size": 1, "wavelet_name": "db2"}),
    ("fourier_svd", {}),
    ("bm3d", {"patch_size": 4, "step_size": 4, "search_window": 8,
               "max_matches": 4, "batch_size": 2, "sigma_random": .02}),
])
def test_installed_optional_backends_process_real_striped_sinograms(method, params):
    try:
        advanced._backend(method)
    except ImportError as exc:
        pytest.skip(str(exc))
    x = np.arange(48)[None, None, :]
    angle = np.arange(32)[:, None, None]
    data = ((1 - .25 * np.exp(-.5 * ((x-24-8*np.sin(angle/5))/3)**2))
            * np.ones((1, 2, 1))).astype(np.float32)
    data[..., 13] *= .9
    result, diagnostics = advanced.preprocess_projections(data,
        {"ring_method": method, "ring_params": params})
    assert result.shape == data.shape
    assert np.isfinite(result).all()
    assert diagnostics["difference_rms"] > 0
