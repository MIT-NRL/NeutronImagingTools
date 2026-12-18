"""Numerical and workflow checks for joint rigid alignment."""

import numpy as np
import pytest
from neutron_imaging_tools import workflow_runner as runner
from neutron_imaging_tools.rigid_geometry import register_detector
from neutron_imaging_tools.workflow import StageStore, default_recipe, save_recipe


def phantom(n=64, w=40):
    pytest.importorskip("numba")
    from neutron_imaging_tools.rigid_alignment import _frames, _rays

    rng = np.random.default_rng(43)
    z, y, x = np.indices((w + 4,) * 3)
    v = np.zeros_like(x, "f")
    for _ in range(14):
        a, b, c = rng.uniform(-w / 4, w / 4, 3) + w / 2 + 1
        v += 0.08 * np.exp(-((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) / rng.uniform(4, 16))
    v[[0, -1]] = 0
    v[:, [0, -1]] = 0
    v[:, :, [0, -1]] = 0
    theta = np.arange(n) * np.pi / n
    pose = rng.uniform(-1, 1, (n, 5)) * np.array([1.2, 1.2, 0.03, 0.03, 0.03])
    f = _frames(theta, pose, ((w - 1) / 2,) * 2, 1.0, 0.0)
    p = _rays(v, f, np.zeros((n, w, w), "f"), np.ones((w, w), "f"), False, False)[0]
    return v, theta, pose, p


def test_pose_jacobian_and_matched_adjoint():
    v, t, a, p = phantom(10, 24)
    from neutron_imaging_tools.rigid_alignment import _frames, _rays

    v = v.astype("d")
    b = np.random.default_rng(0).normal(size=p.shape)
    mask = np.ones(p.shape[1:])

    def evaluate(x):
        f = _frames(t, x, (11.5, 11.5), 1.15, 0.05)
        return _rays(v, f, b, mask, True, False)[:2]

    prediction, grad = evaluate(a)
    f = _frames(t, a, (11.5, 11.5), 1.15, 0.05)
    back = _rays(v, f, b, mask, False, True)[2].sum(0)
    np.testing.assert_allclose(np.sum(v * back), np.sum(prediction * b), rtol=1e-5)
    for k in range(5):
        delta = np.zeros_like(a)
        delta[0, k] = 1e-8
        diff = (evaluate(a + delta)[0] - evaluate(a - delta)[0]) / 2e-8
        np.testing.assert_allclose(
            grad[0, k], np.sum(diff * (prediction - b)), rtol=1e-4, atol=1e-4
        )


def test_asymmetric_phantom_recovers_all_pose_components():
    _, t, a, p = phantom()
    from neutron_imaging_tools.rigid_alignment import fit_rigid_alignment

    fit = fit_rigid_alignment(p, np.rad2deg(t), 19.5, size=40, outer=10, inner=5, pose_steps=5)
    result = np.asarray(fit["poses"])
    result[:, 2:] = np.deg2rad(result[:, 2:])
    assert (np.std(result - a, axis=0) < 0.75 * np.std(a, axis=0)).all()
    assert fit["history"][-1][-1] < 0.02 * fit["history"][0][0]


def test_detector_translation_sign():
    img = np.zeros((15, 21), "f")
    img[5, 12] = 1
    fit = {"poses": [[2, -2, 0, 0, 0]], "center": 10, "aspect": 1, "roll_deg": 0.0}
    assert register_detector(img, fit, 0)[7, 10] == 1


@pytest.fixture
def case(tmp_path):
    _, t, a, p = phantom()
    theta = np.rad2deg(t)
    a[:, 2:] = np.rad2deg(a[:, 2:])
    fit = {
        "version": 1,
        "shape": list(p.shape),
        "angles_deg": theta.tolist(),
        "poses": a.tolist(),
        "center": 19.5,
        "roll_deg": 0.0,
        "aspect": 1.0,
    }
    recipe = default_recipe()
    recipe["geometry"].update(center=19.5, pixel_size_mm=1.0)
    recipe["reconstruction"].update(num_iter=1, pad_each=3, chunk_size=8)
    save_recipe(recipe, tmp_path / "prepared-recipe.json")
    recipe["geometry"]["rigid_alignment"] = fit
    store = StageStore(tmp_path / "checkpoints")
    store.write_stage("preprocessed", {"projections": np.exp(-p), "angles_deg": theta}, {})
    return recipe, store


@pytest.mark.parametrize("method", ["FBP", "SIRT", "RWLS", "MLTR", "ASDPOCS"])
def test_leap_pose_preview(case, tmp_path, method):
    leap = pytest.importorskip("leapctype")
    if not leap.tomographicModels().number_of_gpus():
        pytest.skip("LEAP GPU required")
    recipe, store = case
    recipe["reconstruction"].update(backend="leap", method=method)
    trial = runner.preview_recipe(recipe, tmp_path, [18])
    assert np.isfinite(trial["images"]).all() and np.max(trial["images"]) > 0.01
    if method == "FBP":
        result = runner.reconstruct_recipe(recipe, tmp_path)
        volume = store.open_stage(result["stage"])["volume"]
        np.testing.assert_allclose(volume[18], trial["images"][0], atol=0.008)
        volume.store.close()


def test_tomopy_flat_and_pitch_guard(case, tmp_path):
    pytest.importorskip("tomopy")
    recipe, _store = case
    recipe["reconstruction"].update(backend="tomopy", method="gridrec")
    with pytest.raises(ValueError, match="pitch"):
        runner.preview_recipe(recipe, tmp_path, [18])
    for pose in recipe["geometry"]["rigid_alignment"]["poses"]:
        pose[3] = 0.0
    trial = runner.preview_recipe(recipe, tmp_path, [18])
    assert np.isfinite(trial["images"]).all() and np.max(trial["images"]) > 0.01


def test_centroid_preserves_rotational_trajectory():
    from neutron_imaging_tools.rigid_alignment import centroid_seed

    t = np.linspace(0, np.pi, 101)
    drift = 1.2 * np.sin(3 * t)
    x = np.arange(60) - (30 + 7 * np.sin(t) + 4 * np.cos(t) + drift)[:, None]
    seed = centroid_seed(np.exp(-x * x / 9)[:, None, :], np.rad2deg(t), 4)
    np.testing.assert_allclose(seed[:, 0], drift, atol=1e-5)


def test_changed_center_and_parent_are_rejected(case, tmp_path):
    recipe, _ = case
    recipe["geometry"]["center"] += 2
    with pytest.raises(ValueError, match="Center"):
        runner.attenuation_stage(recipe, tmp_path)
    recipe["geometry"]["center"] -= 2
    recipe["geometry"]["rigid_alignment"]["source_identity"] = "unrelated"
    with pytest.raises(ValueError, match="different prepared"):
        runner.attenuation_stage(recipe, tmp_path)


def test_no_pitch_mode_and_cancel():
    from concurrent.futures import CancelledError
    from threading import Event

    from neutron_imaging_tools.rigid_alignment import fit_rigid_alignment

    _, t, a, p = phantom(24, 24)
    fit = fit_rigid_alignment(p, np.rad2deg(t), 11.5, initial=a, pitch=False, outer=2)
    assert not np.asarray(fit["poses"])[:, 3].any()
    event = Event()
    event.set()
    with pytest.raises(CancelledError):
        fit_rigid_alignment(p, np.rad2deg(t), 11.5, cancel_event=event)


def test_registered_exchange(case, tmp_path):
    h5py = pytest.importorskip("h5py")
    from neutron_imaging_tools.rigid_geometry import export_registered_exchange

    recipe, _ = case
    fit = recipe["geometry"]["rigid_alignment"]
    path = tmp_path / "aligned.h5"
    with pytest.raises(ValueError, match="pitch"):
        export_registered_exchange(recipe, tmp_path, path)
    for pose in fit["poses"]:
        pose[3] = 0
    export_registered_exchange(recipe, tmp_path, path)
    group = runner.attenuation_stage(recipe, tmp_path)
    with h5py.File(path) as file:
        e = file["exchange"]
        np.testing.assert_allclose(e["theta"][:], fit["angles_deg"] + np.array(fit["poses"])[:, 2])
        np.testing.assert_allclose(e["data"][:], np.exp(-group["projections"][:]))
        assert e["data_white"][:].min() == 1 and e["data_dark"][:].max() == 0


@pytest.mark.parametrize("tolerance", [0, 0.15])
def test_cylinder_constraint_in_native_pixels(tolerance):
    _, theta, truth, projections = phantom(24, 32)
    from neutron_imaging_tools.rigid_alignment import fit_rigid_alignment

    shifts = -truth[:, 0]
    fit = fit_rigid_alignment(
        projections,
        np.rad2deg(theta),
        15.5,
        size=24,
        outer=3,
        cylinder_shift_px=shifts,
        cylinder_tolerance_px=tolerance,
        initial=np.zeros_like(truth),
    )
    poses = np.asarray(fit["poses"])
    np.testing.assert_allclose(poses[:, 0], -shifts, atol=tolerance + 1e-7)
    assert np.std(poses[:, 1]) > 0
    assert fit["cylinder_shift_px"] == shifts.tolist()
    with pytest.raises(ValueError, match="cylinder"):
        fit_rigid_alignment(projections, np.rad2deg(theta), 15.5, cylinder_shift_px=shifts[:-1])


def test_curvature_gradient_and_column_bias():
    from neutron_imaging_tools.rigid_alignment import _column_bias, _curvature

    poses = np.random.default_rng(2).normal(size=(15, 5))
    _, grad = _curvature(poses, 0.2)
    for i in (0, 7, 14):
        offset = np.zeros_like(poses)
        offset[i, 2] = 1e-5
        diff = _curvature(poses + offset, 0.2)[0] - _curvature(poses - offset, 0.2)[0]
        assert grad[i, 2] == pytest.approx(diff / 2e-5)
    profile = np.ones((12, 18, 21))
    profile[:, :, 10] += 0.01
    bias = _column_bias(profile, 1)
    assert bias.argmax() == 10 and abs(bias.sum()) < 1e-8
    fit = {
        "poses": [[0] * 5],
        "aspect": 1,
        "roll_deg": 0,
        "center": 10,
        "column_bias": bias.tolist(),
    }
    np.testing.assert_allclose(
        register_detector(np.exp(-bias[None, :]).astype("f"), fit, 0), 1, atol=1e-6
    )


def test_levels_share_limits_and_retain_best():
    from neutron_imaging_tools.rigid_alignment import fit_rigid_alignment
    from neutron_imaging_tools.rigid_geometry import validate_alignment

    _, theta, _, data = phantom(12, 80)
    fit = fit_rigid_alignment(
        data,
        np.rad2deg(theta),
        39.5,
        size=80,
        outer=4,
        inner=2,
        pose_steps=2,
        multiscale=True,
        adaptive=True,
        smoothness=0.1,
        bias_strength=0.3,
        cylinder_shell=[0, 0, 3, 14],
        shell_strength=0.1,
        max_shift=0.25,
        max_angle=0.1,
    )
    validate_alignment(fit)
    assert [level["grid"][0] for level in fit["levels"]] == [64, 80]
    assert np.all(
        np.max(np.abs(fit["poses"]), axis=0) <= [0.250001, 0.250001, 0.100001, 0.100001, 0.100001]
    )
    for level in fit["levels"]:
        assert level["selected"] == np.argmin(np.asarray(level["history"])[:, 1]) + 1
    assert len(fit["column_bias"]) == 80
    fit["column_bias"] = [1.0]
    with pytest.raises(ValueError, match="bias"):
        validate_alignment(fit)


def test_shell_locality_and_common_axis():
    from neutron_imaging_tools.rigid_alignment import _shell_prior

    z, y, x = np.indices((28, 52, 52))
    r = np.hypot(x - 26 - z / 28, y - 26)
    vol = np.exp(-((r - 14) ** 2)).astype("f")
    vol[:, 26, 26] = 7
    axis = _shell_prior(vol, [26, 26, 4, 14], 0.3)
    assert axis is not None and axis[2] > 0
    assert np.all(vol[:, 26, 26] == 7)
