"""Apply fitted parallel-beam poses without depending on the alignment solver."""

import numpy as np


def validate_alignment(fit):
    if not isinstance(fit, dict) or fit.get("version") != 1:
        raise ValueError("Unsupported rigid alignment format")
    shape = fit.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(type(x) is not int or x <= 0 for x in shape)
    ):
        raise ValueError("Invalid rigid alignment source shape")
    if (
        any(
            type(fit.get(k)) not in (float, int) or not np.isfinite(fit[k])
            for k in ("center", "roll_deg", "aspect")
        )
        or fit["aspect"] <= 0
    ):
        raise ValueError("Rigid alignment requires finite center, roll and positive pixel aspect")
    if "column_bias" in fit:
        bias = np.asarray(fit["column_bias"], float)
        if bias.shape != (shape[2],) or not np.isfinite(bias).all() or np.max(abs(bias)) > 0.050001:
            raise ValueError("Invalid fitted detector bias")
    if "cylinder_shift_px" in fit:
        shift = np.asarray(fit["cylinder_shift_px"], float)
        tolerance = fit.get("cylinder_tolerance_px")
        if (
            shift.shape != (shape[0],)
            or not np.isfinite(shift).all()
            or np.any(np.abs(shift) >= shape[2])
            or type(tolerance) not in (int, float)
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("Invalid tracked cylinder shifts or tolerance")
    poses = np.asarray(fit.get("poses"), float)
    angles = np.asarray(fit.get("angles_deg"), float)
    if (
        poses.shape != (shape[0], 5)
        or angles.shape != (shape[0],)
        or not np.isfinite(poses).all()
        or not np.isfinite(angles).all()
        or np.any(np.abs(poses) >= [shape[2], shape[1], 30.0, 30.0, 30.0])
    ):
        raise ValueError("Expected five finite, bounded pose parameters per projection")


def check_source(fit, source, geometry):
    if list(source["projections"].shape) != fit["shape"] or not np.allclose(
        source["angles_deg"][:], fit["angles_deg"], rtol=0, atol=1e-6
    ):
        raise ValueError("Rigid fit belongs to a different detector grid or angle sequence")
    if fit.get("source_identity") and source.attrs["identity"] != fit["source_identity"]:
        raise ValueError("Rigid fit belongs to a different prepared transmission checkpoint")
    if (
        abs(geometry["center"] - fit["center"]) > 0.001
        or abs(geometry["roll_deg"] - fit["roll_deg"]) > 0.0001
    ):
        raise ValueError("Center or roll changed. Disable or refit rigid alignment.")
    if not np.isclose(
        fit["aspect"],
        geometry.get("pixel_height_mm", geometry["pixel_size_mm"]) / geometry["pixel_size_mm"],
    ):
        raise ValueError("Detector aspect changed. Refit rigid alignment.")


def register_detector(image, fit, i):
    """Inverse-map the detector plane. Preserve field size and fill open beam."""
    import cv2

    if "column_bias" in fit:
        image = image * np.exp(np.asarray(fit["column_bias"], dtype="f"))
    dx, dy, _, _, roll = fit["poses"][i]
    a = np.deg2rad(roll + fit["roll_deg"])
    c, s = np.cos(a), np.sin(a)
    ratio = fit["aspect"]
    h, w = image.shape
    center = np.array([fit["center"], (h - 1) / 2])
    inverse = np.array([[c, s * ratio], [-s / ratio, c]])
    offset = center + [dx, dy] - inverse @ center
    return cv2.warpAffine(
        image,
        np.column_stack((inverse, offset)),
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=1.0,
    )


def rigid_fbp(model, data, volume, poses):
    """Filter in nominal, uniformly sampled geometry, then backproject posed rays.

    LEAP's built-in FBP rejects modular detectors with out-of-plane tilt.
    Rotate the full source/detector frame about the object origin after
    cropping rows. The same transformed model is used for iterative updates.
    """
    from scipy.spatial.transform import Rotation

    filtered = model.filterProjections(data.copy())
    if filtered is None:
        raise RuntimeError("LEAP projection filtering failed for rigid reconstruction")
    cols = model.get_colVectors()
    pitch = Rotation.from_rotvec(cols * np.deg2rad(poses[:, 3:4]))
    yaw = Rotation.from_euler("z", np.deg2rad(poses[:, 2:3]))
    rotation = yaw * pitch
    vectors = [model.get_sourcePositions(), model.get_moduleCenters(), model.get_rowVectors(), cols]
    # LEAP cropRows moves the detector origin but retains the full-frame
    # centerRow. set_modularbeam expects the *cropped* detector midpoint.
    vectors[1] += (
        ((model.get_numRows() - 1) / 2 - model.get_centerRow())
        * model.get_pixelHeight()
        * vectors[2]
    )
    moved = [np.ascontiguousarray(rotation.apply(v), dtype="f") for v in vectors]
    if not model.set_modularbeam(
        model.get_numAngles(),
        model.get_numRows(),
        model.get_numCols(),
        model.get_pixelHeight(),
        model.get_pixelWidth(),
        *moved,
    ):
        raise RuntimeError("LEAP rejected the fitted per-view detector geometry")
    result = model.backproject(filtered, volume)
    if result is None or not np.isfinite(result).all():
        raise RuntimeError("LEAP failed to backproject the fitted detector geometry")
    return result


def export_registered_exchange(recipe, run_dir, path, progress=None, cancel_event=None):
    """Stream registered transmission and corrected degree angles for TomoCuPy."""
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    from .workflow_runner import _cancel, _emit, attenuation_stage

    fit = recipe["geometry"].get("rigid_alignment")
    validate_alignment(fit)
    if np.any(np.asarray(fit["poses"])[:, 3]):
        raise ValueError("Refit without pitch before exporting to a slice-based backend")
    import h5py

    path = Path(path)
    group = attenuation_stage(
        recipe,
        run_dir,
        cancel_event=cancel_event,
        progress=lambda f, message: _emit(progress, f * 0.5, message),
    )
    data = group["projections"]
    n, h, w = data.shape
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with h5py.File(partial, "w") as file:
            exchange = file.create_group("exchange")
            exchange.attrs["center_zero_based_px"] = fit["center"]
            exchange.attrs["pixel_height_over_width"] = fit["aspect"]
            theta = exchange.create_dataset("theta", data=group["angles_deg"][:])
            theta.attrs["units"] = "degrees"
            exchange.create_dataset("data_white", data=np.ones((1, h, w), "f"))
            exchange.create_dataset("data_dark", data=np.zeros((1, h, w), "f"))
            output = exchange.create_dataset("data", shape=(n, h, w), dtype="f")
            for i in range(n):
                _cancel(cancel_event)
                output[i] = np.exp(-data[i])
                _emit(progress, 0.5 + 0.5 * (i + 1) / n, f"Exporting view {i + 1}/{n}")
        _cancel(cancel_event)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return str(path)
