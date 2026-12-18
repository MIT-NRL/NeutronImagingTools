"""Joint 3-D parallel-beam reconstruction and rigid alignment (Opt. Express 30, 8898).

Coordinates in object space are (x,y,z); volume storage is (z,y,x). At angle
zero a detector column points along x, a row points along z, and rays run
along y. Positive dx/dy displace the *observed* image right/down.
"""

import math
from concurrent.futures import CancelledError

import cv2
import numpy as np
from scipy.optimize import minimize
from skimage.restoration import denoise_tv_chambolle

try:
    from numba import njit, prange
except ImportError as exc:
    raise ImportError("Install neutron-imaging-tools[fast] for rigid alignment") from exc


def _rotation(axis, phi):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r = np.zeros((len(phi), 3, 3))
    r[:, i, i] = r[:, j, j] = np.cos(phi)
    r[:, i, j] = -np.sin(phi)
    r[:, j, i] = np.sin(phi)
    d = r.copy()
    d[:, i, :] = -r[:, j, :]
    d[:, j, :] = r[:, i, :]
    r[:, axis, axis] = 1
    return r, d


def _frames(theta, pose, center, aspect, roll):
    """Ray origin and increments, and their exact five partial derivatives."""
    az, da = _rotation(2, theta + pose[:, 2])
    tilt, dt = _rotation(0, pose[:, 3])
    spin, ds = _rotation(1, -roll - pose[:, 4])
    r = az @ tilt @ spin
    dr = np.stack([da @ tilt @ spin, az @ dt @ spin, -az @ tilt @ ds], axis=1)
    # Detector pixel and ray coordinates [1, column, row, t].
    q = np.zeros((len(theta), 3, 4))
    q[:, 0, 0] = -center[0] - pose[:, 0]
    q[:, 2, 0] = (-center[1] - pose[:, 1]) * aspect
    q[:, 0, 1], q[:, 2, 2], q[:, 1, 3] = 1, aspect, 1
    f = np.zeros((len(theta), 6, 3, 4))
    f[:, 0] = r @ q
    f[:, 1, :, 0] = -r[:, :, 0]
    f[:, 2, :, 0] = -r[:, :, 2] * aspect
    f[:, 3:] = dr @ q[:, None]
    # Volume Z spacing follows the detector height.
    f[:, :, 2] /= aspect
    return f


@njit(cache=True, parallel=True, nogil=True)
def _rays(volume, frames, data, weights, derivative, adjoint):
    """Trilinear ray integrals, least-squares pose gradient or matched transpose."""
    n, h, w = data.shape
    depth, side, _ = volume.shape
    output = np.zeros_like(data)
    grad = np.zeros((n, 5))
    # Private volumes avoid races on the transpose. Bound scratch memory.
    parts = min(n, 8) if adjoint else n
    scratch = np.zeros((parts if adjoint else 1, depth, side, side), np.float32)
    half = math.ceil(side * 0.74) + 1
    for part in prange(parts):
        for i in range(part, n, parts):
            f = frames[i, 0]
            for y in range(h):
                for x in range(w):
                    if weights[y, x] == 0:
                        continue
                    x0 = (side - 1) * 0.5 + f[0, 0] + x * f[0, 1] + y * f[0, 2]
                    y0 = (side - 1) * 0.5 + f[1, 0] + x * f[1, 1] + y * f[1, 2]
                    z0 = (depth - 1) * 0.5 + f[2, 0] + x * f[2, 1] + y * f[2, 2]
                    total = gx = gy = gz = tx = ty = tz = 0.0
                    for k in range(-half, half):
                        t = k + 0.5
                        a = x0 + t * f[0, 3]
                        b = y0 + t * f[1, 3]
                        c = z0 + t * f[2, 3]
                        if not (0 <= a < side - 1 and 0 <= b < side - 1 and 0 <= c < depth - 1):
                            continue
                        u, v, z = int(a), int(b), int(c)
                        a, b, c = a - u, b - v, c - z
                        if adjoint:
                            val = data[i, y, x]
                            for iz in range(2):
                                for iy in range(2):
                                    wt = val * (c if iz else 1 - c) * (b if iy else 1 - b)
                                    scratch[part, z + iz, v + iy, u] += wt * (1 - a)
                                    scratch[part, z + iz, v + iy, u + 1] += wt * a
                            continue
                        l00 = volume[z, v, u]
                        l01 = volume[z, v + 1, u]
                        l10 = volume[z + 1, v, u]
                        l11 = volume[z + 1, v + 1, u]
                        d00 = volume[z, v, u + 1] - l00
                        d01 = volume[z, v + 1, u + 1] - l01
                        d10 = volume[z + 1, v, u + 1] - l10
                        d11 = volume[z + 1, v + 1, u + 1] - l11
                        e00, e01 = l00 + a * d00, l01 + a * d01
                        e10, e11 = l10 + a * d10, l11 + a * d11
                        lo, hi = e00 + b * (e01 - e00), e10 + b * (e11 - e10)
                        total += lo + c * (hi - lo)
                        if derivative:
                            dx = (1 - c) * (d00 + b * (d01 - d00)) + c * (d10 + b * (d11 - d10))
                            dy = (1 - c) * (e01 - e00) + c * (e11 - e10)
                            dz = hi - lo
                            gx += dx
                            gy += dy
                            gz += dz
                            tx += t * dx
                            ty += t * dy
                            tz += t * dz
                    output[i, y, x] = total
                    if derivative:
                        residual = (total - data[i, y, x]) * weights[y, x]
                        for j in range(5):
                            m = frames[i, j + 1]
                            grad[i, j] += residual * (
                                gx * (m[0, 0] + x * m[0, 1] + y * m[0, 2])
                                + tx * m[0, 3]
                                + gy * (m[1, 0] + x * m[1, 1] + y * m[1, 2])
                                + ty * m[1, 3]
                                + gz * (m[2, 0] + x * m[2, 1] + y * m[2, 2])
                                + tz * m[2, 3]
                            )
    return output, grad, scratch


def _mask(shape):
    # Ignore truncated rays at the detector edges during registration.
    h, w = shape

    def taper(size):
        return np.minimum(
            1.0, np.minimum(np.arange(size), np.arange(size)[::-1]) / max(2.0, 0.09 * size)
        )

    return np.outer(taper(h), taper(w)).astype("f")


def _curvature(params, weight):
    """Quadratic second differences in equivalent detector pixels, no wrap."""
    delta = np.diff(params, n=2, axis=0)
    grad = np.zeros_like(params)
    grad[:-2] += delta
    grad[1:-1] -= 2 * delta
    grad[2:] += delta
    return 0.5 * weight * np.sum(delta**2), weight * grad


def _column_bias(residual, strength):
    from scipy.ndimage import gaussian_filter1d

    # A bounded, zero-DC detector term shared across all rows and views.
    profile = residual.mean(axis=(0, 1), dtype=float)
    high = profile - gaussian_filter1d(profile, 1.5)
    return strength * high / max(1.0, np.max(np.abs(high)) / 0.05)


def _shell_prior(volume, shell, strength):
    """Estimate a common linear axis and coaxial radii from multiple heights.

    Use a shared radial profile inside each wall band only. This encourages
    constant wall thickness without imposing a solid disk or modifying the
    final full-resolution reconstruction.
    """
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    cx, cy, band, *radii = shell
    h, w, _ = volume.shape
    z = np.linspace(3, h - 4, 9)
    angle = np.arange(64) * np.pi / 32
    rr = np.linspace(-band, band, 13)
    pts = []
    for i, r in enumerate(radii):
        zz, aa, dr = np.meshgrid(z, angle, rr, indexing="ij")
        x = cx + (r + dr) * np.cos(aa)
        y = cy + (r + dr) * np.sin(aa)
        signal = map_coordinates(volume, [zz, y, x], order=1)
        weights = np.maximum(signal - signal.min(axis=2, keepdims=True), 0) ** 2
        mass = weights.sum(axis=2)
        valid = mass >= max(1e-14, np.percentile(mass, 20))
        if valid.sum() < 32:
            continue

        def mean(v, weights=weights, valid=valid, mass=mass):
            return (weights * v).sum(axis=2)[valid] / mass[valid]

        pts.append(np.column_stack((mean(x), mean(y), mean(zz), np.full(valid.sum(), i))))
    if not pts:
        return None
    x, y, z, idx = np.concatenate(pts).T

    def residual(v):
        t = 2 * z / (h - 1) - 1
        return (
            np.hypot(x - cx - v[0] - v[2] * t, y - cy - v[1] - v[3] * t)
            - np.asarray(radii)[idx.astype(int)]
            - v[4:][idx.astype(int)]
        )

    v = least_squares(
        residual,
        np.zeros(4 + len(radii)),
        bounds=(-band / 2, band / 2),
        loss="soft_l1",
        f_scale=0.5,
        max_nfev=12,
    ).x
    yy, xx = np.ogrid[:w, :w]
    # Use one radial profile for all heights. Avoid allocating a 3D radius grid.
    for i, r in enumerate(radii):

        def wall(j, r=r, i=i):
            t = 2 * j / (h - 1) - 1
            d = np.hypot(xx - cx - v[0] - v[2] * t, yy - cy - v[1] - v[3] * t) - r - v[4 + i]
            mask = abs(d) <= band
            return mask, np.rint((d[mask] + band) * 2).astype(int)

        total = np.zeros(int(4 * band) + 3)
        count = np.zeros_like(total)
        for j in range(3, h - 3):
            mask, bins = wall(j)
            total += np.bincount(bins, volume[j][mask], minlength=len(total))
            count += np.bincount(bins, minlength=len(count))
        profile = total / np.maximum(count, 1)
        for j in range(3, h - 3):
            mask, bins = wall(j)
            volume[j][mask] += strength * (profile[bins] - volume[j][mask])
    return v.tolist()


def align_stack(
    data,
    angles_deg,
    center,
    *,
    aspect=1.0,
    roll_deg=0.0,
    initial=None,
    outer=6,
    inner=3,
    pose_steps=5,
    max_shift=3.0,
    horizontal_limit=None,
    anchor=None,
    adaptive=False,
    smoothness=0.0,
    bias_strength=0.0,
    shell=None,
    shell_strength=0.0,
    diagnostics=None,
    max_angle=2.0,
    pitch=True,
    tv=0.02,
    progress=None,
    cancel_event=None,
):
    """Alternate TV-FISTA and bounded L-BFGS-B on a reduced attenuation stack.

    Internal positions use reduced pixels and radians. Returned angles are
    degrees. The two translations use reduced column/row pixel units.
    """
    p = np.ascontiguousarray(data, dtype="f")
    n, h, w = p.shape
    theta = np.deg2rad(np.asarray(angles_deg, dtype=float))
    if (
        n < 8
        or min(h, w) < 12
        or theta.shape != (n,)
        or not np.isfinite(theta).all()
        or not np.isfinite(p).all()
        or not np.isfinite([center, aspect, roll_deg]).all()
        or not 0 <= center < w
        or aspect <= 0
        or min(outer, inner, pose_steps) < 1
        or min(max_angle, max_shift, tv) < 0
    ):
        raise ValueError("Invalid rigid alignment data, sampling or bounds")
    if np.ptp(np.unwrap(theta)) < np.pi / 2 or np.std(p) < 1e-7:
        raise ValueError("Need at least 90 degrees and visible sample contrast")
    roll = np.deg2rad(roll_deg)
    origin = center, (h - 1) * 0.5
    pose = np.zeros((n, 5))
    if initial is not None:
        if np.shape(initial) != (n, 5) or not np.isfinite(initial).all():
            raise ValueError("Expected one initial five-parameter pose per view")
        pose[:] = initial
        pose[:, 2:] = np.deg2rad(pose[:, 2:])
    # Scale radians to typical pixel displacement for the optimizer.
    scales = np.array([1.0, 1.0, w / 2, w / 2, w / 2])
    limit = np.array(
        [max_shift, max_shift, *np.deg2rad([max_angle, max_angle if pitch else 0, max_angle])]
    )
    if horizontal_limit is not None:
        limit[0] = min(max_shift, horizontal_limit)
    base = pose.copy()
    if anchor is not None:
        base[:] = anchor
        base[:, 2:] = np.deg2rad(base[:, 2:])
    lower, upper = (base - limit) * scales, (base + limit) * scales
    if diagnostics is None:
        diagnostics = {}
    diagnostics["anchor"] = np.column_stack((base[:, :2], np.rad2deg(base[:, 2:])))
    raw = p
    bias = np.zeros(w)
    best = np.inf
    stable = 0
    steps = []
    changes = []
    # Scale the prior by the data's mean horizontal gradient energy per view.
    penalty = smoothness * np.sum(np.diff(p, axis=2) ** 2, dtype=float) / n
    bounds = list(zip(lower.ravel(), upper.ravel()))
    weights = _mask((h, w))
    vol = np.zeros((h + 4, w + 4, w + 4), "f")
    y, x = np.ogrid[: w + 4, : w + 4]
    support = (x - (w + 3) / 2) ** 2 + (y - (w + 3) / 2) ** 2 <= (0.5 * w) ** 2
    history = []

    def check():
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError()

    def frames(a):
        return _frames(theta, a, origin, aspect, roll)

    def objective(params):
        check()
        f = frames(params.reshape(n, 5) / scales)
        pred, grad, _ = _rays(vol, f, p, weights, True, False)
        cost = 0.5 * np.sum(weights * (pred - p) ** 2, dtype=float)
        if penalty:
            extra, derivative = _curvature(params.reshape(n, 5), penalty)
            return cost + extra, (grad / scales + derivative).ravel()
        return cost, (grad / scales).ravel()

    for cycle in range(outer):
        check()
        f = frames(pose)
        prev, momentum = vol, 1.0
        last_error = np.inf
        for j in range(inner):
            check()
            if progress:
                progress(
                    (cycle + j / (inner + 1)) / outer,
                    f"Rigid alignment {cycle + 1}/{outer} · volume {j + 1}/{inner}",
                )
            pred = _rays(vol, f, p, weights, False, False)[0]
            residual = (pred - p) * weights
            if adaptive:
                error = np.sum(residual * (pred - p), dtype=float)
                if j and error >= last_error:
                    vol = prev
                    break
                last_error = error
            back = _rays(vol, f, residual, weights, False, True)[2].sum(axis=0)
            step = 1.0 / (1.6 * n * w)
            update = vol - step * back
            if tv:
                update = denoise_tv_chambolle(update, weight=tv * step, max_num_iter=6)
            np.maximum(update, 0, out=update)
            update *= support
            update[[0, -1]] = 0
            m = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
            vol = update if j == inner - 1 else update + ((momentum - 1) / m) * (update - prev)
            prev, momentum = update, m
        steps.append(j + 1)
        if shell is not None and shell_strength:
            diagnostics["axis_fit"] = _shell_prior(vol, shell, shell_strength)
            vol *= support
        if bias_strength:
            predicted = _rays(vol, f, p, weights, False, False)[0]
            bias = _column_bias((raw - predicted) * weights, bias_strength)
            p = raw - bias.astype("f")
        if progress:
            progress(
                (cycle + inner / (inner + 1)) / outer,
                f"Matching projections · {cycle + 1}/{outer}",
            )
        start = (pose * scales).ravel()
        before = objective(start)[0]
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": pose_steps, "ftol": 1e-9, "maxls": 8},
        )
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise ValueError("Pose optimization failed to reduce projection mismatch")
        if result.fun > before or not np.isfinite(before):
            raise ValueError(
                "Unstable alignment. Reduce the motion limits or inspect the angle sequence."
            )
        change = float(np.sqrt(np.mean((result.x - start) ** 2)))
        changes.append(change)
        pose = result.x.reshape(n, 5) / scales
        history.append([float(before), float(result.fun)])
        if result.fun < best:
            best = result.fun
            best_pose = pose.copy()
            best_bias = bias.copy()
            best_cycle = cycle + 1
            best_axis = diagnostics.get("axis_fit")
        if adaptive:
            small = cycle and abs(history[-2][1] - result.fun) <= 1e-4 * max(1.0, history[-2][1])
            stable = stable + 1 if small and change < 0.002 else 0
            if stable >= 3:
                break
    if adaptive:
        pose, bias = best_pose, best_bias
        diagnostics["axis_fit"] = best_axis
    diagnostics.update(
        best_cycle=best_cycle if adaptive else len(history), steps=steps, changes=changes, bias=bias
    )
    poses = pose.copy()
    poses[:, 2:] = np.rad2deg(pose[:, 2:])
    return poses, history


def centroid_seed(data, angles_deg, max_shift):
    """Remove only the non-sinusoidal part of the horizontal first moment.

    This initialization assumes little transverse truncation. Fit the unknown
    constant from conjugate views where available. Bound the estimate so a
    stationary background or clipped support cannot make large initial moves.
    """
    n, _, width = data.shape
    angles = np.unwrap(np.deg2rad(np.asarray(angles_deg, float)))
    if angles.shape != (n,) or not np.isfinite(angles).all():
        raise ValueError("Expected one finite angle per view")
    angles -= angles[0]
    if angles[-1] < 0:
        angles *= -1
    mass = np.maximum(data, 0).mean(axis=1, dtype=float)
    if np.any(mass.sum(axis=1) <= 0):
        raise ValueError("Empty view. Inspect attenuation or disable centroid initialization.")
    moment = mass @ np.arange(width) / mass.sum(axis=1)
    basis = np.column_stack((np.cos(angles), np.sin(angles)))
    if np.all(np.diff(angles) > 0) and angles[-1] >= np.pi:
        intercept = (moment[0] + np.interp(np.pi, angles, moment)) * 0.5
        moment -= intercept
    else:
        basis = np.column_stack((basis, np.ones(n)))
    seed = np.zeros((n, 5))
    delta = moment - basis @ np.linalg.lstsq(basis, moment, rcond=None)[0]
    seed[:, 0] = np.clip(delta, -max_shift, max_shift)
    return seed


def fit_rigid_alignment(
    projections,
    angles_deg,
    center,
    *,
    roll_deg=0.0,
    aspect=1.0,
    size=80,
    outer=10,
    inner=5,
    pose_steps=6,
    max_shift=24.0,
    max_angle=1.0,
    pitch=True,
    tv=0.02,
    initial=None,
    workers=8,
    centroid=False,
    cylinder_shift_px=None,
    cylinder_tolerance_px=0.5,
    multiscale=False,
    adaptive=False,
    smoothness=0.0,
    bias_strength=0.0,
    cylinder_shell=None,
    shell_strength=0.0,
    memory_gb=16,
    _anchor=None,
    _stage=False,
    progress=None,
    cancel_event=None,
):
    """Stream native attenuation into a bounded working grid and fit every view.

    initial is optional (N,5) in native pixels/degrees. Bounds apply relative
    to it. Never modify the input geometry or source checkpoint.
    """
    from numba import config, get_num_threads, set_num_threads
    from threadpoolctl import threadpool_limits

    n, h, w = projections.shape
    from .preparation_memory import check_preparation_memory

    if not (0 <= smoothness <= 10 and 0 <= bias_strength <= 1 and 0 <= shell_strength <= 1):
        raise ValueError("Invalid smoothing, detector or wall weight")
    if cylinder_shell is not None:
        cylinder_shell = list(map(float, cylinder_shell))
        if (
            len(cylinder_shell) < 4
            or not np.isfinite(cylinder_shell).all()
            or min(cylinder_shell[2:]) <= 0
            or max(cylinder_shell[2:]) >= w
            or max(map(abs, cylinder_shell[:2])) >= w / 2
            or min(cylinder_shell[3:]) <= cylinder_shell[2]
            or np.any(np.diff(sorted(cylinder_shell[3:])) < 2 * cylinder_shell[2])
        ):
            raise ValueError(
                "Use X, Y offsets, half-width and positive, separated wall radii in prepared pixels"
            )
    if not 16 <= size <= 384:
        raise ValueError("Choose an alignment grid between 16 and 384 pixels")
    scale = min(1.0, size / max(h, w))
    height, width = round(h * scale), round(w * scale)
    if min(height, width) < 12:
        raise ValueError("Choose a grid with at least 12 pixels per side")
    check_preparation_memory(
        128 * (height + 4) * (width + 4) ** 2 + 32 * n * height * width + 12 * h * w,
        memory_gb,
        "rigid alignment",
    )
    if multiscale:
        levels = [
            k
            for k in (64, 96, 160, 256)
            if k < 0.85 * min(size, max(h, w)) and min(h, w) * k / max(h, w) >= 12
        ] + [size]
        if cylinder_shell and shell_strength and cylinder_shell[2] * width / w < 0.75:
            raise ValueError("Increase the grid or wall band to resolve the cylinder")
        levels = levels[-outer:]
        records = []
        total = 0
        for i, k in enumerate(levels):
            cycles = outer // len(levels) + int(i >= len(levels) - outer % len(levels))

            def report(f, msg, total=total, cycles=cycles, k=k):
                if progress:
                    progress((total + cycles * f) / outer, f"Grid {k} · {msg}")

            result = fit_rigid_alignment(
                projections,
                angles_deg,
                center,
                roll_deg=roll_deg,
                aspect=aspect,
                size=k,
                outer=cycles,
                inner=inner,
                pose_steps=pose_steps,
                max_shift=max_shift,
                max_angle=max_angle,
                pitch=pitch,
                tv=tv,
                initial=initial,
                workers=workers,
                centroid=centroid,
                cylinder_shift_px=cylinder_shift_px,
                cylinder_tolerance_px=cylinder_tolerance_px,
                progress=report,
                cancel_event=cancel_event,
                adaptive=adaptive,
                smoothness=smoothness,
                bias_strength=bias_strength,
                cylinder_shell=cylinder_shell,
                shell_strength=shell_strength,
                memory_gb=memory_gb,
                _anchor=_anchor,
                _stage=True,
            )
            total += cycles
            initial = result["poses"]
            _anchor = result.pop("_anchor")
            records.extend(result["levels"])
        result["levels"] = records
        result["settings"].update(multiscale=True, outer=outer)
        return result
    factors = np.array([width / w, height / h, 1.0, 1.0, 1.0])
    if initial is not None:
        if np.shape(initial) != (n, 5) or not np.isfinite(initial).all():
            raise ValueError("Expected one finite starting pose per view")
        initial = np.asarray(initial, float) * factors
        if not pitch:
            initial[:, 3] = 0
    data = np.empty((n, height, width), "f")
    for i in range(n):
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError()
        data[i] = cv2.resize(projections[i], (width, height), interpolation=cv2.INTER_AREA)
        if progress:
            progress(0.12 * (i + 1) / n, f"Reading attenuation {i + 1}/{n}")
    horizontal_limit = None
    if cylinder_shift_px is not None:
        shifts = np.asarray(cylinder_shift_px, dtype=float)
        if (
            shifts.shape != (n,)
            or not np.isfinite(shifts).all()
            or np.any(np.abs(shifts) >= w)
            or not np.isfinite(cylinder_tolerance_px)
            or cylinder_tolerance_px < 0
        ):
            raise ValueError("Expected a finite cylinder shift per view and nonnegative tolerance")
        if initial is None:
            initial = np.zeros((n, 5))
        # Tracker values correct the image. Poses describe the observed motion.
        initial[:, 0] = -shifts * factors[0]
        horizontal_limit = cylinder_tolerance_px * factors[0]
        centroid = False
    if centroid and initial is None:
        initial = centroid_seed(data, angles_deg, max_shift * scale)
    diagnostics = {}
    shell = None
    if cylinder_shell is not None and shell_strength:
        shell = np.array(cylinder_shell) * factors[0]
        shell[:2] += (width + 3) / 2
        if shell[2] < 0.75:
            shell = None
            if not _stage:
                raise ValueError("Increase the grid or wall band to resolve the cylinder")
    previous = get_num_threads()
    try:
        set_num_threads(min(config.NUMBA_NUM_THREADS, max(1, workers)))
        with threadpool_limits(limits=1, user_api="blas"):
            pose, history = align_stack(
                data,
                angles_deg,
                (center + 0.5) * width / w - 0.5,
                aspect=aspect * width * h / (height * w),
                roll_deg=roll_deg,
                initial=initial,
                outer=outer,
                inner=inner,
                pose_steps=pose_steps,
                max_shift=max_shift * scale,
                horizontal_limit=horizontal_limit,
                anchor=None if _anchor is None else np.asarray(_anchor) * factors,
                diagnostics=diagnostics,
                adaptive=adaptive,
                smoothness=smoothness,
                bias_strength=bias_strength,
                shell=shell,
                shell_strength=shell_strength,
                max_angle=max_angle,
                tv=tv,
                pitch=pitch,
                progress=(lambda f, msg: progress(0.12 + 0.88 * f, msg)) if progress else None,
                cancel_event=cancel_event,
            )
    finally:
        set_num_threads(previous)
    if np.any(np.abs(pose / factors) >= [w, h, 30.0, 30.0, 30.0]):
        raise ValueError(
            "Fit exceeds the detector or rotation range. Reduce limits or restart without a seed."
        )
    if progress:
        progress(1.0, "Rigid alignment ready for review" if not _stage else "Grid complete")
    displacement = pose - diagnostics["anchor"]
    limits = np.array(
        [max_shift * scale, max_shift * scale, max_angle, max_angle if pitch else 0.0, max_angle]
    )
    if horizontal_limit is not None:
        limits[0] = min(limits[0], horizontal_limit)
    hits = (np.abs(displacement) >= limits - 1e-6) & (limits > 0)
    return {
        **(
            {
                "cylinder_shift_px": shifts.tolist(),
                "cylinder_tolerance_px": float(cylinder_tolerance_px),
            }
            if cylinder_shift_px is not None
            else {}
        ),
        **({"_anchor": (diagnostics["anchor"] / factors).tolist()} if _stage else {}),
        "levels": [
            {
                "grid": [height, width],
                "history": history,
                "steps": diagnostics["steps"],
                "changes": diagnostics["changes"],
                "selected": diagnostics["best_cycle"],
                "axis_fit": diagnostics.get("axis_fit"),
            }
        ],
        **(
            {"column_bias": cv2.resize(diagnostics["bias"][None], (w, 1))[0].tolist()}
            if bias_strength
            else {}
        ),
        "version": 1,
        "shape": [n, h, w],
        "angles_deg": np.asarray(angles_deg, float).tolist(),
        "boundary_views": int(hits.any(axis=1).sum()),
        "boundary_counts": hits.sum(axis=0).tolist(),
        "poses": (pose / factors).tolist(),
        "center": float(center),
        "roll_deg": float(roll_deg),
        "grid": [height, width],
        "history": history,
        "aspect": float(aspect),
        "settings": {
            "size": size,
            "adaptive": adaptive,
            "multiscale": False,
            "smoothness": smoothness,
            "bias_strength": bias_strength,
            "cylinder_shell": cylinder_shell,
            "shell_strength": shell_strength,
            "centroid": centroid,
            "outer": outer,
            "inner": inner,
            "pose_steps": pose_steps,
            "tv": tv,
            "max_shift": max_shift,
            "max_angle": max_angle,
            "pitch": pitch,
        },
    }
