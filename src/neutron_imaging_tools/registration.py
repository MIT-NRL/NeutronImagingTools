"""Detector registration on cropped, native Y,X arrays."""
import cv2
import numpy as np


def _texture(image, sigma):
    a = np.asarray(image, np.float32)
    smooth = cv2.GaussianBlur(a, (0, 0), sigma)
    return smooth - cv2.GaussianBlur(smooth, (0, 0), max(6., sigma * 3))


def _match(white, sample, point, half, sigma, refine, radius):
    # Filter both windows with the same halo to avoid artificial border features.
    y, x = point
    h, w = white.shape
    r = min(radius, y, x, h-1-y, w-1-x)
    if r < 3:
        raise ValueError("Choose a white-field spot farther from the edge.")
    halo = int(10 * sigma + 20)
    def patch(image, margin):
        ys, xs = max(0, y-margin-halo), max(0, x-margin-halo)
        a = _texture(image[ys:y+margin+halo+1, xs:x+margin+halo+1], sigma)
        top, left = max(0, y-margin), max(0, x-margin)
        return a[top-ys:y+margin+1-ys, left-xs:x+margin+1-xs], np.array([top, left])
    template, _ = patch(white, r)
    search, origin = patch(sample, r+half)
    if template.std() < 1e-6:
        return point, 0.
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    iy, ix = np.unravel_index(scores.argmax(), scores.shape)
    loc = np.array([iy, ix], float)
    if refine:
        for i, (line, j) in enumerate(((scores[:, ix], iy), (scores[iy], ix))):
            if 0 < j < len(line)-1:
                a, b, c = line[j-1:j+2]
                if a+c < 2*b:
                    loc[i] += .5*(a-c)/(a+c-2*b)
    return (origin+r+loc).tolist(), float(scores[iy, ix])


def estimate(white, sample, points, options):
    if white.shape != sample.shape or not all(np.isfinite(a).all() for a in (white, sample)):
        raise ValueError("Registration requires matching finite white and sample images.")
    method = options.get("method", "minimum")
    half, sigma, refine = (options[k] for k in ("half", "smooth_sigma", "subpixel"))
    auto = method == "grid"
    if auto:
        if min(white.shape) < 96:
            raise ValueError("Automatic grid matching needs at least 96 × 96 pixels.")
        points = [(int(y), int(x)) for y in np.linspace(0.12, .88, 7)*white.shape[0]
                  for x in np.linspace(.12, .88, 7)*white.shape[1]]
    pairs = []
    for p in points:
        if method == "minimum":
            from neutron_imaging_tools.alignment import _min_of_smoothed_center
            a, b = [_min_of_smoothed_center(img, p, half, sigma, refine)[0]
                    for img in (white, sample)]
            score = 1.
        else:
            a = p
            b, score = _match(white, sample, p, half, sigma, refine, min(80, min(white.shape)//16) if auto else 20)
        pairs.append((a, b, score))
    src, dst, scores = (np.asarray(v, float) for v in zip(*pairs))
    src, dst = src[:, ::-1], dst[:, ::-1]
    good = scores >= (.16 if auto else .35)
    rigid = options.get("tilt", False)
    minimum = 4 if auto else 2 if rigid else 1
    if good.sum() < minimum:
        raise ValueError("Too few reliable matches. Choose distinct spots or increase search width.")
    center = (np.array(white.shape[::-1])-1)/2

    def fit(mask):
        a, b = src[mask]-center, dst[mask]-center
        if not rigid:
            return np.eye(2), np.median(b-a, axis=0)
        x, y = a-a.mean(0), b-b.mean(0)
        if min(np.linalg.norm(x), np.linalg.norm(y)) < 5:
            raise ValueError("Tilt needs well-separated, distinct spots.")
        angle = np.arctan2(x[:, 0] @ y[:, 1] - x[:, 1] @ y[:, 0], (x*y).sum())
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        return rotation, b.mean(0)-rotation @ a.mean(0)

    def errors(rotation, shift):
        return np.linalg.norm((src-center) @ rotation.T+center+shift-dst, axis=1)

    if good.sum() >= 3:
        # Deterministic consensus over minimal fits, excluding obscured patches.
        from itertools import combinations
        best = (0, -np.inf)
        accepted = None
        for subset in combinations(np.flatnonzero(good)[:64], 2 if rigid else 1):
            try:
                residual = errors(*fit(list(subset)))
            except ValueError:
                continue
            mask = good & (residual <= 2.)
            rank = (mask.sum(), -residual[mask].sum())
            if rank > best:
                best, accepted = rank, mask
        if accepted is None or accepted.sum() < max(minimum, 2):
            raise ValueError("Inconsistent matches. Select clearer detector features.")
        good = accepted
    rotation, shift = fit(good)
    residual = errors(rotation, shift)
    if good.sum() >= 3 and residual[good].max() > 2:
        good &= residual <= 2
        if good.sum() < max(minimum,2):
            raise ValueError("Too few consistent matches after refinement.")
        rotation, shift = fit(good)
        residual = errors(rotation, shift)
    if residual[good].max() > 3:
        raise ValueError("Spot separation changed. Check the matches and search width.")
    matrix = np.column_stack((rotation, center + shift - rotation @ center))
    return dict(white_shift_yx_pixels=shift[::-1].tolist(),
                roll_degrees=float(np.degrees(np.arctan2(*rotation[1]))),
                matrix_xy=matrix.tolist(), method=method,
                matches=[dict(white_yx=a[::-1].tolist(), sample_yx=b[::-1].tolist(),
                              used=bool(ok), score=float(s) if method != "minimum" else None,
                              error_px=float(e))
                         for a,b,ok,s,e in zip(src,dst,good,scores,residual)])


def register(white, sample, points, options):
    result = estimate(white, sample, points, options)
    if options.get("tilt"):
        aligned = cv2.warpAffine(white, np.asarray(result["matrix_xy"]), white.shape[::-1],
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    else:
        from neutron_imaging_tools.alignment import shift_image
        aligned = shift_image(white, tuple(result["white_shift_yx_pixels"]), mode="fourier")
    return np.asarray(aligned, np.float32), result
