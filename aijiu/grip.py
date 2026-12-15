"""Localize the woven sleeve and the white reference band in a BGR image."""

import cv2
import numpy as np


_METHOD = "woven_stripes"
# Rectify each red stripe to this width. All distances below are in this
# local coordinate system, independent of the image resolution or location.
_WIDTH = 96
_X, _Y = 144, 76


def _red_stripes(image):
    b, g, r = cv2.split(cv2.blur(image, (3, 3)).astype(np.int16))
    # Local contrast tolerates color cast. A strong blue LED can still
    # have R > G, so rule out blue-dominated pixels at both stages.
    excess = r - g
    local = excess - cv2.blur(excess, (33, 33))
    mask = ((excess > 12) & (3 * r > 4 * g) & (2 * r > b) & ((local > 7) | (excess > 52))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 55:
            continue
        center, (w, h), angle = cv2.minAreaRect(contour)
        if w < h:
            w, h, angle = h, w, angle - 90
        # Under a high camera angle an arc fills little of its rotated box.
        if w < 23 or not 0.07 * w < h < 0.50 * w or area < 0.15 * w * h:
            continue
        a = np.deg2rad(angle)
        axis = np.array([np.cos(a), np.sin(a)]) * (w / _WIDTH)
        for direction in (1, -1):
            u = direction * axis
            yield np.array(center), np.column_stack((u, [-u[1], u[0]]))


def _arc(x):
    return 1. - np.sqrt(np.maximum(0, 1 - np.square(x)))


def _red_curve(patch):
    """Fit offset, tilt, and elliptical sag of the visible red stripe."""
    # Skip extreme silhouette edges, where the stripe disappears.
    xs = np.arange(_X-42, _X+43, 3)
    sub = patch[_Y-26:_Y+27, xs]
    b, g, r = cv2.split(cv2.blur(sub, (1, 3)).astype(np.int16))
    red = (r-g >= 12) & (3*r > 4*g) & (2*r > b)
    ok = red.sum(axis=0) >= 4
    if not ok[np.abs(xs - _X) <= 6].all() or ok.mean() < .70:
        return None
    heights = np.nanmedian(np.where(red[:, ok], np.arange(-26, 27)[:, None], np.nan), axis=0)
    u = (xs[ok] - _X) / (_WIDTH / 2)
    matrix = np.column_stack((np.ones(len(u)), u, _arc(u)))
    fit = np.linalg.lstsq(matrix, heights, rcond=None)[0]
    residual = np.abs(matrix @ fit - heights)
    if np.median(residual) > 2.4 or abs(fit[2]) > 58 or abs(fit[1]) > 12:
        return None
    return fit


def _flatten(patch, curve):
    y, x = np.indices(patch.shape[:2], dtype=np.float32)
    u = (x - _X) / (_WIDTH / 2)
    dy = curve[0] + curve[1] * u + curve[2] * _arc(u)
    return cv2.remap(patch, x, (y + dy).astype(np.float32), cv2.INTER_LINEAR)


def _match(patch, *, strong_arc):
    # Black, red, green, white, black, gold, black. Fit the spacing from
    # the observed repeat pattern, allowing for foreshortening.
    colors = np.median(patch[:, _X-23:_X+23].astype(np.float32), axis=1)
    b, g, r = cv2.blur(colors, (1, 5)).T
    y = (b + 2 * g + r) / 4
    red = r - g
    mid = _Y - 8 + np.argmax(red[_Y-8:_Y+9])
    if red[mid] < 13:
        return None
    # A flat-topped red profile should be represented by its midpoint.
    red_rows = np.flatnonzero(red[_Y-11:_Y+12] > 0.65 * red[mid])
    mid = _Y - 11 + int(round(float(np.median(red_rows))))
    # On a steep view even half a pixel per stripe becomes 2.5 pixels
    # at the last stripe. Round each expected row only after accumulating.
    pitches = np.arange(10, 26)
    if strong_arc:
        pitches = np.r_[np.arange(7, 10, .5), pitches]
    green, white, dark, gold, bottom = np.rint(mid + np.arange(1, 6)[:, None] * pitches).astype(int)
    contrast = y[white] - np.maximum(y[green], y[dark])
    gold_contrast = y[gold] - np.maximum(y[dark], y[bottom])
    valid = ((contrast > 14) & (gold_contrast > 8) & (red[green] < -3)
             & (r[gold] - b[gold] > np.minimum(5, r[white] - b[white] + 6)) & (y[white] > 42)
             & (np.maximum.reduce((r, g, b))[white]
                - np.minimum.reduce((r, g, b))[white] < 0.56 * y[white]))
    if not valid.any():
        return None
    score = contrast + 0.55 * gold_contrast - red[green] * 0.45
    i = np.argmax(np.where(valid, score, -np.inf))
    return mid, float(pitches[i])


def _sides(patch, mid, pitch):
    # Perspective makes the cylinder sides oblique even after rotating
    # the red band. Search for two parallel long edges, excluding the knob.
    rows = np.arange(round(mid - pitch), round(mid + 4 * pitch))
    edge = np.abs(cv2.Sobel(patch, cv2.CV_32F, 1, 0)).mean(axis=2)
    edge = cv2.blur(np.minimum(edge, 230), (5, 1))
    slopes = np.linspace(-0.45, 0.45, 31)
    dx = np.rint(slopes[:, None] * (rows - mid)).astype(int)
    offsets = np.arange(-11, 12)
    scores = []
    for x in (_X - _WIDTH // 2, _X + _WIDTH // 2):
        samples = edge[rows, x + dx[:, None, :] + offsets[:, None]]
        scores.append(samples.mean(axis=2) - abs(offsets) * 1.1)
    i = np.argmax(scores[0].max(axis=1) + scores[1].max(axis=1) - abs(slopes) * 10)
    left = _X - _WIDTH / 2 + offsets[scores[0][i].argmax()]
    right = _X + _WIDTH / 2 + offsets[scores[1][i].argmax()]
    return left, right, slopes[i]


def _geometry(patch, mid, pitch):
    left, right, slope = _sides(patch, mid, pitch)
    # Verify the white stripe across the sleeve, including its central
    # columns. A bright spot or a hidden band must not create a grip point.
    rows = np.arange(round(mid + pitch), round(mid + 3 * pitch) + 1)
    middle = round(mid + 2 * pitch) - rows[0]
    cols = np.linspace(left, right, 25)[3:-3]
    x = np.rint(cols + slope * (rows[:, None] - mid)).astype(int)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    signal = cv2.blur(gray, (5, 3))[rows[:, None], x]
    peak = signal[middle-2:middle+3].mean(axis=0)
    sides = np.maximum(signal[:3].mean(axis=0), signal[-3:].mean(axis=0))
    visible = peak - sides > 12
    if visible.mean() < 0.68 or not visible[8:11].all():
        return None
    white = signal > (peak + sides) / 2
    extent = white.shape[0] - white.argmax(axis=0) - white[::-1].argmax(axis=0)
    # A hand can be bright enough to pass a luminance threshold, but
    # usually spans adjacent bands. Reject a widened central stripe.
    if np.any(extent[8:11] > 1.25 * pitch):
        return None
    color = cv2.blur(patch, (5, 3))[rows[:, None], x][middle-2:middle+3].mean(axis=0)
    # Reject a colored object covering the center of an otherwise white stripe.
    if np.any(np.ptp(color[8:11], axis=1) > 0.48 * peak[8:11] + 6):
        return None
    top = rows[0] + np.median(white[:, visible].argmax(axis=0)) - 0.5
    bottom = rows[-1] - np.median(white[::-1, visible].argmax(axis=0)) + 0.5
    if not 0.45 * pitch <= bottom - top <= 1.45 * pitch:
        return None
    # The end bands are slightly wider than the inner ones. Refine each
    # outer boundary on its dark-to-light transition if clearly visible.
    def end(start, sign):
        ys = np.arange(int(start - 0.45 * pitch), int(start + 0.45 * pitch) + 1)
        xs = np.rint(cols + slope * (ys[:, None] - mid)).astype(int)
        step = sign * (np.median(gray[ys[:, None] + 2, xs], axis=1)
                       - np.median(gray[ys[:, None] - 2, xs], axis=1))
        return ys[step.argmax()] if step.max() > 15 else start

    def quad(a, b):
        return np.array([[x + slope * (y - mid), y]
                         for x, y in ((left, a), (right, a), (right, b), (left, b))])

    return quad(end(mid - 1.8 * pitch, -1), end(mid + 5.8 * pitch, 1)), quad(top, bottom)


def _unwarp(points, curve, *, contour):
    """The quad is tangent to the central face. The contour follows the arc."""
    if not contour:
        restored = points.copy()
        restored[:, 1] += curve[0] + curve[1] * (points[:, 0] - _X) / (_WIDTH / 2)
        return restored
    # Denser sampling at both sides of the visible arc.
    u = np.sin(np.linspace(-1.42, 1.42, 27))
    frac = (1 + u[:, None]) / 2
    upper = points[0] + (points[1] - points[0]) * frac
    lower = points[3] + (points[2] - points[3]) * frac
    for side in (upper, lower):
        side[:, 1] += curve[0] + curve[1] * (side[:, 0] - _X) / (_WIDTH / 2) + curve[2] * _arc(u)
    return np.vstack((upper, lower[::-1]))


def detect_grip(image, *, box=None):
    """Find the sleeve in the full image or inside a pixel xyxy proposal.

    The two four-corner polygons approximate the tangent plane around the
    front face, preserving the center used by white_surface_depth. Contours
    wrap around the curved sleeve for display. All units are source pixels.
    """
    def failure(reason):
        return {"ok": False, "method": _METHOD, "reason": reason}

    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not image.size):
        return failure("需要非空的八位 BGR 图像")
    h, w = image.shape[:2]
    x1, y1, x2, y2 = 0, 0, w, h
    if box is not None:
        try:
            bounds = np.asarray(box, dtype=float)
        except (TypeError, ValueError):
            return failure("候选框无效")
        if bounds.shape != (4,) or not np.isfinite(bounds).all():
            return failure("候选框无效")
        x1, y1, x2, y2 = np.rint(np.clip(bounds, 0, [w, h, w, h])).astype(int)
        if x1 >= x2 or y1 >= y2:
            return failure("候选框为空")
    matches = []
    # Bound memory on phone photos. Warp the final patch from the original
    # pixels so small white stripes are not measured after a second resize.
    search = image[y1:y2, x1:x2]
    scale = min(1., 1600. / max(search.shape[:2]))
    if scale < 1:
        search = cv2.resize(search, (max(1, round((x2-x1)*scale)), max(1, round((y2-y1)*scale))),
                            interpolation=cv2.INTER_AREA)
    ratio = np.array([(x2-x1) / search.shape[1], (y2-y1) / search.shape[0]])
    for origin, basis in _red_stripes(search):
        origin = (origin + .5) * ratio - .5
        basis = basis * ratio[:, None]
        offset = origin + [x1, y1] - basis @ [_X, _Y]
        # Average multiple source samples for high-resolution woven texture.
        k = min(3, max(1, int(round(np.linalg.norm(basis[:, 0])))))
        transform = np.column_stack((basis / k, offset + basis @ np.full(2, (.5 / k - .5))))
        patch = cv2.warpAffine(image, transform, (2 * _X * k, 260 * k),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        if k > 1:
            patch = cv2.resize(patch, (2 * _X, 260), interpolation=cv2.INTER_AREA)
        curve = _red_curve(patch)
        if curve is None:
            continue
        patch = _flatten(patch, curve)
        # A narrow pitch can result from foreshortening, but only when
        # the stripes wrap strongly around the cylinder. Exclude flat straps.
        fit = _match(patch, strong_arc=abs(curve[2]) >= 30)
        if fit is None:
            continue
        mid, pitch = fit
        geometry = _geometry(patch, mid, pitch)
        if geometry is None:
            continue
        polygon, white = (_unwarp(points, curve, contour=False) @ basis.T + offset
                          for points in geometry)
        center = white.mean(axis=0)
        if (not np.all((polygon >= 0) & (polygon < [w, h]))
                or not (x1 <= center[0] < x2 and y1 <= center[1] < y2)):
            continue
        sleeve_contour, white_contour = (_unwarp(points, curve, contour=True) @ basis.T + offset
                                          for points in geometry)
        if not np.all((sleeve_contour >= 0) & (sleeve_contour < [w, h])):
            continue
        matches.append((polygon, white, center, sleeve_contour, white_contour))
    if not matches:
        return failure("未找到白色带清晰可见的彩色编织段")
    if len(matches) > 1:
        return failure("发现多个编织段，请指定候选框")
    polygon, white, center, sleeve_contour, white_contour = matches[0]
    return {"ok": True, "method": _METHOD, "polygon": polygon.tolist(),
            "white_polygon": white.tolist(), "center": center.tolist(),
            "sleeve_contour": sleeve_contour.tolist(), "white_contour": white_contour.tolist()}
