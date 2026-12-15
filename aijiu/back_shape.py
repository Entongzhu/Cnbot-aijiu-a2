"""Conservative back estimate from a complete overhead silhouette and an empty bed.

Both views must share a viewpoint. Depth, when supplied, is registered in mm.
A missing head/neck/shoulder transition is grounds to request landmarks.
"""
import cv2
import numpy as np


def _foreground(gray, empty_gray, depth, empty_depth):
    if depth is not None or empty_depth is not None:
        if any(not isinstance(a, np.ndarray) or a.shape != gray.shape or a.dtype.kind not in "uif"
               for a in (depth, empty_depth)):
            raise ValueError("需要同尺寸、已对齐的当前和空床深度图（毫米）")
        valid = np.isfinite(depth) & np.isfinite(empty_depth) & (depth > 0) & (empty_depth > 0)
        if valid.mean() < 0.4:
            raise ValueError("空床与当前帧的有效深度重叠不足")
        # Only positive relief above the bed, independent of visible appearance.
        return valid & (empty_depth.astype(np.float32) - depth.astype(np.float32) > 25)

    if not isinstance(empty_gray, np.ndarray) or empty_gray.dtype != np.uint8 or empty_gray.shape != gray.shape:
        raise ValueError("需要同机位同尺寸空床照片，或点选两肩两髋")
    # Measure change in either direction relative to the scene, compensating
    # for an overall shift in exposure. No absolute clothing-intensity test.
    delta = gray.astype(np.int16) - empty_gray.astype(np.int16)
    shift = int(np.median(delta))
    change = np.abs(delta - shift)
    return change > max(6.0, 6.0 * np.median(change))


def _silhouette(raw):
    size = min(raw.shape)
    mask = raw.astype(np.uint8)
    for operation, scale in ((cv2.MORPH_CLOSE, .016), (cv2.MORPH_OPEN, .005)):
        k = max(3, round(size * scale) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, operation, kernel)
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outlines = sorted(outlines, key=cv2.contourArea, reverse=True)
    if not outlines or cv2.contourArea(outlines[0]) < raw.size * .012:
        raise ValueError("未找到完整轮廓，请检查空床对照或点选两肩两髋")
    area = cv2.contourArea(outlines[0])
    if area > raw.size * .60 or (len(outlines) > 1 and cv2.contourArea(outlines[1]) > .25 * area):
        raise ValueError("背景变化过大或有多个主体，请点选两肩两髋")
    x, y, w, h = cv2.boundingRect(outlines[0])
    if min(x, y, raw.shape[1] - x - w, raw.shape[0] - y - h) < max(2, .005 * size):
        raise ValueError("轮廓贴边或被裁切，请点选两肩两髋")
    mask.fill(0)
    cv2.drawContours(mask, outlines[:1], -1, 1, cv2.FILLED)
    return mask


def _profile(mask):
    # Project onto principal axes. The silhouette spans 100 axial bins from
    # one end to the other. No image orientation or bed coordinates assumed.
    points = cv2.findNonZero(mask).reshape(-1, 2).astype(np.float32)
    origin, axes = cv2.PCACompute(points, mean=None)
    along, across = ((points - origin) @ axes.T).T
    start, span = along.min(), np.ptp(along)
    if span < 100 or not 1.30 <= span / max(1, np.ptp(across)) <= 6.5:
        raise ValueError("轮廓尺寸或长宽比不适合定位，请点选两肩两髋")
    bins = np.clip(((along - start) * (100 / span)).astype(int), 0, 99)
    left, right = np.full(100, np.inf), np.full(100, -np.inf)
    np.minimum.at(left, bins, across)
    np.maximum.at(right, bins, across)
    if not np.isfinite(left).all():
        raise ValueError("轮廓不连续，请点选两肩两髋")
    density = np.bincount(bins, minlength=100) / ((right - left + 1) * span / 100)
    return origin[0] + start * axes[0], axes, span, left, right, density


def _estimate(left, right, density, span):
    """Look for a narrow head followed by sustained widening at the shoulders."""
    width = right - left
    peak = np.percentile(width, 90)
    candidates = []
    for i in range(10, 42):
        head = np.median(width[3:i - 2])
        after = np.median(width[i + 2:i + 10])
        before = np.median(width[i - 4:i])
        # Simple stacked rectangular objects also have a width jump. Require
        # a rounded cap or a narrowing near the neck before the shoulders.
        if min(np.mean(width[:2]), np.min(width[i - 4:i])) > .90 * head:
            continue
        if not (.35 <= head / (span * i / 100) <= 1.30 and
                .24 * after <= head <= .77 * after and after >= .68 * peak and
                before <= .80 * after and np.median(density[3:i - 2]) >= .72):
            continue
        candidates.append((after - before, i, after))
    if not candidates:
        return None
    _, shoulder, breadth = max(candidates)
    # Limit the usable length by head-to-shoulder distance AND shoulder
    # breadth; this excludes hips and legs even for a full-length subject.
    reach = min(1.35 * shoulder, 100 * breadth / span, 40)
    top, bottom = round(shoulder + .23 * reach), round(shoulder + reach)
    band = slice(top, bottom + 1)
    if bottom - top < 9 or np.median(density[band]) < .73:
        return None
    lo, hi = np.percentile(left[band], 90), np.percentile(right[band], 10)
    if hi - lo < .45 * breadth:
        return None
    mid = (lo + hi) / 2
    half = min(.28 * (hi - lo), .40 * (bottom - top) * span / 100)
    if half < 5:
        return None
    return np.array([[top, mid - half], [top, mid + half],
                     [bottom, mid + half], [bottom, mid - half]])


def detect_shape(gray, empty_gray=None, *, depth=None, empty_depth=None, head_hint=None):
    """Return inward rectangle in image pixels, or a Chinese rejection reason.

    A head hint selects an end only. It cannot override missing geometry.
    Depth takes precedence over photos and must be supplied as a pair.
    """
    has_depth = depth is not None or empty_depth is not None
    method = "shape_depth" if has_depth else "shape_gray"
    try:
        if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 48:
            raise ValueError("需要足够大的二维 8 位灰度图")
        raw = _foreground(gray, empty_gray, depth, empty_depth)
        # Keep the silhouette and the PCA point cloud small for phone photos.
        # The output is mapped back to original pixel centers below.
        h, w = raw.shape
        if max(h, w) > 1600:
            ratio = 1600. / max(h, w)
            raw = cv2.resize(raw.astype(np.uint8), (round(w*ratio), round(h*ratio)),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
        scale_xy = np.array([w / raw.shape[1], h / raw.shape[0]])
        mask = _silhouette(raw)
        start, axes, span, left, right, density = _profile(mask)
        directions = (1, -1)
        if head_hint is not None:
            try:
                hint = np.asarray(head_hint, dtype=float)
            except (ValueError, TypeError, OverflowError):
                raise ValueError("头部提示应为有效的图像像素坐标") from None
            if hint.shape != (2,) or not np.isfinite(hint).all():
                raise ValueError("头部提示应为有效的图像像素坐标")
            u, v = ((hint + .5) / scale_xy - .5 - start) @ axes.T
            if (not 0 <= hint[0] < gray.shape[1] or not 0 <= hint[1] < gray.shape[0]
                    or not -.12 <= u / span <= 1.12 or .38 < u / span < .62
                    or abs(v) > .5 * np.ptp(np.r_[left, right])):
                raise ValueError("请在轮廓头部附近给出提示，或点选两肩两髋")
            directions = (1,) if u / span < .5 else (-1,)
        results = []
        for direction in directions:
            rect = _estimate(left[::direction], right[::direction], density[::direction], span)
            if rect is None:
                continue
            if direction < 0:
                rect[:, 0] = 100 - rect[:, 0]
            rect[:, 0] *= span / 100
            polygon = np.rint(start + rect @ axes).astype(np.int32)
            region = cv2.fillConvexPoly(np.zeros_like(mask), polygon, 1).astype(bool)
            support = float(raw[region].mean())
            if mask[region].mean() >= .98 and support >= (.80 if has_depth else .30):
                results.append((polygon, support))
        if not results:
            raise ValueError("无法确认头肩与躯干轮廓，请点选两肩两髋")
        if len(results) != 1:
            raise ValueError("头尾方向不明确，请标出头部或点选两肩两髋")
        polygon, support = results[0]
        polygon = (polygon + .5) * scale_xy - .5
        return {"ok": True, "method": method, "polygon": polygon.tolist(),
                "center": polygon.mean(axis=0).tolist(), "foreground_fraction": support}
    except ValueError as exc:
        return {"ok": False, "method": method, "reason": str(exc)}
