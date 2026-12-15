"""Transfer a confirmed back rectangle to a closer shot in the same sequence.

This optional 2-D registration assumes the subject, clothing and pose stayed
fixed. It cannot tell whether the source rectangle identifies the right area.
"""

import cv2
import numpy as np


_LONG_SIDE = 1440
_MIN_INLIERS = 10


def _preview(gray):
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2
            or gray.dtype != np.uint8 or min(gray.shape) < 48):
        raise ValueError("配对需要两张有效的单通道 8 位灰度图")
    h, w = gray.shape
    if max(w, h) > _LONG_SIDE:
        ratio = _LONG_SIDE / max(w, h)
        size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return gray, np.array([gray.shape[1] / w, gray.shape[0] / h])


def _rectangle(polygon, shape):
    rect = np.asarray(polygon, dtype=np.float64)
    if (rect.shape != (4, 2) or not np.isfinite(rect).all()
            or (rect < 0).any() or (rect >= shape[::-1]).any()
            or not cv2.isContourConvex(rect.astype(np.float32))):
        raise ValueError("参考背框必须包含四个顺序相邻且位于原图内的角点")
    sides = np.roll(rect, -1, axis=0) - rect
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < 12 or np.max(np.abs(sides[:2] + sides[2:])) > .05 * lengths.min():
        raise ValueError("参考背框过小或形状无效")
    if abs(sides[0] @ sides[1]) > .05 * lengths[0] * lengths[1]:
        raise ValueError("参考背框应为矩形")
    return rect


def _features(sift, image, mask=None):
    points, descriptors = sift.detectAndCompute(image, mask)
    if descriptors is None or len(points) < _MIN_INLIERS:
        raise ValueError("背框内或近图中可匹配的特征不足")
    # RootSIFT compares local gray gradients across changes in exposure.
    desc = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1))
    return np.float32([p.pt for p in points]), desc


def _matches(source, target, rect):
    if not hasattr(cv2, "SIFT_create"):
        raise ValueError("当前 OpenCV 不支持 SIFT 配对")
    mask = np.zeros_like(source)
    cv2.fillConvexPoly(mask, np.rint(rect).astype(np.int32), 255)
    sift = cv2.SIFT_create(contrastThreshold=.008, edgeThreshold=15)
    ref, a = _features(sift, source, mask)
    near, b = _features(sift, target)
    pairs = cv2.BFMatcher().knnMatch(a, b, k=2)
    # SIFT may produce several orientations at one location. Count it once.
    seen_ref, seen_near, points = set(), set(), []
    for match, other in sorted(pairs, key=lambda p: p[0].distance / max(1e-6, p[1].distance)):
        if match.distance >= .78 * other.distance:
            continue
        x, y = ref[match.queryIdx], near[match.trainIdx]
        left, right = tuple(np.rint(x)), tuple(np.rint(y))
        if left in seen_ref or right in seen_near:
            continue
        seen_ref.add(left)
        seen_near.add(right)
        points.append((x, y))
    if len(points) < _MIN_INLIERS:
        raise ValueError("背部对应点不足，请用同一姿势连续拍摄的远图和近图")
    return np.float32(points).transpose(1, 0, 2).copy()


def _fit(x, y, rect):
    transform, _ = cv2.estimateAffinePartial2D(
        x, y, method=cv2.RANSAC, ransacReprojThreshold=5,
        maxIters=1000, confidence=.995, refineIters=10,
    )
    if transform is None or not np.isfinite(transform).all():
        raise ValueError("没有稳定的背部配对变换")
    linear, offset = transform[:, :2], transform[:, 2]
    scale = np.linalg.norm(linear[:, 0])
    angle = np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))
    if not 1.15 <= scale <= 2.5 or abs(angle) > 15:
        raise ValueError("远近图的放大倍数或拍摄方向不适合配对")
    error = np.linalg.norm(x @ linear.T + offset - y, axis=1)
    # OpenCV's returned mask precedes the final refinement. Measure support
    # against the transformation that will actually be applied to the corners.
    valid = error <= 5
    if (valid.sum() < _MIN_INLIERS or valid.mean() < .35
            or np.sqrt(np.mean(error[valid] ** 2)) > 3.5):
        raise ValueError("背部对应点的几何一致性不足")

    # A single cuff or fold can fit a transform locally. Require support on
    # both axes, covering a substantial part of the reference rectangle.
    axes = np.stack((rect[1] - rect[0], rect[3] - rect[0]))
    local = (x[valid] - rect.mean(axis=0)) @ np.linalg.inv(axes)
    span = np.ptp(local, axis=0)
    hull = cv2.convexHull(local.astype(np.float32))
    if (span.min() < .40 or span.max() < .55 or cv2.contourArea(hull) < .20
            or cv2.pointPolygonTest(hull, (0, 0), True) < -.10):
        raise ValueError("对应点过于集中，无法确认整个背框的位置")
    return rect @ linear.T + offset, int(valid.sum())


def transfer_back(ref_gray, gray, polygon):
    """Return the transferred rectangle in full-resolution target pixels."""
    try:
        source, source_scale = _preview(ref_gray)
        target, target_scale = _preview(gray)
        reference = _rectangle(polygon, ref_gray.shape)
        rect = (reference + .5) * source_scale - .5
        if np.linalg.norm(np.roll(rect, -1, axis=0) - rect, axis=1).min() < 12:
            raise ValueError("参考图中背框过小，无法可靠配对")
        x, y = _matches(source, target, rect)
        projected, count = _fit(x, y, rect)
        result = (projected + .5) / target_scale - .5
        if (result < 0).any() or (result >= gray.shape[::-1]).any():
            raise ValueError("背框超出近图边缘，请拍全背部")
        return {"ok": True, "method": "paired", "polygon": result.round(2).tolist(),
                "center": result.mean(axis=0).round(2).tolist(), "inliers": count}
    except (ValueError, TypeError, OverflowError) as exc:
        return {"ok": False, "method": "paired", "reason": str(exc)}
    except cv2.error:
        return {"ok": False, "method": "paired", "reason": "OpenCV 无法完成背部配对"}
