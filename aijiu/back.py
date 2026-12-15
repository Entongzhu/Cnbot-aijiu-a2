"""Estimate a conservative, oriented 2-D torso rectangle. Never selects by colour."""

import cv2
import numpy as np

from .back_shape import _foreground, detect_shape
from .torso_outline import detect_human_shape


def _reject(method, reason):
    return {"ok": False, "method": method, "reason": reason}


def _from_points(shape, points, method, arm_visibility=None):
    """Use the line joining the shoulder and hip midpoints as the long axis."""
    pts = np.asarray(points, dtype=float).reshape(4, 2)
    if (not np.isfinite(pts).all() or (pts < 0).any() or (pts >= shape[::-1]).any()):
        raise ValueError("肩髋点超出图像")
    shoulders, hips = pts[:2], pts[2:]
    start, end = shoulders.mean(axis=0), hips.mean(axis=0)
    length = np.linalg.norm(end - start)
    if length < 24:
        raise ValueError("肩髋距离过短，请拍全躯干")
    axis = (end - start) / length
    lateral = np.array([-axis[1], axis[0]])
    pairs = pts[[1, 3]] - pts[[0, 2]]
    widths = pairs @ lateral
    if widths[0] * widths[1] <= 0:
        if method != "manual":
            raise ValueError("模型给出的肩髋连线交叉，无法确定躯干方向")
        raise ValueError("两髋的点选顺序应与两肩一致")
    widths = np.abs(widths)
    if (widths.min() < max(14, length * .18) or widths.max() > 1.8 * length
            or widths.max() > widths.min() * 3 or (abs(pairs @ axis) > .50 * length).any()):
        raise ValueError("肩髋比例或拍摄角度不适合估计背部，请从上方拍摄")
    hull = pts[[0, 1, 3, 2]].astype(np.float32)
    if not cv2.isContourConvex(hull):
        raise ValueError("肩髋四点不能形成完整躯干")
    # In a low side view the near arm can project into the shoulder/hip
    # quadrilateral. Retreat from that side only if the arm evidence agrees.
    risk = 0.
    if arm_visibility is not None and widths.max() < .6 * length:
        a, b = arm_visibility
        if max(a, b) > .80 and abs(a-b) >= .30:
            risk = float(np.sign((b-a) * (pairs[0] @ lateral)))
    offset = -risk * .18 * widths.min() * lateral
    # Work inside the quadrilateral, not its larger axis-aligned bounding box.
    # Trim the neck and lower waist and allow extra margin in oblique photos.
    for inset in (.0, .05, .10):
        top = start + (.14 + inset) * length * axis + offset
        bottom = start + (.76 - .07 * abs(risk) - inset) * length * axis + offset
        edge = lateral * widths.min() * (.38 - .10 * abs(risk) - inset)
        corners = np.array([top - edge, top + edge, bottom + edge, bottom - edge])
        if all(cv2.pointPolygonTest(hull, tuple(p), False) >= 0 for p in corners):
            return {"method": method, "ok": True, "polygon": corners.round(2).tolist(),
                    "center": corners.mean(axis=0).round(2).tolist(),
                    "points": pts.round(2).tolist(), "arm_margin": bool(risk)}
    raise ValueError("无法在肩髋范围内放置矩形，请调整视角或检查四点")


def detect_back(gray, *, pose=None, points=None, box=None, empty_gray=None,
                depth=None, empty_depth=None, head_hint=None):
    """Single prone subject, within an optional bed crop. No controller coordinates."""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8:
        return _reject("back", "背部分析仅接受单通道 8 位灰度图")
    if points is not None:
        try:
            return _from_points(gray.shape, points, "manual")
        except (ValueError, TypeError) as exc:
            return _reject("manual", str(exc))

    previous = "没有可用的本地姿态模型"
    if pose is not None:
        candidate = pose.landmarks(gray, box=box)
        if candidate["ok"] or "body_box" in candidate:
            try:
                if candidate["ok"]:
                    result = _from_points(gray.shape, candidate["points"], "pose",
                                          candidate.get("arm_visibility"))
                else:
                    result = detect_human_shape(gray, candidate["body_box"])
                    if not result["ok"]:
                        raise ValueError(result["reason"])
                if empty_gray is None and empty_depth is None:
                    return result
                # An unchanged bystander or a poster should not win over the bed.
                raw = _foreground(gray, empty_gray, depth if empty_depth is not None else None,
                                  empty_depth)
                mask = np.zeros_like(gray)
                cv2.fillConvexPoly(mask, np.rint(result["polygon"]).astype(np.int32), 1)
                support = float(raw[mask == 1].mean())
                if support >= (.70 if empty_depth is not None else .25):
                    result["foreground_fraction"] = support
                    return result
                previous = "肩髋矩形和空床对照不一致"
            except ValueError as exc:
                previous = str(exc)
        else:
            previous = candidate["reason"]
    if empty_gray is None and empty_depth is None:
        if "点选" not in previous:
            previous += "，可提供同机位空床图或点选两肩两髋"
        return _reject("back", previous)

    h, w = gray.shape
    x1, y1, x2, y2 = (0, 0, w, h) if box is None else box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        return _reject("back", "躯干搜索范围越界")
    origin = np.array([x1, y1])

    def crop(array):
        return None if array is None else array[y1:y2, x1:x2]

    result = detect_shape(crop(gray), crop(empty_gray),
                          depth=crop(depth) if empty_depth is not None else None,
                          empty_depth=crop(empty_depth),
                          head_hint=None if head_hint is None else np.asarray(head_hint) - origin)
    if result["ok"]:
        for key in ("polygon", "center"):
            result[key] = (np.asarray(result[key]) + origin).tolist()
    elif pose is not None:
        result["reason"] = previous + "。空床对照也未通过，" + result["reason"]
    return result


def mark_back(image):
    """Optional local annotation only. Scale clicks back to original photo pixels."""
    window = "1 shoulder A   2 shoulder B   3 hip A   4 hip B   Enter accept   R reset   Esc cancel"
    h, w = image.shape[:2]
    scale = min(1., 1152/w, 720/h)
    screen = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    points = []

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(window)
    try:
        cv2.setMouseCallback(window, click)
        while True:
            preview = screen.copy()
            for i, p in enumerate(points):
                cv2.circle(preview, p, 6, (50, 180, 255), -1)
                cv2.putText(preview, str(i+1), p, cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
            cv2.imshow(window, preview)
            key = cv2.waitKey(50) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("已取消点选")
            if key in (ord('r'), ord('R')):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                return np.asarray(points) / scale
    finally:
        cv2.destroyWindow(window)
