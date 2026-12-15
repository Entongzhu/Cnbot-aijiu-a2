"""Estimate an inset back rectangle for a single, nearly axis-aligned prone figure.

The detector must supply a coarse person box. Segmentation is fitted anew to
each grayscale image. This assumes a visible head, arms beside the torso, and
a visible transition into the narrower legs. It is a 2-D visual estimate only.
"""

import cv2
import numpy as np


_METHOD = "pose_outline"


def _segment(gray, box):
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("请提供二维 8 位灰度图")
    try:
        bounds = np.asarray(box, dtype=float)
        if bounds.shape != (4,) or not np.isfinite(bounds).all():
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("需要有效的全身候选框") from None
    x, y, x2, y2 = bounds
    h, w = gray.shape
    if not (0 <= x < x2 <= w and 0 <= y < y2 <= h):
        raise ValueError("全身候选框为空或越界")
    width, height = x2 - x, y2 - y
    transposed = width > height
    if transposed:
        x, y, width, height, w, h = y, x, height, width, h, w
    if not (1.2 <= height / width <= 5.8 and height >= max(128, .35 * max(h, w))):
        raise ValueError("全身轮廓太小或方向不明确，请点选两肩两髋")

    # Normalize the longer side for bounded cost, without cutting off the
    # surrounding samples. Internal coordinates use y as the lengthwise axis.
    k = 340.0 / height
    size = (round(w * k), round(h * k))
    if min(size) < 32:
        raise ValueError("全身轮廓太窄，请调整画面")
    if transposed:
        small = cv2.resize(gray, size[::-1], interpolation=cv2.INTER_AREA).T.copy()
    else:
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    rows, cols = np.ogrid[:size[1], :size[0]]
    u = np.abs((cols / k - x) / width - .5)
    v = (rows / k - y) / height
    # Hard foreground is a small torso seed. All other regions inside the
    # padded box can switch labels. No absolute intensity test is applied.
    labels = np.full_like(small, cv2.GC_BGD)
    labels[(u < .55) & (v > -.05) & (v < 1.05)] = cv2.GC_PR_BGD
    labels[(u < .21) & (v > .04) & (v < .80)] = cv2.GC_PR_FGD
    seed = (u < .09) & (v > .35) & (v < .61)
    labels[seed] = cv2.GC_FGD
    # GrabCut starts with k-means. Keep repeat runs of the same view stable.
    cv2.setRNGSeed(7)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR), labels, None, None, None,
                2, cv2.GC_INIT_WITH_MASK)
    raw = labels & 1
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, regions, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError("没有连续的主体轮廓，请点选两肩两髋")
    index = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    subject = regions == index
    if (subject[seed].mean() < .95 or stats[index, cv2.CC_STAT_HEIGHT] < .65 * k * height
            or subject[:, 0].any() or subject[:, -1].any()):
        raise ValueError("主体不完整或横向被截断，请点选两肩两髋")
    return subject, transposed, np.array([w / size[0], h / size[1]])


def _from_end(mask, head_clipped, feet_clipped):
    length, across = mask.shape
    left = mask.argmax(axis=1)
    right = across - 1 - mask[:, ::-1].argmax(axis=1)
    width = right - left + 1
    density = mask.sum(axis=1) / width
    peak = np.percentile(width, 90)
    if not 1.7 < length / peak < 5.8:
        return None
    # The head is a single narrow lobe before sustained shoulder widening.
    wide = np.flatnonzero(width > .80 * peak)
    if not wide.size:
        return None
    shoulder = int(wide[0])
    if not .12 < shoulder / length < .43:
        return None
    head = slice(round(.045 * length), shoulder - round(.035 * length))
    head_width = np.median(width[head]) / peak
    if (not .27 < head_width < .73 or np.percentile(density[head], 10) < .95
            or width[0] > .90 * head_width * peak):
        return None

    # Arms alongside the body broaden its outline. End the torso estimate
    # before the silhouette narrows again at the hands and thighs.
    search = shoulder + round(.16 * length)
    narrow = np.flatnonzero(width[search:] < .85 * peak)
    if not narrow.size:
        return None
    hands = search + int(narrow[0])
    span = hands - shoulder
    if not (.42 < hands / length < .81 and .21 < span / length < .50):
        return None
    trunk = slice(shoulder, hands)
    legs = slice(hands + round(.05 * length), round(.95 * length))
    if (np.median(width[trunk]) < .92 * peak or np.percentile(density[trunk], 10) < .93
            or np.median(width[legs]) > .81 * peak):
        return None

    # A visible split at the feet supports the direction even when only the
    # crown is clipped. Otherwise require an intact, tapered head and a
    # narrower leg section reaching the frame boundary.
    feet = slice(round(.78 * length), round(.98 * length))
    gap = ~mask[np.arange(length), (left + right) // 2]
    split = np.count_nonzero(gap[feet] & (density[feet] < .92)) > .05 * length
    if head_clipped and (not split or width[0] > .36 * peak):
        return None
    if not split and not (feet_clipped and head_width < .60 and width[0] < .30 * peak):
        return None

    # Oblique views can include much more of the near arm. Pull the central
    # strip toward the head axis and shrink it when the view is asymmetric.
    centers = (left + right) / 2
    mid = np.median(centers[trunk])
    offset = np.median(centers[head]) - mid
    if abs(offset) > .26 * peak:
        return None
    x = mid + .60 * offset
    half = .18 * peak - .19 * abs(offset)
    top, bottom = shoulder + .10 * span, shoulder + .60 * span
    band = slice(round(top), round(bottom))
    if (np.max(left[band]) > x - half - .09 * peak or np.min(right[band]) < x + half + .09 * peak
            or mask[band, round(x - half):round(x + half)].mean() < .98):
        return None
    return np.array([[x - half, top], [x + half, top], [x + half, bottom], [x - half, bottom]])


def detect_human_shape(gray, box):
    """Return a visual estimate from a coarse (x1, y1, x2, y2) person box."""
    try:
        mask, transposed, scale = _segment(gray, box)
        lo, hi = np.flatnonzero(mask.any(axis=1))[[0, -1]]
        cropped = mask[lo:hi + 1]
        first = _from_end(cropped, lo == 0, hi == len(mask) - 1)
        last = _from_end(cropped[::-1], hi == len(mask) - 1, lo == 0)
        if (first is None) == (last is None):
            raise ValueError("无法确认头尾方向及肩臂轮廓，请点选两肩两髋")
        if last is not None:
            last[:, 1] = hi - last[:, 1]
            polygon = last
        else:
            first[:, 1] += lo
            polygon = first
        polygon = (polygon + .5) * scale - .5
        if transposed:
            polygon = polygon[:, ::-1]
        return {"ok": True, "method": _METHOD, "polygon": polygon.round(2).tolist(),
                "center": polygon.mean(axis=0).round(2).tolist()}
    except ValueError as exc:
        return {"ok": False, "method": _METHOD, "reason": str(exc)}
    except cv2.error:
        return {"ok": False, "method": _METHOD, "reason": "轮廓分割失败，请点选两肩两髋"}
