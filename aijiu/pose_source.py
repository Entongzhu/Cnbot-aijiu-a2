"""Optional, offline shoulder/hip estimates from a YOLO11 pose ONNX model."""

from pathlib import Path

import cv2
import numpy as np


_SIZE = 640
_PERSON_SCORE = 0.45
_POINT_SCORE = 0.5
_TORSO = [5, 6, 11, 12]  # COCO left/right shoulder, then left/right hip


def _failure(reason):
    return {"ok": False, "method": "pose", "reason": reason}


def _letterbox(gray):
    h, w = gray.shape
    scale = _SIZE / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (_SIZE - width) // 2, (_SIZE - height) // 2
    image = np.full((_SIZE, _SIZE), 114, dtype=np.uint8)
    image[top:top + height, left:left + width] = cv2.resize(gray, (width, height))
    return image, (left, top), (width / w, height / h)


def _undo_turn(xy, turns):
    """Map continuous coordinates out of the rotated square detector input."""
    x, y = xy.T
    if turns == 1:
        return np.column_stack((y, _SIZE - x))
    if turns == -1:
        return np.column_stack((_SIZE - y, x))
    if turns == 2:
        return _SIZE - xy
    return xy


def _candidates(output, turns):
    if output.ndim != 3 or output.shape[:2] != (1, 56):
        raise ValueError("需要 YOLO11 姿态模型，输出应为 1×56×N")
    rows = output[0].T
    for row in rows[rows[:, 4] > _PERSON_SCORE]:
        if not np.isfinite(row).all() or row[4] > 1 or min(row[2:4]) <= 0:
            continue
        x, y = _undo_turn(row[:2].reshape(1, 2), turns)[0]
        w, h = row[2:4] if turns % 2 == 0 else row[2:4][::-1]
        bounds = [float(x - w / 2), float(y - h / 2), float(w), float(h)]
        torso = row[5:].reshape(17, 3)[_TORSO]
        points = _undo_turn(torso[:, :2], turns)
        score = float(torso[:, 2].min()) if np.all(torso[:, 2] <= 1) else 0.0
        joints = row[5:].reshape(17, 3)
        # Elbow & wrist visibility for each side, in the same order as the shoulders.
        arms = np.clip(joints[7:11, 2].reshape(2, 2).mean(axis=0), 0, 1)
        yield bounds, float(row[4]), points, score, arms


def _foreground_views(output, turns):
    """Ignore distant bystanders. Compare large proposals after undoing rotation."""
    view = [c for c in _candidates(output, turns)
            if max(c[0][2:]) >= .30 * _SIZE and c[0][2] * c[0][3] >= .055 * _SIZE**2]
    if not view:
        return []
    boxes, scores, *_ = zip(*view)
    keep = cv2.dnn.NMSBoxes(boxes, scores, _PERSON_SCORE, .45)
    return [view[i] for i in np.asarray(keep).flatten()]


def _same_subject(a, b):
    """A second angle can include more bed around the same subject."""
    x, y, w, h = a
    u, v, p, q = b
    intersection = max(0, min(x+w, u+p)-max(x, u)) * max(0, min(y+h, v+q)-max(y, v))
    return intersection >= .60 * min(w*h, p*q)


class PoseSource:
    """Read gray uint8 frames. The optional crop is half-open (x1, y1, x2, y2)."""

    def __init__(self, path):
        self.path = Path(path)
        self._net = None

    def _infer(self, image):
        if self._net is None:
            # A byte buffer also works for Windows paths containing Chinese text.
            self._net = cv2.dnn.readNetFromONNX(np.fromfile(self.path, np.uint8))
        self._net.setInput(cv2.dnn.blobFromImage(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), 1 / 255))
        return self._net.forward()

    def landmarks(self, gray, *, box=None):
        if (not isinstance(gray, np.ndarray) or gray.ndim != 2
                or gray.dtype != np.uint8 or not gray.size):
            return _failure("需要二维 8 位灰度图")
        height, width = gray.shape
        x1, y1, x2, y2 = 0, 0, width, height
        if box is not None:
            try:
                x1, y1, x2, y2 = (round(float(v)) for v in box)
            except (ValueError, TypeError, OverflowError):
                return _failure("躯干搜索框格式无效")
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                return _failure("躯干搜索框为空或越界")

        image, padding, scale = _letterbox(gray[y1:y2, x1:x2])
        candidates = []
        try:
            # A prone subject can have the head on either side. Fuse all views
            # in one coordinate system before deciding whether the target is unique.
            for turns in (0, 1, -1, 2):
                output = self._infer(np.rot90(image, -turns))
                candidates.extend(_foreground_views(output, turns))
        except OSError:
            return _failure("无法读取姿态模型文件")
        except cv2.error:
            return _failure("OpenCV 无法加载或运行姿态模型")
        except ValueError as exc:
            return _failure(str(exc))
        if not candidates:
            return _failure("没有检测到可信的人体")

        primary = max(candidates, key=lambda c: c[1] * c[0][2] * c[0][3])
        if any(not _same_subject(c[0], primary[0]) for c in candidates):
            return _failure("检测到多个人体候选，请缩小躯干搜索框")
        reliable = [c for c in candidates if c[3] >= _POINT_SCORE]
        if not reliable:
            # The outline may still be usable. Expose a search window, never a
            # guessed back. A separate geometry check must decide on the result.
            x, y, w, h = primary[0]
            corners = (np.array([[x, y], [x+w, y+h]]) - padding) / scale
            bounds = np.clip(corners, 0, (x2-x1, y2-y1)) + (x1, y1)
            return dict(_failure("肩或髋关键点置信度不足"),
                        body_box=np.rint(bounds).astype(int).ravel().tolist())
        # A large padded rectangle must not merge two real, distinct people.
        boxes, scores, *_ = zip(*reliable)
        if len(cv2.dnn.NMSBoxes(boxes, scores, _PERSON_SCORE, .45)) > 1:
            return _failure("检测到多个人体候选，请缩小躯干搜索框")
        _, _, points, _, arms = max(reliable, key=lambda c: c[1] * c[3])
        local = (points - padding) / scale
        if np.any(local < 0) or np.any(local >= (x2 - x1, y2 - y1)):
            return _failure("肩或髋关键点超出搜索区域")
        return {"ok": True, "method": "pose", "points": (local + (x1, y1)).tolist(),
                "arm_visibility": arms.tolist()}
