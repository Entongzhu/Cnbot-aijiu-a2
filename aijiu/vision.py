"""Bucket detection and the legacy HSV diagnostic, with explicit projection."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


BUCKET_LABELS = ("aijiuyi", "aijiuer", "aijiusan", "aijiusi")
DEVICE_FOUR_COORDINATES = slice(11, 14)
EMPTY_POSE = (None, None, None)
EMPTY_RESULT = (None, None) + EMPTY_POSE * len(BUCKET_LABELS)
DEFAULT_WEIGHTS = Path(__file__).parent.parent / "models" / "best.pt"
ProjectPoint = Callable[[str, int, int, float], tuple[float, float, float]]


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]


def _aligned_rgbd(image, depth):
    image = np.asarray(image)
    depth = np.asarray(depth)
    if (
        image.ndim != 3 or image.shape[2] != 3 or image.size == 0
        or image.dtype != np.uint8 or depth.shape != image.shape[:2]
        or depth.dtype.kind not in "uif"
    ):
        raise ValueError("Expected aligned BGR and numeric depth images")
    return image, depth


def _positive_finite(pixels):
    pixels = pixels.astype(np.float32)
    return pixels[(pixels > 0) & np.isfinite(pixels)]


def _bucket_depth(depth, box, x, y):
    height, width = depth.shape
    if not (0 <= x < width and 0 <= y < height):
        return None

    center = depth[max(0, y - 3):min(height, y + 4), max(0, x - 3):min(width, x + 4)]
    valid = _positive_finite(center)
    if valid.size:
        return float(valid.mean())

    x1, y1, x2, y2 = box
    inset_x, inset_y = (x2 - x1) * 0.25, (y2 - y1) * 0.25
    x_min, x_max = max(0, round(x1 + inset_x)), min(width, round(x2 - inset_x))
    y_min, y_max = max(0, round(y1 + inset_y)), min(height, round(y2 - inset_y))
    if x_min >= x_max or y_min >= y_max:
        return None
    valid = _positive_finite(depth[y_min:y_max, x_min:x_max])
    return float(np.median(valid)) if valid.size else None


def _project(project_point, label, x, y, depth_mm):
    pose = tuple(float(value) for value in project_point(label, x, y, depth_mm))
    if len(pose) != 3 or not np.isfinite(pose).all():
        raise ValueError("Camera projection must return three finite coordinates")
    return pose


class CameraDetector:
    def __init__(self, weights=None, conf=0.45, imgsz=640, device=None, *, model=None):
        self.weights = Path(weights).expanduser() if weights is not None else DEFAULT_WEIGHTS
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self._model = model

    def _load_model(self):
        if not self.weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights}")
        if self.weights.stat().st_size == 0:
            raise ValueError(f"YOLO weights are empty: {self.weights}")

        from ultralytics import YOLO

        try:
            return YOLO(str(self.weights))
        except EOFError as exc:
            raise RuntimeError(f"YOLO weights appear incomplete: {self.weights}") from exc

    def _predict(self, image):
        if self._model is None:
            self._model = self._load_model()
        options = {"conf": self.conf, "imgsz": self.imgsz, "save": False, "verbose": False}
        if self.device:
            options["device"] = self.device
        results = self._model.predict(source=image, **options)
        boxes = getattr(results[0], "boxes", None) if results else None
        if boxes is None or len(boxes) == 0:
            return []
        names = self._model.names
        detections = []
        for box, confidence, class_id in zip(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()
        ):
            class_id = int(class_id)
            if isinstance(names, dict):
                name = names.get(class_id, names.get(str(class_id), class_id))
            else:
                name = names[class_id] if 0 <= class_id < len(names) else class_id
            if np.isfinite(box).all() and np.isfinite(confidence):
                detections.append(Detection(str(name), float(confidence), tuple(map(float, box))))
        return detections

    def detect(self, image, depth, *, project_point: ProjectPoint):
        """Return left/right hand pixels followed by four bucket XYZ triples in mm.

        ``project_point`` carries calibrated camera geometry supplied by the caller.
        Unsupported labels and buckets with missing depth yield empty triples.
        """
        if not callable(project_point):
            raise ValueError("Bucket coordinates require a calibrated projection")
        if image is None or depth is None:
            return EMPTY_RESULT
        image, depth = _aligned_rgbd(image, depth)
        detections = self._predict(image)
        if not detections:
            detections = self._predict(image[..., ::-1].copy())

        left_hand = right_hand = None
        buckets = {}
        for detection in detections:
            x1, y1, x2, _ = detection.box
            if detection.label == "left hand":
                left_hand = (round(x2), round(y1))
            elif detection.label == "right hand":
                right_hand = (round(x1), round(y1))
            elif detection.label in BUCKET_LABELS:
                current = buckets.get(detection.label)
                if current is None or detection.confidence > current.confidence:
                    buckets[detection.label] = detection

        coordinates = [left_hand, right_hand]
        for label in BUCKET_LABELS:
            target = buckets.get(label)
            if target is None:
                coordinates.extend(EMPTY_POSE)
                continue
            x1, y1, x2, y2 = target.box
            x, y = round((x1 + x2) / 2), round((y1 + y2) / 2)
            depth_mm = _bucket_depth(depth, target.box, x, y)
            pose = EMPTY_POSE if depth_mm is None else _project(project_point, label, x, y, depth_mm)
            coordinates.extend(pose)
        return tuple(coordinates)


def skin_detection_hsv(image, depth, *, project_point: ProjectPoint):
    """Return a diagnostic skin-color candidate, not a verified back position."""
    if not callable(project_point):
        raise ValueError("HSV candidate coordinates require a calibrated projection")
    if image is None or depth is None:
        return (None, *EMPTY_POSE)

    import cv2

    image, depth = _aligned_rgbd(image, depth)
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    skin = ((15 < hue) & (hue < 30) & (54 < saturation) & (saturation < 97)
            & (199 < value) & (value < 248))
    mask = skin.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    width = image.shape[1]
    x_offset, x_end = int(width * 0.1), int(width * 0.9)
    if x_offset >= x_end:
        return (None, *EMPTY_POSE)
    contours, _ = cv2.findContours(mask[:, x_offset:x_end], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (None, *EMPTY_POSE)
    x, y, box_width, box_height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    x, y = x_offset + x + box_width // 4, y + box_height // 2
    depth_mm = float(depth[y, x])
    if not np.isfinite(depth_mm) or depth_mm <= 0:
        return ((x, y), *EMPTY_POSE)
    return ((x, y), *_project(project_point, "skin", x, y, depth_mm))


def make_bucket_locator(latest_frame, project_point: ProjectPoint, *, detector=None):
    """Build a device-4 locator from a synchronized frame source and A2 calibration."""
    if not callable(project_point):
        raise ValueError("展厅桶定位需要 A2 相机标定")
    detector = CameraDetector() if detector is None else detector

    def locate(cancelled):
        if cancelled.is_set():
            return None
        pair = latest_frame()
        if pair is None or cancelled.is_set():
            return None
        color, depth = pair
        result = detector.detect(color, depth, project_point=project_point)
        bucket = result[DEVICE_FOUR_COORDINATES]
        if cancelled.is_set() or any(value is None for value in bucket):
            return None
        return bucket

    return locate
