"""Bucket detection with explicit projection. Back analysis lives in back.py."""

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


def white_surface_depth(depth, white_polygon, *, white_contour=None):
    """Estimate visible surface depth in mm, clipping the central patch to the curved stripe."""
    import cv2

    corners = np.asarray(white_polygon, dtype=float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return None
    across = ((corners[1] - corners[0]) + (corners[2] - corners[3])) / 2
    along = ((corners[3] - corners[0]) + (corners[2] - corners[1])) / 2
    # Stay near the central face of the cylinder and away from adjacent stripes.
    offsets = np.array([[-.18, -.28], [.18, -.28], [.18, .28], [-.18, .28]])
    xy = np.rint(corners.mean(axis=0) + offsets @ [across, along]).astype(np.int32)
    x, y, w, h = cv2.boundingRect(xy)
    if x < 0 or y < 0 or x + w > depth.shape[1] or y + h > depth.shape[0]:
        return None
    mask = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), xy - np.int32([x, y]), 1)
    required = max(9, .55 * np.count_nonzero(mask))
    if white_contour is not None:
        # At steep viewing angles the tangent patch can cross the curved
        # edge of the white band. Keep the original minimum sample count.
        try:
            contour = np.asarray(white_contour, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return None
        if (contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3
                or not np.isfinite(contour).all() or (contour < 0).any()
                or (contour >= depth.shape[:2][::-1]).any()):
            return None
        local = np.rint(contour).astype(np.int32) - np.int32([x, y])
        mask &= cv2.fillPoly(np.zeros_like(mask), [local], 1)
    values = depth[y:y+h, x:x+w][mask > 0].astype(np.float32)
    valid = values[np.isfinite(values) & (values > 0)]
    if valid.size < required:
        return None
    median = float(np.median(valid))
    # A majority cluster must remain after ignoring holes and far outliers.
    inliers = valid[np.abs(valid - median) <= max(6., .025 * median)]
    if inliers.size < .75 * valid.size:
        return None
    return float(np.median(inliers))


def _project(project_point, label, x, y, depth_mm):
    pose = tuple(float(value) for value in project_point(label, x, y, depth_mm))
    if len(pose) != 3 or not np.isfinite(pose).all():
        raise ValueError("Camera projection must return three finite coordinates")
    return pose


def _unique_grip(image, candidates):
    """Several YOLO boxes may cover one sleeve. Require geometric agreement."""
    from .grip import detect_grip

    selected = None
    for target in sorted(candidates, key=lambda item: item.confidence, reverse=True):
        grip = detect_grip(image, box=target.box)
        if not grip["ok"]:
            return None
        if selected is None:
            selected = grip
            continue
        reference = np.asarray(selected["white_polygon"])
        thickness = np.linalg.norm(reference[3] - reference[0])
        distance = np.linalg.norm(np.asarray(grip["center"]) - selected["center"])
        if distance > max(2., .25 * thickness):
            return None
    return selected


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
        YOLO supplies identity and a search region only. Coordinates refer to the
        visible white-band surface. Ambiguous or unverified buckets yield empty triples.
        """
        if not callable(project_point):
            raise ValueError("Bucket coordinates require a calibrated projection")
        if image is None or depth is None:
            return EMPTY_RESULT
        image, depth = _aligned_rgbd(image, depth)
        detections = self._predict(image)

        left_hand = right_hand = None
        buckets = {}
        for detection in detections:
            x1, y1, x2, _ = detection.box
            if detection.label == "left hand":
                left_hand = (round(x2), round(y1))
            elif detection.label == "right hand":
                right_hand = (round(x1), round(y1))
            elif detection.label in BUCKET_LABELS:
                buckets.setdefault(detection.label, []).append(detection)

        coordinates = [left_hand, right_hand]
        for label in BUCKET_LABELS:
            grip = _unique_grip(image, buckets.get(label, []))
            if grip is None:
                coordinates.extend(EMPTY_POSE)
                continue
            x, y = (round(v) for v in grip["center"])
            depth_mm = white_surface_depth(depth, grip["white_polygon"],
                                           white_contour=grip.get("white_contour"))
            pose = EMPTY_POSE if depth_mm is None else _project(project_point, label, x, y, depth_mm)
            coordinates.extend(pose)
        return tuple(coordinates)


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
