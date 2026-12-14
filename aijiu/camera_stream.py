"""Synchronized RGB-D frames from an explicitly started Orbbec stream."""

import logging
from threading import Lock
from time import monotonic
from typing import Optional, Tuple

import cv2
import numpy as np


FramePair = Tuple[np.ndarray, np.ndarray]
MAX_FRAME_AGE_SECONDS = 5.0
logger = logging.getLogger(__name__)


class CameraStreamError(RuntimeError):
    """The Orbbec stream could not be started."""


def validate_frame(color: np.ndarray, depth: np.ndarray) -> None:
    if (
        not isinstance(color, np.ndarray)
        or color.dtype != np.uint8
        or color.ndim != 3
        or color.shape[2] != 3
        or not color.size
    ):
        raise ValueError("彩色帧必须是非空的 8 位 BGR 图像")
    if not isinstance(depth, np.ndarray) or depth.dtype != np.uint16:
        raise ValueError("深度帧必须是 16 位无符号整数图像")
    if depth.shape != color.shape[:2]:
        raise ValueError("深度帧与彩色帧尺寸不一致")
    if not np.any(depth):
        raise ValueError("深度帧没有有效的非零深度")


class OrbbecStream:
    def __init__(self, width: int, height: int, fps: int):
        self.width = width
        self.height = height
        self.fps = fps
        self._lock = Lock()
        self._latest: Optional[FramePair] = None
        self._captured_at = 0.0

    def __enter__(self):
        try:
            import pyorbbecsdk as sdk
        except (ImportError, OSError) as exc:
            raise CameraStreamError(f"无法加载 Orbbec SDK：{exc}") from exc

        try:
            self._align = sdk.AlignFilter(align_to_stream=sdk.OBStreamType.COLOR_STREAM)
            self._threshold = sdk.ThresholdFilter()
            self._threshold.set_value_range(200, 10000)
            self._pipeline = sdk.Pipeline()
            config = sdk.Config()
            config.set_align_mode(sdk.OBAlignMode.SW_MODE)
            for sensor, pixel_format in (
                (sdk.OBSensorType.COLOR_SENSOR, sdk.OBFormat.MJPG),
                (sdk.OBSensorType.DEPTH_SENSOR, sdk.OBFormat.Y16),
            ):
                profiles = self._pipeline.get_stream_profile_list(sensor)
                config.enable_stream(
                    profiles.get_video_stream_profile(
                        self.width, self.height, pixel_format, self.fps
                    )
                )
            self._pipeline.enable_frame_sync()
            self._pipeline.start(config, self._capture)
        except Exception as exc:
            raise CameraStreamError(
                f"无法启动 Orbbec {self.width}×{self.height} @ {self.fps} FPS：{exc}"
            ) from exc
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self._pipeline.stop()
        finally:
            with self._lock:
                self._latest = None

    def latest(self) -> Optional[FramePair]:
        with self._lock:
            if monotonic() - self._captured_at > MAX_FRAME_AGE_SECONDS:
                return None
            return self._latest

    def _capture(self, frames) -> None:
        if frames is None or not frames.get_color_frame() or not frames.get_depth_frame():
            return
        try:
            aligned = self._align.process(frames)
            if not aligned:
                return
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                return
            depth_frame = self._threshold.process(depth_frame)
            if not depth_frame:
                return

            compressed_color = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
            color = cv2.imdecode(compressed_color, cv2.IMREAD_COLOR)
            raw_depth = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(
                (depth_frame.get_height(), depth_frame.get_width())
            )
            scale = depth_frame.get_depth_scale()
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("相机返回的深度比例无效")
            depth_mm = raw_depth.astype(np.float32) * scale
            depth = np.clip(depth_mm, 0, np.iinfo(np.uint16).max).astype(np.uint16)
            validate_frame(color, depth)
        except (RuntimeError, ValueError, cv2.error) as exc:
            logger.debug("跳过无效 Orbbec 帧：%s", exc)
            return

        with self._lock:
            self._latest = (color, depth)
            self._captured_at = monotonic()
