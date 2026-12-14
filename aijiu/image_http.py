"""HTTP transport for the synchronized color and depth frame pair."""

import base64
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
from typing import Callable, Optional

import cv2
import numpy as np

from .camera_stream import FramePair, OrbbecStream, validate_frame


IMAGE_PATH = "/get_image"
JPEG_SIGNATURE = b"\xff\xd8"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ImageServiceError(RuntimeError):
    """An image request failed or did not contain a usable frame pair."""


def create_server(
    host: str, port: int, latest_frame: Callable[[], Optional[FramePair]]
) -> ThreadingHTTPServer:
    class ImageHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != IMAGE_PATH:
                self._send_json(404, {"error": "路径不存在"})
                return

            frame = latest_frame()
            if frame is None:
                self._send_json(404, {"error": "当前没有可用的彩色和深度帧"})
                return

            try:
                color, depth = frame
                validate_frame(color, depth)
                image = _encode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 75])
                depth_image = _encode(".png", depth, [cv2.IMWRITE_PNG_COMPRESSION, 0])
            except (ValueError, cv2.error) as exc:
                self._send_json(503, {"error": f"RGB-D 帧不可用：{exc}"})
                return

            self._send_json(200, {"image": image, "depth": depth_image})

        def _send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer((host, port), ImageHandler)


def _encode(extension, image, parameters):
    ok, encoded = cv2.imencode(extension, image, parameters)
    if not ok:
        raise ValueError(f"图像编码失败（{extension}）")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _decode(value, signature, mode):
    encoded = base64.b64decode(value, validate=True)
    if not encoded.startswith(signature):
        raise ValueError("图像编码与协议不符")
    return cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), mode)


class ImageClient:
    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.host = host
        self.port = port
        self.timeout = timeout

    def get_image(self) -> FramePair:
        connection = HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            connection.request("GET", IMAGE_PATH)
            response = connection.getresponse()
            body = response.read()
        except (TimeoutError, socket.timeout) as exc:
            raise ImageServiceError("图像服务请求超时") from exc
        except (HTTPException, OSError) as exc:
            raise ImageServiceError(f"无法读取图像服务：{exc}") from exc
        finally:
            connection.close()

        if response.status != 200:
            raise ImageServiceError(f"图像服务未返回帧（HTTP {response.status}）")

        try:
            data = json.loads(body)
            color = _decode(data["image"], JPEG_SIGNATURE, cv2.IMREAD_COLOR)
            depth = _decode(data["depth"], PNG_SIGNATURE, cv2.IMREAD_UNCHANGED)
            validate_frame(color, depth)
        except (ValueError, KeyError, TypeError, cv2.error) as exc:
            raise ImageServiceError(f"图像服务响应无效：{exc}") from exc
        return color, depth


def serve(settings) -> None:
    stream = OrbbecStream(settings.camera.width, settings.camera.height, settings.camera.fps)
    with create_server(settings.image.host, settings.image.port, stream.latest) as server:
        with stream:
            print(f"图像服务正在监听 {settings.image.host}:{settings.image.port}{IMAGE_PATH}")
            server.serve_forever()
