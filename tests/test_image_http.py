import base64
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from aijiu.camera_stream import MAX_FRAME_AGE_SECONDS, OrbbecStream
from aijiu.image_http import IMAGE_PATH, ImageClient, ImageServiceError, create_server


@contextmanager
def running_server(server):
    with server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def stub_server(payload):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def read_wire_payload(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", IMAGE_PATH)
        response = connection.getresponse()
        if response.status != 200:
            raise AssertionError(f"Expected HTTP 200, received {response.status}")
        return json.loads(response.read())
    finally:
        connection.close()


class ImageHttpTests(unittest.TestCase):
    def setUp(self):
        self.color = np.zeros((8, 8, 3), dtype=np.uint8)
        self.color[1:4, 1:4, 1] = 170
        self.depth = np.full((8, 8), 1200, dtype=np.uint16)
        self.depth[0, 0] = 0

    def test_recorded_frames_round_trip_with_legacy_wire_fields(self):
        source = Path(__file__).resolve().parents[2] / "cn_xiaokang"
        color_file = source / "client_received_rgb.jpg"
        depth_file = source / "client_received_depth.png"
        if not color_file.is_file() or not depth_file.is_file():
            self.skipTest("旧机历史样本未放在副本的同级目录")

        color = cv2.imdecode(np.frombuffer(color_file.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        depth = cv2.imdecode(
            np.frombuffer(depth_file.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED
        )
        with running_server(create_server("127.0.0.1", 0, lambda: (color, depth))) as port:
            payload = read_wire_payload(port)
            captured_color, captured_depth = ImageClient("127.0.0.1", port).get_image()

        self.assertEqual(set(payload), {"image", "depth"})
        self.assertTrue(base64.b64decode(payload["image"]).startswith(b"\xff\xd8"))
        self.assertTrue(base64.b64decode(payload["depth"]).startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(captured_color.shape, color.shape)
        self.assertEqual(captured_color.dtype, np.uint8)
        self.assertEqual(captured_depth.dtype, np.uint16)
        np.testing.assert_array_equal(captured_depth, depth)

    def test_complete_synthetic_frame_preserves_nonzero_and_missing_depth(self):
        with running_server(
            create_server("127.0.0.1", 0, lambda: (self.color, self.depth))
        ) as port:
            _, depth = ImageClient("127.0.0.1", port).get_image()
        np.testing.assert_array_equal(depth, self.depth)

    def test_no_frame_reports_404(self):
        with running_server(create_server("127.0.0.1", 0, lambda: None)) as port:
            with self.assertRaisesRegex(ImageServiceError, "HTTP 404"):
                ImageClient("127.0.0.1", port).get_image()

    def test_missing_or_unusable_depth_reports_503(self):
        for depth in (None, np.zeros_like(self.depth), self.depth[:2], self.depth.astype(np.uint8)):
            with self.subTest(depth=None if depth is None else (depth.shape, depth.dtype)):
                server = create_server("127.0.0.1", 0, lambda: (self.color, depth))
                with running_server(server) as port:
                    with self.assertRaisesRegex(ImageServiceError, "HTTP 503"):
                        ImageClient("127.0.0.1", port).get_image()

    def test_client_rejects_partial_and_corrupt_payloads(self):
        valid_server = create_server("127.0.0.1", 0, lambda: (self.color, self.depth))
        with running_server(valid_server) as port:
            payload = read_wire_payload(port)

        for malformed in (
            b"invalid JSON",
            json.dumps({"image": payload["image"], "depth": None}).encode(),
            json.dumps({"image": payload["image"], "depth": "invalid base64!"}).encode(),
            json.dumps({"image": payload["image"], "depth": payload["image"]}).encode(),
        ):
            with running_server(stub_server(malformed)) as port:
                with self.assertRaisesRegex(ImageServiceError, "响应无效"):
                    ImageClient("127.0.0.1", port).get_image()

    def test_connection_timeout_has_explicit_error(self):
        for timeout_type in (TimeoutError, socket.timeout):
            with self.subTest(timeout_type=timeout_type):
                with patch("aijiu.image_http.HTTPConnection.request", side_effect=timeout_type):
                    with self.assertRaisesRegex(ImageServiceError, "超时"):
                        ImageClient("127.0.0.1", 5001).get_image()

    def test_camera_callback_publishes_complete_aligned_pair_and_expires_it(self):
        _, jpeg = cv2.imencode(".jpg", self.color)
        color_frame = Mock(get_data=Mock(return_value=jpeg))
        depth_frame = Mock(
            get_data=Mock(return_value=self.depth),
            get_height=Mock(return_value=8),
            get_width=Mock(return_value=8),
            get_depth_scale=Mock(return_value=0.5),
        )
        aligned = Mock(
            get_color_frame=Mock(return_value=color_frame),
            get_depth_frame=Mock(return_value=depth_frame),
        )
        raw_frames = Mock()
        align = Mock(process=Mock(return_value=aligned))
        threshold = Mock(process=Mock(return_value=depth_frame))
        pipeline = Mock()
        sdk = SimpleNamespace(
            AlignFilter=Mock(return_value=align),
            ThresholdFilter=Mock(return_value=threshold),
            Pipeline=Mock(return_value=pipeline),
            Config=Mock(),
            OBStreamType=SimpleNamespace(COLOR_STREAM=1),
            OBAlignMode=SimpleNamespace(SW_MODE=1),
            OBSensorType=SimpleNamespace(COLOR_SENSOR=1, DEPTH_SENSOR=2),
            OBFormat=SimpleNamespace(MJPG=1, Y16=2),
        )
        stream = OrbbecStream(8, 8, 6)
        pipeline.start.assert_not_called()
        with patch.dict(sys.modules, {"pyorbbecsdk": sdk}):
            with stream, patch("aijiu.camera_stream.monotonic", return_value=20) as now:
                callback = pipeline.start.call_args.args[1]
                callback(None)
                self.assertIsNone(stream.latest())
                callback(raw_frames)
                align.process.assert_called_once_with(raw_frames)
                threshold.process.assert_called_once_with(depth_frame)
                color, depth = stream.latest()
                self.assertEqual(color.shape, self.color.shape)
                np.testing.assert_array_equal(depth, self.depth // 2)
                now.return_value += MAX_FRAME_AGE_SECONDS + 1
                self.assertIsNone(stream.latest())
        pipeline.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
