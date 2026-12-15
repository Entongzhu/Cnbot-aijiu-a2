import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aijiu.__main__ import main
from aijiu.vision_cli import _save, load_image


class OfflineTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "试拍.png"
        self.image = np.zeros((120, 160, 3), np.uint8)
        self.path.write_bytes(cv2.imencode(".png", self.image)[1].tobytes())

    def run_cli(self, *extra):
        log = io.StringIO()
        with patch("socket.socket", side_effect=AssertionError("禁止连接设备")), \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            return main(["vision-test", "--image", str(self.path), "--out", str(self.folder),
                         "--no-pose", *extra]), log

    def test_overlay_and_json_keep_source(self):
        result = {"back": {"ok": True, "polygon": [[10,20],[30,20],[30,60],[10,60]],
                           "center": [20,40]}, "grip": {"ok": False, "reason": "不可见"}}
        _save(self.folder, self.path, self.image, result)
        np.testing.assert_array_equal(load_image(self.path), self.image)
        self.assertTrue(load_image(self.folder / "试拍.png.overlay.png").any())
        saved = json.loads((self.folder / "试拍.png.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["grip"]["reason"], "不可见")

    def test_invalid_depth(self):
        rc, log = self.run_cli("--depth", str(self.path))
        self.assertEqual(rc, 1)
        self.assertIn("16 位", log.getvalue())

    def test_no_robot_or_model_required_to_reject_empty_photo(self):
        rc, log = self.run_cli("--empty", str(self.path))
        self.assertEqual(rc, 0, log.getvalue())
        result = json.loads((self.folder / "试拍.png.json").read_text(encoding="utf-8"))
        self.assertEqual(result["size"], [160, 120])
        for task in ["back", "grip"]:
            self.assertFalse(result[task]["ok"])
            self.assertNotIn("center", result[task])
            self.assertTrue(result[task]["reason"])

    def test_points_explicitly_marked_as_manual(self):
        with patch("socket.socket", side_effect=AssertionError("禁止连接设备")), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = main(["vision-test", "--image", str(self.path), "--out", str(self.folder),
                       "--task", "back", "--points", "30", "33", "30", "88",
                       "129", "35", "129", "78"])
        self.assertEqual(rc, 0)
        result = json.loads((self.folder / "试拍.png.json").read_text(encoding="utf-8"))
        self.assertTrue(result["back"]["ok"])
        self.assertEqual(result["back"]["method"], "manual")
        self.assertNotIn("grip", result)

    def test_misaligned_depth(self):
        depth = self.folder / "深度.png"
        depth.write_bytes(cv2.imencode(".png", np.ones((50, 75), np.uint16))[1].tobytes())
        rc, log = self.run_cli("--depth", str(depth))
        self.assertEqual(rc, 1)
        self.assertIn("尺寸", log.getvalue())

    def test_reference_only_runs_when_single_image_failed(self):
        ref = self.folder / "远照.png"
        ref.write_bytes(self.path.read_bytes())
        fail = {"ok": False, "reason": "躯干不完整", "method": "back"}
        polygon = [[10, 20], [30, 20], [30, 60], [10, 60]]
        found = {"ok": True, "method": "pose", "polygon": polygon, "center": [20, 40]}
        for first in (fail, found):
            with patch("aijiu.back.detect_back", side_effect=[first, found]) as detect, \
                    patch("aijiu.back_pair.transfer_back", return_value=dict(found, method="paired")) as pair, \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = main(["vision-test", "--image", str(self.path), "--reference", str(ref),
                           "--out", str(self.folder), "--task", "back"])
            self.assertEqual(rc, 0)
            result = json.loads((self.folder / "试拍.png.json").read_text(encoding="utf-8"))["back"]
            if first["ok"]:
                self.assertEqual(detect.call_count, 1)
                pair.assert_not_called()
                self.assertEqual(result, found)
            else:
                pair.assert_called_once()
                self.assertEqual(result["method"], "paired")
                self.assertEqual(result["reference"], ref.name)
                self.assertEqual(result["single_reason"], fail["reason"])

    def test_reference_does_not_mix_with_no_pose(self):
        rc, log = self.run_cli("--reference", str(self.path))
        self.assertEqual(rc, 1)
        self.assertIn("--reference", log.getvalue())
