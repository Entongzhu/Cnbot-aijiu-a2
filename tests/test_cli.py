"""Integration checks for the offline commands and A2 defaults."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aijiu.__main__ import main
from aijiu.config import DEFAULT_CONFIG, ConfigError, load_settings


class ConfigTests(unittest.TestCase):
    def test_a2_defaults(self):
        settings = load_settings()
        self.assertEqual((settings.image.host, settings.image.port), ("192.168.10.166", 5001))
        self.assertEqual((settings.left_arm.role, settings.left_arm.host, settings.left_arm.port),
                         ("left", "192.168.10.18", 8080))
        self.assertEqual((settings.right_arm.role, settings.right_arm.host, settings.right_arm.port),
                         ("right", "192.168.10.19", 8080))
        self.assertEqual((settings.camera.width, settings.camera.height, settings.camera.fps), (1280, 720, 6))

    def test_invalid_settings_are_rejected(self):
        changes = (
            ({"right_arm": {"host": "192.168.10.18", "port": 8080}}, "distinct IP"),
            ({"main_host": "not-an-address"}, "main_host"),
            ({"image_port": 65536}, "image_port"),
            ({"camera": {"width": 1280, "height": 720, "fps": True}}, "camera.fps"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for overrides, message in changes:
                with self.subTest(overrides=overrides):
                    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
                    config.update(overrides)
                    path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(ConfigError, message):
                        load_settings(path)


class CliTests(unittest.TestCase):
    def test_check_and_task_previews_never_open_a_socket(self):
        commands = (
            (["check"], "Image service: http://192.168.10.166:5001/get_image"),
            (["massage", "--dry-run"], "massage: right arm at 192.168.10.19:8080"),
            (["grab", "--dry-run"], "grab: left arm at 192.168.10.18:8080"),
        )
        for args, expected in commands:
            with self.subTest(args=args), patch("socket.socket", side_effect=AssertionError("unexpected socket")):
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(main(args), 0)
                self.assertIn(expected, output.getvalue())
                if args[0] == "grab":
                    self.assertIn("Target device: 4", output.getvalue())

    def test_task_command_requires_explicit_preview_flag(self):
        output = io.StringIO()
        with redirect_stderr(output), self.assertRaises(SystemExit) as failure:
            main(["massage"])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("--dry-run", output.getvalue())

    def test_missing_config_blocks_command_before_opening_a_socket(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"
            output = io.StringIO()
            with redirect_stderr(output), patch("socket.socket", side_effect=AssertionError("unexpected socket")):
                self.assertEqual(main(["--config", str(path), "camera"]), 1)
            self.assertIn("Could not read config", output.getvalue())
