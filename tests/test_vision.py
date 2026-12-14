from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from aijiu.vision import CameraDetector, DEFAULT_WEIGHTS, EMPTY_RESULT, make_bucket_locator, skin_detection_hsv


class ArrayOutput:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Boxes:
    def __init__(self, detections):
        self.xyxy = ArrayOutput([box for box, _, _ in detections])
        self.conf = ArrayOutput([confidence for _, confidence, _ in detections])
        self.cls = ArrayOutput([label for _, _, label in detections])
        self.count = len(detections)

    def __len__(self):
        return self.count


def fake_model(*batches):
    model = Mock()
    model.names = {0: "left hand", 1: "right hand", 2: "aijiuyi", 5: "aijiusi"}
    model.predict.side_effect = [[SimpleNamespace(boxes=Boxes(batch))] for batch in batches]
    return model


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((24, 24, 3), dtype=np.uint8)
        self.depth = np.zeros((24, 24), dtype=np.float32)
        self.project = Mock(side_effect=lambda label, x, y, depth_mm: (x, y, depth_mm))

    def test_uses_most_confident_bucket_and_center_average(self):
        detector = CameraDetector(model=fake_model([
            ((1, 2, 5, 7), .9, 0),
            ((14, 1, 20, 6), .9, 1),
            ((1, 1, 3, 3), .8, 2),
            ((5, 5, 15, 15), .95, 2),
            ((6, 6, 14, 14), .94, 5),
        ]))
        self.depth[10, 10] = 700
        self.depth[11, 10] = 800
        self.depth[9, 10] = np.nan
        self.depth[10, 9] = -10

        result = detector.detect(self.image, self.depth, project_point=self.project)

        self.assertEqual(result, ((5, 2), (14, 1), 10, 10, 750, *(None,) * 6, 10, 10, 750))
        self.assertEqual(self.project.call_args_list[0].args, ("aijiuyi", 10, 10, 750))
        self.assertEqual(self.project.call_args_list[1].args, ("aijiusi", 10, 10, 750))

    def test_tries_swapped_channels_and_box_depth_median(self):
        self.image[0, 0] = (1, 2, 3)
        self.depth[5, 5:8] = (100, 500, 1200)
        model = fake_model([], [((0, 0, 20, 20), .9, 5)])

        result = CameraDetector(model=model).detect(self.image, self.depth, project_point=self.project)

        self.assertEqual(result[-3:], (10, 10, 500))
        self.assertEqual(tuple(model.predict.call_args.kwargs["source"][0, 0]), (3, 2, 1))
        self.assertFalse(model.predict.call_args.kwargs["save"])

    def test_invalid_or_missing_depth_does_not_call_projection(self):
        detector = CameraDetector(model=fake_model([((4, 4, 20, 20), .9, 5)]))
        self.depth[11, 11] = np.inf

        self.assertEqual(detector.detect(self.image, self.depth, project_point=self.project), EMPTY_RESULT)
        self.assertEqual(detector.detect(self.image, None, project_point=self.project), EMPTY_RESULT)
        self.project.assert_not_called()

    def test_calibration_is_required_before_loading_model(self):
        detector = CameraDetector(weights=Path("missing.pt"))
        with self.assertRaisesRegex(ValueError, "calibrated projection"):
            detector.detect(self.image, self.depth, project_point=None)
        with self.assertRaisesRegex(FileNotFoundError, "missing.pt"):
            detector.detect(self.image, self.depth, project_point=self.project)
        self.assertTrue(DEFAULT_WEIGHTS.is_file())

    def test_showroom_locator_projects_device_four_from_latest_frame(self):
        model = fake_model([((4, 4, 20, 20), .9, 5)])
        self.depth[12, 12] = 350
        locate = make_bucket_locator(lambda: (self.image, self.depth), self.project,
                                     detector=CameraDetector(model=model))

        self.assertEqual(locate(Event()), (12, 12, 350))
        self.project.assert_called_once_with("aijiusi", 12, 12, 350)

    def test_showroom_locator_skips_cancelled_or_stale_frame(self):
        source, detector = Mock(return_value=None), Mock()
        locate = make_bucket_locator(source, self.project, detector=detector)
        cancelled = Event()
        cancelled.set()

        self.assertIsNone(locate(cancelled))
        source.assert_not_called()
        cancelled.clear()
        self.assertIsNone(locate(cancelled))
        detector.detect.assert_not_called()

    def test_hsv_calculates_legacy_pixel_without_modifying_input(self):
        hsv = np.zeros_like(self.image)
        hsv[6:14, 8:16] = (20, 80, 220)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        original = image.copy()
        self.depth[10, 10] = 900

        self.assertEqual(skin_detection_hsv(image, self.depth, project_point=self.project), ((10, 10), 10, 10, 900))
        np.testing.assert_array_equal(image, original)
        self.project.assert_called_once_with("skin", 10, 10, 900)

    def test_hsv_invalid_depth_remains_pixel_only(self):
        hsv = np.zeros_like(self.image)
        hsv[6:14, 8:16] = (20, 80, 220)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        self.assertEqual(skin_detection_hsv(image, self.depth, project_point=self.project), ((10, 10), None, None, None))
        self.project.assert_not_called()
