from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from aijiu.vision import (
    CameraDetector, DEFAULT_WEIGHTS, EMPTY_RESULT, make_bucket_locator, white_surface_depth,
)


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
        self.image = np.full((260, 320, 3), 225, np.uint8)
        colors = [(20,20,20), (35,35,155), (50,100,10), (230,230,230),
                  (20,20,20), (40,120,155), (20,20,20)]
        for i, color in enumerate(colors):
            self.image[40+16*i:56+16*i, 110:200] = color
        self.depth = np.zeros(self.image.shape[:2], dtype=np.float32)
        self.depth[88:104, 110:200] = 560
        self.project = Mock(side_effect=lambda label, x, y, depth_mm: (x, y, depth_mm))
        self.bucket = ((70, 5, 260, 235), .94, 5)

    def test_white_center_instead_of_candidate_box_center(self):
        model = fake_model([((1, 2, 5, 7), .9, 0), ((14, 1, 20, 6), .9, 1), self.bucket])
        self.depth[95, 155] = 2400
        self.depth[94, 156] = np.nan
        result = CameraDetector(model=model).detect(self.image, self.depth, project_point=self.project)
        self.assertEqual(result[:2], ((5, 2), (14, 1)))
        self.assertEqual(result[2:11], (None,) * 9)
        np.testing.assert_allclose(result[-3:], [154.5, 95.5, 560], atol=1)
        self.assertEqual(self.project.call_args.args[0], "aijiusi")
        self.assertFalse(model.predict.call_args.kwargs["save"])

    def test_depth_intersects_curved_band_with_central_patch(self):
        import cv2

        corners = [[110, 88], [200, 88], [200, 104], [110, 104]]
        band = np.int32([[110, 54], [155, 88], [200, 54],
                         [200, 70], [155, 104], [110, 70]])
        self.depth.fill(1500)
        cv2.fillPoly(self.depth, [band], 560)
        self.assertIsNone(white_surface_depth(self.depth, corners))
        self.assertEqual(white_surface_depth(self.depth, corners, white_contour=band), 560)

    def test_malformed_or_tiny_contour_does_not_relax_sample_requirement(self):
        corners = [[110, 88], [200, 88], [200, 104], [110, 104]]
        tiny = [[153, 94], [157, 94], [157, 98], [153, 98]]
        self.assertEqual(white_surface_depth(self.depth, corners), 560)
        for contour in (tiny, [], [[1], [2, 3]], [[110, 88], [200, 88], [np.nan, 104]]):
            self.assertIsNone(white_surface_depth(self.depth, corners, white_contour=contour))

    def test_no_channel_swap_or_guess_without_visible_stripe(self):
        for batch in ([], [self.bucket]):
            model = fake_model(batch)
            detector = CameraDetector(model=model)
            image = self.image if len(batch) != 1 else np.zeros_like(self.image)
            result = detector.detect(image, self.depth, project_point=self.project)
            self.assertEqual(result, EMPTY_RESULT)
            model.predict.assert_called_once()
            self.project.assert_not_called()

    def test_duplicate_proposals_must_agree_on_the_white_band(self):
        box = ((83, 28, 231, 177), .85, 5)
        detector = CameraDetector(model=fake_model([self.bucket, box]))
        result = detector.detect(self.image, self.depth, project_point=self.project)
        np.testing.assert_allclose(result[-3:], [154.5, 95.5, 560], atol=1)
        self.project.assert_called_once()

    def test_two_distinct_sleeves_with_same_label_are_ambiguous(self):
        other = ((390, 5, 580, 235), .64, 5)
        detector = CameraDetector(model=fake_model([self.bucket, other]))
        result = detector.detect(np.hstack([self.image]*2), np.hstack([self.depth]*2),
                                 project_point=self.project)
        self.assertEqual(result, EMPTY_RESULT)
        self.project.assert_not_called()

    def test_ambiguous_or_sparse_depth_does_not_call_projection(self):
        for case in ("sparse", "two layers", "none"):
            depth = self.depth.copy()
            if case == "sparse":
                depth.fill(0)
                depth[95, 155] = 500
                depth[96, 155] = np.inf
            elif case == "two layers":
                depth[:, :155] = 1200
            else:
                depth = None
            detector = CameraDetector(model=fake_model([self.bucket]))
            self.assertEqual(detector.detect(self.image, depth, project_point=self.project), EMPTY_RESULT)
            self.project.assert_not_called()

    def test_calibration_is_required_before_loading_model(self):
        detector = CameraDetector(weights=Path("missing.pt"))
        with self.assertRaisesRegex(ValueError, "calibrated projection"):
            detector.detect(self.image, self.depth, project_point=None)
        with self.assertRaisesRegex(FileNotFoundError, "missing.pt"):
            detector.detect(self.image, self.depth, project_point=self.project)
        self.assertTrue(DEFAULT_WEIGHTS.is_file())

    def test_showroom_locator_projects_device_four_from_latest_frame(self):
        detector = CameraDetector(model=fake_model([self.bucket]))
        locate = make_bucket_locator(lambda: (self.image, self.depth), self.project, detector=detector)
        np.testing.assert_allclose(locate(Event()), [154.5, 95.5, 560], atol=1)
        self.project.assert_called_once()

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
