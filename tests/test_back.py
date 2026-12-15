import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from aijiu.back import detect_back


class BackTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((340, 430), np.uint8)
        self.points = np.array([[100, 100], [95, 220], [310, 105], [300, 195]])

    def test_manual_rectangle_inside_rotated_torso(self):
        for angle in (0, 17, 90, 159):
            m = cv2.getRotationMatrix2D((205., 160.), angle, .85)
            pts = self.points @ m[:, :2].T + m[:, 2]
            value = detect_back(self.gray, points=pts.flatten())
            self.assertEqual(value["method"], "manual")
            hull = cv2.convexHull(pts.astype(np.float32))
            for p in value["polygon"]:
                self.assertGreater(cv2.pointPolygonTest(hull, tuple(p), True), 0)
            corners = np.asarray(value["polygon"])
            self.assertAlmostEqual(np.dot(corners[1]-corners[0], corners[2]-corners[1]), 0, delta=3)

    def test_crossed_or_offscreen_landmarks_fail(self):
        for points in (self.points[[0,1,3,2]], self.points - 160, [np.nan] * 8, [1,2,3]):
            result = detect_back(self.gray, points=points)
            self.assertFalse(result["ok"])
            self.assertNotIn("center", result)

    def test_pose_requires_grayscale_and_valid_geometry(self):
        pose = Mock()
        pose.landmarks.return_value = {"ok":True, "points":self.points}
        self.assertTrue(detect_back(self.gray, pose=pose)["ok"])
        color = cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR)
        self.assertFalse(detect_back(color, pose=pose)["ok"])
        self.assertEqual(pose.landmarks.call_count, 1)
        self.assertFalse(detect_back(self.gray, pose=pose, empty_gray=self.gray)["ok"])

    def test_depth_reference_rejects_unchanged_bed(self):
        pose = Mock()
        pose.landmarks.return_value = {"ok":True, "points":self.points}
        bed = np.full(self.gray.shape, 900, np.uint16)
        self.assertFalse(detect_back(self.gray, pose=pose, depth=bed, empty_depth=bed)["ok"])
        current = bed.copy()
        current[90:225, 75:320] = 700
        self.assertTrue(detect_back(self.gray, pose=pose, depth=current, empty_depth=bed)["ok"])

    def test_no_source_gives_no_coordinates(self):
        value = detect_back(self.gray)
        self.assertFalse(value["ok"])
        self.assertNotIn("polygon", value)

    def test_oblique_arm_margin_moves_away_from_visible_arm(self):
        pose = Mock()
        for arms, direction in [([.9, .3], 1), ([.2, .9], -1), ([.8, .8], 0)]:
            pose.landmarks.return_value = {
                "ok": True, "points": [[100, 100], [100, 200], [310, 100], [310, 200]],
                "arm_visibility": arms}
            back = detect_back(self.gray, pose=pose)
            self.assertTrue(back["ok"], back)
            self.assertEqual(back["arm_margin"], bool(direction))
            self.assertEqual(np.sign(back["center"][1] - 150), direction)
