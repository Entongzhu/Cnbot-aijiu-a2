import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aijiu.back_pair import transfer_back


class BackPairTests(unittest.TestCase):
    def setUp(self):
        self.rect = np.float32([[200, 160], [440, 160], [440, 320], [200, 320]])
        rng = np.random.default_rng(273)
        noise = rng.integers(0, 256, size=(480, 640), dtype=np.uint8)
        self.image = cv2.GaussianBlur(noise, (5, 5), 1)
        self.transform = cv2.getRotationMatrix2D((320, 240), 6, 1.5)
        self.transform[:, 2] += (15, -20)

    def _warp(self, image):
        return cv2.warpAffine(image, self.transform, (640, 480))

    def test_known_zoom_and_rotation_preserve_full_resolution_coordinates(self):
        # Unequal input resolutions exercise both preview and inverse mapping.
        ref = cv2.resize(self.image, (1920, 1440))
        target = cv2.resize(self._warp(self.image), (2560, 1920))
        result = transfer_back(ref, target, (self.rect + .5) * 3 - .5)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["method"], "paired")
        self.assertGreaterEqual(result["inliers"], 10)
        projected = self.rect @ self.transform[:, :2].T + self.transform[:, 2]
        expected = (projected + .5) * 4 - .5
        np.testing.assert_allclose(result["polygon"], expected, atol=3)
        np.testing.assert_allclose(result["center"], expected.mean(axis=0), atol=3)

    def test_unchanged_frame_unrelated_scene_and_blank_are_rejected(self):
        for target in (self.image, self.image[::-1].copy(), np.zeros_like(self.image)):
            result = transfer_back(self.image, target, self.rect)
            self.assertFalse(result["ok"])
            self.assertIn("reason", result)
            self.assertNotIn("polygon", result)

    def test_matching_background_cannot_substitute_for_missing_torso(self):
        ref = self.image.copy()
        ref[130:350, 170:470] = 120
        result = transfer_back(ref, self._warp(ref), self.rect)
        self.assertFalse(result["ok"])

    def _with_points(self, points, transform):
        x = np.float32(points)
        y = np.float32(x @ transform[:, :2].T + transform[:, 2])
        with patch("aijiu.back_pair._matches", return_value=(x, y)):
            return transfer_back(self.image, self.image, self.rect)

    def test_clustered_matches_cannot_project_the_whole_back(self):
        cluster = [(260 + i * 4, 220 + j * 4) for i in range(5) for j in range(5)]
        self.assertIn("集中", self._with_points(cluster, self.transform)["reason"])

    def test_rejects_cropped_result_and_large_rotation(self):
        points = [(x, y) for x in range(210, 431, 40) for y in range(170, 311, 40)]
        clipped = self.transform.copy()
        clipped[0, 2] += 190
        self.assertIn("超出", self._with_points(points, clipped)["reason"])
        rotated = cv2.getRotationMatrix2D((320, 240), 45, 1.5)
        self.assertIn("方向", self._with_points(points, rotated)["reason"])

    def test_invalid_image_and_polygon_rejected(self):
        for image in (None, self.image[:, :, None], self.image.astype(float)):
            self.assertFalse(transfer_back(image, self.image, self.rect)["ok"])
        for polygon in (None, self.rect[:3], self.rect - 300, self.rect * np.nan,
                        self.rect[[0, 2, 1, 3]], self.rect * .01):
            self.assertFalse(transfer_back(self.image, self.image, polygon)["ok"])
