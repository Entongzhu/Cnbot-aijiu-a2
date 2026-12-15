"""Synthetic overhead silhouettes only. These tests do not measure real accuracy."""
import json
import unittest

import cv2
import numpy as np

from aijiu.back_shape import detect_shape


def person():
    figure = np.zeros((480, 480), np.uint8)
    cv2.ellipse(figure, (240, 64), (20, 26), 0, 0, 360, 1, -1)
    cv2.rectangle(figure, (226, 80), (254, 108), 1, -1)
    cv2.fillPoly(figure, [np.array([(185, 110), (214, 97), (266, 97), (295, 110),
                                    (283, 205), (290, 249), (190, 249), (197, 205)])], 1)
    for x in (215, 265):
        cv2.line(figure, (x, 234), (x, 426), 1, 34)
    return figure


class ShapeTests(unittest.TestCase):
    def setUp(self):
        self.mask = person().astype(bool)
        self.empty = np.full(self.mask.shape, 142, np.uint8)
        self.frame = self.empty.copy()
        self.frame[self.mask] = 50

    def check_back(self, result, transform=None):
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["ok"], result)
        polygon = np.array(result["polygon"], dtype=np.float32)
        if transform is not None:
            polygon = cv2.transform(polygon[None, :, :], cv2.invertAffineTransform(transform))[0]
        self.assertEqual(polygon.shape, (4, 2))
        self.assertTrue(np.all((200 < polygon[:, 0]) & (polygon[:, 0] < 280)), polygon)
        self.assertTrue(np.all((103 < polygon[:, 1]) & (polygon[:, 1] < 210)), polygon)
        self.assertGreater(cv2.contourArea(polygon), 1000)
        self.assertTrue(np.allclose(np.mean(result["polygon"], axis=0), result["center"]))

    def reject(self, result):
        json.dumps(result, allow_nan=False)
        self.assertFalse(result["ok"], result)
        self.assertTrue(result["reason"])

    def test_polarity_pattern_and_rotation(self):
        y, x = np.indices(self.mask.shape)
        for cloth in (45, 235, np.where((x // 12 + y // 8) % 2, 50, 230)):
            for angle in (0, 34, 90, 180, 281):
                with self.subTest(angle=angle, cloth=cloth if np.isscalar(cloth) else "checker"):
                    frame = np.where(self.mask, cloth, self.empty).astype(np.uint8)
                    transform = cv2.getRotationMatrix2D((240, 240), angle, 1)
                    frame = cv2.warpAffine(frame, transform, (480, 480), borderValue=142)
                    self.check_back(detect_shape(frame, self.empty), transform)

    def test_short_mannequin_with_half_the_pattern_matching_bed(self):
        y, x = np.indices(self.mask.shape)
        torso = self.mask & (y < 245)
        for background in (35, 198):
            bed = np.full(self.mask.shape, background, np.uint8)
            frame = np.where(torso & ((x // 6 + y // 6) % 2 == 1), 115, bed).astype(np.uint8)
            self.check_back(detect_shape(frame, bed))

    def test_phone_size_head_hint_and_corners(self):
        zoom = lambda x: cv2.resize(x, (2400, 2400), interpolation=cv2.INTER_NEAREST)
        full = detect_shape(zoom(self.frame), zoom(self.empty), head_hint=(1200, 320))
        self.assertTrue(full["ok"], full)
        self.check_back(full, np.array([[5., 0., 0.], [0., 5., 0.]]))

    def test_depth_can_work_without_visible_difference(self):
        bed = np.full(self.empty.shape, 1000, np.uint16)
        depth = bed.copy()
        depth[self.mask] -= 140
        depth[140:145, 238:241] = 0
        result = detect_shape(self.empty, depth=depth, empty_depth=bed)
        self.assertEqual(result["method"], "shape_depth")
        self.check_back(result)
        self.reject(detect_shape(self.frame, self.empty, depth=bed, empty_depth=bed))
        self.reject(detect_shape(self.frame, depth=depth))
        self.reject(detect_shape(self.frame, depth=np.zeros_like(depth), empty_depth=bed))

    def test_reject_empty_clipped_ambiguous_or_bed(self):
        self.reject(detect_shape(self.frame))
        self.reject(detect_shape(self.empty, self.empty))
        self.reject(detect_shape(self.empty + 24, self.empty))
        self.reject(detect_shape(self.frame[52:], self.empty[52:]))
        bed = self.empty.copy()
        bed[45:435, 130:350] = 85
        self.reject(detect_shape(bed, self.empty))
        self.reject(detect_shape(np.hstack((self.frame, self.frame)), np.hstack((self.empty, self.empty))))

    def test_reject_rectangular_pillow_with_blanket(self):
        scene = self.empty.copy()
        scene[50:140, 204:277] = 195
        scene[140:415, 180:301] = 55
        self.reject(detect_shape(scene, self.empty, head_hint=(240, 80)))

    def test_head_hint_disambiguates_but_cannot_invent_a_back(self):
        symmetric = self.frame.copy()
        symmetric[240:] = symmetric[:240][::-1]
        self.reject(detect_shape(symmetric, self.empty))
        self.check_back(detect_shape(symmetric, self.empty, head_hint=(240, 60)))
        self.reject(detect_shape(symmetric, self.empty, head_hint=(240, 239)))
        self.reject(detect_shape(symmetric, self.empty, head_hint=("x", "y")))
        self.reject(detect_shape(self.empty, self.empty, head_hint=(240, 60)))
