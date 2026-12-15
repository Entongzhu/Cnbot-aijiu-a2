"""Test outline geometry using only synthetic figures and arbitrary contrasts."""

import json
import unittest

import cv2
import numpy as np

from aijiu.torso_outline import detect_human_shape


def figure():
    """Upright figure with a hood, arms against the body and a gap between feet."""
    mask = np.zeros((440, 300), np.uint8)
    cv2.ellipse(mask, (150, 69), (30, 40), 0, 0, 360, 1, -1)
    cv2.rectangle(mask, (130, 92), (170, 118), 1, -1)
    cv2.fillPoly(mask, [np.int32([(126, 105), (174, 105), (215, 131), (215, 245),
                                  (194, 253), (194, 313), (106, 313), (106, 253),
                                  (85, 245), (85, 131)])], 1)
    cv2.rectangle(mask, (108, 290), (142, 410), 1, -1)
    cv2.rectangle(mask, (158, 290), (192, 410), 1, -1)
    return mask


def rough_box(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return max(x - 18, 0), max(y - 10, 0), min(mask.shape[1], x + w + 18), min(mask.shape[0], y + h + 10)


class OutlineTests(unittest.TestCase):
    def check_reject(self, gray, box):
        result = detect_human_shape(gray, box)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["method"], "pose_outline")
        self.assertTrue(result["reason"])
        json.dumps(result, allow_nan=False)

    def test_four_directions_and_contrast_reversal(self):
        source = figure()
        for turns in range(4):
            with self.subTest(turns=turns):
                mask = np.rot90(source, turns).copy()
                gray = np.where(mask, 35, 195).astype(np.uint8)
                if turns >= 2:
                    gray = 255 - gray
                result = detect_human_shape(gray, rough_box(mask))
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["method"], "pose_outline")
                json.dumps(result, allow_nan=False)
                polygon = np.asarray(result["polygon"])
                self.assertEqual(polygon.shape, (4, 2))
                np.testing.assert_allclose(result["center"], polygon.mean(0), atol=.02)
                region = np.zeros_like(mask)
                cv2.fillConvexPoly(region, np.rint(polygon).astype(np.int32), 1)
                y, x = np.where(np.rot90(region, -turns))
                self.assertGreater(len(x), 1500)
                self.assertGreater(x.min(), 110)
                self.assertLess(x.max(), 190)
                self.assertGreater(y.min(), 117)
                self.assertLess(y.max(), 238)

    def test_no_figure_or_unusable_box(self):
        gray = np.zeros((440, 300), np.uint8)
        self.check_reject(gray, (55, 20, 245, 420))
        gray[55:395, 105:210] = 180
        self.check_reject(gray, (75, 35, 235, 410))
        for box in (None, (), (-1, 5, 120, 130), (8, 8, 30, 40), (50, 5, 260, np.nan)):
            self.check_reject(gray, box)

    def test_truncated_head_and_side_or_missing_lower_body(self):
        full = figure()
        for cut in (full[80:], full[:, 100:], full[:250]):
            self.check_reject(cut * 160, rough_box(cut))

    def test_ambiguous_ends_and_rectangular_cap(self):
        full = figure()
        ambiguous = full.copy()
        ambiguous[220:] = full[:220][::-1]
        self.check_reject(ambiguous * 180, rough_box(ambiguous))
        full[29:105, 120:181] = 1
        self.check_reject(full * 180, rough_box(full))
