import json
import unittest

import cv2
import numpy as np

from aijiu.grip import _match, detect_grip


def sleeve(angle=0, scale=1, center=(185, 154), occluded=False):
    image = np.full((330, 420, 3), 229, np.uint8)
    dark = (23, 24, 24)
    colors = [dark, (35, 35, 142), (45, 91, 18), (228, 231, 230),
              dark, (53, 119, 152), dark]
    for i, color in enumerate(colors):
        image[110 + 16*i:126 + 16*i, 162:252] = color
    if occluded:
        image[156:176, 193:221] = (36, 36, 36)
    transform = cv2.getRotationMatrix2D((206.5, 165.5), angle, scale)
    transform[:, 2] += np.array(center) - [206.5, 165.5]
    return cv2.warpAffine(image, transform, (420, 330), borderMode=cv2.BORDER_REPLICATE)


def curved_sleeve(*, pitch=30, bow=82, occluded=False):
    # Project the seven colored stripes onto the near side of a cylinder.
    yy, xx = np.indices((460, 600))
    u = (xx - 280) / 130
    surface = 236 - bow * (1 - np.sqrt(np.clip(1 - u*u, 0, 1)))
    stripe = np.floor((yy - surface) / pitch + 3.5).astype(int)
    dark = (20, 21, 24)
    colors = np.array([dark, (35, 35, 140), (42, 83, 18), (185, 190, 187),
                       dark, (54, 110, 136), dark], np.uint8)
    mask = (np.abs(u) <= 1) & (stripe >= 0) & (stripe < 7)
    image = np.full((460, 600, 3), 209, np.uint8)
    image[mask] = colors[stripe[mask]]
    if occluded:
        image[215:260, 227:333] = (141, 163, 184)
    return image


class GripTests(unittest.TestCase):
    def test_fractional_spacing_only_on_curved_view(self):
        patch = np.full((260, 288, 3), 18, np.uint8)
        colors = [(35, 35, 142), (44, 92, 20), (155, 158, 165),
                  (18, 18, 18), (60, 110, 156), (18, 18, 18)]
        for i, color in enumerate(colors):
            y = round(76 + i * 7.5)
            patch[y-3:y+4] = color
        self.assertEqual(_match(patch, strong_arc=True), (76, 7.5))
        self.assertIsNone(_match(patch, strong_arc=False))

    def test_curved_stripe_center_and_contour(self):
        for pitch, bow in ((30, 82), (22, 104)):
            result = detect_grip(curved_sleeve(pitch=pitch, bow=bow))
            self.assertTrue(result["ok"], result)
            np.testing.assert_allclose(result["center"], [280, 236], atol=2)
            np.testing.assert_allclose(np.mean(result["white_polygon"], axis=0), result["center"])
            contour = np.array(result["white_contour"])
            self.assertGreater(np.ptp(contour[:, 1]), 0.7 * bow)
            self.assertGreater(len(result["sleeve_contour"]), 4)
            json.dumps(result, allow_nan=False)

    def test_thin_straight_strap_and_covered_curved_stripe(self):
        self.assertFalse(detect_grip(curved_sleeve(pitch=22, bow=0))["ok"])
        self.assertFalse(detect_grip(curved_sleeve(occluded=True))["ok"])

    def test_blue_light_is_not_a_red_band(self):
        # Blue light can have a stronger red channel than green. Even if
        # the other stripes match perfectly, this is not a red anchor.
        image = sleeve()
        image[114:130, 140:230] = (242, 8, 40)
        self.assertFalse(detect_grip(image)["ok"])

    def test_center_and_extents(self):
        image = sleeve()
        original = image.copy()
        result = detect_grip(image)
        self.assertTrue(result["ok"], result)
        json.dumps(result, allow_nan=False)
        np.testing.assert_array_equal(image, original)
        np.testing.assert_allclose(result["center"], [185, 154], atol=1.5)
        np.testing.assert_allclose(np.ptp(result["polygon"], axis=0), [90, 112], atol=5)
        np.testing.assert_allclose(np.ptp(result["white_polygon"], axis=0), [90, 16], atol=4)

    def test_scale_rotation_translation_and_box(self):
        for angle, scale in [(32, .62), (88, 1.35), (-17, 1.7), (170, 1.0)]:
            with self.subTest(angle=angle, scale=scale):
                image = sleeve(angle, scale, (264, 179))
                result = detect_grip(image, box=[135, 28, 402, 329])
                self.assertTrue(result["ok"], result)
                np.testing.assert_allclose(result["center"], [264, 179], atol=2.0)
                np.testing.assert_allclose(result["center"], np.mean(result["white_polygon"], axis=0))

    def test_occlusion_and_false_positives(self):
        for image in (sleeve(occluded=True), np.full((150, 100, 3), 255, np.uint8),
                      np.zeros((100, 110, 3), np.uint8)):
            result = detect_grip(image)
            self.assertFalse(result["ok"], result)
            self.assertNotIn("center", result)
        image = sleeve()
        image[144:164, 139:231] = 27
        self.assertFalse(detect_grip(image)["ok"])

    def test_phone_resolution_preserves_original_coordinates(self):
        large = cv2.resize(sleeve(angle=-19), None, fx=6, fy=6)
        result = detect_grip(large)
        self.assertTrue(result["ok"], result)
        np.testing.assert_allclose(result["center"], [1112.5, 926.5], atol=7)

    def test_bright_occluder_and_wrong_band_order(self):
        for color in [(72, 169, 224), (250, 250, 250)]:
            image = sleeve()
            image[140:170, 176:194] = color
            self.assertFalse(detect_grip(image)["ok"])
        image = sleeve()
        image[129:145, 140:230] = (18, 30, 30)
        self.assertFalse(detect_grip(image)["ok"])

    def test_ambiguous_targets_and_invalid_box(self):
        image = np.hstack((sleeve(), sleeve()))
        self.assertFalse(detect_grip(image)["ok"])
        result = detect_grip(image, box=[500, 50, 710, 271])
        self.assertTrue(result["ok"], result)
        np.testing.assert_allclose(result["center"], [605, 154], atol=1.5)
        for box in ([0, 0, 15, 30], [10, 10, 8, 8], [0, 0, np.nan, 10], [1]):
            self.assertFalse(detect_grip(image, box=box)["ok"])


if __name__ == "__main__":
    unittest.main()
