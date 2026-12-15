from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from aijiu.pose_source import PoseSource


_EMPTY = np.zeros((1, 56, 1), np.float32)
_MODEL = (Path(__file__).resolve().parents[2] / "aijiu_robot_A" /
          "vision_service" / "models" / "yolo11m-pose.onnx")


def _person():
    data = _EMPTY.copy()
    data[0, :5, 0] = [320, 320, 400, 280, 0.93]
    joints = data[0, 5:, 0].reshape(17, 3)
    joints[[5, 6, 11, 12]] = [
        [160, 400, .8], [160, 240, .9], [480, 400, .9], [480, 240, .8]
    ]
    return data


class PoseSourceTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((400, 800), np.uint8)
        self.source = PoseSource("missing.onnx")

    def test_letterbox_crop_and_duplicate_boxes(self):
        self.source._infer = Mock(side_effect=[
            np.concatenate([_person(), _person()], axis=2), _EMPTY, _EMPTY, _EMPTY
        ])
        result = self.source.landmarks(self.gray, box=(100, 50, 500, 250))
        self.assertTrue(result["ok"])
        self.assertEqual(result["method"], "pose")
        np.testing.assert_allclose(result["points"], [[200, 200], [200, 100], [400, 200], [400, 100]])
        self.assertEqual(self.source._infer.call_args_list[0].args[0].shape, (640, 640))

    def test_prone_subject_in_both_directions(self):
        for outputs, first in [([_EMPTY, _person(), _EMPTY, _EMPTY], [500, 600]),
                               ([_EMPTY, _EMPTY, _person(), _EMPTY], [300, 200]),
                               ([_EMPTY, _EMPTY, _EMPTY, _person()], [600, 300])]:
            self.source._infer = Mock(side_effect=outputs)
            result = self.source.landmarks(np.zeros((800, 800), np.uint8))
            self.assertTrue(result["ok"])
            np.testing.assert_allclose(result["points"][0], first)

    def test_multiple_distinct_people_are_not_ranked_by_score(self):
        data = np.concatenate([_person(), _person()], axis=2)
        data[0, 0, :] = [150, 490]
        data[0, 2, :] = [200, 200]
        data[0, 4, :] = [.99, .7]
        self.source._infer = Mock(return_value=data)
        self.assertIn("多个", self.source.landmarks(self.gray)["reason"])

    def test_distant_bystander_is_not_a_torso(self):
        distant = _person()
        distant[0, :5, 0] = [50, 220, 40, 85, .99]
        self.source._infer = Mock(return_value=distant)
        self.assertFalse(self.source.landmarks(self.gray)["ok"])
        self.source._infer = Mock(side_effect=[distant, _EMPTY, _EMPTY, _person()])
        self.assertTrue(self.source.landmarks(self.gray)["ok"])

    def test_padded_weak_proposal_does_not_override_reliable_joints(self):
        padded = _person()
        padded[0, 2:4, 0] = [600, 580]
        padded[0, 5 + 5 * 3 + 2, 0] = .1
        self.source._infer = Mock(side_effect=[_person(), _EMPTY, _EMPTY, padded])
        result = self.source.landmarks(self.gray)
        self.assertTrue(result["ok"])
        np.testing.assert_allclose(result["points"][0], [200, 300])

    def test_weak_joints_only_supply_clipped_outline_window(self):
        data = _person()
        data[0, 2:4, 0] = [320, 480]
        data[0, 5 + 5 * 3 + 2, 0] = .2
        self.source._infer = Mock(side_effect=[data, _EMPTY, _EMPTY, _EMPTY])
        result = self.source.landmarks(self.gray, box=(100, 50, 500, 250))
        self.assertFalse(result["ok"])
        self.assertNotIn("points", result)
        self.assertEqual(result["body_box"], [200, 50, 400, 250])

    def test_missing_weak_outside_or_wrong_model(self):
        weak = _person()
        weak[0, 5 + 12 * 3 + 2, 0] = .2
        outside = _person()
        outside[0, 5 + 5 * 3 + 1, 0] = 50
        for data, expected in [(_EMPTY, "没有检测"), (weak, "置信度"),
                               (outside, "超出"), (np.zeros((1, 84, 5)), "模型")]:
            self.source._infer = Mock(side_effect=[data, _EMPTY, _EMPTY, _EMPTY])
            result = self.source.landmarks(self.gray)
            self.assertFalse(result["ok"])
            self.assertIn(expected, result["reason"])

    def test_rejects_invalid_inputs_or_missing_file(self):
        self.assertFalse(self.source.landmarks(self.gray)["ok"])
        self.assertFalse(self.source.landmarks(self.gray[:, :, None])["ok"])
        self.assertFalse(self.source.landmarks(self.gray.astype(float))["ok"])
        for box in [(-1, 0, 12, 21), (10, 2, 10, 21), (1, 2), (0, 0, np.nan, 50)]:
            self.assertIn("搜索框", self.source.landmarks(self.gray, box=box)["reason"])

    @unittest.skipUnless(_MODEL.is_file(), "未安装可选的本地姿态模型")
    def test_local_model_rejects_blank_frame(self):
        result = PoseSource(_MODEL).landmarks(self.gray)
        self.assertFalse(result["ok"])
        self.assertIn("没有检测", result["reason"])


if __name__ == "__main__":
    unittest.main()
