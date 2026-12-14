import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from aijiu.image_http import ImageServiceError
from aijiu.motion import (
    CartesianTarget,
    GraspTeaching,
    MassageFeedback,
    MassageTeaching,
    inspect_task,
    plan_grasp,
    read_arm_state,
    search_grasp_target,
)


TEST_POSE = (0.0,) * 6


def example_grasp_teaching():
    return GraspTeaching(
        work_frame="test_only",
        search_joints=(TEST_POSE,),
        stow_joints=(TEST_POSE,),
        open_angles=(0,) * 6,
        hold_angles=(1,) * 6,
        stow_angles=(2,) * 6,
        grasp=CartesianTarget((1, 2, 3), (0, 0, 0)),
        apply_to_back=CartesianTarget((4, 5, 6), (0, 0, 0)),
        release=CartesianTarget((7, 8, 9), (0, 0, 0)),
        circle_via_offset_m=(0.01, 0, 0),
        circle_end_offset_m=(0, 0, 0.01),
    )


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.left = SimpleNamespace(role="left", host="192.168.10.18", port=8080)
        self.right = SimpleNamespace(role="right", host="192.168.10.19", port=8080)
        self.settings = SimpleNamespace(left_arm=self.left, right_arm=self.right)

    def test_preview_uses_correct_arms_and_never_enables_motion(self):
        massage = inspect_task(self.settings, "massage")
        grab = inspect_task(self.settings, "grab")
        self.assertIs(massage.arm, self.right)
        self.assertIs(grab.arm, self.left)
        self.assertEqual(grab.device_number, 4)
        for preview in (massage, grab):
            self.assertFalse(preview.motion_enabled)
            self.assertTrue(preview.missing)

    def test_missing_grasp_teaching_blocks_even_frame_fetch(self):
        read_frames, detect = Mock(), Mock()
        with self.assertRaisesRegex(ValueError, "示教"):
            search_grasp_target(None, read_frames, detect)
        with self.assertRaisesRegex(ValueError, "示教"):
            plan_grasp(None, (0, 0, 300), (0, 0, 300))
        read_frames.assert_not_called()
        detect.assert_not_called()

    def test_grasp_target_search_retries_missing_pair_then_uses_device_four(self):
        teaching = example_grasp_teaching()
        rgb, depth = object(), object()
        read_frames = Mock(side_effect=[None, (rgb, None), (rgb, depth)])
        detector = Mock(return_value=(None,) * 11 + (15, 25, 350))
        self.assertEqual(search_grasp_target(teaching, read_frames, detector), (15, 25, 350))
        self.assertEqual(read_frames.call_count, 3)
        detector.assert_called_once_with(rgb, depth)
        detector.return_value = (None,) * 11 + (15, 25, float('nan'))
        self.assertIsNone(search_grasp_target(teaching, lambda: (rgb, depth), detector))

    def test_image_service_failures_retry_and_last_error_is_reported(self):
        teaching = example_grasp_teaching()
        rgb, depth = object(), object()
        detector = Mock(return_value=(None,) * 11 + (15, 25, 350))
        read_frames = Mock(side_effect=[ImageServiceError("timeout"), (rgb, depth)])
        self.assertEqual(search_grasp_target(teaching, read_frames, detector), (15, 25, 350))
        self.assertEqual(read_frames.call_count, 2)

        detector.reset_mock()
        read_frames = Mock(side_effect=[ImageServiceError("timeout")] * 2 + [ImageServiceError("no frame")])
        with self.assertRaisesRegex(ImageServiceError, "no frame"):
            search_grasp_target(teaching, read_frames, detector)
        self.assertEqual(read_frames.call_count, 3)
        detector.assert_not_called()

    def test_grasp_plan_uses_only_supplied_teaching(self):
        teaching = example_grasp_teaching()
        plan = plan_grasp(teaching, (15, 25, 350), (30, 40, 290))
        self.assertEqual(plan.grasp_pose[:3], (0.016, 0.027, 0.353))
        self.assertEqual(plan.back_pose[:3], (0.034, 0.045, 0.296))
        self.assertEqual(plan.release_pose[:3], (0.022, 0.033, 0.359))
        self.assertAlmostEqual(plan.circle_via[0], 0.044)
        self.assertAlmostEqual(plan.circle_end[2], 0.306)
        self.assertEqual(plan.circle_count, 5)
        with self.assertRaisesRegex(ValueError, "灵巧手"):
            replace(teaching, hold_angles=(1001,) * 6)
        with self.assertRaisesRegex(ValueError, "背部深度"):
            plan_grasp(teaching, (15, 25, 350), (30, 40, 0))

    def test_force_feedback_retains_old_steps_deadband_and_cycle(self):
        feedback = MassageFeedback(TEST_POSE)
        self.assertEqual(feedback.next_pose((12, 0, 0))[:3], (0.001, -0.001, 0))
        self.assertEqual(feedback.next_pose((0, 0, -8))[:3], (0.002, 0, 0))
        wrench = SimpleNamespace(wrench=SimpleNamespace(force=SimpleNamespace(x=6, y=8, z=0)))
        self.assertEqual(feedback.next_from_wrench(wrench)[:3], (0.003, 0, 0))
        for _ in range(148):
            first_leg = feedback.next_pose((10, 0, 0))
        self.assertAlmostEqual(first_leg[0], 0.151)
        self.assertAlmostEqual(feedback.next_pose((10, 0, 0))[0], 0.150)
        for _ in range(149):
            second_leg = feedback.next_pose((10, 0, 0))
        self.assertAlmostEqual(second_leg[0], 0.001)
        self.assertAlmostEqual(feedback.next_pose((10, 0, 0))[0], 0.002)

    def test_massage_requires_new_path_and_back_position(self):
        with self.assertRaisesRegex(ValueError, "工作坐标系"):
            MassageTeaching("", (TEST_POSE,), (TEST_POSE,), TEST_POSE)
        teaching = MassageTeaching("test_only", (TEST_POSE,), (TEST_POSE,), TEST_POSE)
        with self.assertRaisesRegex(ValueError, "背部深度"):
            teaching.feedback((0, 0, -1))
        self.assertIsInstance(teaching.feedback((0, 0, 300)), MassageFeedback)

    def test_arm_state_uses_only_two_read_calls_and_tool_force(self):
        sdk = Mock()
        sdk.rm_get_current_arm_state.return_value = (0, {"joint": TEST_POSE, "pose": TEST_POSE})
        sdk.rm_get_force_data.return_value = (0, {"tool_zero_force_data": (1, 2, 3, 4, 5, 6)})
        state = read_arm_state(self.right, sdk)
        self.assertEqual(state.wrench_topic, "/right_arm/wrench")
        self.assertEqual(state.tool_wrench, (1, 2, 3, 4, 5, 6))
        self.assertEqual([call[0] for call in sdk.mock_calls], [
            "rm_get_current_arm_state", "rm_get_force_data",
        ])
        sdk.reset_mock()
        with self.assertRaisesRegex(ValueError, "角色"):
            read_arm_state(SimpleNamespace(role="unknown"), sdk)
        self.assertEqual(sdk.mock_calls, [])


if __name__ == "__main__":
    unittest.main()
