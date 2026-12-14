import unittest
from dataclasses import replace
from threading import Event
from time import perf_counter as monotonic
from unittest.mock import Mock, patch

from aijiu.config import load_settings
from aijiu.show_hardware import (
    A2Hardware,
    ArmChecks,
    ArmSample,
    GripSample,
    MoxaProgram,
    SdkArm,
    TaughtMove,
    build_hardware_workflows,
)
from aijiu.show_workflows import ShowroomWorkflows, WorkflowBlocked


_ORIGIN = (0.0,) * 6
_GOAL = (1.0,) * 6


def arm_checks():
    return ArmChecks(_ORIGIN, "test_fixture", 0.01, 0.001, 0.5, 0.1, 0.001, 0.03, 0.02)


def snapshot(joints=_ORIGIN, speed=_ORIGIN, mode="idle"):
    return ArmSample(monotonic(), mode, "test_fixture", joints, speed, _ORIGIN, (0.0,) * 3)


@patch("aijiu.show_hardware.monotonic", monotonic)
class NativeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings()
        self.sdk = Mock()
        self.sdk.rm_movej.return_value = 0
        self.sdk.rm_movec.return_value = 0
        self.sdk.rm_set_hand_angle.return_value = 0
        self.sdk.rm_set_arm_stop.return_value = 0

    def test_sdk_only_sends_nonblocking_and_waits_for_goal_feedback(self):
        next_sample = iter((snapshot(), snapshot(speed=_GOAL, mode="moving"), snapshot(joints=_GOAL)))

        def received():
            return replace(next(next_sample), captured_at=monotonic())

        arm = SdkArm(self.settings.right_arm, self.sdk, received, arm_checks())
        guard = Mock()
        arm.move(TaughtMove("joint", _GOAL, 10), guard)
        self.sdk.rm_movej.assert_called_once_with(list(_GOAL), 10, 0, 0, 0)
        self.assertGreaterEqual(guard.call_count, 3)

    def test_same_endpoint_circle_does_not_finish_before_controller_moves(self):
        arm = SdkArm(self.settings.left_arm, self.sdk, snapshot, arm_checks())
        circle = TaughtMove("circle", _ORIGIN, 10, via=_GOAL, turns=2)
        with self.assertRaisesRegex(RuntimeError, "等待机械臂到位超时"):
            arm.move(circle, lambda: None)
        self.sdk.rm_movec.assert_called_once_with(list(_GOAL), list(_ORIGIN), 10, 0, 2, 0, 0)

    def test_stopping_requires_new_stationary_feedback(self):
        pre_stop = snapshot()
        arm = SdkArm(self.settings.right_arm, self.sdk, lambda: pre_stop, arm_checks())
        self.assertFalse(arm.request_stop())
        arm = SdkArm(self.settings.right_arm, self.sdk, lambda: snapshot(speed=_GOAL), arm_checks())
        self.assertFalse(arm.request_stop())
        arm = SdkArm(self.settings.right_arm, self.sdk, snapshot, arm_checks())
        self.assertTrue(arm.request_stop())
        with self.assertRaisesRegex(RuntimeError, "停止已锁定"):
            arm.move(TaughtMove("joint", _GOAL, 10), lambda: None)
        with self.assertRaisesRegex(RuntimeError, "停止已锁定"):
            arm.hand((1,) * 6, lambda: None)
        self.sdk.rm_movej.assert_not_called()
        self.sdk.rm_set_hand_angle.assert_not_called()

    def test_cancelled_guard_prevents_commands(self):
        arm = SdkArm(self.settings.right_arm, self.sdk, snapshot, arm_checks())
        guard = Mock(side_effect=RuntimeError("cancelled"))
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            arm.move(TaughtMove("joint", _GOAL, 10), guard)
        self.sdk.rm_movej.assert_not_called()


@patch("aijiu.show_hardware.monotonic", monotonic)
class HardwareBindingTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings()
        self.left = Mock(endpoint=self.settings.left_arm, checks=arm_checks())
        self.right = Mock(endpoint=self.settings.right_arm, checks=arm_checks())
        self.left.parked.return_value = True
        self.right.parked.return_value = True
        joint = (TaughtMove("joint", _GOAL, 10),)
        circle = (TaughtMove("circle", _ORIGIN, 10, via=_GOAL),)
        self.program = MoxaProgram(
            grasp=joint, lift=joint, approach=joint, circles=circle, withdraw=joint,
            return_to_holder=joint, home=joint, close_angles=(100,) * 6,
            open_angles=(200,) * 6, bucket_min_mm=(0, 0, 100), bucket_max_mm=(100, 100, 400),
        )
        self.grip = False
        self.left.hand.side_effect = self.hand

    def hand(self, angles, guard):
        guard()
        self.grip = angles == self.program.close_angles

    def make_hardware(self, read_grip):
        return A2Hardware(
            self.left, self.right, moxa=self.program,
            detect_bucket=lambda _: (1.0, 1.0, 200.0), read_grip=read_grip,
        )

    def test_uncommissioned_service_cannot_start_either_task(self):
        workflows = build_hardware_workflows(self.settings)
        for task in ("massage", "moxa"):
            with self.assertRaisesRegex(WorkflowBlocked, "尚未安装"):
                workflows.run(task, lambda _: None, Event())
        self.assertFalse(workflows.request_stop())

    def test_no_separate_grip_provider_keeps_moxa_unavailable(self):
        hardware = self.make_hardware(None)
        with self.assertRaisesRegex(WorkflowBlocked, "夹持检测"):
            ShowroomWorkflows(hardware).run("moxa", lambda _: None, Event())
        self.left.move.assert_not_called()
        self.left.hand.assert_not_called()

    def test_hand_acknowledgement_does_not_authorize_lifting(self):
        stamp = monotonic()
        before_close = GripSample(stamp, seated=True, released=True)
        stale_after_close = GripSample(stamp, secured=True)
        hardware = self.make_hardware(lambda: stale_after_close if self.grip else before_close)
        with self.assertRaisesRegex(RuntimeError, "灵巧手反馈无法确认"):
            ShowroomWorkflows(hardware).run("moxa", lambda _: None, Event())
        self.left.hand.assert_called_once()
        self.assertEqual(self.left.move.call_count, 1)
        self.right.move.assert_not_called()

    def test_gripper_and_bucket_must_be_clear_before_pickup(self):
        hardware = self.make_hardware(lambda: GripSample(monotonic(), secured=True))
        with self.assertRaisesRegex(WorkflowBlocked, "未确认冷桶在架"):
            ShowroomWorkflows(hardware).run("moxa", lambda _: None, Event())
        self.left.hand.assert_not_called()
        self.left.move.assert_not_called()

    def test_with_verified_fixture_feedback_release_follows_seating(self):
        hardware = self.make_hardware(lambda: GripSample(
            monotonic(), secured=self.grip is True, seated=True, released=self.grip is False,
        ))
        shows = ShowroomWorkflows(hardware)
        stages = []
        shows.run("moxa", stages.append, Event())
        actions = [(entry[0], entry[1][0]) for entry in self.left.mock_calls if entry[0] in ("hand", "move")]
        self.assertEqual(actions[1], ("hand", self.program.close_angles))
        self.assertEqual(actions[-2], ("hand", self.program.open_angles))
        self.assertEqual(actions[-1], ("move", self.program.home[0]))
        self.right.move.assert_not_called()
        self.assertEqual(stages[-1], "左臂归位")

    def test_stop_covers_both_arms_if_inactive_arm_left_its_park(self):
        hardware = self.make_hardware(None)
        self.left.parked.return_value = False
        self.right.parked.return_value = False
        self.left.issue_stop.return_value = None
        self.right.issue_stop.return_value = monotonic()
        self.right.confirm_stopped.return_value = True
        self.assertFalse(hardware.request_stop())
        self.left.issue_stop.assert_called_once()
        self.right.issue_stop.assert_called_once()
        self.right.confirm_stopped.assert_called_once()
