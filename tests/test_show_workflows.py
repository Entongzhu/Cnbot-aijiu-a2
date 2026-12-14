from threading import Event
import unittest

from aijiu.show_workflows import (
    ShowroomWorkflows,
    WorkflowBlocked,
    WorkflowCancelled,
    WorkflowFault,
    build_simulated_workflows,
    describe_steps,
    simulate_technician_phase,
)


class RecordingBackend:
    def __init__(self):
        self.commands = []
        self.parked = {"left": True, "right": True}
        self.bucket = (10.0, 20.0, 350.0)
        self.grip = True
        self.seated = True
        self.released = False
        self.stop_result = True
        self.blocked_task = None
        self.slip_during_stage = None
        self.failed_home = False
        self.park_drift_stage = None

    def available(self, task):
        return "尚未验收" if self.blocked_task == task else None

    def is_parked(self, arm):
        return self.parked[arm]

    def scan_bucket(self, cancelled):
        return self.bucket

    def execute(self, stage, guard, *, bucket=None):
        guard()
        self.commands.append((stage, bucket))
        if self.slip_during_stage == stage:
            self.grip = False
        if self.park_drift_stage == stage:
            self.parked["left"] = False
        if self.failed_home and stage.endswith("_home"):
            active = "right" if stage.startswith("massage") else "left"
            self.parked[active] = False
        if stage == "moxa_release":
            self.released = True
        guard()

    def has_secure_grip(self):
        return self.grip

    def is_bucket_seated(self):
        return self.seated

    def is_bucket_released(self):
        return self.released

    def request_stop(self):
        return self.stop_result


class ShowroomWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.backend = RecordingBackend()
        self.workflow = ShowroomWorkflows(self.backend)
        self.event = Event()
        self.progress = []

    def run_task(self, task):
        self.workflow.run(task, self.progress.append, self.event)

    def test_massage_independently_runs_only_right_arm(self):
        self.backend.bucket = None
        self.run_task("massage")
        self.assertEqual(self.backend.commands, [
            ("massage_approach", None),
            ("massage_feedback", None),
            ("massage_withdraw", None),
            ("massage_home", None),
        ])
        self.assertEqual(tuple(self.progress), describe_steps("massage"))

    def test_moxa_independently_returns_and_releases_then_homes(self):
        self.run_task("moxa")
        names = [stage for stage, _ in self.backend.commands]
        self.assertEqual(names, [
            "grab_lift", "moxa_approach", "moxa_circles", "moxa_withdraw",
            "moxa_return", "moxa_release", "moxa_home",
        ])
        self.assertEqual(tuple(self.progress), describe_steps("moxa"))
        self.assertEqual(self.backend.commands[0][1], self.backend.bucket)

    def test_uncommissioned_or_unparked_hardware_does_not_move(self):
        self.backend.blocked_task = "massage"
        with self.assertRaisesRegex(WorkflowBlocked, "尚未验收"):
            self.run_task("massage")
        self.backend.parked["left"] = False
        with self.assertRaisesRegex(WorkflowBlocked, "待机位"):
            self.run_task("moxa")
        self.assertEqual(self.backend.commands, [])

    def test_bucket_without_valid_depth_blocks_motion(self):
        for invalid in (None, (2, 3, 0), (2, 3, float("nan"))):
            with self.subTest(observation=invalid), self.assertRaisesRegex(WorkflowBlocked, "有效深度"):
                self.backend.bucket = invalid
                self.run_task("moxa")
        self.assertEqual(self.backend.commands, [])

    def test_missing_grip_blocks_approach_and_automatic_release(self):
        self.backend.grip = False
        with self.assertRaisesRegex(WorkflowFault, "抓稳"):
            self.run_task("moxa")
        self.assertEqual([stage for stage, _ in self.backend.commands], ["grab_lift"])

    def test_grip_loss_mid_motion_aborts_without_auto_return_or_release(self):
        self.backend.slip_during_stage = "moxa_circles"
        with self.assertRaisesRegex(WorkflowFault, "夹持"):
            self.run_task("moxa")
        self.assertEqual([stage for stage, _ in self.backend.commands], [
            "grab_lift", "moxa_approach", "moxa_circles",
        ])

    def test_bucket_support_must_be_confirmed_before_opening(self):
        self.backend.seated = False
        with self.assertRaisesRegex(WorkflowFault, "桶架支撑"):
            self.run_task("moxa")
        self.assertEqual(self.backend.commands[-1][0], "moxa_return")
        self.assertFalse(self.backend.released)

    def test_no_success_without_arm_home_confirmation(self):
        self.backend.failed_home = True
        with self.assertRaisesRegex(WorkflowFault, "回待机位"):
            self.run_task("massage")

    def test_inactive_arm_leaving_park_aborts_the_active_task(self):
        self.backend.park_drift_stage = "massage_feedback"
        with self.assertRaisesRegex(WorkflowFault, "另一侧机械臂离开待机位"):
            self.run_task("massage")
        self.assertEqual([stage for stage, _ in self.backend.commands], ["massage_approach", "massage_feedback"])

    def test_cancellation_from_progress_preempts_the_next_hardware_action(self):
        def report(step):
            if step == "右臂力反馈按摩":
                self.event.set()

        with self.assertRaises(WorkflowCancelled):
            self.workflow.run("massage", report, self.event)
        self.assertEqual(self.backend.commands, [("massage_approach", None)])

    def test_stop_confirmation_requires_positive_feedback(self):
        for result in (False, None, 0, 1, True):
            self.backend.stop_result = result
            self.assertIs(self.workflow.request_stop(), result is True)

    def test_full_and_staged_simulations_use_same_progress(self):
        workflows = build_simulated_workflows(step_seconds=0)
        progress = []
        workflows.run("moxa", progress.append, self.event)
        workflows.run("massage", progress.append, self.event)
        self.assertEqual(tuple(progress), describe_steps("moxa") + describe_steps("massage"))

        for phase in ("scan", "massage", "grab", "finish"):
            with self.subTest(phase=phase):
                progress.clear()
                simulate_technician_phase(phase, progress.append, self.event)
                self.assertEqual(tuple(progress), describe_steps(phase))


if __name__ == "__main__":
    unittest.main()
