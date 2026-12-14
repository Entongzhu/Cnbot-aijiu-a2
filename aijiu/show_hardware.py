"""Hardware boundary for a separately commissioned A2 showroom installation.

The default factory never loads a vendor library. Active integrations must
provide typed, measured controller and gripper feedback with the taught paths.
"""

from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Real
from threading import Event, Lock
from time import monotonic, sleep
from typing import Optional, Tuple

from .config import ArmEndpoint
from .motion import MassageFeedback, Pose, Vector3


def _finite(values, length):
    try:
        return len(values) == length and all(
            isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
            for value in values
        )
    except TypeError:
        return False


def _inside(values, lower, upper):
    return all(lo <= value <= hi for value, lo, hi in zip(values, lower, upper))


def _near(actual, expected, tolerance):
    return all(abs(actual_value - target) <= tolerance for actual_value, target in zip(actual, expected))


@dataclass(frozen=True)
class ArmSample:
    """Independent controller telemetry with a monotonic reception timestamp."""

    captured_at: float
    mode: str  # idle, moving, streaming, stopped or fault, mapped from the actual controller
    work_frame: str
    joints: Pose
    joint_speed: Pose
    pose: Pose
    tool_force_n: Vector3


@dataclass(frozen=True)
class ArmChecks:
    park_joints: Pose
    work_frame: str
    joint_tolerance_deg: float
    pose_tolerance: float
    stationary_speed_deg_s: float
    sample_age_s: float
    poll_s: float
    move_timeout_s: float
    stop_timeout_s: float

    def __post_init__(self):
        if not _finite(self.park_joints, 6) or not isinstance(self.work_frame, str) or not self.work_frame.strip():
            raise ValueError("缺少 A2 待机位或工作坐标系")
        limits = (self.joint_tolerance_deg, self.pose_tolerance, self.stationary_speed_deg_s,
                  self.sample_age_s, self.poll_s, self.move_timeout_s, self.stop_timeout_s)
        if not _finite(limits, 7) or min(limits) <= 0:
            raise ValueError("机械臂反馈阈值和超时必须是正数")


@dataclass(frozen=True)
class TaughtMove:
    kind: str
    target: Pose
    speed: int
    via: Optional[Pose] = None
    turns: int = 1

    def __post_init__(self):
        if self.kind not in ("joint", "line", "circle") or not _finite(self.target, 6):
            raise ValueError("无效的 A2 示教动作")
        if type(self.speed) is not int or not 1 <= self.speed <= 100:
            raise ValueError("示教速度必须是 1 至 100 的整数百分比")
        if self.kind == "circle":
            if self.via is None or not _finite(self.via, 6) or type(self.turns) is not int or self.turns < 1:
                raise ValueError("缺少有效的 A2 画圈经过点或圈数")


class SdkArm:
    """Use a supplied, commissioned SDK handle alongside independent telemetry."""

    def __init__(self, endpoint: ArmEndpoint, sdk, read_feedback, checks: ArmChecks):
        self.endpoint = endpoint
        self.sdk = sdk
        self.read_feedback = read_feedback
        self.checks = checks
        self._command_lock = Lock()
        self._stop = Event()

    def _sample(self) -> ArmSample:
        sample = self.read_feedback()
        if not isinstance(sample, ArmSample) or not _finite((sample.captured_at,), 1):
            raise RuntimeError("机械臂反馈不可用")
        if (not 0 <= monotonic() - sample.captured_at <= self.checks.sample_age_s
                or sample.mode not in ("idle", "moving", "streaming", "stopped", "fault")
                or sample.work_frame != self.checks.work_frame
                or not all(_finite(data, 6) for data in (sample.joints, sample.joint_speed, sample.pose))):
            raise RuntimeError("机械臂反馈过期、坐标系不一致或状态无效")
        return sample

    def _still(self, sample):
        return max(abs(value) for value in sample.joint_speed) <= self.checks.stationary_speed_deg_s

    def _send(self, method, guard, *args):
        with self._command_lock:
            modes = ("idle", "streaming") if method == "rm_movep_canfd" else ("idle",)
            if self._sample().mode not in modes:
                raise RuntimeError("机械臂状态禁止发送动作")
            guard()
            if self._stop.is_set():
                raise RuntimeError("停止已锁定，拒绝发送动作")
            if getattr(self.sdk, method)(*args) != 0:
                raise RuntimeError(f"机械臂指令执行失败：{method}")
            return monotonic()

    def parked(self):
        sample = self._sample()
        return (sample.mode == "idle" and self._still(sample)
                and _near(sample.joints, self.checks.park_joints, self.checks.joint_tolerance_deg))

    def _wait_idle(self, guard, after, reaches_goal, *, require_motion=False):
        deadline = monotonic() + self.checks.move_timeout_s
        saw_motion = not require_motion
        while monotonic() < deadline:
            guard()
            sample = self._sample()
            if sample.mode not in ("idle", "moving", "streaming"):
                raise RuntimeError("运动中控制器进入停止或故障状态")
            if sample.captured_at > after:
                saw_motion = saw_motion or sample.mode == "moving"
                if saw_motion and sample.mode == "idle" and self._still(sample) and reaches_goal(sample):
                    return
            sleep(self.checks.poll_s)
        raise RuntimeError("等待机械臂到位超时")

    def move(self, path: TaughtMove, guard):
        if path.kind == "joint":
            sent = self._send("rm_movej", guard, list(path.target), path.speed, 0, 0, 0)
            reaches_goal = lambda sample: _near(sample.joints, path.target, self.checks.joint_tolerance_deg)
        else:
            if path.kind == "circle":
                sent = self._send("rm_movec", guard, list(path.via), list(path.target), path.speed, 0, path.turns, 0, 0)
            else:
                sent = self._send("rm_movel", guard, list(path.target), path.speed, 0, 0, 0)
            reaches_goal = lambda sample: _near(sample.pose, path.target, self.checks.pose_tolerance)
        self._wait_idle(guard, sent, reaches_goal, require_motion=path.kind == "circle")

    def hand(self, angles, guard):
        self._send("rm_set_hand_angle", guard, list(angles))

    def massage(self, profile, guard):
        start = self._sample()
        if not _inside(start.pose, profile.pose_min, profile.pose_max):
            raise RuntimeError("力反馈起点超出演示范围")
        feedback = MassageFeedback(start.pose, threshold=profile.target_force_n, gain=profile.step_m)
        previous_sample = float("-inf")
        period = 1 / feedback.frequency_hz
        for _ in range(profile.samples):
            started = monotonic()
            guard()
            sample = self._sample()
            if (sample.captured_at <= previous_sample or not _finite(sample.tool_force_n, 3)
                    or hypot(*sample.tool_force_n) > profile.max_force_n):
                raise RuntimeError("力反馈缺失、重复或超出验收范围")
            target = feedback.next_pose(sample.tool_force_n)
            if not _inside(target, profile.pose_min, profile.pose_max):
                raise RuntimeError("力反馈目标超出演示范围")
            sent = self._send("rm_movep_canfd", guard, list(target), False, 0, 0)
            previous_sample = sample.captured_at
            sleep(max(0, period - (monotonic() - started)))
        # The controller must actually leave streaming mode before a withdrawal.
        self._wait_idle(guard, sent, lambda sample: True)

    def issue_stop(self):
        """Latch command dispatch and return the ACK timestamp, if accepted."""
        with self._command_lock:
            self._stop.set()
            if self.sdk.rm_set_arm_stop() != 0:
                return None
            return monotonic()

    def confirm_stopped(self, after):
        deadline = after + self.checks.stop_timeout_s
        confirmed = 0
        while monotonic() < deadline:
            try:
                sample = self._sample()
            except RuntimeError:
                return False
            if sample.captured_at > after:
                after = sample.captured_at
                if sample.mode in ("idle", "stopped") and self._still(sample):
                    confirmed += 1
                    if confirmed == 2:
                        return True
                else:
                    confirmed = 0
            sleep(self.checks.poll_s)
        return False

    def request_stop(self):
        after = self.issue_stop()
        return after is not None and self.confirm_stopped(after)


@dataclass(frozen=True)
class MassageProgram:
    approach: Tuple[TaughtMove, ...]
    withdraw: Tuple[TaughtMove, ...]
    home: Tuple[TaughtMove, ...]
    target_force_n: float
    max_force_n: float
    step_m: float
    samples: int
    pose_min: Pose
    pose_max: Pose

    def __post_init__(self):
        _paths(self.approach, self.withdraw, self.home)
        if (not _finite((self.target_force_n, self.max_force_n, self.step_m), 3)
                or not 1 < self.target_force_n < self.max_force_n or self.step_m <= 0
                or type(self.samples) is not int or not 1 <= self.samples <= MassageFeedback.max_samples):
            raise ValueError("缺少有效的 A2 力控演示指标")
        _bounds(self.pose_min, self.pose_max, 6)


@dataclass(frozen=True)
class MoxaProgram:
    grasp: Tuple[TaughtMove, ...]
    lift: Tuple[TaughtMove, ...]
    approach: Tuple[TaughtMove, ...]
    circles: Tuple[TaughtMove, ...]
    withdraw: Tuple[TaughtMove, ...]
    return_to_holder: Tuple[TaughtMove, ...]
    home: Tuple[TaughtMove, ...]
    close_angles: Tuple[int, ...]
    open_angles: Tuple[int, ...]
    bucket_min_mm: Vector3
    bucket_max_mm: Vector3

    def __post_init__(self):
        _paths(self.grasp, self.lift, self.approach, self.circles, self.withdraw, self.return_to_holder, self.home)
        if any(path.kind != "circle" for path in self.circles):
            raise ValueError("画圈路径需要已示教的圆弧")
        for angles in (self.close_angles, self.open_angles):
            if len(angles) != 6 or any(type(value) is not int or not -1 <= value <= 1000 for value in angles):
                raise ValueError("缺少新机灵巧手的有效示教角度")
        _bounds(self.bucket_min_mm, self.bucket_max_mm, 3)


def _paths(*paths):
    if any(not path or not all(isinstance(move, TaughtMove) for move in path) for path in paths):
        raise ValueError("缺少完整的 A2 示教路径")


def _bounds(lower, upper, length):
    if not _finite(lower, length) or not _finite(upper, length) or any(lo >= hi for lo, hi in zip(lower, upper)):
        raise ValueError("缺少有效的 A2 验收范围")


@dataclass(frozen=True)
class GripSample:
    """An installation-specific measured condition, independent of hand command acknowledgements."""

    captured_at: float
    secured: bool = False
    seated: bool = False
    released: bool = False
    fault: bool = False


class A2Hardware:
    """Bind the guided workflow to commissioned A2 paths and sensor adapters."""

    def __init__(self, left: SdkArm, right: SdkArm, *, massage=None, moxa=None,
                 detect_bucket=None, read_grip=None):
        if left.endpoint.role != "left" or right.endpoint.role != "right" or left.endpoint.host == right.endpoint.host:
            raise ValueError("A2 机械臂角色或地址无效")
        self.arms = {"left": left, "right": right}
        self.massage = massage
        self.moxa = moxa
        self.detect_bucket = detect_bucket
        self.read_grip = read_grip
        self._active_arm = None
        self._close_sent_at = float("inf")
        self._open_sent_at = float("inf")
        self._return_completed_at = float("inf")

    def available(self, task):
        if task == "massage" and not isinstance(self.massage, MassageProgram):
            return "右臂示教、力反馈和停止尚未通过验收"
        if task == "moxa" and (not isinstance(self.moxa, MoxaProgram)
                               or not callable(self.detect_bucket) or not callable(self.read_grip)):
            return "左臂路径、相机或夹持检测尚未通过验收"
        return None

    def is_parked(self, arm):
        return self.arms[arm].parked()

    def scan_bucket(self, cancelled):
        if cancelled.is_set():
            return None
        sample = self._fresh_grip()
        if sample is None or sample.seated is not True or sample.released is not True or sample.secured is not False:
            from .show_workflows import WorkflowBlocked

            raise WorkflowBlocked("未确认冷桶在架和灵巧手已松开，请联系技术人员")
        target = self.detect_bucket(cancelled)
        # Grasp is taught at a fixed holder. Vision confirms an eligible bucket
        # lies inside the commissioned pickup envelope; it does not invent a path.
        if (target is not None and _finite(target, 3)
                and _inside(target, self.moxa.bucket_min_mm, self.moxa.bucket_max_mm)):
            return target
        return None

    def _fresh_grip(self):
        sample = self.read_grip()
        if (isinstance(sample, GripSample) and sample.fault is False
                and _finite((sample.captured_at,), 1)
                and 0 <= monotonic() - sample.captured_at <= self.arms["left"].checks.sample_age_s):
            return sample
        return None

    def _grip(self, field, after):
        sample = self._fresh_grip()
        return sample is not None and sample.captured_at > after and getattr(sample, field) is True

    def has_secure_grip(self):
        return self._grip("secured", self._close_sent_at)

    def is_bucket_seated(self):
        return self._grip("seated", self._return_completed_at)

    def is_bucket_released(self):
        return self._grip("released", self._open_sent_at)

    def _path(self, arm, sequence, guard):
        for move in sequence:
            arm.move(move, guard)

    def _wait_grip(self, arm, guard, confirmation):
        deadline = monotonic() + arm.checks.move_timeout_s
        while monotonic() < deadline:
            guard()
            if confirmation():
                return
            sleep(arm.checks.poll_s)
        raise RuntimeError("灵巧手反馈无法确认，联系技术人员")

    def execute(self, stage, guard, *, bucket=None):
        if stage.startswith("massage_"):
            self._active_arm = arm = self.arms["right"]
            if stage == "massage_feedback":
                arm.massage(self.massage, guard)
                return
            paths = {"massage_approach": self.massage.approach,
                     "massage_withdraw": self.massage.withdraw, "massage_home": self.massage.home}
        else:
            self._active_arm = arm = self.arms["left"]
            if stage == "grab_lift":
                if (bucket is None or not _finite(bucket, 3)
                        or not _inside(bucket, self.moxa.bucket_min_mm, self.moxa.bucket_max_mm)):
                    raise RuntimeError("4 号桶超出验收范围")
                self._path(arm, self.moxa.grasp, guard)
                arm.hand(self.moxa.close_angles, guard)
                self._close_sent_at = monotonic()
                self._wait_grip(arm, guard, self.has_secure_grip)

                def lift_guard():
                    guard()
                    if not self.has_secure_grip():
                        raise RuntimeError("提桶时夹持反馈失效")

                self._path(arm, self.moxa.lift, lift_guard)
                return
            if stage == "moxa_release":
                if not self.is_bucket_seated():
                    raise RuntimeError("桶架状态尚未确认")
                arm.hand(self.moxa.open_angles, guard)
                self._open_sent_at = monotonic()
                self._wait_grip(arm, guard, self.is_bucket_released)
                return
            paths = {"moxa_approach": self.moxa.approach, "moxa_circles": self.moxa.circles,
                     "moxa_withdraw": self.moxa.withdraw, "moxa_return": self.moxa.return_to_holder,
                     "moxa_home": self.moxa.home}
        self._path(arm, paths[stage], guard)
        if stage == "moxa_return":
            self._return_completed_at = monotonic()
            self._wait_grip(arm, guard, self.is_bucket_seated)
        if stage in ("massage_home", "moxa_home") and arm.parked():
            self._active_arm = None

    def request_stop(self):
        tickets = []
        for arm in self.arms.values():
            try:
                parked = arm.parked()
            except (RuntimeError, OSError):
                parked = False
            if arm is self._active_arm or not parked:
                try:
                    tickets.append((arm, arm.issue_stop()))
                except (RuntimeError, OSError):
                    tickets.append((arm, None))
        # Issue all necessary stops before waiting on either feedback stream.
        confirmations = [after is not None and arm.confirm_stopped(after) for arm, after in tickets]
        return all(confirmations)


class UncommissionedHardware:
    def available(self, task):
        return "A2 尚未安装已验收的示教、力反馈、夹持与停机配置，请联系技术人员"

    def request_stop(self):
        return False


def build_hardware_workflows(settings, profile=None):
    """Default to a locked installation. A site supplies commissioned adapters explicitly."""
    from .show_workflows import ShowroomWorkflows

    if profile is None:
        return ShowroomWorkflows(UncommissionedHardware())
    if not isinstance(profile, A2Hardware) or any(
        profile.arms[role].endpoint != endpoint
        for role, endpoint in (("left", settings.left_arm), ("right", settings.right_arm))
    ):
        raise ValueError("展厅实机接口与 A2 配置不匹配")
    return ShowroomWorkflows(profile)
