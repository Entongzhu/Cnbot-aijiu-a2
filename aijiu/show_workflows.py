"""展厅冷桶和固定假人演示的动作顺序及软件联锁。"""

from math import isfinite
from numbers import Real
from threading import Event
from time import monotonic, sleep
from typing import Callable, Optional, Protocol

from .motion import Vector3


_MASSAGE_STAGES = (
    ("massage_approach", "右臂接近假人"),
    ("massage_feedback", "右臂力反馈按摩"),
    ("massage_withdraw", "右臂抬离假人"),
    ("massage_home", "右臂归位"),
)
_SCAN_LABEL = "识别艾灸桶"
_GRAB_LABEL = "左臂抓桶并试提"
_GRIP_LABEL = "核验夹持"
_CARRY_STAGES = (
    ("moxa_approach", "左臂接近假人"),
    ("moxa_circles", "左臂在示教位置画圈"),
    ("moxa_withdraw", "左臂撤离假人"),
    ("moxa_return", "放回桶架"),
)
_RELEASE_LABEL = "确认放稳并松手"
_LEFT_HOME_LABEL = "左臂归位"


class WorkflowBlocked(RuntimeError):
    """本次演示在发出任何动作前因前置条件不足而取消。"""


class WorkflowFault(RuntimeError):
    """动作失败或失去运行中的联锁条件，控制服务须请求停机。"""


class WorkflowCancelled(RuntimeError):
    """控制服务已请求停止本次演示。"""


class ShowBackend(Protocol):
    """设备层提供已验收的动作和有时效性的状态反馈。"""

    def available(self, task: str) -> Optional[str]: ...

    def is_parked(self, arm: str) -> bool: ...

    def scan_bucket(self, cancelled: Event) -> Optional[Vector3]: ...

    def execute(self, stage: str, guard: Callable[[], None], *, bucket: Optional[Vector3] = None) -> None:
        """在动作前及执行期间反复调用 guard，验证动作完成后返回。

        grab_lift 的行程限于已验收的抓桶位置和试提位置。moxa_return
        结束时桶由桶架支撑，灵巧手保持夹持到 moxa_release。
        """
        ...

    def has_secure_grip(self) -> bool: ...

    def is_bucket_seated(self) -> bool: ...

    def is_bucket_released(self) -> bool: ...

    def request_stop(self) -> bool: ...


class ShowroomWorkflows:
    def __init__(self, backend: ShowBackend):
        self._backend = backend

    def available(self, task: str) -> Optional[str]:
        if task not in ("massage", "moxa"):
            return "未知演示"
        return self._backend.available(task)

    def request_stop(self) -> bool:
        """只有得到设备停止反馈才返回 True。"""
        return self._backend.request_stop() is True

    def run(self, task: str, report: Callable[[str], None], cancelled: Event) -> None:
        self._check_cancelled(cancelled)
        reason = self.available(task)
        if reason is not None:
            raise WorkflowBlocked(reason)
        self._require_idle()
        if task == "massage":
            self._massage(report, cancelled)
        else:
            self._moxa(report, cancelled)
        self._check_cancelled(cancelled)
        if any(self._backend.is_parked(arm) is not True for arm in ("left", "right")):
            raise WorkflowFault("未确认双臂已回待机位，请联系技术人员")

    @staticmethod
    def _check_cancelled(cancelled: Event) -> None:
        if cancelled.is_set():
            raise WorkflowCancelled("收到停止请求")

    def _require_idle(self) -> None:
        if any(self._backend.is_parked(arm) is not True for arm in ("left", "right")):
            raise WorkflowBlocked("请由技术人员确认双臂处于待机位")

    def _stage(self, stage, label, report, cancelled, inactive, *, carrying=False, seated=False, bucket=None):
        def guard():
            self._check_cancelled(cancelled)
            if self._backend.is_parked(inactive) is not True:
                raise WorkflowFault("另一侧机械臂离开待机位或反馈缺失，请联系技术人员")
            if carrying and self._backend.has_secure_grip() is not True:
                raise WorkflowFault("未确认艾灸桶夹持可靠，请联系技术人员")
            if seated and self._backend.is_bucket_seated() is not True:
                raise WorkflowFault("未确认艾灸桶由桶架支撑，请联系技术人员")

        guard()
        report(label)
        guard()
        self._backend.execute(stage, guard, bucket=bucket)
        guard()

    def _massage(self, report, cancelled):
        for stage, label in _MASSAGE_STAGES:
            self._stage(stage, label, report, cancelled, "left")

    def _moxa(self, report, cancelled):
        bucket = self._scan(report, cancelled)
        self._grab(bucket, report, cancelled)
        self._finish(bucket, report, cancelled)

    def _scan(self, report, cancelled):
        self._check_cancelled(cancelled)
        report(_SCAN_LABEL)
        self._check_cancelled(cancelled)
        bucket = self._backend.scan_bucket(cancelled)
        self._check_cancelled(cancelled)
        if not _valid_bucket(bucket):
            raise WorkflowBlocked("未识别到有有效深度的 4 号艾灸桶")
        return tuple(bucket)

    def _grab(self, bucket, report, cancelled):
        self._require_idle()
        self._stage("grab_lift", _GRAB_LABEL, report, cancelled, "right", bucket=bucket)

        report(_GRIP_LABEL)
        self._check_cancelled(cancelled)
        if self._backend.has_secure_grip() is not True:
            raise WorkflowFault("未确认艾灸桶抓稳，请联系技术人员")

    def _finish(self, bucket, report, cancelled):
        for stage, label in _CARRY_STAGES:
            self._stage(stage, label, report, cancelled, "right", carrying=True, bucket=bucket)

        self._stage("moxa_release", _RELEASE_LABEL, report, cancelled, "right", seated=True, bucket=bucket)
        self._check_cancelled(cancelled)
        if self._backend.is_bucket_released() is not True:
            raise WorkflowFault("未确认艾灸桶已脱离灵巧手，请联系技术人员")
        self._stage("moxa_home", _LEFT_HOME_LABEL, report, cancelled, "right")


def _valid_bucket(bucket) -> bool:
    return (
        isinstance(bucket, (tuple, list))
        and len(bucket) == 3
        and all(isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) for value in bucket)
        and bucket[2] > 0
    )


class _SimulatedBackend:
    """用确定性状态演示联锁和进度，供无硬件的界面验收。"""

    def __init__(self, step_seconds):
        self._step_seconds = step_seconds
        self._parked = {"left": True, "right": True}
        self._gripped = False
        self._seated = True

    def available(self, task):
        return None

    def is_parked(self, arm):
        return self._parked[arm]

    def scan_bucket(self, cancelled):
        return None if cancelled.is_set() else (0.0, 0.0, 350.0)

    def execute(self, stage, guard, *, bucket=None):
        arm = "right" if stage.startswith("massage_") else "left"
        guard()
        self._parked[arm] = False
        deadline = monotonic() + self._step_seconds
        while monotonic() < deadline:
            guard()
            sleep(min(0.025, max(0.0, deadline - monotonic())))
        guard()
        if stage.endswith("_home"):
            self._parked[arm] = True
        elif stage == "grab_lift":
            self._gripped = True
            self._seated = False
        elif stage == "moxa_return":
            self._seated = True
        elif stage == "moxa_release":
            self._gripped = False

    def has_secure_grip(self):
        return self._gripped

    def is_bucket_seated(self):
        return self._seated

    def is_bucket_released(self):
        return not self._gripped

    def request_stop(self):
        return True


def build_simulated_workflows(step_seconds: float = 0.35) -> ShowroomWorkflows:
    return ShowroomWorkflows(_SimulatedBackend(step_seconds))


def describe_steps(phase: str):
    """Read-only description shared by the staged technician commands."""
    scan = (_SCAN_LABEL,)
    grab = scan + (_GRAB_LABEL, _GRIP_LABEL)
    finish = tuple(label for _, label in _CARRY_STAGES) + (_RELEASE_LABEL, _LEFT_HOME_LABEL)
    steps = {
        "scan": scan,
        "massage": tuple(label for _, label in _MASSAGE_STAGES),
        "grab": grab,
        "finish": finish,
        "moxa": grab + finish,
    }
    if phase not in steps:
        raise ValueError(f"未知调试阶段：{phase}")
    return steps[phase]


def simulate_technician_phase(phase, report, cancelled, step_seconds=0.0):
    """Run an independent phase with a fresh simulator and no device access."""
    describe_steps(phase)
    workflows = build_simulated_workflows(step_seconds)
    if phase in ("massage", "moxa"):
        workflows.run(phase, report, cancelled)
        return
    if phase == "finish":
        # Simulate a securely held bucket as the initial condition for this isolated phase.
        bucket = workflows._scan(lambda _: None, cancelled)
        workflows._grab(bucket, lambda _: None, cancelled)
        workflows._finish(bucket, report, cancelled)
        return
    bucket = workflows._scan(report, cancelled)
    if phase == "grab":
        workflows._grab(bucket, report, cancelled)
