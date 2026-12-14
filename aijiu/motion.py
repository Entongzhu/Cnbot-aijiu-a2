"""艾灸任务的离线预演、参数校验和运动计算。"""

from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral, Real
from typing import Iterable, Optional, Tuple

from .config import ArmEndpoint, Settings


DEVICE_NUMBER = 4
Pose = Tuple[float, float, float, float, float, float]
Vector3 = Tuple[float, float, float]


@dataclass(frozen=True)
class TaskPreview:
    task: str
    arm: ArmEndpoint
    device_number: Optional[int]
    missing: Tuple[str, ...]
    motion_enabled: bool = False


def inspect_task(settings: Settings, task: str) -> TaskPreview:
    common = ("侧装与末端 24 V 确认", "新机工作坐标系与相机标定")
    if task == "massage":
        return TaskPreview(
            task, settings.right_arm, None,
            common + ("右臂贴背和退出示教", "力传感器验收", "低速空载验证"),
        )
    if task == "grab":
        return TaskPreview(
            task, settings.left_arm, DEVICE_NUMBER,
            common + ("左臂抓桶、贴背和画圈示教", "灵巧手姿态与联调", "低速空载验证"),
        )
    raise ValueError(f"未知艾灸任务：{task}")


def _vector(values: Iterable[Real], size: int, label: str) -> tuple:
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{label}需要 {size} 个有限数值") from exc
    if len(result) != size or any(
        isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
        for value in result
    ):
        raise ValueError(f"{label}需要 {size} 个有限数值")
    return result


def _joint_path(values, label):
    if not values:
        raise ValueError(f"缺少{label}")
    return tuple(_vector(point, 6, label) for point in values)


def _required_frame(frame):
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError("缺少新机工作坐标系")


@dataclass(frozen=True)
class ArmState:
    role: str
    joints: Pose
    pose: Pose
    tool_wrench: Pose

    @property
    def wrench_topic(self):
        return f"/{self.role}_arm/wrench"


def read_arm_state(endpoint: ArmEndpoint, reader) -> ArmState:
    """Read through a supplied SDK handle without connecting or resetting it."""
    if endpoint.role not in ("left", "right"):
        raise ValueError("机械臂角色必须为 left 或 right")
    state_code, state = reader.rm_get_current_arm_state()
    if state_code != 0:
        raise RuntimeError(f"读取机械臂状态失败，SDK 返回 {state_code}")
    force_code, force = reader.rm_get_force_data()
    if force_code != 0:
        raise RuntimeError(f"读取机械臂力和力矩失败，SDK 返回 {force_code}")
    return ArmState(
        endpoint.role,
        _vector(state.get("joint"), 6, "关节角"),
        _vector(state.get("pose"), 6, "末端位姿"),
        _vector(force.get("tool_zero_force_data"), 6, "工具坐标系力和力矩"),
    )


class MassageFeedback:
    """旧机力反馈步进的计算部分，输出位姿而不发送控制指令。"""

    frequency_hz = 40.0
    max_samples = 10_000

    def __init__(self, initial_pose: Pose, threshold: float = 10.0, gain: float = 0.001):
        self._pose = list(_vector(initial_pose, 6, "按摩起点位姿"))
        self.threshold, self.gain = _vector((threshold, gain), 2, "力阈值和步进增益")
        if self.threshold <= 1 or self.gain <= 0:
            raise ValueError("力反馈阈值必须大于 1 N，步进增益必须大于零")
        self.samples = 0

    def next_pose(self, force_xyz: Vector3):
        if self.samples == self.max_samples:
            return None
        force = hypot(*_vector(force_xyz, 3, "力反馈"))
        # 保留旧力控 301 拍的 X 往复步进和 Y 方向 1 N 死区。
        self._pose[0] += 0.001 if self.samples % 301 <= 150 else -0.001
        if force > self.threshold + 1:
            self._pose[1] -= self.gain
        elif force < self.threshold - 1:
            self._pose[1] += self.gain
        self.samples += 1
        return tuple(self._pose)

    def next_from_wrench(self, message):
        """Accept the force fields of geometry_msgs/WrenchStamped."""
        force = message.wrench.force
        return self.next_pose((force.x, force.y, force.z))


@dataclass(frozen=True)
class MassageTeaching:
    work_frame: str
    approach_joints: Tuple[Pose, ...]
    retreat_joints: Tuple[Pose, ...]
    initial_pose: Pose

    def __post_init__(self):
        _required_frame(self.work_frame)
        object.__setattr__(self, "approach_joints", _joint_path(self.approach_joints, "贴背示教点"))
        object.__setattr__(self, "retreat_joints", _joint_path(self.retreat_joints, "退出示教点"))
        object.__setattr__(self, "initial_pose", _vector(self.initial_pose, 6, "按摩起点位姿"))

    def feedback(self, back_xyz_mm: Vector3) -> MassageFeedback:
        _visible_back(back_xyz_mm)
        return MassageFeedback(self.initial_pose)


def _visible_back(back_xyz_mm):
    result = _vector(back_xyz_mm, 3, "背部坐标")
    if not 0 < result[2] <= 450:
        raise ValueError("背部深度无效或超出旧流程的视觉范围")
    return result


@dataclass(frozen=True)
class CartesianTarget:
    offset_mm: Vector3
    rotation_radians: Vector3

    def __post_init__(self):
        object.__setattr__(self, "offset_mm", _vector(self.offset_mm, 3, "目标偏移"))
        object.__setattr__(self, "rotation_radians", _vector(self.rotation_radians, 3, "目标旋转"))

    def pose_for(self, target_xyz_mm: Vector3) -> Pose:
        target = _vector(target_xyz_mm, 3, "视觉坐标")
        translated = tuple((value + offset) / 1000 for value, offset in zip(target, self.offset_mm))
        return (*translated, *self.rotation_radians)


@dataclass(frozen=True)
class GraspTeaching:
    work_frame: str
    search_joints: Tuple[Pose, ...]
    stow_joints: Tuple[Pose, ...]
    open_angles: Pose
    hold_angles: Pose
    stow_angles: Pose
    grasp: CartesianTarget
    apply_to_back: CartesianTarget
    release: CartesianTarget
    circle_via_offset_m: Vector3
    circle_end_offset_m: Vector3

    def __post_init__(self):
        _required_frame(self.work_frame)
        object.__setattr__(self, "search_joints", _joint_path(self.search_joints, "抓桶准备示教点"))
        object.__setattr__(self, "stow_joints", _joint_path(self.stow_joints, "收纳示教点"))
        for name in ("open_angles", "hold_angles", "stow_angles"):
            angles = _vector(getattr(self, name), 6, "灵巧手示教角度")
            if any(not isinstance(angle, Integral) or not -1 <= angle <= 1000 for angle in angles):
                raise ValueError("灵巧手角度必须为 -1 至 1000 的整数")
            object.__setattr__(self, name, angles)
        for name in ("grasp", "apply_to_back", "release"):
            if not isinstance(getattr(self, name), CartesianTarget):
                raise ValueError(f"缺少新机目标参数 {name}")
        for name in ("circle_via_offset_m", "circle_end_offset_m"):
            object.__setattr__(self, name, _vector(getattr(self, name), 3, "画圈示教参数"))


@dataclass(frozen=True)
class GraspPlan:
    teaching: GraspTeaching
    grasp_pose: Pose
    back_pose: Pose
    circle_via: Pose
    circle_end: Pose
    release_pose: Pose
    circle_count: int = 5


def plan_grasp(teaching: GraspTeaching, target_xyz_mm: Vector3, back_xyz_mm: Vector3) -> GraspPlan:
    """Prepare the grab, apply, circle and release poses with supplied teaching."""
    if not isinstance(teaching, GraspTeaching):
        raise ValueError("缺少新机抓桶、贴背及画圈示教")
    target = _vector(target_xyz_mm, 3, "4 号桶坐标")
    if not 200 < target[2] < 600:
        raise ValueError("4 号桶深度无效或超出旧流程的视觉范围")
    back_pose = teaching.apply_to_back.pose_for(_visible_back(back_xyz_mm))

    def circle_pose(offset):
        xyz = tuple(value + shift for value, shift in zip(back_pose[:3], offset))
        return (*xyz, *back_pose[3:])

    return GraspPlan(
        teaching, teaching.grasp.pose_for(target), back_pose,
        circle_pose(teaching.circle_via_offset_m), circle_pose(teaching.circle_end_offset_m),
        teaching.release.pose_for(target),
    )


def search_grasp_target(teaching: GraspTeaching, read_frames, detect):
    """Retry missing frame pairs and return the old detector's device-4 XYZ."""
    if not isinstance(teaching, GraspTeaching):
        raise ValueError("缺少新机抓桶、贴背及画圈示教")
    from .image_http import ImageServiceError

    last_error = None
    for _ in range(3):
        try:
            frames = read_frames()
        except ImageServiceError as exc:
            last_error = exc
            continue
        if frames is None:
            continue
        rgb, depth = frames
        if rgb is None or depth is None:
            continue
        result = detect(rgb, depth)
        try:
            target = _vector(result[11:14], 3, "4 号桶坐标")
        except (TypeError, ValueError):
            return None
        return target if 200 < target[2] < 600 else None
    if last_error is not None:
        raise last_error
    return None
