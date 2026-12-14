"""Validated configuration shared by the CLI, camera and motion previews."""

from dataclasses import dataclass
from ipaddress import IPv4Address
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "robot.json"


class ConfigError(ValueError):
    """The supplied settings cannot be used as robot configuration."""


@dataclass(frozen=True)
class ArmEndpoint:
    role: str
    host: str
    port: int


@dataclass(frozen=True)
class ImageEndpoint:
    host: str
    port: int


@dataclass(frozen=True)
class CameraSettings:
    width: int
    height: int
    fps: int


@dataclass(frozen=True)
class Settings:
    left_arm: ArmEndpoint
    right_arm: ArmEndpoint
    image: ImageEndpoint
    camera: CameraSettings


def _object(value, keys, name):
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a JSON object")
    missing = keys - value.keys()
    extra = value.keys() - keys
    if missing:
        raise ConfigError(f"{name} is missing: {', '.join(sorted(missing))}")
    if extra:
        raise ConfigError(f"{name} has unknown settings: {', '.join(sorted(extra))}")
    return value


def _ipv4(value, name):
    if not isinstance(value, str):
        raise ConfigError(f"{name} must be a unicast IPv4 address")
    try:
        address = IPv4Address(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a unicast IPv4 address") from exc
    if address.is_unspecified or address.is_multicast or address.is_reserved:
        raise ConfigError(f"{name} must be a unicast IPv4 address")
    return str(address)


def _positive_int(value, name, maximum=None):
    if type(value) is not int or value < 1:
        raise ConfigError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} must be at most {maximum}")
    return value


def _arm(value, role):
    name = f"{role}_arm"
    value = _object(value, {"host", "port"}, name)
    return ArmEndpoint(
        role=role,
        host=_ipv4(value["host"], f"{name}.host"),
        port=_positive_int(value["port"], f"{name}.port", 65535),
    )


def load_settings(path=DEFAULT_CONFIG):
    """Load a config without opening a socket or loading a device library."""
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Could not read config {path}: {exc}") from exc
    document = _object(document, {"main_host", "left_arm", "right_arm", "image_port", "camera"}, "config")
    image = ImageEndpoint(
        host=_ipv4(document["main_host"], "main_host"),
        port=_positive_int(document["image_port"], "image_port", 65535),
    )
    left_arm = _arm(document["left_arm"], "left")
    right_arm = _arm(document["right_arm"], "right")
    if len({image.host, left_arm.host, right_arm.host}) != 3:
        raise ConfigError("Main controller, left arm and right arm must have distinct IP addresses")
    camera = _object(document["camera"], {"width", "height", "fps"}, "camera")
    return Settings(
        left_arm=left_arm,
        right_arm=right_arm,
        image=image,
        camera=CameraSettings(
            width=_positive_int(camera["width"], "camera.width"),
            height=_positive_int(camera["height"], "camera.height"),
            fps=_positive_int(camera["fps"], "camera.fps"),
        ),
    )
