"""The project's single command-line entry point."""

import argparse
from importlib.util import find_spec
from pathlib import Path
import sys

from .config import DEFAULT_CONFIG, PROJECT_ROOT, load_settings


def _parser():
    parser = argparse.ArgumentParser(prog="python -m aijiu", description="A2 moxibustion robot tools")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to robot.json")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check configuration, assets and dependency availability offline")
    commands.add_parser("camera", help="open the Orbbec camera and serve RGB-D frames over HTTP")
    from .vision_cli import add_vision_command
    add_vision_command(commands)
    showroom = commands.add_parser("showroom", help="open the single-window Chinese operator menu")
    showroom.add_argument("--simulate", action="store_true", help="use local simulated devices")
    showroom.add_argument("--socket", type=Path, help="local board service socket")
    service = commands.add_parser("showroom-service", help="run the board-local showroom service")
    service.add_argument("--socket", type=Path, help="local board service socket")
    step = commands.add_parser("showroom-step", help="inspect or simulate a technician phase offline")
    step.add_argument("phase", choices=("scan", "massage", "grab", "finish"))
    step.add_argument("--simulate", action="store_true", help="exercise this phase with simulated devices")
    for task in ("massage", "grab"):
        command = commands.add_parser(task, help=f"preview {task} without using hardware")
        command.add_argument("--dry-run", action="store_true", required=True, help="show the offline task preview")
    return parser


def _check(settings):
    print(f"Image service: http://{settings.image.host}:{settings.image.port}/get_image")
    for arm in (settings.left_arm, settings.right_arm):
        print(f"{arm.role.capitalize()} arm: {arm.host}:{arm.port}")
    camera = settings.camera
    print(f"Camera profile: {camera.width}x{camera.height} @ {camera.fps} fps")

    assets = (
        PROJECT_ROOT / "models" / "best.pt",
        PROJECT_ROOT / "aijiu" / "Robotic_Arm" / "libs" / "linux_arm" / "libapi_c.so",
    )
    missing_assets = [path for path in assets if not path.is_file()]
    for path in missing_assets:
        print(f"Missing asset: {path.relative_to(PROJECT_ROOT)}", file=sys.stderr)

    for section, modules in (
        ("Camera and image service", ("numpy", "cv2", "pyorbbecsdk")),
        ("YOLO inference", ("torch", "ultralytics")),
        ("ROS force feedback", ("rospy", "geometry_msgs")),
    ):
        missing_modules = [module for module in modules if find_spec(module) is None]
        if missing_modules:
            print(f"{section}: missing {', '.join(missing_modules)}")
        else:
            print(f"{section}: modules found")
    return 1 if missing_assets else 0


def _preview(settings, task):
    from .motion import inspect_task

    preview = inspect_task(settings, task)
    print(f"{preview.task}: {preview.arm.role} arm at {preview.arm.host}:{preview.arm.port}")
    if preview.device_number is not None:
        print(f"Target device: {preview.device_number}")
    print("Mode: offline preview. Hardware motion is disabled in this version.")
    if preview.missing:
        print("Required before hardware validation:")
        for item in preview.missing:
            print(f"  - {item}")
    return 0


def _showroom(args):
    from .show_console import console, default_socket_path, simulate_console

    if args.simulate:
        from .show_workflows import build_simulated_workflows

        simulate_console(build_simulated_workflows())
    else:
        console(args.socket or default_socket_path())
    return 0


def _showroom_step(args):
    from threading import Event

    from .show_workflows import describe_steps, simulate_technician_phase

    if args.simulate:
        print("技术联调模拟。设备保持断开。")
        simulate_technician_phase(args.phase, print, Event())
    else:
        print("离线阶段检查")
        for index, step in enumerate(describe_steps(args.phase), start=1):
            print(f"{index}. {step}")
    return 0


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "showroom" and args.simulate and args.socket is not None:
        parser.error("--simulate uses a private local connection and cannot be combined with --socket")
    try:
        if args.command == "vision-test":
            from .vision_cli import run_vision
            return run_vision(args)
        if args.command == "showroom":
            return _showroom(args)
        if args.command == "showroom-step":
            return _showroom_step(args)
        settings = load_settings(args.config)
        if args.command == "showroom-service":
            from .show_console import default_socket_path, serve
            from .show_hardware import build_hardware_workflows

            serve(build_hardware_workflows(settings), args.socket or default_socket_path())
            return 0
        if args.command == "check":
            return _check(settings)
        if args.command == "camera":
            from .image_http import serve

            serve(settings)
            return 0
        return _preview(settings, args.command)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"aijiu: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
