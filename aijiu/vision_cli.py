"""Offline photo processing. Keep heavy dependencies out of the robot CLI parser."""

import json
from pathlib import Path
import sys

from .config import PROJECT_ROOT


def add_vision_command(commands):
    parser = commands.add_parser("vision-test", help="离线分析照片或目录，不连接设备")
    parser.add_argument("--image", type=Path, required=True, help="照片或只含待测照片的文件夹")
    parser.add_argument("--task", choices=("back", "grip", "both"), default="both")
    parser.add_argument("--out", type=Path, default=Path("vision-output"))
    parser.add_argument("--empty", type=Path, help="同机位空床照片")
    parser.add_argument("--reference", type=Path, help="近照单图未找到背部时，使用姿势不变的同组远照配对")
    parser.add_argument("--depth", type=Path, help="当前照片对应的毫米深度 PNG（单图）")
    parser.add_argument("--empty-depth", type=Path, help="同机位空床毫米深度 PNG")
    parser.add_argument("--grip-box", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--back-box", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--head", type=int, nargs=2, help="空床对照时指示头部位置 x y")
    pose = parser.add_mutually_exclusive_group()
    pose.add_argument("--pose-model", type=Path, help="本地 YOLO11 pose ONNX")
    pose.add_argument("--no-pose", action="store_true", help="只用空床对照或人工提示")
    pose.add_argument("--points", nargs=8, type=float, help="两肩、同侧顺序两髋，四组 x y")
    pose.add_argument("--mark-back", action="store_true", help="在单张照片上依次点两肩和两髋")


def load_image(path, *, depth=False):
    import cv2
    import numpy as np

    raw = path.read_bytes()
    flags = cv2.IMREAD_UNCHANGED if depth else cv2.IMREAD_COLOR
    array = cv2.imdecode(np.frombuffer(raw, np.uint8), flags) if raw else None
    if array is None:
        raise ValueError(f"无法解码 {path}，请使用 JPG 或 PNG")
    if depth and (array.dtype != np.uint16 or array.ndim != 2):
        raise ValueError(f"{path} 应为单通道 16 位毫米深度图")
    return array


def overlay(image, result):
    """Draw only accepted geometry. All coordinates use the displayed image orientation."""
    import cv2
    import numpy as np

    canvas = image.copy()
    width = max(2, round(min(image.shape[:2]) / 380))
    for name, color in (("back", (95, 225, 55)), ("grip", (0, 160, 255))):
        item = result.get(name, {})
        if not item.get("ok"):
            continue
        for key, stroke in (("polygon", color), ("white_polygon", (255, 245, 0))):
            if key in item:
                contour = "white_contour" if key == "white_polygon" else "sleeve_contour"
                polygon = item.get(contour, item[key])
                line = np.rint(polygon).astype(np.int32)
                if name == "grip":
                    band = np.asarray(item["white_polygon"])
                    width = min(width, max(2, round(np.linalg.norm(band[3]-band[0]) / 9)))
                cv2.polylines(canvas, [line], True, (22, 25, 32), width + 2, cv2.LINE_AA)
                cv2.polylines(canvas, [line], True, stroke, width, cv2.LINE_AA)
        center = tuple(np.rint(item["center"]).astype(int))
        cv2.drawMarker(canvas, center, (20, 20, 20), cv2.MARKER_CROSS, width*10, width+2)
        cv2.drawMarker(canvas, center, (30, 40, 255), cv2.MARKER_CROSS, width*10, width)
    return canvas


def _photos(args):
    if args.reference:
        if (args.image.is_dir() or args.task == "grip" or args.no_pose or args.points
                or args.mark_back or args.empty or args.empty_depth or args.back_box or args.head):
            raise ValueError("--reference 只用于单张近照的自动背部识别，不能与空床、手动提示或裁剪混用")
        if not args.reference.is_file() or args.image.resolve() == args.reference.resolve():
            raise ValueError("--reference 应为另一张存在的远照")
    if not args.image.is_dir():
        return [args.image]
    if args.depth or args.points or args.mark_back:
        raise ValueError("逐张指定深度、肩髋或点选时需传入单张图片")
    if args.image.resolve() == args.out.resolve():
        raise ValueError("批处理输出目录和照片目录应分开")
    exclude = {p.resolve() for p in (args.empty, args.empty_depth) if p}
    files = sorted(p for p in args.image.iterdir() if p.is_file()
                   and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
                   and p.resolve() not in exclude)
    if not files:
        raise ValueError("文件夹内未找到待测照片")
    return files


def _pose_source(args):
    if args.task == "grip" or args.points or args.mark_back or args.no_pose:
        return None
    from .pose_source import PoseSource

    if args.pose_model:
        return PoseSource(args.pose_model)
    for folder in (PROJECT_ROOT / "models", PROJECT_ROOT.parent / "aijiu_robot_A" / "vision_service" / "models"):
        path = folder / "yolo11m-pose.onnx"
        if path.is_file():
            return PoseSource(path)
    return None


def _pair_back(reference, gray, pose, single):
    import cv2

    from .back import detect_back
    from .back_pair import transfer_back

    ref_gray = cv2.cvtColor(load_image(reference), cv2.COLOR_BGR2GRAY)
    source = detect_back(ref_gray, pose=pose)
    if source["ok"]:
        result = transfer_back(ref_gray, gray, source["polygon"])
    else:
        result = {"ok": False, "method": "paired", "reason": "远照未找到背部，" + source["reason"]}
    result.update(reference=reference.name, reference_method=source["method"],
                  single_reason=single["reason"])
    return result


def _analyze(args, photo, pose, empty, depth, empty_depth):
    import cv2

    h, w = photo.shape[:2]
    result = {"size": [w, h], "units": "px", "origin": "top_left"}
    for ref in (empty, depth, empty_depth):
        if ref is not None and ref.shape[:2] != (h, w):
            raise ValueError("参考图、深度图和原图的尺寸和方向必须一致")
    for box in (args.back_box, args.grip_box):
        if box and not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
            raise ValueError("框应位于原图内，顺序为左、上、右、下")
    if args.task != "grip":
        from .back import detect_back, mark_back

        points = mark_back(photo) if args.mark_back else args.points
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        result["back"] = detect_back(gray, pose=pose, points=points, box=args.back_box,
                                     empty_gray=empty, depth=depth, empty_depth=empty_depth,
                                     head_hint=args.head)
        if args.reference and not result["back"]["ok"]:
            result["back"] = _pair_back(args.reference, gray, pose, result["back"])
    if args.task != "back":
        from .grip import detect_grip

        result["grip"] = detect_grip(photo, box=args.grip_box)
        if depth is not None and result["grip"]["ok"]:
            from .vision import white_surface_depth

            stripe = result["grip"]["white_polygon"]
            result["grip"]["surface_depth_mm"] = white_surface_depth(
                depth, stripe, white_contour=result["grip"].get("white_contour"))
    return result


def _save(folder, path, photo, result):
    import cv2

    folder.mkdir(exist_ok=True, parents=True)
    result["source"] = path.name
    ok, data = cv2.imencode(".png", overlay(photo, result))
    if not ok:
        raise ValueError("结果图编码失败")
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (folder / (path.name + ".overlay.png")).write_bytes(data.tobytes())
    (folder / (path.name + ".json")).write_text(payload + "\n", encoding="utf-8")


def run_vision(args):
    import cv2

    try:
        if args.empty_depth and not args.depth:
            raise ValueError("--empty-depth 需要配套的 --depth")
        photos = _photos(args)
        pose = _pose_source(args)
        empty = cv2.cvtColor(load_image(args.empty), cv2.COLOR_BGR2GRAY) if args.empty else None
        depth = load_image(args.depth, depth=True) if args.depth else None
        baseline = load_image(args.empty_depth, depth=True) if args.empty_depth else None
        errors = 0
        for path in photos:
            try:
                image = load_image(path)
                result = _analyze(args, image, pose, empty, depth, baseline)
                _save(args.out, path, image, result)
                print(path.name)
                for key, title in (("back", "背部"), ("grip", "握持区")):
                    if key in result:
                        item = result[key]
                        state = str([round(v, 2) for v in item["center"]]) + " px" if item["ok"] else item["reason"]
                        print(f"  {title} [{item['method']}] {state}")
            except (ValueError, OSError, cv2.error) as exc:
                errors += 1
                print(f"{path.name} 处理失败，{exc}", file=sys.stderr)
        print(f"已分析 {len(photos) - errors}/{len(photos)} 张，输出目录 {args.out.resolve()}")
        return int(bool(errors))
    except cv2.error as exc:
        raise ValueError(f"图像或模型不可用，{exc}") from exc
