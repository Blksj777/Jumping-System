# -*- coding: utf-8 -*-
"""
Self-check a mat_config.json after calibration.

This script intentionally does not compare against a previous hand-labeled
config. It only checks whether the current calibration is geometrically
self-consistent enough to be used for distance measurement.
"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np


def get_project_root() -> Path:
    env_root = os.environ.get("JUMPING_SYSTEM_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    if here.parent.name.lower() == "code":
        return here.parent.parent
    return here.parent


PROJECT_ROOT = get_project_root()
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "mat_config.json"
DEFAULT_JSON = PROJECT_ROOT / "calibration" / "mat_config_self_check.json"
DEFAULT_IMAGE = PROJECT_ROOT / "calibration" / "mat_config_self_check.jpg"


def _num(v, default=float("nan")):
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _pt(obj):
    return np.array([_num(obj.get("x")), _num(obj.get("y"))], dtype=np.float32)


def _line_pts(line):
    return _pt(line.get("left", {})), _pt(line.get("right", {}))


def _dist(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def _angle_deg(a, b):
    v = np.asarray(b, dtype=np.float32) - np.asarray(a, dtype=np.float32)
    if np.linalg.norm(v) < 1e-6:
        return float("nan")
    return float(math.degrees(math.atan2(float(v[1]), float(v[0]))))


def _safe_ratio(a, b):
    a = _num(a)
    b = _num(b)
    if not math.isfinite(a) or not math.isfinite(b) or abs(b) < 1e-6:
        return float("nan")
    return float(a / b)


def _add_issue(issues, level, code, message, metrics=None):
    issues.append({
        "level": level,
        "code": code,
        "message": message,
        "metrics": metrics or {},
    })


def _status_from_issues(issues):
    if any(x["level"] == "fail" for x in issues):
        return "fail"
    if any(x["level"] == "warn" for x in issues):
        return "warn"
    return "pass"


def _load_image(image_path="", video_path="", frame_idx=0):
    if image_path:
        img = cv2.imread(str(image_path))
        if img is None:
            raise RuntimeError(f"无法读取图片：{image_path}")
        return img, str(image_path)

    if video_path:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频：{video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"无法读取视频第 {frame_idx} 帧：{video_path}")
        return frame, f"{video_path}#frame={frame_idx}"

    return None, ""


def _point_inside_image(p, w, h, margin=8.0):
    return -margin <= float(p[0]) <= w + margin and -margin <= float(p[1]) <= h + margin


def _point_poly_dist(poly, p):
    try:
        return float(cv2.pointPolygonTest(poly.astype(np.float32), (float(p[0]), float(p[1])), True))
    except Exception:
        return float("nan")


def _text_lines(result):
    lines = [
        f"status: {result['status']}",
        f"area_px2: {result['metrics'].get('polygon_area_px2', float('nan')):.0f}",
        f"bbox: {result['metrics'].get('bbox_width_px', float('nan')):.0f} x {result['metrics'].get('bbox_height_px', float('nan')):.0f}",
        f"cm_per_axis_px: {result['metrics'].get('cm_per_axis_px', float('nan')):.4f}",
    ]
    for item in result.get("issues", [])[:8]:
        lines.append(f"{item['level'].upper()} {item['code']}: {item['message']}")
    return lines


def _draw_overlay(img, cfg, result):
    if img is None:
        return None
    out = img.copy()

    poly_pts = np.array([_pt(p) for p in cfg.get("mat_polygon", [])], dtype=np.float32)
    if len(poly_pts) >= 3:
        pts_i = np.round(poly_pts).astype(np.int32)
        cv2.polylines(out, [pts_i], True, (0, 220, 0), 3)
        for i, p in enumerate(pts_i):
            cv2.circle(out, tuple(p), 7, (0, 0, 255), -1)
            cv2.putText(out, f"M{i+1}", (int(p[0]) + 8, int(p[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)

    for key, color, label in [
        ("zero_line", (255, 80, 0), "0cm"),
        ("known_line", (0, 230, 255), "known"),
    ]:
        line = cfg.get(key, {})
        if "left" in line and "right" in line:
            a, b = _line_pts(line)
            ai = tuple(np.round(a).astype(int))
            bi = tuple(np.round(b).astype(int))
            cv2.line(out, ai, bi, color, 3)
            mid = ((ai[0] + bi[0]) // 2, (ai[1] + bi[1]) // 2)
            cv2.putText(out, label, (mid[0] + 8, mid[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

    if len(poly_pts) == 4:
        zero = cfg.get("zero_line", {})
        known = cfg.get("known_line", {})
        if "left" in zero and "right" in zero and "left" in known and "right" in known:
            z_mid = (_pt(zero["left"]) + _pt(zero["right"])) * 0.5
            k_mid = (_pt(known["left"]) + _pt(known["right"])) * 0.5
            cv2.arrowedLine(
                out,
                tuple(np.round(z_mid).astype(int)),
                tuple(np.round(k_mid).astype(int)),
                (255, 255, 255),
                2,
                tipLength=0.04,
            )
            cv2.putText(out, "jump axis", tuple(np.round((z_mid + k_mid) * 0.5).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    panel_h = min(out.shape[0], 34 + 24 * min(10, len(result.get("issues", [])) + 4))
    cv2.rectangle(out, (0, 0), (out.shape[1], panel_h), (0, 0, 0), -1)
    color = (0, 220, 0) if result["status"] == "pass" else ((0, 210, 255) if result["status"] == "warn" else (0, 0, 255))
    y = 26
    for i, line in enumerate(_text_lines(result)):
        c = color if i == 0 else (245, 245, 245)
        cv2.putText(out, line[:150], (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, c, 2, cv2.LINE_AA)
        y += 24
        if y > panel_h - 8:
            break
    return out


def check_config(cfg, image_shape=None):
    issues = []
    metrics = {}
    apriltag_layout = str(cfg.get("apriltag_layout", "") or "")

    poly_raw = cfg.get("mat_polygon", [])
    if len(poly_raw) != 4:
        _add_issue(issues, "fail", "polygon_count", f"mat_polygon 必须有 4 个点，当前为 {len(poly_raw)}")
        return {"status": "fail", "metrics": metrics, "issues": issues}

    poly = np.array([_pt(p) for p in poly_raw], dtype=np.float32)
    if not np.all(np.isfinite(poly)):
        _add_issue(issues, "fail", "polygon_nan", "mat_polygon 中存在非数字坐标")
        return {"status": "fail", "metrics": metrics, "issues": issues}

    contour = poly.reshape((-1, 1, 2))
    area = abs(float(cv2.contourArea(contour)))
    convex = bool(cv2.isContourConvex(poly.astype(np.float32)))
    x, y, w, h = cv2.boundingRect(poly.astype(np.int32))

    top_len = _dist(poly[0], poly[1])
    right_len = _dist(poly[1], poly[2])
    bottom_len = _dist(poly[3], poly[2])
    left_len = _dist(poly[0], poly[3])
    length_avg = (top_len + bottom_len) * 0.5
    width_avg = (left_len + right_len) * 0.5
    width_length_ratio = _safe_ratio(width_avg, length_avg)
    bbox_ratio = _safe_ratio(w, h)

    metrics.update({
        "polygon_area_px2": area,
        "polygon_is_convex": convex,
        "bbox_width_px": float(w),
        "bbox_height_px": float(h),
        "bbox_width_height_ratio": bbox_ratio,
        "top_edge_px": top_len,
        "bottom_edge_px": bottom_len,
        "left_edge_px": left_len,
        "right_edge_px": right_len,
        "mat_length_px_avg": length_avg,
        "mat_width_px_avg": width_avg,
        "mat_width_length_ratio": width_length_ratio,
    })

    if not convex:
        _add_issue(issues, "fail", "polygon_not_convex", "垫子四边形不是凸四边形，点顺序或点位可能错误")
    if area < 8000:
        _add_issue(issues, "fail", "polygon_area_too_small", "垫子区域太小，无法稳定测距", {"area_px2": area})
    elif area < 25000:
        _add_issue(issues, "warn", "polygon_area_small", "垫子区域偏小，几像素误差会被放大", {"area_px2": area})

    if h < 35:
        _add_issue(issues, "fail", "bbox_height_too_small", "画面中垫子高度太小，标定点上下误差会严重放大", {"bbox_height_px": float(h)})
    elif h < 55:
        _add_issue(issues, "warn", "bbox_height_small", "画面中垫子高度偏小，建议提高分辨率或调整机位", {"bbox_height_px": float(h)})

    if not (3.5 <= bbox_ratio <= 30.0):
        _add_issue(issues, "warn", "bbox_ratio_unusual", "垫子画面长宽比例异常，请检查四角点顺序和位置", {"bbox_ratio": bbox_ratio})
    max_width_length_ratio = 0.35
    metrics["mat_width_length_ratio_max_allowed"] = max_width_length_ratio
    if apriltag_layout != "line_side_bounds_v1" and not (0.035 <= width_length_ratio <= max_width_length_ratio):
        _add_issue(issues, "warn", "mat_width_length_ratio_unusual", "垫子宽长比例异常，请检查四角点", {"ratio": width_length_ratio})

    top_bottom_ratio = _safe_ratio(min(top_len, bottom_len), max(top_len, bottom_len))
    left_right_ratio = _safe_ratio(min(left_len, right_len), max(left_len, right_len))
    metrics["top_bottom_edge_ratio"] = top_bottom_ratio
    metrics["left_right_edge_ratio"] = left_right_ratio
    if top_bottom_ratio < 0.55:
        _add_issue(issues, "warn", "top_bottom_edge_mismatch", "垫子上下长边差异过大，可能点错角或透视过强", {"ratio": top_bottom_ratio})
    if left_right_ratio < 0.45:
        _add_issue(issues, "warn", "left_right_edge_mismatch", "垫子左右短边差异过大，可能点错角或透视过强", {"ratio": left_right_ratio})

    if image_shape is not None:
        ih, iw = image_shape[:2]
        metrics["image_width_px"] = float(iw)
        metrics["image_height_px"] = float(ih)
        outside = []
        for i, p in enumerate(poly):
            if not _point_inside_image(p, iw, ih):
                outside.append(f"M{i+1}")
        for line_key in ("zero_line", "known_line"):
            line = cfg.get(line_key, {})
            if "left" in line and "right" in line:
                for side in ("left", "right"):
                    if not _point_inside_image(_pt(line[side]), iw, ih):
                        outside.append(f"{line_key}.{side}")
        if outside:
            _add_issue(issues, "fail", "points_outside_image", "部分标定点落在图像外", {"points": outside})

    zero = cfg.get("zero_line", {})
    known = cfg.get("known_line", {})
    if not all(k in zero for k in ("left", "right")):
        _add_issue(issues, "fail", "missing_zero_line", "缺少 zero_line.left/right")
    if not all(k in known for k in ("left", "right")):
        _add_issue(issues, "fail", "missing_known_line", "缺少 known_line.left/right")

    if all(k in zero for k in ("left", "right")) and all(k in known for k in ("left", "right")):
        z_l, z_r = _line_pts(zero)
        k_l, k_r = _line_pts(known)
        z_mid = (z_l + z_r) * 0.5
        k_mid = (k_l + k_r) * 0.5
        axis_len = _dist(z_mid, k_mid)
        known_cm = _num(known.get("distance_cm", cfg.get("known_distance_cm", 270.0)), 270.0)
        cm_per_axis_px = _safe_ratio(known_cm, axis_len)
        z_len = _dist(z_l, z_r)
        k_len = _dist(k_l, k_r)
        line_len_ratio = _safe_ratio(min(z_len, k_len), max(z_len, k_len))

        metrics.update({
            "known_distance_cm": known_cm,
            "jump_axis_midline_px": axis_len,
            "jump_axis_angle_deg": _angle_deg(z_mid, k_mid),
            "cm_per_axis_px": cm_per_axis_px,
            "zero_line_length_px": z_len,
            "known_line_length_px": k_len,
            "zero_known_line_length_ratio": line_len_ratio,
            "zero_line_angle_deg": _angle_deg(z_l, z_r),
            "known_line_angle_deg": _angle_deg(k_l, k_r),
        })

        if axis_len < 200:
            _add_issue(issues, "fail", "axis_too_short", "0cm 到终点线的像素距离太短，测距会非常不稳定", {"axis_px": axis_len})
        elif axis_len < 500:
            _add_issue(issues, "warn", "axis_short", "0cm 到终点线的像素距离偏短，建议提高分辨率或靠近垫子", {"axis_px": axis_len})

        if not (0.08 <= cm_per_axis_px <= 0.80):
            _add_issue(issues, "warn", "cm_per_px_unusual", "厘米/像素比例异常，请检查 0cm 和终点线位置", {"cm_per_axis_px": cm_per_axis_px})

        if line_len_ratio < 0.55:
            _add_issue(issues, "warn", "line_length_mismatch", "0cm线和终点线长度差异较大，可能点位不一致", {"ratio": line_len_ratio})

        poly_cv = poly.astype(np.float32)
        line_margin = max(12.0, min(35.0, width_avg * 0.35))
        line_dists = {
            "zero_left": _point_poly_dist(poly_cv, z_l),
            "zero_right": _point_poly_dist(poly_cv, z_r),
            "known_left": _point_poly_dist(poly_cv, k_l),
            "known_right": _point_poly_dist(poly_cv, k_r),
        }
        metrics["line_endpoint_polygon_distance_px"] = line_dists
        far = {k: v for k, v in line_dists.items() if math.isfinite(v) and abs(v) > line_margin}
        outside_far = {k: v for k, v in line_dists.items() if math.isfinite(v) and v < -line_margin}
        if outside_far:
            _add_issue(issues, "fail", "line_endpoint_outside_mat", "起点线/终点线端点明显落在垫子外", outside_far)
        elif far:
            _add_issue(issues, "warn", "line_endpoint_far_from_edge", "起点线/终点线端点离垫子边界较远，请确认是否贴合标线", far)

        axis = k_mid - z_mid
        if float(axis[0]) < 0:
            _add_issue(issues, "warn", "axis_points_left", "当前跳跃轴从 0cm 到终点线在画面中向左，若实际向右跳请检查线位置")

    return {
        "status": _status_from_issues(issues),
        "metrics": metrics,
        "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description="Self-check mat_config.json geometry")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="mat_config.json 路径")
    parser.add_argument("--image", default="", help="标定图片路径；不填则优先使用 mat_config.source_image")
    parser.add_argument("--video", default="", help="视频路径，可读取某一帧做 overlay")
    parser.add_argument("--frame", type=int, default=0, help="读取视频帧号")
    parser.add_argument("--output-json", default=str(DEFAULT_JSON), help="自检 JSON 输出路径")
    parser.add_argument("--output-image", default=str(DEFAULT_IMAGE), help="overlay 图片输出路径")
    parser.add_argument("--strict-exit", action="store_true", help="fail 时返回退出码 2，warn 时返回退出码 1")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"找不到配置文件：{cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    image_path = args.image.strip()
    if not image_path and not args.video.strip():
        image_path = str(cfg.get("source_image", "") or "")
        if image_path and not Path(image_path).is_absolute():
            image_path = str((cfg_path.parent.parent / image_path).resolve())

    img = None
    image_source = ""
    if image_path or args.video.strip():
        try:
            img, image_source = _load_image(image_path=image_path, video_path=args.video.strip(), frame_idx=args.frame)
        except Exception as e:
            img = None
            image_source = ""
            cfg_check = check_config(cfg, image_shape=None)
            _add_issue(cfg_check["issues"], "warn", "image_load_failed", f"无法读取图像做画面边界检查：{e}")
            cfg_check["status"] = _status_from_issues(cfg_check["issues"])
            result = cfg_check
        else:
            result = check_config(cfg, image_shape=img.shape)
    else:
        result = check_config(cfg, image_shape=None)

    result.update({
        "check_version": "mat_config_self_check_v1",
        "config_path": str(cfg_path),
        "image_source": image_source,
    })

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if img is not None and args.output_image:
        overlay = _draw_overlay(img, cfg, result)
        if overlay is not None:
            out_img = Path(args.output_image)
            out_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_img), overlay)
            result["overlay_path"] = str(out_img)
            out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"标定自检结果: {result['status']}")
    print(f"自检JSON: {out_json}")
    if result.get("overlay_path"):
        print(f"自检图片: {result['overlay_path']}")
    for item in result.get("issues", []):
        print(f"[{item['level']}] {item['code']}: {item['message']}")

    if args.strict_exit:
        if result["status"] == "fail":
            raise SystemExit(2)
        if result["status"] == "warn":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
