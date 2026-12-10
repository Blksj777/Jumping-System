# -*- coding: utf-8 -*-
r"""
检查 mat_config.json 是否和当前画面匹配

作用：
1. 读取 项目根目录\config\mat_config.json
2. 读取一张图片，或读取视频某一帧
3. 把垫子四边形、0cm线、270cm线画到画面上
4. 保存到 项目根目录\calibration\mat_config_check.jpg
"""

import os
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


# =========================
# 相对路径项目根目录
# =========================
def get_project_root() -> Path:
    """
    自动识别 Jumping System 项目根目录。
    默认假设本文件位于：项目根目录/code/xxx.py
    也支持用环境变量 JUMPING_SYSTEM_ROOT 强制指定。
    """
    env_root = os.environ.get("JUMPING_SYSTEM_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()

    here = Path(__file__).resolve()
    if here.parent.name.lower() == "code":
        return here.parent.parent
    return here.parent

PROJECT_ROOT = get_project_root()
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "mat_config.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "calibration" / "mat_config_check.jpg"


def read_config(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"找不到 mat_config.json：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_image_or_video_frame(image_path: str = "", video_path: str = "", frame_idx: int = 0):
    if image_path:
        img = cv2.imread(str(image_path))
        if img is None:
            raise RuntimeError(f"无法读取图片：{image_path}")
        return img

    if video_path:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频：{video_path}")

        frame_idx = max(0, int(frame_idx))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        ok, frame = cap.read()
        cap.release()

        if not ok or frame is None:
            raise RuntimeError(f"无法读取视频第 {frame_idx} 帧：{video_path}")

        return frame

    raise RuntimeError("必须提供 --image 或 --video")


def p_xy(p):
    return int(round(float(p["x"]))), int(round(float(p["y"])))


def draw_line_with_label(img, p1, p2, color, label):
    cv2.line(img, p1, p2, color, 3)
    x = int((p1[0] + p2[0]) / 2)
    y = int((p1[1] + p2[1]) / 2)
    cv2.putText(img, label, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)


def draw_config(img, cfg):
    out = img.copy()

    poly = cfg.get("mat_polygon", [])
    if len(poly) >= 3:
        pts = np.array([p_xy(p) for p in poly], dtype=np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
        for i, pt in enumerate(pts):
            cv2.circle(out, tuple(pt), 8, (0, 0, 255), -1)
            cv2.putText(out, f"M{i+1}", (pt[0] + 8, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    zero = cfg.get("zero_line", {})
    if "left" in zero and "right" in zero:
        draw_line_with_label(out, p_xy(zero["left"]), p_xy(zero["right"]), (255, 0, 0), "0cm")

    known = cfg.get("known_line", {})
    if "left" in known and "right" in known:
        cm = known.get("distance_cm", "")
        draw_line_with_label(out, p_xy(known["left"]), p_xy(known["right"]), (0, 255, 255), f"{cm}cm")

    cv2.rectangle(out, (0, 0), (out.shape[1], 55), (0, 0, 0), -1)
    cv2.putText(out, "Green polygon = mat area, Blue = 0cm, Yellow = known end line",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return out


def resize_preview(img, max_width=1400, max_height=850):
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default="", help="要检查的图片路径")
    parser.add_argument("--video", type=str, default="", help="要检查的视频路径")
    parser.add_argument("--frame", type=int, default=0, help="读取视频第几帧，默认0")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="mat_config.json路径")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="输出图片路径")
    args = parser.parse_args()

    cfg = read_config(Path(args.config))
    img = load_image_or_video_frame(args.image, args.video, args.frame)
    overlay = draw_config(img, cfg)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)

    print(f"已保存检查图：{output_path}")
    print("请打开这张图检查：绿色四边形是否刚好框住黑色垫子；蓝线是否在0cm起跳线；黄线是否在270cm终点线。")

    cv2.imshow("mat_config_check", resize_preview(overlay))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
