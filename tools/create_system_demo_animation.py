from __future__ import annotations

import math
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "output" / "20260918_164057_立定跳远"
VIDEO_PATH = SOURCE_DIR / "原始视频.mp4"
CALIBRATION_PATH = SOURCE_DIR / "自动标定快照" / "empty_mat.jpg"
KEYFRAME_DIR = SOURCE_DIR / "关键帧图片"
OUTPUT_DIR = ROOT / "demo_assets" / "system_demo_animation"
MP4_PATH = OUTPUT_DIR / "立定跳远智能测试系统_演示动画.mp4"
GIF_PATH = OUTPUT_DIR / "立定跳远智能测试系统_演示动画.gif"
COVER_PATH = OUTPUT_DIR / "立定跳远智能测试系统_演示封面.png"

WIDTH, HEIGHT = 1920, 1080
FPS = 30
DURATION = 12.0

FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    preferred = Path(r"C:\Windows\Fonts\msyhbd.ttc") if bold else FONT_CANDIDATES[0]
    candidates = [preferred, *FONT_CANDIDATES]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


F_TITLE = font(70, True)
F_H1 = font(52, True)
F_H2 = font(36, True)
F_BODY = font(28)
F_SMALL = font(23)
F_TINY = font(19)
F_SCORE = font(116, True)

CONFIG = json.loads((SOURCE_DIR / "自动标定快照" / "mat_config.json").read_text(encoding="utf-8-sig"))
CENTERS = CONFIG["apriltag_centers"]
MAT_POINTS = np.float32([[p["x"], p["y"]] for p in CENTERS.values()])
MAT_TO_IMAGE = cv2.getPerspectiveTransform(np.float32([[0, 0], [0, 1], [270, 1], [270, 0]]), MAT_POINTS)
# Presentation annotation: visually located rear heel on the supplied landing frame.
# This does not replace or alter the measurement algorithm's contact selection.
HEEL_PIXEL = np.float32([835, 591])
HEEL_MAT = cv2.perspectiveTransform(HEEL_PIXEL.reshape(1, 1, 2), np.linalg.inv(MAT_TO_IMAGE))[0, 0]


def project(x, y):
    point = cv2.perspectiveTransform(np.float32([[[x, y]]]), MAT_TO_IMAGE)[0, 0]
    return tuple(point * np.float32([WIDTH / 1280, HEIGHT / 720]))


def growing_line(draw, start, end, progress, color, width=5):
    if progress <= 0:
        return
    end_now = tuple(a + (b - a) * min(progress, 1) for a, b in zip(start, end))
    draw.line((start, end_now), fill=color, width=width)


def ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def alpha_between(t: float, start: float, end: float, fade: float = 0.35) -> float:
    if t < start or t > end:
        return 0.0
    return min(ease((t - start) / fade), ease((end - t) / fade), 1.0)


def cover_image(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    scale = max(size[0] / image.width, size[1] / image.height)
    resized = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    left = (resized.width - size[0]) // 2
    top = (resized.height - size[1]) // 2
    return resized.crop((left, top, left + size[0], top + size[1]))


def rounded(draw: ImageDraw.ImageDraw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text(draw: ImageDraw.ImageDraw, xy, value: str, fnt, fill, anchor=None):
    draw.text(xy, value, font=fnt, fill=fill, anchor=anchor)


def add_header(img: Image.Image, active: int):
    draw = ImageDraw.Draw(img, "RGBA")
    rounded(draw, (64, 38, 1856, 130), 28, (6, 17, 31, 226), (71, 99, 130, 160), 2)
    text(draw, (105, 84), "立定跳远智能测试系统", F_H2, (242, 248, 255), "lm")
    labels = ["智能标定", "动作捕捉", "自动测距", "分析报告"]
    x0 = 930
    for index, label in enumerate(labels):
        x = x0 + index * 215
        color = (20, 211, 174) if index == active else (140, 158, 178)
        draw.ellipse((x, 69, x + 24, 93), fill=color)
        text(draw, (x + 38, 82), label, F_SMALL, color, "lm")


def scene_calibration(calibration: Image.Image, t: float) -> Image.Image:
    img = calibration.copy().resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    dark = Image.new("RGBA", img.size, (2, 10, 18, 72))
    img = Image.alpha_composite(img.convert("RGBA"), dark)
    add_header(img, 0)
    draw = ImageDraw.Draw(img, "RGBA")
    corners = [project(0, 0), project(0, 1), project(270, 1), project(270, 0)]
    for i, (x, y) in enumerate(corners):
        if t >= i * 0.10:
            r = 10 + 10 * (1 - ease((t - i * 0.10) / 0.3))
            draw.ellipse((x-r, y-r, x+r, y+r), outline=(70, 240, 205), width=3)
            text(draw, (x, y + 30), f"ID{i}", F_TINY, (255, 255, 255), "mm")
        growing_line(draw, corners[i], corners[(i+1) % 4], ease((t-0.25-i*0.12)/0.45), (43, 224, 187))
    for i, distance in enumerate(range(0, 271, 30)):
        p = ease((t - 0.65 - i * 0.085) / 0.38)
        color = (250, 195, 90) if distance == 0 else (70, 218, 246)
        growing_line(draw, project(distance, 1), project(distance, 0), p, color, 4)
        if p > 0.95:
            x, y = project(distance, 1)
            text(draw, (x, y - 24), f"{distance}", F_TINY, (242, 250, 255), "mm")
    rounded(draw, (92, 190, 702, 406), 34, (5, 19, 34, 225), (38, 230, 192, 180), 2)
    text(draw, (135, 242), "01  四点自动标定", F_H1, (245, 250, 255))
    text(draw, (137, 312), "AprilTag 锁定垫面坐标", F_BODY, (175, 196, 216))
    text(draw, (137, 360), "移动机位后重新标定，确保映射有效", F_SMALL, (80, 231, 199))
    return img.convert("RGB")


def scene_action(frame: np.ndarray, source_index: int) -> Image.Image:
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(frame_rgb).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (3, 10, 18, 24))
    base = Image.alpha_composite(base, overlay)
    add_header(base, 1)
    draw = ImageDraw.Draw(base, "RGBA")

    labels = ["预摆", "下蹲", "起跳", "腾空", "落地"]
    boundaries = [0, 150, 160, 164, 171]
    active = max(i for i in range(5) if source_index >= boundaries[i])
    active = min(active, 4)
    panel_y = 946
    rounded(draw, (135, panel_y, 1785, 1070), 34, (4, 16, 29, 225), (74, 105, 136, 150), 2)
    for i, label in enumerate(labels):
        x = 250 + i * 325
        selected = i <= active
        color = (28, 224, 181) if selected else (117, 137, 158)
        draw.line((x, 989, x + 230, 989), fill=color, width=8)
        draw.ellipse((x - 18, 971, x + 18, 1007), fill=color)
        text(draw, (x + 112, 1031), label, F_SMALL, color, "mm")
    rounded(draw, (92, 166, 510, 258), 24, (7, 23, 39, 220), (34, 226, 189, 160), 2)
    text(draw, (130, 212), f"正在识别：{labels[active]}", F_BODY, (241, 249, 255), "lm")
    return base.convert("RGB")


def scene_measurement(landing: Image.Image, t: float) -> Image.Image:
    img = landing.copy().resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).convert("RGBA")
    img = Image.alpha_composite(img, Image.new("RGBA", img.size, (1, 10, 18, 74)))
    add_header(img, 2)
    draw = ImageDraw.Draw(img, "RGBA")
    reveal = ease((t - 5.55) / 0.8)
    start = project(0, HEEL_MAT[1])
    heel = tuple(HEEL_PIXEL * 1.5)
    growing_line(draw, start, heel, reveal, (28, 226, 184), 7)
    x, y = start
    draw.line((x, y-15, x, y+15), fill=(255, 255, 255), width=4)
    if reveal > 0.99:
        x, y = heel
        draw.ellipse((x-9, y-9, x+9, y+9), outline=(255, 255, 255), width=3)
        draw.line((x, y+12, x, y+49), fill=(255, 255, 255), width=2)
        text(draw, (x, y+70), "后脚跟", F_SMALL, (255, 255, 255), "mm")
    rounded(draw, (100, 220, 620, 720), 38, (4, 18, 32, 232), (37, 228, 190, 170), 2)
    text(draw, (360, 293), "本次成绩", F_H2, (176, 197, 218), "mm")
    shown = 1.57 * reveal
    text(draw, (360, 450), f"{shown:.2f}", F_SCORE, (255, 255, 255), "mm")
    text(draw, (360, 558), "米", F_H1, (29, 224, 184), "mm")
    text(draw, (360, 650), "起跳线 → 后脚跟", F_SMALL, (89, 242, 210), "mm")
    return img.convert("RGB")


def scene_report(keyframes: list[Image.Image], t: float) -> Image.Image:
    bg = Image.new("RGB", (WIDTH, HEIGHT), (5, 15, 27)).convert("RGBA")
    draw = ImageDraw.Draw(bg, "RGBA")
    for i in range(8):
        x = 100 + i * 260
        draw.ellipse((x, 180 + (i % 2) * 160, x + 460, 640 + (i % 2) * 160), fill=(12, 77, 96, 16))
    add_header(bg, 3)
    text(draw, (92, 190), "五个关键阶段，一次看懂动作", F_H1, (245, 250, 255))
    text(draw, (95, 258), "系统自动提取关键帧，并给出可执行的改进建议", F_BODY, (151, 174, 197))
    labels = ["预摆", "下蹲", "起跳", "腾空", "落地"]
    card_w, card_h, gap = 310, 290, 28
    total = card_w * 5 + gap * 4
    left = (WIDTH - total) // 2
    local = max(0.0, t - 7.55)
    for i, (kf, label) in enumerate(zip(keyframes, labels)):
        appear = ease((local - i * 0.11) / 0.45)
        y = int(340 + (1.0 - appear) * 50)
        x = left + i * (card_w + gap)
        thumb = kf.copy().resize((card_w, 200), Image.Resampling.LANCZOS)
        mask = Image.new("L", (card_w, 200), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, card_w, 200), radius=24, fill=int(255 * appear))
        bg.paste(thumb, (x, y), mask)
        rounded(draw, (x, y + 176, x + card_w, y + card_h), 24, (10, 28, 45, int(245 * appear)), (59, 91, 121, int(160 * appear)), 2)
        text(draw, (x + 28, y + 225), f"0{i + 1}  {label}", F_BODY, (242, 248, 255, int(255 * appear)), "lm")
        state = "已识别" if i < 4 else "测距帧"
        text(draw, (x + 28, y + 268), state, F_TINY, (41, 225, 187, int(255 * appear)), "lm")
    rounded(draw, (168, 720, 1752, 990), 34, (9, 27, 43, 240), (48, 82, 112, 180), 2)
    text(draw, (220, 777), "动作建议", F_H2, (47, 230, 193))
    text(draw, (220, 841), "起跳前下压重心，双臂向前上方快速摆动；", F_BODY, (238, 245, 252))
    text(draw, (220, 892), "腾空后积极收腿，落地屈膝缓冲并站稳。", F_BODY, (238, 245, 252))
    rounded(draw, (1405, 791, 1680, 911), 28, (21, 210, 173, 28), (21, 210, 173, 150), 2)
    text(draw, (1542, 828), "1.57 米", F_H2, (255, 255, 255), "mm")
    text(draw, (1542, 876), "成绩 + 报告", F_TINY, (86, 239, 208), "mm")
    return bg.convert("RGB")


def scene_outro(t: float) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), (4, 14, 26)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    pulse = 0.5 + 0.5 * math.sin((t - 10.85) * math.pi * 2)
    for radius in (200, 330, 470):
        a = int((22 - radius / 35) * (0.5 + pulse * 0.5))
        draw.ellipse((WIDTH // 2 - radius, HEIGHT // 2 - radius, WIDTH // 2 + radius, HEIGHT // 2 + radius), fill=(16, 210, 177, max(a, 3)))
    rounded(draw, (470, 304, 1450, 770), 54, (7, 25, 42, 232), (37, 230, 192, 180), 3)
    text(draw, (960, 407), "立定跳远智能测试系统", F_TITLE, (247, 251, 255), "mm")
    text(draw, (960, 515), "标定 · 录制 · 测距 · 分析", F_H2, (42, 229, 191), "mm")
    text(draw, (960, 618), "让每一次起跳都有数据，让每一次训练都有方向", F_BODY, (177, 197, 216), "mm")
    rounded(draw, (770, 675, 1150, 735), 24, (20, 211, 174, 40), (20, 211, 174, 130), 2)
    text(draw, (960, 705), "家庭与校园测试场景", F_SMALL, (100, 241, 212), "mm")
    return img.convert("RGB")


def read_video_frames() -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Cannot read source video: {VIDEO_PATH}")
    return frames


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    calibration = cover_image(CALIBRATION_PATH, (WIDTH, HEIGHT))
    keyframe_paths = sorted(KEYFRAME_DIR.glob("*.jpg"))
    keyframes = [cover_image(path, (620, 400)) for path in keyframe_paths]
    landing = cover_image(keyframe_paths[-1], (WIDTH, HEIGHT))
    video_frames = read_video_frames()

    ffmpeg = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(MP4_PATH),
    ]
    proc = subprocess.Popen(ffmpeg, stdin=subprocess.PIPE)
    cover = None
    for frame_index in range(int(DURATION * FPS)):
        t = frame_index / FPS
        if t < 2.2:
            frame = scene_calibration(calibration, t)
        elif t < 5.55:
            local_t = t - 2.2
            source_index = min(171, 120 + int(local_t / 3.30 * 51))
            frame = scene_action(video_frames[source_index], source_index)
        elif t < 7.55:
            frame = scene_measurement(landing, t)
        elif t < 10.85:
            frame = scene_report(keyframes, t)
        else:
            frame = scene_outro(t)
        if cover is None and t >= 0.8:
            cover = frame.copy()
        proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed while encoding MP4")

    if cover is not None:
        cover.save(COVER_PATH, quality=95)

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(MP4_PATH),
            "-vf", "fps=10,scale=800:-1:flags=lanczos", "-loop", "0", str(GIF_PATH),
        ],
        check=True,
    )
    print(MP4_PATH)
    print(GIF_PATH)
    print(COVER_PATH)


if __name__ == "__main__":
    main()
