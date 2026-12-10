# -*- coding: utf-8 -*-
r"""
camera_setup_tool.py

立定跳远系统：机位校准 + 手动标定工具 v13_c922_ffmpeg_mjpeg

本版改动：
1. 保留 v11 的 Tkinter 清晰界面思路：文字不画进视频帧，视频区域只显示模板线。
2. 摄像头读取改为“FFmpeg + C922 + MJPEG 60帧低延迟”模式：
   - 后台线程持续读取摄像头。
   - UI 每次只显示最新帧，不排队显示旧帧。
   - DroidCam / FFmpeg MJPEG 流会主动丢弃旧帧，减少预览延迟。
3. 不再走旧 OpenCV/YUY2 或手机 IP 路线，优先使用 C922 的 DirectShow 设备名。
4. 仍支持主控面板通过 stdin 自动输入：
   - 1 = 机位校准模式
   - 2 = 手动标定模式

放置位置：
    F:\Jumping System\code\camera_setup_tool.py
"""

import ast
import json
import os
import re
import sys
import subprocess
import time
import socket
import ctypes
import threading
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except Exception:
    Image = None
    ImageTk = None

import tkinter as tk
from tkinter import messagebox


# ============================================================
# 1. DPI
# ============================================================
def enable_windows_dpi_awareness():
    if os.name != "nt":
        return

    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass

    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


enable_windows_dpi_awareness()


# ============================================================
# 2. 路径
# ============================================================
def get_project_root():
    env_root = os.environ.get("JUMPING_SYSTEM_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()

    here = Path(__file__).resolve()
    if here.parent.name.lower() == "code":
        return here.parent.parent
    return here.parent


PROJECT_ROOT = get_project_root()
CODE_DIR = PROJECT_ROOT / "code"
RECORDER_PATH = CODE_DIR / "recorder.py"

CONFIG_DIR = PROJECT_ROOT / "config"
CALIBRATION_DIR = PROJECT_ROOT / "calibration"

CAMERA_CONFIG_PATH = CONFIG_DIR / "camera_config.json"
MAT_CONFIG_PATH = CONFIG_DIR / "mat_config.json"
MAT_CONFIG_BACKUP_PATH = CONFIG_DIR / "mat_config_backup.json"

ALIGNMENT_CHECK_PATH = CALIBRATION_DIR / "camera_alignment_check.jpg"
MANUAL_CAPTURE_PATH = CALIBRATION_DIR / "manual_calibration_frame.jpg"
MANUAL_CHECK_PATH = CALIBRATION_DIR / "manual_calibration_check.jpg"

FALLBACK_CAMERA_SOURCE = "c922 Pro Stream Webcam"
KNOWN_DISTANCE_CM = 270.0

CAMERA_OPEN_TIMEOUT = 4
MJPEG_READ_TIMEOUT = 4
LOCAL_CAMERA_WIDTH = 1280
LOCAL_CAMERA_HEIGHT = 720
LOCAL_CAMERA_FPS = 60

POINT_NAMES_CN = [
    "1/8 垫子有效区域左上角",
    "2/8 垫子有效区域右上角",
    "3/8 垫子有效区域右下角",
    "4/8 垫子有效区域左下角",
    "5/8 0cm 起跳线一端",
    "6/8 0cm 起跳线另一端",
    "7/8 270cm 终点线一端",
    "8/8 270cm 终点线另一端",
]


# ============================================================
# 3. UI 常量
# ============================================================
UI_FONT = "Microsoft YaHei UI"
UI_BG = "#F3F4F6"
UI_DARK = "#111827"
UI_PANEL = "#FFFFFF"
UI_BLUE = "#2563EB"
UI_GREEN = "#16A34A"
UI_GRAY = "#374151"
UI_TEXT = "#111827"
UI_WARN = "#FACC15"


def setup_tk_root(root, title, geometry="1650x980"):
    root.title(title)
    root.geometry(geometry)
    root.configure(bg=UI_BG)

    try:
        root.tk.call("tk", "scaling", 1.15)
    except Exception:
        pass

    try:
        root.state("zoomed")
    except Exception:
        pass

    try:
        if os.name == "nt":
            hwnd = root.winfo_id()
            ctypes.windll.user32.ShowWindow(hwnd, 3)
    except Exception:
        pass


def make_button(parent, text, command, primary=False, width=12):
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=(UI_FONT, 19, "bold"),
        bg=UI_BLUE if primary else UI_GRAY,
        fg="white",
        activebackground="#1D4ED8" if primary else "#4B5563",
        activeforeground="white",
        relief=tk.FLAT,
        bd=0,
        width=width,
        padx=24,
        pady=16,
        cursor="hand2",
    )


def ensure_dirs():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. 摄像头源读取
# ============================================================
def parse_python_literal(value_text):
    value_text = value_text.strip()
    if "#" in value_text:
        value_text = value_text.split("#", 1)[0].strip()

    try:
        return ast.literal_eval(value_text)
    except Exception:
        pass

    if value_text.startswith(("'", '"')) and value_text.endswith(("'", '"')):
        return value_text[1:-1]

    try:
        return int(value_text)
    except Exception:
        pass

    return None


def load_camera_source():
    """
    V13：机位校准/手动标定统一使用 C922 的 FFmpeg DirectShow 设备名。

    不再使用旧的 camera_source=0/1 走 OpenCV，也不再使用手机 IP。
    这样和 recorder.py 保持一致：C922 + FFmpeg + MJPEG。
    """
    if CAMERA_CONFIG_PATH.exists():
        try:
            data = json.loads(CAMERA_CONFIG_PATH.read_text(encoding="utf-8"))

            # 优先使用 recorder 当前写入的 DirectShow 设备名
            dshow_name = str(data.get("dshow_device_name", "")).strip()
            if dshow_name:
                print(f"已从 camera_config.json 读取 DirectShow 摄像头设备名：{dshow_name}", flush=True)
                return dshow_name

            # 兼容旧配置：如果只写了 USB 1，也不要回到 OpenCV，仍默认 C922 设备名
            src = str(data.get("camera_source", data.get("source", ""))).strip()
            if src:
                print(f"camera_config.json 中只有 camera_source={src}，机位校准将改用 C922 DirectShow。", flush=True)
        except Exception as e:
            print(f"读取 camera_config.json 失败：{e}", flush=True)

    print(f"未找到 DirectShow 设备名，默认使用：{FALLBACK_CAMERA_SOURCE}", flush=True)
    return FALLBACK_CAMERA_SOURCE


def is_network_source(source):
    return isinstance(source, str) and source.lower().startswith(("http://", "https://", "rtsp://"))


def normalize_video_url(url: str) -> str:
    url = str(url).strip().rstrip("/")
    if url.startswith("http") and not url.endswith("/video"):
        url += "/video"
    return url


# ============================================================
# 5. 低延迟摄像头读取
# ============================================================
class CameraOpenError(Exception):
    pass


class LowLatencyCamera:
    """
    V13：机位校准/手动标定专用 C922 低延迟读取器。

    采集路线与 recorder.py 保持一致：
    FFmpeg DirectShow -> C922 -> MJPEG 1280x720 60fps -> Python 只保留最新帧

    目的：
    - 避免 OpenCV 直接打开 C922 时退回 YUY2 / 10fps；
    - 避免手机/DroidCam 旧路线；
    - 机位校准和手动标定拿到的画面与正式录制画面一致。
    """
    SOI = b"\xff\xd8"
    EOI = b"\xff\xd9"

    def __init__(self, source):
        self.source = str(source).strip() or FALLBACK_CAMERA_SOURCE
        self.device_name = self.source

        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_time = 0.0
        self.error = None

        self.proc = None
        self.buffer = bytearray()
        self.ffmpeg = None

        self.total_frames = 0
        self.input_fps = 0.0

    def _run_cmd(self, cmd, timeout=6):
        try:
            p = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            return p.stdout + "\n" + p.stderr
        except Exception as e:
            return str(e)

    def _is_modern_ffmpeg(self, path):
        low = str(path).lower().replace("\\", "/")
        if "anaconda" in low or "miniconda" in low or "/conda" in low:
            return False

        text = self._run_cmd([str(path), "-version"], timeout=4).lower()
        if "ffmpeg version" not in text:
            return False
        if "n-55702" in text or "copyright (c) 2000-2013" in text:
            return False
        return True

    def _find_ffmpeg(self):
        candidates = []

        def add(p):
            if not p:
                return
            try:
                p = Path(str(p)).expanduser()
                if p.exists() and p.is_file():
                    s = str(p.resolve())
                    if s not in candidates:
                        candidates.append(s)
            except Exception:
                pass

        add(PROJECT_ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe")
        add(PROJECT_ROOT / "ffmpeg" / "bin" / "ffmpeg.exe")
        add(Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe")

        pkg_dir = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
        try:
            if pkg_dir.exists():
                for p in pkg_dir.rglob("ffmpeg.exe"):
                    add(p)
        except Exception:
            pass

        add(r"C:\ffmpeg\bin\ffmpeg.exe")
        add(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe")
        add(r"C:\Program Files\Gyan\ffmpeg\bin\ffmpeg.exe")

        try:
            for d in os.environ.get("PATH", "").split(os.pathsep):
                add(Path(d) / "ffmpeg.exe")
        except Exception:
            pass

        print("FFmpeg 候选列表：", flush=True)
        for c in candidates:
            ok = self._is_modern_ffmpeg(c)
            print(f"  {'可用' if ok else '跳过'}: {c}", flush=True)
            if ok:
                return c

        return ""

    def _list_dshow_video_devices(self):
        cmd = [self.ffmpeg, "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
        text = self._run_cmd(cmd, timeout=8)

        devices = []
        in_video_section = False

        for line in text.splitlines():
            s = line.strip()

            if "DirectShow video devices" in s:
                in_video_section = True
                continue
            if "DirectShow audio devices" in s:
                in_video_section = False
                continue

            m = re.search(r'"([^"]+)"', s)
            if not m:
                continue

            name = m.group(1).strip()
            low = name.lower()

            if low.startswith("@device_"):
                continue

            if "(video)" in s.lower() or in_video_section:
                if name not in devices:
                    devices.append(name)

        return devices, text

    def _choose_device_name(self):
        configured = self.device_name

        devices, raw = self._list_dshow_video_devices()
        print("DirectShow 视频设备列表：", flush=True)

        if devices:
            for i, d in enumerate(devices, 1):
                print(f"  {i}. {d}", flush=True)
        else:
            print("  未识别到视频设备。", flush=True)
            print(raw, flush=True)

        # 配置中的设备名存在时直接使用
        for d in devices:
            if d == configured:
                print(f"使用配置中的设备名：{configured}", flush=True)
                return configured

        # 自动选择 C922 / Logitech
        keywords = ["c922", "logitech", "pro stream", "webcam"]
        for d in devices:
            low = d.lower()
            if any(k in low for k in keywords):
                print(f"自动选择设备：{d}", flush=True)
                return d

        if len(devices) == 1:
            print(f"只有一个视频设备，使用：{devices[0]}", flush=True)
            return devices[0]

        # 最后兜底
        print(f"未匹配到设备列表，尝试使用配置设备名：{configured}", flush=True)
        return configured

    def start(self):
        self.ffmpeg = self._find_ffmpeg()
        if not self.ffmpeg:
            raise CameraOpenError(
                "未找到可用的新版 FFmpeg。\n\n"
                "请确认已经安装 Gyan.FFmpeg，或把 ffmpeg.exe 放到：\n" +
                str(PROJECT_ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe")
            )

        self.device_name = self._choose_device_name()

        cmd = [
            self.ffmpeg,
            "-loglevel", "warning",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-f", "dshow",
            "-rtbufsize", "32M",
            "-vcodec", "mjpeg",
            "-framerate", "60",
            "-video_size", "1280x720",
            "-i", f"video={self.device_name}",
            "-an",
            "-c:v", "copy",
            "-f", "mjpeg",
            "pipe:1",
        ]

        print("启动 FFmpeg DirectShow MJPEG 机位校准捕获：", flush=True)
        print(" ".join([f'"{x}"' if " " in str(x) else str(x) for x in cmd]), flush=True)

        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                bufsize=0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
        except Exception as e:
            raise CameraOpenError(f"无法启动 FFmpeg 摄像头捕获：{e}")

        self.running = True
        self.thread = threading.Thread(target=self._ffmpeg_mjpeg_loop, daemon=True)
        self.thread.start()

        # 等待第一帧
        start = time.time()
        while time.time() - start < CAMERA_OPEN_TIMEOUT:
            frame = self.read_latest()
            if frame is not None:
                return True
            if self.error:
                break
            time.sleep(0.03)

        err_text = self.error or "摄像头已连接，但在限定时间内没有读取到有效画面。"
        self.release()
        raise CameraOpenError(str(err_text))

    def _set_latest(self, frame):
        with self.lock:
            self.latest_frame = frame
            self.latest_time = time.time()

    def _ffmpeg_mjpeg_loop(self):
        last_count = 0
        last_time = time.perf_counter()

        while self.running:
            try:
                chunk = self.proc.stdout.read(65536)
            except Exception as e:
                self.error = e
                self.running = False
                break

            if not chunk:
                self.error = "FFmpeg 视频流中断。"
                self.running = False
                break

            self.buffer.extend(chunk)
            latest_jpg = None
            parsed_count = 0

            while True:
                start = self.buffer.find(self.SOI)
                if start < 0:
                    if len(self.buffer) > 2_000_000:
                        del self.buffer[:-2]
                    break

                if start > 0:
                    del self.buffer[:start]

                end = self.buffer.find(self.EOI, 2)
                if end < 0:
                    if len(self.buffer) > 8_000_000:
                        del self.buffer[:-2]
                    break

                latest_jpg = bytes(self.buffer[:end + 2])
                del self.buffer[:end + 2]
                parsed_count += 1

            if latest_jpg is not None:
                arr = np.frombuffer(latest_jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    self._set_latest(frame)

                now = time.perf_counter()
                self.total_frames += parsed_count
                if now - last_time >= 1.0:
                    self.input_fps = (self.total_frames - last_count) / max(0.001, now - last_time)
                    last_count = self.total_frames
                    last_time = now

    def read_latest(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def release(self):
        self.running = False

        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
        except Exception:
            pass

        self.proc = None



# ============================================================
# 6. 标定配置
# ============================================================
def load_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"读取 JSON 失败：{path}\n{e}", flush=True)
        return None


def backup_old_config_single():
    if MAT_CONFIG_PATH.exists():
        try:
            if MAT_CONFIG_BACKUP_PATH.exists():
                MAT_CONFIG_BACKUP_PATH.unlink()
            os.replace(str(MAT_CONFIG_PATH), str(MAT_CONFIG_BACKUP_PATH))
            print(f"已备份旧标定文件：{MAT_CONFIG_BACKUP_PATH}", flush=True)
        except Exception as e:
            print(f"备份旧 mat_config.json 失败：{e}", flush=True)
            return False
    return True


def save_config(cfg):
    if not backup_old_config_single():
        return False

    MAT_CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存新的 mat_config.json：{MAT_CONFIG_PATH}", flush=True)
    return True


def p_xy(p):
    return int(round(float(p["x"]))), int(round(float(p["y"])))


def draw_config_overlay(img, cfg):
    out = img.copy()

    poly = cfg.get("mat_polygon", [])
    if len(poly) >= 3:
        pts = np.array([p_xy(p) for p in poly], dtype=np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 0), thickness=4)
        for i, pt in enumerate(pts):
            cv2.circle(out, tuple(pt), 7, (0, 0, 255), -1)
            cv2.putText(out, f"M{i+1}", (pt[0] + 8, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2, cv2.LINE_AA)

    zero = cfg.get("zero_line", {})
    if "left" in zero and "right" in zero:
        p1 = p_xy(zero["left"])
        p2 = p_xy(zero["right"])
        cv2.line(out, p1, p2, (255, 0, 0), 5)
        mid = (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2))
        cv2.putText(out, "0cm", (mid[0] + 8, mid[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255, 0, 0), 3, cv2.LINE_AA)

    known = cfg.get("known_line", {})
    if "left" in known and "right" in known:
        p1 = p_xy(known["left"])
        p2 = p_xy(known["right"])
        cm = float(known.get("distance_cm", KNOWN_DISTANCE_CM))
        cv2.line(out, p1, p2, (0, 255, 255), 5)
        mid = (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2))
        cv2.putText(out, f"{cm:.0f}cm", (mid[0] + 8, mid[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 255, 255), 3, cv2.LINE_AA)

    return out


def make_config_from_points(points):
    return {
        "schema_version": "1.0",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "created_by": "camera_setup_tool.py manual calibration v13_c922_ffmpeg_mjpeg",
        "source_image": str(MANUAL_CAPTURE_PATH),
        "known_distance_cm": float(KNOWN_DISTANCE_CM),
        "mat_polygon": [
            {"name": "M1_top_left", "x": points[0][0], "y": points[0][1]},
            {"name": "M2_top_right", "x": points[1][0], "y": points[1][1]},
            {"name": "M3_bottom_right", "x": points[2][0], "y": points[2][1]},
            {"name": "M4_bottom_left", "x": points[3][0], "y": points[3][1]},
        ],
        "zero_line": {
            "name": "0cm_takeoff_line",
            "distance_cm": 0.0,
            "left": {"x": points[4][0], "y": points[4][1]},
            "right": {"x": points[5][0], "y": points[5][1]},
        },
        "known_line": {
            "name": "known_end_line",
            "distance_cm": float(KNOWN_DISTANCE_CM),
            "left": {"x": points[6][0], "y": points[6][1]},
            "right": {"x": points[7][0], "y": points[7][1]},
        }
    }


# ============================================================
# 7. 图像转换
# ============================================================
def bgr_to_tk(frame_bgr, max_w=1366, max_h=768):
    if Image is None or ImageTk is None:
        raise RuntimeError("缺少 Pillow。请安装 pillow：pip install pillow")

    h, w = frame_bgr.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    if (new_w, new_h) != (w, h):
        pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)

    return ImageTk.PhotoImage(pil), scale, new_w, new_h


# ============================================================
# 8. 机位校准窗口
# ============================================================
class AlignmentWindow:
    def __init__(self, camera_source, cfg):
        self.camera_source = camera_source
        self.cfg = cfg
        self.camera = None
        self.last_frame = None
        self.last_overlay = None
        self.photo = None
        self.result = None

        self.root = tk.Tk()
        setup_tk_root(self.root, "机位校准模式", "1650x980")
        self.build_ui()
        self.bind_keys()

    def build_ui(self):
        header = tk.Frame(self.root, bg=UI_DARK, height=158)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        left = tk.Frame(header, bg=UI_DARK)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=24)

        tk.Label(left, text="机位校准模式", font=(UI_FONT, 36, "bold"),
                 fg="white", bg=UI_DARK).pack(anchor="w", pady=(26, 8))

        tk.Label(left, text="请调整 C922 摄像头，让真实垫子与绿色模板框重合",
                 font=(UI_FONT, 23), fg="#E5E7EB", bg=UI_DARK).pack(anchor="w")

        right = tk.Frame(header, bg=UI_DARK)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=20)

        make_button(right, "确认 S", self.confirm, primary=True, width=10).pack(side=tk.LEFT, padx=8, pady=30)
        make_button(right, "手动标定 M", self.to_manual, primary=False, width=12).pack(side=tk.LEFT, padx=8, pady=30)
        make_button(right, "退出 Q", self.quit, primary=False, width=10).pack(side=tk.LEFT, padx=8, pady=30)

        legend = tk.Frame(self.root, bg="white", height=58)
        legend.pack(side=tk.TOP, fill=tk.X)
        legend.pack_propagate(False)

        tk.Label(legend, text="绿色框：垫子区域", font=(UI_FONT, 19, "bold"),
                 fg="#16A34A", bg="white").pack(side=tk.LEFT, padx=(24, 30), pady=12)
        tk.Label(legend, text="蓝色线：0cm 起跳线", font=(UI_FONT, 19, "bold"),
                 fg="#2563EB", bg="white").pack(side=tk.LEFT, padx=30, pady=12)
        tk.Label(legend, text="黄色线：270cm 终点线", font=(UI_FONT, 19, "bold"),
                 fg="#D97706", bg="white").pack(side=tk.LEFT, padx=30, pady=12)
        tk.Label(legend, text="当前模式不会修改 mat_config.json", font=(UI_FONT, 18),
                 fg="#6B7280", bg="white").pack(side=tk.RIGHT, padx=24, pady=12)

        body = tk.Frame(self.root, bg=UI_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.video_label = tk.Label(body, bg=UI_DARK)
        self.video_label.pack(expand=True)

        footer = tk.Frame(self.root, bg=UI_BG, height=44)
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        footer.pack_propagate(False)

        self.status_label = tk.Label(
            footer,
            text="正在打开摄像头...",
            font=(UI_FONT, 16),
            fg="#374151", bg=UI_BG
        )
        self.status_label.pack(side=tk.LEFT, padx=18)

    def bind_keys(self):
        self.root.bind("<KeyPress-s>", lambda e: self.confirm())
        self.root.bind("<KeyPress-S>", lambda e: self.confirm())
        self.root.bind("<KeyPress-m>", lambda e: self.to_manual())
        self.root.bind("<KeyPress-M>", lambda e: self.to_manual())
        self.root.bind("<KeyPress-q>", lambda e: self.quit())
        self.root.bind("<KeyPress-Q>", lambda e: self.quit())
        self.root.bind("<Escape>", lambda e: self.quit())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    def start(self):
        try:
            self.camera = LowLatencyCamera(self.camera_source)
            self.camera.start()
        except Exception as e:
            messagebox.showerror("C922 摄像头连接失败", str(e))
            self.result = "quit"
            self.root.destroy()
            return self.result

        self.status_label.configure(text="摄像头已打开。当前为 C922 / FFmpeg 低延迟预览模式，可按 S / M / Q。")
        self.update_frame()
        self.root.mainloop()
        self.release()
        return self.result

    def update_frame(self):
        if self.camera is None:
            return

        frame = self.camera.read_latest()
        if frame is not None:
            self.last_frame = frame.copy()
            overlay = draw_config_overlay(frame, self.cfg)
            self.last_overlay = overlay.copy()

            try:
                photo, _, _, _ = bgr_to_tk(overlay, max_w=1600, max_h=800)
                self.photo = photo
                self.video_label.configure(image=self.photo)
            except Exception as e:
                self.status_label.configure(text=f"画面显示失败：{e}")

        self.root.after(16, self.update_frame)

    def confirm(self):
        if self.last_overlay is not None:
            ok = cv2.imwrite(str(ALIGNMENT_CHECK_PATH), self.last_overlay)
            if ok:
                self.status_label.configure(text=f"已保存机位检查图：{ALIGNMENT_CHECK_PATH}")
                print(f"已保存机位检查图：{ALIGNMENT_CHECK_PATH}", flush=True)
            else:
                self.status_label.configure(text="保存机位检查图失败。")

        self.result = "saved"
        self.root.after(300, self.root.destroy)

    def to_manual(self):
        self.result = "manual"
        self.root.destroy()

    def quit(self):
        self.result = "quit"
        self.root.destroy()

    def release(self):
        try:
            if self.camera is not None:
                self.camera.release()
        except Exception:
            pass
        self.camera = None


# ============================================================
# 9. 手动标定取图窗口
# ============================================================
class ManualCaptureWindow:
    def __init__(self, camera_source):
        self.camera_source = camera_source
        self.camera = None
        self.last_frame = None
        self.photo = None
        self.result_frame = None

        self.root = tk.Tk()
        setup_tk_root(self.root, "手动标定取图", "1650x980")
        self.build_ui()
        self.bind_keys()

    def build_ui(self):
        header = tk.Frame(self.root, bg=UI_DARK, height=150)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        left = tk.Frame(header, bg=UI_DARK)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=24)

        tk.Label(left, text="手动标定取图", font=(UI_FONT, 36, "bold"),
                 fg="white", bg=UI_DARK).pack(anchor="w", pady=(26, 8))

        tk.Label(left, text="请让垫子完整出现在画面中，按 S 截取当前画面",
                 font=(UI_FONT, 23), fg="#E5E7EB", bg=UI_DARK).pack(anchor="w")

        right = tk.Frame(header, bg=UI_DARK)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=20)

        make_button(right, "截取 S", self.capture, primary=True, width=10).pack(side=tk.LEFT, padx=8, pady=30)
        make_button(right, "退出 Q", self.quit, primary=False, width=10).pack(side=tk.LEFT, padx=8, pady=30)

        body = tk.Frame(self.root, bg=UI_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.video_label = tk.Label(body, bg=UI_DARK)
        self.video_label.pack(expand=True)

        self.status_label = tk.Label(
            self.root,
            text="正在打开摄像头...",
            font=(UI_FONT, 16),
            fg="#374151", bg=UI_BG
        )
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, padx=18, pady=12)

    def bind_keys(self):
        self.root.bind("<KeyPress-s>", lambda e: self.capture())
        self.root.bind("<KeyPress-S>", lambda e: self.capture())
        self.root.bind("<KeyPress-q>", lambda e: self.quit())
        self.root.bind("<KeyPress-Q>", lambda e: self.quit())
        self.root.bind("<Escape>", lambda e: self.quit())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    def start(self):
        try:
            self.camera = LowLatencyCamera(self.camera_source)
            self.camera.start()
        except Exception as e:
            messagebox.showerror("C922 摄像头连接失败", str(e))
            self.root.destroy()
            return None

        self.status_label.configure(text="摄像头已打开。当前为 C922 / FFmpeg 低延迟预览模式，点击“截取 S”或按 S。")
        self.update_frame()
        self.root.mainloop()
        self.release()
        return self.result_frame

    def update_frame(self):
        if self.camera is None:
            return

        frame = self.camera.read_latest()
        if frame is not None:
            self.last_frame = frame.copy()
            try:
                photo, _, _, _ = bgr_to_tk(frame, max_w=1600, max_h=800)
                self.photo = photo
                self.video_label.configure(image=self.photo)
            except Exception as e:
                self.status_label.configure(text=f"画面显示失败：{e}")

        self.root.after(16, self.update_frame)

    def capture(self):
        frame = None
        if self.camera is not None:
            frame = self.camera.read_latest()

        if frame is None and self.last_frame is not None:
            frame = self.last_frame.copy()

        if frame is None:
            self.status_label.configure(text="当前没有可用画面，请稍等。")
            return

        self.result_frame = frame.copy()
        cv2.imwrite(str(MANUAL_CAPTURE_PATH), self.result_frame)
        print(f"已保存手动标定帧：{MANUAL_CAPTURE_PATH}", flush=True)
        self.root.destroy()

    def quit(self):
        self.result_frame = None
        self.root.destroy()

    def release(self):
        try:
            if self.camera is not None:
                self.camera.release()
        except Exception:
            pass
        self.camera = None


# ============================================================
# 10. 手动 8 点标定窗口
# ============================================================
class ManualCalibrationWindow:
    def __init__(self, frame_bgr):
        self.frame_bgr = frame_bgr
        self.points = []
        self.photo = None
        self.scale = 1.0
        self.img_w = 0
        self.img_h = 0
        self.img_origin = (0, 0)
        self.result = False

        self.root = tk.Tk()
        setup_tk_root(self.root, "手动 8 点标定", "1650x980")
        self.build_ui()
        self.bind_keys()

    def build_ui(self):
        header = tk.Frame(self.root, bg=UI_DARK, height=170)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        header.grid_columnconfigure(0, weight=0, minsize=560)
        header.grid_columnconfigure(1, weight=1)
        header.grid_columnconfigure(2, weight=0, minsize=520)
        header.grid_rowconfigure(0, weight=1)

        left = tk.Frame(header, bg=UI_DARK)
        left.grid(row=0, column=0, sticky="nsew", padx=(24, 10))

        tk.Label(left, text="手动标定模式", font=(UI_FONT, 34, "bold"),
                 fg="white", bg=UI_DARK).pack(anchor="w", pady=(24, 6))

        self.next_label = tk.Label(
            left,
            text="下一步：" + POINT_NAMES_CN[0],
            font=(UI_FONT, 24, "bold"),
            fg=UI_WARN, bg=UI_DARK
        )
        self.next_label.pack(anchor="w", pady=(4, 0))

        center = tk.Frame(header, bg=UI_DARK)
        center.grid(row=0, column=1, sticky="nsew", padx=10)

        tk.Label(center, text="快捷键说明", font=(UI_FONT, 18, "bold"),
                 fg="#CBD5E1", bg=UI_DARK).pack(anchor="center", pady=(32, 4))

        tk.Label(
            center,
            text="鼠标左键标点   U=撤销   R=重来   S=保存   Q=退出",
            font=(UI_FONT, 20, "bold"),
            fg="#E5E7EB", bg=UI_DARK
        ).pack(anchor="center", pady=(2, 0))

        right = tk.Frame(header, bg=UI_DARK)
        right.grid(row=0, column=2, sticky="nsew", padx=(10, 20))

        make_button(right, "保存 S", self.save, primary=True, width=8).pack(side=tk.LEFT, padx=6, pady=42)
        make_button(right, "撤销 U", self.undo, primary=False, width=8).pack(side=tk.LEFT, padx=6, pady=42)
        make_button(right, "重来 R", self.reset, primary=False, width=8).pack(side=tk.LEFT, padx=6, pady=42)
        make_button(right, "退出 Q", self.quit, primary=False, width=8).pack(side=tk.LEFT, padx=6, pady=42)

        self.canvas = tk.Canvas(self.root, bg=UI_DARK, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        self.canvas.bind("<Button-1>", self.on_click)

        self.status_label = tk.Label(
            self.root,
            text="请按提示依次点击 8 个点。保存、撤销、重来、退出均可点击按钮或使用快捷键。",
            font=(UI_FONT, 16),
            fg="#374151", bg=UI_BG
        )
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, padx=18, pady=12)

        self.root.after(100, self.render)

    def bind_keys(self):
        self.root.bind("<KeyPress-u>", lambda e: self.undo())
        self.root.bind("<KeyPress-U>", lambda e: self.undo())
        self.root.bind("<KeyPress-r>", lambda e: self.reset())
        self.root.bind("<KeyPress-R>", lambda e: self.reset())
        self.root.bind("<KeyPress-s>", lambda e: self.save())
        self.root.bind("<KeyPress-S>", lambda e: self.save())
        self.root.bind("<KeyPress-q>", lambda e: self.quit())
        self.root.bind("<KeyPress-Q>", lambda e: self.quit())
        self.root.bind("<Escape>", lambda e: self.quit())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    def start(self):
        self.root.mainloop()
        return self.result

    def render(self):
        self.canvas.delete("all")

        max_w = max(600, self.canvas.winfo_width() - 20)
        max_h = max(400, self.canvas.winfo_height() - 20)

        photo, scale, img_w, img_h = bgr_to_tk(self.frame_bgr, max_w=max_w, max_h=max_h)
        self.photo = photo
        self.scale = scale
        self.img_w = img_w
        self.img_h = img_h

        x0 = (self.canvas.winfo_width() - img_w) // 2
        y0 = (self.canvas.winfo_height() - img_h) // 2
        self.img_origin = (x0, y0)

        self.canvas.create_image(x0, y0, image=self.photo, anchor="nw")

        display_pts = []
        for p in self.points:
            dx = x0 + p[0] * scale
            dy = y0 + p[1] * scale
            display_pts.append((dx, dy))

        if len(display_pts) >= 2:
            for i in range(min(len(display_pts), 4) - 1):
                self.canvas.create_line(*display_pts[i], *display_pts[i + 1], fill="#00FF00", width=4)
        if len(display_pts) >= 4:
            self.canvas.create_line(*display_pts[3], *display_pts[0], fill="#00FF00", width=4)

        if len(display_pts) >= 6:
            self.canvas.create_line(*display_pts[4], *display_pts[5], fill="#2563EB", width=5)
            mx = (display_pts[4][0] + display_pts[5][0]) / 2
            my = (display_pts[4][1] + display_pts[5][1]) / 2
            self.canvas.create_text(mx + 25, my - 20, text="0cm", fill="#2563EB", font=(UI_FONT, 28, "bold"))

        if len(display_pts) >= 8:
            self.canvas.create_line(*display_pts[6], *display_pts[7], fill="#FACC15", width=5)
            mx = (display_pts[6][0] + display_pts[7][0]) / 2
            my = (display_pts[6][1] + display_pts[7][1]) / 2
            self.canvas.create_text(mx + 40, my - 20, text=f"{KNOWN_DISTANCE_CM:.0f}cm", fill="#FACC15", font=(UI_FONT, 28, "bold"))

        for i, (dx, dy) in enumerate(display_pts):
            self.canvas.create_oval(dx - 7, dy - 7, dx + 7, dy + 7, fill="#EF4444", outline="")
            self.canvas.create_text(dx + 18, dy - 16, text=str(i + 1), fill="#EF4444", font=(UI_FONT, 28, "bold"))

        self.update_next_text()

    def update_next_text(self):
        if len(self.points) < 8:
            self.next_label.configure(text="下一步：" + POINT_NAMES_CN[len(self.points)])
        else:
            self.next_label.configure(text="已完成 8 个点，请点击“保存 S”")

    def on_click(self, event):
        if len(self.points) >= 8:
            return

        x0, y0 = self.img_origin
        if event.x < x0 or event.y < y0 or event.x > x0 + self.img_w or event.y > y0 + self.img_h:
            return

        img_x = (event.x - x0) / max(self.scale, 1e-6)
        img_y = (event.y - y0) / max(self.scale, 1e-6)

        self.points.append([float(img_x), float(img_y)])
        self.status_label.configure(text=f"已标记 {len(self.points)}/8：{POINT_NAMES_CN[len(self.points)-1]}")
        self.render()

    def undo(self):
        if self.points:
            self.points.pop()
            self.status_label.configure(text="已撤销上一个点。")
            self.render()

    def reset(self):
        self.points.clear()
        self.status_label.configure(text="已清空所有点，请重新标定。")
        self.render()

    def save(self):
        if len(self.points) < 8:
            messagebox.showwarning("无法保存", "还没有点满 8 个点，不能保存。")
            return

        cfg = make_config_from_points(self.points)
        ok = save_config(cfg)

        if ok:
            overlay = draw_config_overlay(self.frame_bgr, cfg)
            cv2.imwrite(str(MANUAL_CHECK_PATH), overlay)
            messagebox.showinfo("保存成功", f"新的 mat_config.json 已保存。\n\n检查图：\n{MANUAL_CHECK_PATH}")
            self.result = True
            self.root.destroy()
        else:
            messagebox.showerror("保存失败", "保存 mat_config.json 失败。")

    def quit(self):
        self.result = False
        self.root.destroy()


# ============================================================
# 11. 模式入口
# ============================================================
def alignment_mode(camera_source):
    cfg = load_json(MAT_CONFIG_PATH)
    if cfg is None:
        messagebox.showerror(
            "缺少标定文件",
            f"未找到有效的 mat_config.json：\n{MAT_CONFIG_PATH}\n\n请先进入手动标定模式。"
        )
        return False

    win = AlignmentWindow(camera_source, cfg)
    result = win.start()

    if result == "manual":
        return manual_mode(camera_source)

    return result == "saved"


def manual_mode(camera_source):
    cap_win = ManualCaptureWindow(camera_source)
    frame = cap_win.start()

    if frame is None:
        print("未截取画面，退出手动标定。", flush=True)
        return False

    cal_win = ManualCalibrationWindow(frame)
    return cal_win.start()


def print_menu():
    print()
    print("=" * 70)
    print("立定跳远系统：机位校准 + 手动标定")
    print("=" * 70)
    print("1. 机位校准模式")
    print("   使用已有 mat_config.json 叠加模板，引导你调整摄像头。")
    print("   此模式不会修改 mat_config.json。")
    print()
    print("2. 手动标定模式")
    print("   当换场地、换机位，模板怎么都对不上时，用 8 点手动标定。")
    print("   此模式按 S 保存后会生成新的 mat_config.json。")
    print()
    print("Q. 退出")
    print("=" * 70)


def get_choice_from_args_or_stdin():
    if len(sys.argv) >= 2:
        arg = str(sys.argv[1]).strip().lower()
        if arg in ("1", "2", "q"):
            return arg

    try:
        print_menu()
        return input("请选择模式：").strip().lower()
    except EOFError:
        # 主控面板通常会写入 stdin；如果没有写入，安全退出而不是报红色异常。
        return "q"


def main():
    ensure_dirs()

    if Image is None or ImageTk is None:
        messagebox.showerror("缺少依赖", "当前环境缺少 Pillow。\n\n请先安装：pip install pillow")
        return

    camera_source = load_camera_source()

    while True:
        choice = get_choice_from_args_or_stdin()

        if choice == "1":
            alignment_mode(camera_source)
            return

        if choice == "2":
            manual_mode(camera_source)
            return

        if choice == "q":
            print("已退出。", flush=True)
            return

        print("输入无效，请输入 1、2 或 Q。", flush=True)


if __name__ == "__main__":
    main()
