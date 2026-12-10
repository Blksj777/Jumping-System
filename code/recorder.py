# -*- coding: utf-8 -*-
"""
立定跳远录制器 V43 - 小按钮 + 快捷键说明版

目标：
- 保留 V37/V38 的 FFmpeg DirectShow MJPEG 低延迟采集路线
- 恢复之前那种 Tkinter 中文操作窗口
- 支持鼠标按钮 + 键盘快捷键
- 显示 INPUT 摄像头输入帧率 和 UI 预览/写入帧率
- 录制视频自动送入 incoming_videos，由 analyzer_service 自动分析

快捷键：
S：开始录制
E / 空格：停止录制
Q / ESC：退出

重要：
- C922 请保持“自动对焦关闭”，否则可能又回到 30fps 或对焦不稳。
- 如果 Tkinter 窗口预览达不到 60fps，但 INPUT 接近 60，说明摄像头没问题，是 UI 显示跟不上。
"""

import os
import re
import sys
import time
import json
import shutil
import subprocess
import threading
import queue
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

try:
    import tkinter as tk
    from tkinter import messagebox
except Exception as e:
    print("无法导入 tkinter：", e)
    raise

try:
    from PIL import Image, ImageTk
except Exception as e:
    print("无法导入 Pillow，请先安装：pip install pillow")
    raise


# ============================================================
# 路径
# ============================================================
def get_project_root() -> Path:
    env_root = os.environ.get("JUMPING_SYSTEM_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    this_file = Path(__file__).resolve()
    if this_file.parent.name.lower() == "code":
        return this_file.parent.parent
    return this_file.parent


PROJECT_ROOT = get_project_root()
INCOMING_DIR = PROJECT_ROOT / "incoming_videos"
RECORDING_TEMP_DIR = PROJECT_ROOT / "recording_temp"
CONFIG_DIR = PROJECT_ROOT / "config"
SHUTDOWN_FLAG = PROJECT_ROOT / "shutdown.flag"

INCOMING_DIR.mkdir(parents=True, exist_ok=True)
RECORDING_TEMP_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

CAMERA_CONFIG = CONFIG_DIR / "camera_config.json"

WIDTH = 1280
HEIGHT = 720
FPS_REQUEST = 60

DEVICE_KEYWORDS = ["c922", "logitech", "pro stream", "webcam"]


# ============================================================
# FFmpeg 查找
# ============================================================
def run_cmd(cmd, timeout=8):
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
        return p.returncode, (p.stdout or ""), (p.stderr or "")
    except Exception as e:
        return -1, "", str(e)


def ffmpeg_version_text(path):
    _, out, err = run_cmd([str(path), "-version"], timeout=5)
    return out + "\n" + err


def is_modern_ffmpeg(path):
    low = str(path).lower().replace("\\", "/")
    if "anaconda" in low or "miniconda" in low or "/conda" in low:
        return False

    ver = ffmpeg_version_text(path).lower()
    if "ffmpeg version" not in ver:
        return False
    if "n-55702" in ver or "copyright (c) 2000-2013" in ver:
        return False
    return True


def find_ffmpeg():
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

    for d in os.environ.get("PATH", "").split(os.pathsep):
        add(Path(d) / "ffmpeg.exe")

    print("FFmpeg 候选列表：", flush=True)
    for c in candidates:
        ok = is_modern_ffmpeg(c)
        print(f"  {'可用' if ok else '跳过'}: {c}", flush=True)
        if ok:
            return c
    return ""


FFMPEG_EXE = find_ffmpeg()


# ============================================================
# DirectShow 设备
# ============================================================
def list_dshow_video_devices():
    if not FFMPEG_EXE:
        return [], "未找到 ffmpeg.exe"

    cmd = [FFMPEG_EXE, "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    _, out, err = run_cmd(cmd, timeout=10)
    text = out + "\n" + err

    devices = []
    in_video = False

    for line in text.splitlines():
        s = line.strip()

        if "DirectShow video devices" in s:
            in_video = True
            continue
        if "DirectShow audio devices" in s:
            in_video = False
            continue

        m = re.search(r'"([^"]+)"', s)
        if not m:
            continue

        name = m.group(1).strip()
        low = name.lower()

        if low.startswith("@device_"):
            continue

        if "(video)" in s.lower() or in_video:
            if name not in devices:
                devices.append(name)

    return devices, text


def load_config_device_name():
    try:
        if CAMERA_CONFIG.exists():
            data = json.loads(CAMERA_CONFIG.read_text(encoding="utf-8"))
            name = str(data.get("dshow_device_name", "")).strip()
            if name:
                return name
    except Exception:
        pass
    return ""


def save_config_device_name(name):
    data = {}
    try:
        if CAMERA_CONFIG.exists():
            data = json.loads(CAMERA_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        data = {}

    data["dshow_device_name"] = name
    data.setdefault("camera_source", "1")
    data.setdefault("source", "1")
    CAMERA_CONFIG.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def choose_device_name():
    cfg_name = load_config_device_name()
    devices, raw = list_dshow_video_devices()

    print("DirectShow 视频设备列表：", flush=True)
    if devices:
        for i, d in enumerate(devices, 1):
            print(f"  {i}. {d}", flush=True)
    else:
        print("  未识别到视频设备。", flush=True)
        print(raw, flush=True)

    if cfg_name:
        for d in devices:
            if d == cfg_name:
                print(f"使用配置中的设备名：{cfg_name}", flush=True)
                return cfg_name

    for d in devices:
        low = d.lower()
        if any(k in low for k in DEVICE_KEYWORDS):
            print(f"自动选择设备：{d}", flush=True)
            try:
                save_config_device_name(d)
            except Exception:
                pass
            return d

    if len(devices) == 1:
        try:
            save_config_device_name(devices[0])
        except Exception:
            pass
        return devices[0]

    return ""


# ============================================================
# FFmpeg MJPEG 捕获
# ============================================================
def start_ffmpeg_capture(device_name):
    cmd = [
        FFMPEG_EXE,
        "-loglevel", "warning",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-f", "dshow",
        "-rtbufsize", "32M",

        "-vcodec", "mjpeg",
        "-framerate", str(FPS_REQUEST),
        "-video_size", f"{WIDTH}x{HEIGHT}",
        "-i", f"video={device_name}",

        "-an",
        "-c:v", "copy",
        "-f", "mjpeg",
        "pipe:1",
    ]

    print("启动 FFmpeg DirectShow MJPEG 捕获：", flush=True)
    print(" ".join([f'"{x}"' if " " in str(x) else str(x) for x in cmd]), flush=True)

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        bufsize=0,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )


def stderr_reader(proc, q):
    try:
        for raw in iter(proc.stderr.readline, b""):
            try:
                line = raw.decode("utf-8", errors="ignore").strip()
            except Exception:
                line = str(raw)
            if line:
                q.put(line)
    except Exception:
        pass


class MJPEGLatestReader:
    SOI = b"\xff\xd8"
    EOI = b"\xff\xd9"

    def __init__(self, proc):
        self.proc = proc
        self.running = True
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.seq = 0
        self.total_frames = 0
        self.input_fps = 0.0
        self.last_error = ""

        # V43：录制和界面显示分开。
        # UI 只显示最新帧；录制队列尽量接收每一帧 MJPEG。
        self.record_queue = None
        self.record_lock = threading.Lock()
        self.record_drop_count = 0

        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.running = False

    def set_record_queue(self, q):
        with self.record_lock:
            self.record_queue = q
            self.record_drop_count = 0

    def clear_record_queue(self):
        with self.record_lock:
            self.record_queue = None

    def _push_record_jpeg(self, jpg):
        with self.record_lock:
            q = self.record_queue

        if q is None:
            return

        try:
            q.put_nowait(jpg)
        except queue.Full:
            self.record_drop_count += 1

    def _loop(self):
        buf = bytearray()
        last_count = 0
        last_time = time.perf_counter()

        while self.running:
            try:
                chunk = self.proc.stdout.read(65536)
            except Exception as e:
                self.last_error = str(e)
                self.running = False
                break

            if not chunk:
                self.last_error = "FFmpeg stdout ended"
                self.running = False
                break

            buf.extend(chunk)
            latest = None
            parsed_count = 0

            while True:
                start = buf.find(self.SOI)
                if start < 0:
                    if len(buf) > 2_000_000:
                        del buf[:-2]
                    break

                if start > 0:
                    del buf[:start]

                end = buf.find(self.EOI, 2)
                if end < 0:
                    if len(buf) > 8_000_000:
                        del buf[:-2]
                    break

                jpg = bytes(buf[:end + 2])
                del buf[:end + 2]
                latest = jpg
                parsed_count += 1

                # V43：录制时把每一帧送入后台录制队列，不受 Tkinter 预览帧率限制。
                self._push_record_jpeg(jpg)

            if latest is not None and parsed_count > 0:
                now = time.perf_counter()
                with self.lock:
                    self.latest_jpeg = latest
                    self.seq += 1
                    self.total_frames += parsed_count

                if now - last_time >= 1.0:
                    with self.lock:
                        cur = self.total_frames
                    self.input_fps = (cur - last_count) / max(0.001, now - last_time)
                    last_count = cur
                    last_time = now

    def get_latest_jpeg(self, last_seq=-1):
        with self.lock:
            if self.latest_jpeg is None or self.seq == last_seq:
                return None, self.seq, self.input_fps
            return self.latest_jpeg, self.seq, self.input_fps


# ============================================================
# 视频保存
# ============================================================
def unique_path(folder: Path, filename: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / filename
    if not p.exists():
        return p

    stem, suffix = p.stem, p.suffix
    i = 1
    while True:
        c = folder / f"{stem}_{i}{suffix}"
        if not c.exists():
            return c
        i += 1


def make_video_writer(w, h, fps):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"jump_{timestamp}"

    temp_path = unique_path(RECORDING_TEMP_DIR, f"{stem}_recording.mp4")
    final_path = unique_path(INCOMING_DIR, f"{stem}.mp4")

    writer = cv2.VideoWriter(
        str(temp_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(w), int(h)),
    )

    if not writer.isOpened():
        temp_path = unique_path(RECORDING_TEMP_DIR, f"{stem}_recording.avi")
        final_path = unique_path(INCOMING_DIR, f"{stem}.avi")
        writer = cv2.VideoWriter(
            str(temp_path),
            cv2.VideoWriter_fourcc(*"XVID"),
            float(fps),
            (int(w), int(h)),
        )

    return writer, temp_path, final_path


def move_finished_recording(temp_path, final_path):
    if temp_path is None:
        return None

    temp_path = Path(temp_path)
    final_path = Path(final_path)

    if not temp_path.exists():
        return final_path

    final_path = unique_path(final_path.parent, final_path.name)

    try:
        shutil.move(str(temp_path), str(final_path))
    except Exception:
        shutil.copy2(str(temp_path), str(final_path))
        try:
            temp_path.unlink()
        except Exception:
            pass

    return final_path


def format_time(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


# ============================================================
# Tkinter 应用
# ============================================================
class RecorderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("立定跳远录制器")
        self.root.configure(bg="#111827")

        try:
            self.root.state("zoomed")
        except Exception:
            pass

        self.proc = None
        self.err_q = queue.Queue()
        self.reader = None
        self.device_name = ""

        self.last_seq = -1
        self.last_image_ref = None

        self.recording = False
        self.writer = None
        self._set_recording_buttons(False)

        self.temp_path = None
        self.final_path = None
        self.start_time = None
        self.saved_count = 0
        self.write_fps = 30.0

        # V43：后台录制线程。UI 可以低帧率显示，但后台尽量按 INPUT 60fps 保存。
        self.record_queue = None
        self.record_stop_event = None
        self.record_thread = None
        self.record_lock = threading.Lock()
        self.record_dropped = 0

        self.preview_count = 0
        self.preview_fps = 0.0
        self.preview_last_time = time.perf_counter()

        self.current_frame_shape = (HEIGHT, WIDTH)

        self.build_ui()
        self.bind_keys()

        self.root.protocol("WM_DELETE_WINDOW", self.exit_app)

        self.start_camera()
        self.root.after(10, self.update_loop)

    def build_ui(self):
        """
        V43：恢复之前的“左侧实时画面 + 右侧操作面板 + 顶部状态栏”窗口布局。
        后端仍然使用 V39 的 FFmpeg MJPEG 60帧低延迟采集。
        """
        self.root.configure(bg="#f2f3f5")

        self.status_var = tk.StringVar(value="准备就绪")
        self.big_status_var = tk.StringVar(value="准备中")
        self.tip_var = tk.StringVar(value="点击开始录制，完成跳远后点击停止录制。")
        self.time_var = tk.StringVar(value="00:00")

        # 顶部黑色标题栏
        header = tk.Frame(self.root, bg="#111827", height=78)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        tk.Label(
            header,
            text="立定跳远录制器",
            font=("Microsoft YaHei", 26, "bold"),
            fg="white",
            bg="#111827",
        ).pack(side=tk.LEFT, padx=28)

        self.status_label = tk.Label(
            header,
            textvariable=self.status_var,
            font=("Microsoft YaHei", 17, "bold"),
            fg="#facc15",
            bg="#111827",
        )
        self.status_label.pack(side=tk.LEFT, padx=22)

        self.time_label = tk.Label(
            header,
            textvariable=self.time_var,
            font=("Microsoft YaHei", 30, "bold"),
            fg="white",
            bg="#111827",
        )
        self.time_label.pack(side=tk.RIGHT, padx=30)

        # 中间主体：左侧画面，右侧操作
        body = tk.Frame(self.root, bg="#f2f3f5")
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=22, pady=18)

        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=0, minsize=380)
        body.grid_rowconfigure(0, weight=1)

        # 左侧视频卡片
        video_card = tk.Frame(
            body,
            bg="white",
            bd=0,
            highlightthickness=1,
            highlightbackground="#d1d5db",
        )
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        video_card.grid_rowconfigure(0, weight=0)
        video_card.grid_rowconfigure(1, weight=1)
        video_card.grid_columnconfigure(0, weight=1)

        video_header = tk.Frame(video_card, bg="white", height=48)
        video_header.grid(row=0, column=0, sticky="ew")
        video_header.grid_propagate(False)

        tk.Label(
            video_header,
            text="实时摄像头画面",
            font=("Microsoft YaHei", 17, "bold"),
            fg="#111827",
            bg="white",
        ).pack(side=tk.LEFT, padx=18)

        self.preview_label = tk.Label(
            video_card,
            text="正在打开摄像头...",
            bg="#111827",
            fg="white",
            font=("Microsoft YaHei", 22, "bold"),
            anchor="center",
        )
        self.preview_label.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))

        # 右侧操作面板
        panel = tk.Frame(
            body,
            bg="white",
            width=380,
            highlightthickness=1,
            highlightbackground="#d1d5db",
        )
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)

        tk.Label(
            panel,
            text="操作面板",
            font=("Microsoft YaHei", 23, "bold"),
            fg="#111827",
            bg="white",
        ).pack(anchor="w", padx=24, pady=(24, 10))

        self.big_status = tk.Label(
            panel,
            textvariable=self.big_status_var,
            font=("Microsoft YaHei", 25, "bold"),
            fg="#dc2626",
            bg="white",
        )
        self.big_status.pack(anchor="w", padx=24, pady=(0, 12))

        self.tip_label = tk.Label(
            panel,
            textvariable=self.tip_var,
            font=("Microsoft YaHei", 14),
            fg="#374151",
            bg="white",
            wraplength=320,
            justify="left",
        )
        self.tip_label.pack(anchor="w", padx=24, pady=(0, 22))

        self.btn_start = tk.Button(
            panel,
            text="开始录制",
            font=("Microsoft YaHei", 18, "bold"),
            bg="#dc2626",
            fg="white",
            activebackground="#b91c1c",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            height=1,
            cursor="hand2",
            command=self.start_recording,
        )
        self.btn_start.pack(fill=tk.X, padx=24, pady=(0, 12))

        self.btn_stop = tk.Button(
            panel,
            text="停止录制",
            font=("Microsoft YaHei", 18, "bold"),
            bg="#f59e0b",
            fg="white",
            activebackground="#d97706",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            height=1,
            cursor="hand2",
            state=tk.DISABLED,
            command=self.stop_recording,
        )
        self.btn_stop.pack(fill=tk.X, padx=24, pady=(0, 12))

        self.btn_exit = tk.Button(
            panel,
            text="退出并关闭",
            font=("Microsoft YaHei", 17, "bold"),
            bg="#374151",
            fg="white",
            activebackground="#111827",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            height=1,
            cursor="hand2",
            command=self.exit_app,
        )
        self.btn_exit.pack(fill=tk.X, padx=24, pady=(0, 18))

        line = tk.Frame(panel, bg="#e5e7eb", height=1)
        line.pack(fill=tk.X, padx=24, pady=12)

        tk.Label(
            panel,
            text="快捷键说明",
            font=("Microsoft YaHei", 16, "bold"),
            fg="#111827",
            bg="white",
        ).pack(anchor="w", padx=24, pady=(8, 8))

        self.help_label = tk.Label(
            panel,
            text=(
                "S：开始录制\n"
                "E / 空格：停止录制\n"
                "Q / ESC：退出并关闭"
            ),
            font=("Microsoft YaHei", 13),
            fg="#4b5563",
            bg="white",
            justify="left",
            wraplength=320,
        )
        self.help_label.pack(anchor="w", padx=24)

        self.last_file_label = tk.Label(
            panel,
            text="最近保存：暂无",
            font=("Microsoft YaHei", 12),
            fg="#6b7280",
            bg="white",
            justify="left",
            wraplength=320,
        )
        self.last_file_label.pack(anchor="w", padx=24, pady=(26, 0))

        # 底部信息栏
        footer = tk.Frame(self.root, bg="#e5e7eb", height=42)
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        footer.pack_propagate(False)

        self.footer_label = tk.Label(
            footer,
            text=f"保存目录：{INCOMING_DIR}   录制临时目录：{RECORDING_TEMP_DIR}",
            font=("Microsoft YaHei", 12),
            fg="#374151",
            bg="#e5e7eb",
        )
        self.footer_label.pack(side=tk.LEFT, padx=22)

    def _set_recording_buttons(self, recording: bool):
        try:
            if recording:
                self.btn_start.configure(state=tk.DISABLED)
                self.btn_stop.configure(state=tk.NORMAL)
            else:
                self.btn_start.configure(state=tk.NORMAL)
                self.btn_stop.configure(state=tk.DISABLED)
        except Exception:
            pass

    def bind_keys(self):
        self.root.bind("<s>", lambda e: self.start_recording())
        self.root.bind("<S>", lambda e: self.start_recording())
        self.root.bind("<e>", lambda e: self.stop_recording())
        self.root.bind("<E>", lambda e: self.stop_recording())
        self.root.bind("<space>", lambda e: self.stop_recording())
        self.root.bind("<q>", lambda e: self.exit_app())
        self.root.bind("<Q>", lambda e: self.exit_app())
        self.root.bind("<Escape>", lambda e: self.exit_app())

    def start_camera(self):
        if not FFMPEG_EXE:
            self.status_var.set("未找到新版 FFmpeg，请检查安装")
            messagebox.showerror("启动失败", "未找到新版 FFmpeg。")
            return

        self.device_name = choose_device_name()
        if not self.device_name:
            self.status_var.set("未找到 C922 摄像头")
            messagebox.showerror("启动失败", "未找到 C922 摄像头。")
            return

        self.proc = start_ffmpeg_capture(self.device_name)
        threading.Thread(target=stderr_reader, args=(self.proc, self.err_q), daemon=True).start()

        self.reader = MJPEGLatestReader(self.proc)
        self.reader.start()

        self.status_var.set("准备就绪")
        self.big_status_var.set("准备就绪")
        self.tip_var.set("点击开始录制，完成跳远后点击停止录制。")

    def decode_jpeg(self, jpg):
        arr = np.frombuffer(jpg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame

    def _record_worker_loop(self):
        """
        V43：后台保存录制帧。
        reader 线程把每一帧 MJPEG 放入 record_queue；
        这里单独解码并写入视频文件，避免受 Tkinter UI 刷新速度限制。
        """
        while True:
            should_stop = self.record_stop_event is not None and self.record_stop_event.is_set()
            queue_empty = True
            try:
                queue_empty = self.record_queue is None or self.record_queue.empty()
            except Exception:
                queue_empty = True

            if should_stop and queue_empty:
                break

            try:
                jpg = self.record_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            except Exception:
                break

            try:
                arr = np.frombuffer(jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                if self.writer is not None:
                    self.writer.write(frame)
                    with self.record_lock:
                        self.saved_count += 1
            except Exception as e:
                print(f"后台写入视频失败：{e}", flush=True)

    def _get_saved_count(self):
        with self.record_lock:
            return int(self.saved_count)

    def start_recording(self):
        if self.recording:
            return

        if self.current_frame_shape is None:
            return

        h, w = self.current_frame_shape

        # V43：录制 fps 主要看 INPUT。UI 即使只有 35fps，也不限制后台录制。
        input_fps = 0.0
        try:
            if self.reader is not None:
                input_fps = float(self.reader.input_fps or 0.0)
        except Exception:
            input_fps = 0.0

        if input_fps >= 50:
            self.write_fps = 60.0
        elif input_fps >= 35:
            self.write_fps = round(input_fps)
        else:
            self.write_fps = 30.0

        self.writer, self.temp_path, self.final_path = make_video_writer(w, h, self.write_fps)
        if self.writer is None or not self.writer.isOpened():
            self.writer = None
            messagebox.showerror("录制失败", "无法创建视频文件，请检查保存目录权限。")
            return

        self.record_queue = queue.Queue(maxsize=1200)
        self.record_stop_event = threading.Event()

        if self.reader is not None:
            self.reader.set_record_queue(self.record_queue)

        with self.record_lock:
            self.saved_count = 0

        self.record_thread = threading.Thread(target=self._record_worker_loop, daemon=True)
        self.record_thread.start()

        self.recording = True
        self.start_time = time.time()
        self.status_var.set("正在录制")
        self.big_status_var.set("录制中")
        self.tip_var.set("请完成一次立定跳远动作，结束后点击停止录制。")
        self._set_recording_buttons(True)

        print(f"▶ 开始录制：{self.temp_path}", flush=True)
        print(f"▶ 后台录制写入fps={self.write_fps:.1f}，当前输入fps={input_fps:.1f}", flush=True)

    def stop_recording(self):
        if not self.recording:
            return

        self.recording = False
        self.big_status_var.set("保存中")
        self.tip_var.set("正在保存视频，请稍候。")
        self.status_var.set("正在保存视频")
        self.root.update_idletasks()

        if self.reader is not None:
            try:
                self.reader.clear_record_queue()
                self.record_dropped = int(getattr(self.reader, "record_drop_count", 0) or 0)
            except Exception:
                self.record_dropped = 0

        if self.record_stop_event is not None:
            try:
                self.record_stop_event.set()
            except Exception:
                pass

        if self.record_thread is not None:
            try:
                self.record_thread.join(timeout=8)
            except Exception:
                pass

        if self.writer is not None:
            try:
                self.writer.release()
            except Exception:
                pass
            self.writer = None

        try:
            out = move_finished_recording(self.temp_path, self.final_path)
            self.status_var.set(f"录制完成：{out.name}")
            self.big_status_var.set("分析中")
            self.tip_var.set("视频已保存，系统会自动分析。可以等待结果窗口弹出。")
            self.last_file_label.configure(text=f"最近保存：{out.name}")
            self._set_recording_buttons(False)
            print(f"✅ 录制完成：{out}", flush=True)
            print(f"   保存帧数：{self._get_saved_count()}，写入fps={self.write_fps:.1f}，丢帧={self.record_dropped}", flush=True)
        except Exception as e:
            self.status_var.set(f"移动视频失败：{e}")
            self.big_status_var.set("保存失败")
            self.tip_var.set("视频保存失败，请查看日志。")
            self._set_recording_buttons(False)
            print(f"⚠️ 移动视频失败：{e}", flush=True)

        self.record_queue = None
        self.record_stop_event = None
        self.record_thread = None
        self.temp_path = None
        self.final_path = None
        self.start_time = None
        with self.record_lock:
            self.saved_count = 0

    def update_loop(self):
        if SHUTDOWN_FLAG.exists():
            self.exit_app()
            return

        if self.reader is not None:
            jpg, seq, input_fps = self.reader.get_latest_jpeg(self.last_seq)

            if jpg is not None:
                self.last_seq = seq
                frame = self.decode_jpeg(jpg)

                if frame is not None:
                    h, w = frame.shape[:2]
                    self.current_frame_shape = (h, w)

                    self.preview_count += 1
                    now = time.perf_counter()
                    if now - self.preview_last_time >= 1.0:
                        self.preview_fps = self.preview_count / max(0.001, now - self.preview_last_time)
                        self.preview_count = 0
                        self.preview_last_time = now

                    self.show_frame(frame)

                    elapsed = time.time() - self.start_time if self.recording and self.start_time else 0
                    state = "录制中" if self.recording else "准备就绪"
                    saved = self._get_saved_count()
                    self.time_var.set(format_time(elapsed))

                    # V43：界面不再显示 INPUT/UI 帧率，只保留普通用户需要的信息。
                    if self.recording:
                        self.status_var.set(f"{state}｜已保存帧数 {saved}")
                    else:
                        self.status_var.set(state)

                    if not self.recording and self.big_status_var.get() not in ("分析中", "保存中"):
                        self.big_status_var.set("准备就绪")

        while not self.err_q.empty():
            line = self.err_q.get()
            if line:
                print("FFmpeg:", line, flush=True)

        # 约 60Hz 刷新；如果电脑显示跟不上，会自动只显示最新帧，不排队。
        self.root.after(15, self.update_loop)

    def show_frame(self, frame):
        # BGR -> RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        label_w = max(1, self.preview_label.winfo_width())
        label_h = max(1, self.preview_label.winfo_height())

        h, w = rgb.shape[:2]
        scale = min(label_w / w, label_h / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        img = Image.fromarray(resized)
        photo = ImageTk.PhotoImage(image=img)

        self.preview_label.configure(image=photo, text="")
        self.last_image_ref = photo

    def exit_app(self):
        if self.recording:
            self.stop_recording()

        try:
            if self.reader is not None:
                self.reader.clear_record_queue()
                self.reader.stop()
        except Exception:
            pass

        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
        except Exception:
            pass

        try:
            self.root.destroy()
        except Exception:
            pass

        print("录制器已退出。", flush=True)


def main():
    print("=" * 72, flush=True)
    print("立定跳远录制器 V43 - 小按钮 + 快捷键说明版", flush=True)
    print("=" * 72, flush=True)
    print(f"项目根目录：{PROJECT_ROOT}", flush=True)
    print(f"保存目录：{INCOMING_DIR}", flush=True)
    print("快捷键：S 开始录制，E/空格 停止录制，Q/ESC 退出", flush=True)
    print("=" * 72, flush=True)

    root = tk.Tk()
    app = RecorderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
