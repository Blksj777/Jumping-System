# -*- coding: utf-8 -*-
r"""
main_launcher.py

立定跳远智能测试系统主控面板 V45

本版修复：
1. 主界面精简为用户使用版：左侧只保留开始测试和退出系统。
2. 右侧只保留机位校准、打开分析结果目录、删除分析结果。
3. 删除分析结果支持选择删除和全部删除。

1. 机位校准与标定页面左右卡片严格对齐，按钮位置一致。
2. 开始测试 / 进入机位工具不再强制检查USB摄像头 IP。
   使用 socket 端口检查，不提前读取 /video，避免占用 USB摄像头 视频流。
3. 机位工具启动成功不再弹出提示框，只在主控面板顶部显示状态。
4. 继续保持：启动测试后先只显示录制器，分析完成后再打开结果窗口。
5. “退出系统”会关闭子程序并关闭主控面板。

放置位置：
    F:\Jumping System\code\main_launcher.py
"""

import os
import sys
import json
import time
import ctypes
import queue
import socket
import threading
import subprocess
import shutil
import urllib.request
import urllib.parse
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk


# ============================================================
# 1. Windows DPI 适配
# ============================================================
def enable_windows_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


enable_windows_dpi_awareness()


# ============================================================
# 2. 路径配置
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
CODE_DIR = PROJECT_ROOT / "code"
CONFIG_DIR = PROJECT_ROOT / "config"
MAT_CONFIG_PATH = CONFIG_DIR / "mat_config.json"
OUTPUT_DIR = PROJECT_ROOT / "output"
INPUT_DIR = PROJECT_ROOT / "input_videos"
INCOMING_DIR = PROJECT_ROOT / "incoming_videos"
PROCESSED_DIR = PROJECT_ROOT / "processed_videos"
RECORDING_TEMP_DIR = PROJECT_ROOT / "recording_temp"
LEGACY_FAILED_DIR = PROJECT_ROOT / "failed_videos"
LOG_DIR = PROJECT_ROOT / "logs"
SHUTDOWN_FLAG = PROJECT_ROOT / "shutdown.flag"
STATUS_DIR = PROJECT_ROOT / "status"
ANALYSIS_STATUS_FILE = STATUS_DIR / "analysis_status.json"

for d in [CONFIG_DIR, OUTPUT_DIR, INPUT_DIR, INCOMING_DIR, PROCESSED_DIR, LOG_DIR, RECORDING_TEMP_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CAMERA_CONFIG = CONFIG_DIR / "camera_config.json"

ANALYZER_SCRIPT = CODE_DIR / "analyzer_service.py"
RECORDER_SCRIPT = CODE_DIR / "recorder.py"
VIEWER_SCRIPT = CODE_DIR / "result_viewer.py"
CAMERA_SETUP_SCRIPT = CODE_DIR / "camera_setup_tool.py"

DEFAULT_CAMERA_SOURCE = "0"
CAMERA_CHECK_TIMEOUT = 3.0

RESULT_WAIT_AFTER_VIDEO_STABLE_SECONDS = 8
VIDEO_STABLE_SECONDS = 0.5


# ============================================================
# 3. Python 与进程工具
# ============================================================
def find_python_exe() -> str:
    candidates = [
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        Path(sys.executable),
    ]

    if Path(sys.executable).name.lower() == "pythonw.exe":
        candidates.insert(1, Path(sys.executable).with_name("python.exe"))

    for p in candidates:
        try:
            if p.exists():
                return str(p)
        except Exception:
            pass

    return "python"


PYTHON_EXE = find_python_exe()


def base_env():
    env = os.environ.copy()
    env["JUMPING_SYSTEM_ROOT"] = str(PROJECT_ROOT)

    # V45：统一子进程输出编码，避免 logs 里中文乱码。
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    # 不显示 Python SyntaxWarning 这类开发警告，避免用户误以为日志乱码。
    env["PYTHONWARNINGS"] = "ignore::SyntaxWarning"

    # 尽量减少 OpenCV/FFmpeg 的英文底层输出。
    # 如果摄像头打不开，recorder.py 会用中文在界面和日志里提示。
    env["OPENCV_LOG_LEVEL"] = "ERROR"
    env["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    return env


def is_running(proc):
    return proc is not None and proc.poll() is None


def kill_process_tree(proc, name="process"):
    if proc is None or proc.poll() is not None:
        return

    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            return
        except Exception:
            pass

    try:
        proc.terminate()
        proc.wait(timeout=2)
        return
    except Exception:
        pass

    try:
        proc.kill()
    except Exception:
        pass


def open_folder(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as e:
        messagebox.showerror("打开失败", str(e))


def remove_shutdown_flag():
    try:
        if SHUTDOWN_FLAG.exists():
            SHUTDOWN_FLAG.unlink()
    except Exception:
        pass


def create_shutdown_flag():
    try:
        SHUTDOWN_FLAG.write_text("shutdown\n", encoding="utf-8")
    except Exception:
        pass


# ============================================================
# 4. Windows 窗口置顶工具
# ============================================================
def bring_window_to_front_by_keywords(keywords):
    if sys.platform != "win32":
        return False

    try:
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        EnumWindows = user32.EnumWindows
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        IsWindowVisible = user32.IsWindowVisible
        GetWindowTextLengthW = user32.GetWindowTextLengthW
        GetWindowTextW = user32.GetWindowTextW

        matched = []

        def callback(hwnd, lParam):
            if not IsWindowVisible(hwnd):
                return True
            length = GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buffer = ctypes.create_unicode_buffer(length + 1)
            GetWindowTextW(hwnd, buffer, length + 1)
            title = buffer.value
            if all(k in title for k in keywords):
                matched.append(hwnd)
                return False
            return True

        EnumWindows(EnumWindowsProc(callback), 0)

        if not matched:
            return False

        hwnd = matched[0]
        SW_RESTORE = 9
        SW_SHOWMAXIMIZED = 3
        HWND_TOPMOST = -1
        HWND_NOTOPMOST = -2
        SWP_NOMOVE = 0x0002
        SWP_NOSIZE = 0x0001
        SWP_SHOWWINDOW = 0x0040

        try:
            # 返回录制器时直接最大化，避免 SW_RESTORE 把录制器还原成小窗口。
            if any(("录制器" in str(k) or "Recorder" in str(k)) for k in keywords):
                user32.ShowWindow(hwnd, SW_SHOWMAXIMIZED)
            else:
                user32.ShowWindow(hwnd, SW_RESTORE)

            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
            user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
            user32.SetForegroundWindow(hwnd)
        except Exception:
            pass

        return True

    except Exception:
        return False


# ============================================================
# 5. 摄像头配置与快速检查
# ============================================================
def is_network_source(src: str) -> bool:
    return isinstance(src, str) and src.lower().startswith(("http://", "https://", "rtsp://"))


def normalize_video_url(url: str) -> str:
    url = str(url).strip().rstrip("/")
    if url.startswith("http") and not url.endswith("/video"):
        url += "/video"
    return url


def ensure_usb_camera_config():
    """
    V45：系统改为 USB 摄像头专用。
    如果旧配置里保存的是手机 IP 地址，自动改回 USB 摄像头 0。
    """
    data = {}
    try:
        if CAMERA_CONFIG.exists():
            data = json.loads(CAMERA_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        data = {}

    src = str(data.get("camera_source", data.get("source", ""))).strip()

    if (not src) or src.lower().startswith(("http://", "https://", "rtsp://")) or (not src.isdigit()):
        data["camera_source"] = "0"
        data["source"] = "0"
        try:
            CAMERA_CONFIG.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass


def load_camera_source_text() -> str:
    if CAMERA_CONFIG.exists():
        try:
            data = json.loads(CAMERA_CONFIG.read_text(encoding="utf-8"))
            src = data.get("camera_source", data.get("source", ""))
            if str(src).strip():
                return str(src).strip()
        except Exception:
            pass
    return DEFAULT_CAMERA_SOURCE


def save_camera_source_text(src_text: str):
    src_text = str(src_text).strip()
    if not src_text:
        raise ValueError("USB摄像头编号不能为空。")

    data = {}
    if CAMERA_CONFIG.exists():
        try:
            data = json.loads(CAMERA_CONFIG.read_text(encoding="utf-8"))
        except Exception:
            data = {}

    data["camera_source"] = src_text
    data["source"] = src_text

    CAMERA_CONFIG.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def check_camera_source_once(src: str):
    """
    启动子程序前快速检查摄像头地址。

    V7 改动：
    不再用 urllib 打开 /video 读取视频流。
    原因是部分 USB摄像头 环境短时间内被主控面板和 recorder.py 连续连接，
    可能出现“主控检查通过，但录制器打不开”的问题。

    现在只检查 IP 和端口是否可连接：
    - 摄像头不可用：会提前弹窗。
    - 真正的视频流是否能被 OpenCV 打开：交给 recorder.py / camera_setup_tool.py。
    """
    src = str(src).strip()

    if not src:
        return False, "USB摄像头 IP 地址为空。"

    # 本地摄像头编号不预打开，避免占用摄像头。
    if src.isdigit():
        return True, ""

    if not is_network_source(src):
        return False, (
            "摄像头地址格式不正确。\n\n"
            "USB摄像头地址通常应类似：\n"
            "http://127.0.0.1:4747/video"
        )

    url = normalize_video_url(src)

    try:
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname
        port = parsed.port

        if not host:
            return False, (
                "摄像头地址中没有识别到 IP。\n\n"
                "USB摄像头地址通常应类似：\n"
                "http://127.0.0.1:4747/video"
            )

        if port is None:
            port = 443 if parsed.scheme == "https" else 80

        with socket.create_connection((host, port), timeout=CAMERA_CHECK_TIMEOUT):
            pass

        return True, ""

    except Exception as e:
        return False, (
            "无法连接摄像头。\n\n"
            f"当前地址：{url}\n\n"
            "请检查：\n"
            "1. 手机 USB摄像头 是否已经打开。\n"
            "2. 手机和电脑是否在同一网络下。\n"
            "3. IP 地址是否与手机 USB摄像头 显示一致。\n"
            "4. 端口是否为 4747。\n\n"
            f"系统返回：{e}"
        )


# ============================================================
# 6. 文件检测
# ============================================================
def find_latest_report():
    if not OUTPUT_DIR.exists():
        return None

    patterns = ["*用户版动作分析报告.txt", "*动作分析报告.txt", "*报告.txt", "*.txt"]
    files = []
    for pat in patterns:
        files.extend(OUTPUT_DIR.rglob(pat))
        if files:
            break

    files = [p for p in files if p.is_file()]
    if not files:
        return None

    return max(files, key=lambda p: p.stat().st_mtime)


def find_latest_video_file():
    roots = [INCOMING_DIR, PROCESSED_DIR]
    videos = []
    for root in roots:
        if not root.exists():
            continue
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
            videos.extend(root.rglob(ext))

    videos = [p for p in videos if p.is_file()]
    if not videos:
        return None

    return max(videos, key=lambda p: p.stat().st_mtime)



# ============================================================
# 自动清理旧文件 V32
# ============================================================
CLEANUP_PROCESSED_KEEP_COUNT = 50
CLEANUP_FAILED_KEEP_COUNT = 30
CLEANUP_LOG_KEEP_DAYS = 7
CLEANUP_STALE_VIDEO_HOURS = 1.0
CLEANUP_TEMP_RECORDING_MINUTES = 10.0



def _read_text_with_common_encodings(path: Path):
    """
    尝试读取旧日志。旧日志可能是 utf-8、utf-8-sig 或 gbk。
    """
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=enc, errors="strict")
        except Exception:
            continue
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None


def rewrite_existing_logs_with_bom():
    """
    V45：把 logs 目录里已有的 .log/.txt 重新保存成 utf-8-sig。
    这样旧日志用 Windows 记事本打开也更容易显示中文。
    """
    changed = 0
    try:
        if not LOG_DIR.exists():
            return 0

        for p in LOG_DIR.glob("*"):
            try:
                if not p.is_file() or p.suffix.lower() not in (".log", ".txt"):
                    continue

                text = _read_text_with_common_encodings(p)
                if text is None:
                    continue

                # 已经带 BOM 的文件不用重复写。
                raw = p.read_bytes()[:3]
                if raw == b"\xef\xbb\xbf":
                    continue

                p.write_text(text, encoding="utf-8-sig", errors="replace")
                changed += 1
            except Exception:
                pass

    except Exception:
        pass

    return changed


def _safe_unlink(path: Path) -> bool:
    try:
        if path.exists() and path.is_file():
            path.unlink()
            return True
    except Exception:
        pass
    return False


def _iter_files(directory: Path):
    try:
        if not directory.exists():
            return []
        return [p for p in directory.iterdir() if p.is_file()]
    except Exception:
        return []


def _file_age_seconds(path: Path) -> float:
    try:
        return max(0.0, time.time() - float(path.stat().st_mtime))
    except Exception:
        return 0.0


def _cleanup_files_older_than(directory: Path, seconds: float, suffixes=None):
    removed = 0
    suffixes = tuple(s.lower() for s in suffixes) if suffixes else None

    for p in _iter_files(directory):
        try:
            if suffixes and p.suffix.lower() not in suffixes:
                continue
            if _file_age_seconds(p) >= seconds:
                if _safe_unlink(p):
                    removed += 1
        except Exception:
            pass

    return removed


def _cleanup_keep_latest(directory: Path, keep_count: int, suffixes=None):
    removed = 0
    suffixes = tuple(s.lower() for s in suffixes) if suffixes else None

    files = []
    for p in _iter_files(directory):
        try:
            if suffixes and p.suffix.lower() not in suffixes:
                continue
            files.append(p)
        except Exception:
            pass

    files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)

    for p in files[max(0, int(keep_count)):]:
        if _safe_unlink(p):
            removed += 1

    return removed


def _clear_directory_files(directory: Path, suffixes=None):
    removed = 0
    suffixes = tuple(s.lower() for s in suffixes) if suffixes else None

    for p in _iter_files(directory):
        try:
            if suffixes and p.suffix.lower() not in suffixes:
                continue
            if _safe_unlink(p):
                removed += 1
        except Exception:
            pass

    return removed




def _remove_dir_if_exists(path: Path):
    """
    删除旧目录。用于清理旧输出结构：
        output/普通动作关键帧图片
        output/用户版报告
    """
    try:
        if path.exists() and path.is_dir():
            shutil.rmtree(str(path), ignore_errors=True)
            return True
    except Exception:
        pass
    return False


def _remove_legacy_empty_output_dirs():
    removed = 0
    try:
        legacy_dirs = [
            OUTPUT_DIR / "普通动作关键帧图片",
            OUTPUT_DIR / "用户版报告",
            OUTPUT_DIR / "普通动作关键帧标注CSV",
            OUTPUT_DIR / "普通动作逐帧角度CSV",
            OUTPUT_DIR / "对比输出",
            LEGACY_FAILED_DIR,
        ]
        for d in legacy_dirs:
            if _remove_dir_if_exists(d):
                removed += 1
    except Exception:
        pass
    return removed


def _cleanup_output_json_files():
    """
    清理 output 目录下的 JSON 快照/旧调试 JSON。
    不清理 config/mat_config.json 和 config/camera_config.json。
    """
    removed = 0
    try:
        if not OUTPUT_DIR.exists():
            return 0
        for p in OUTPUT_DIR.rglob("*.json"):
            try:
                if p.is_file() and _safe_unlink(p):
                    removed += 1
            except Exception:
                pass
    except Exception:
        pass
    return removed


def cleanup_old_system_files(startup=True):
    """
    后台自动清理。
    设计原则：
    1. 不删除 output/用户版报告；
    2. 不删除当前刚录制完成的视频；
    3. 只清理临时目录、残留输入、旧日志、旧归档视频；
    4. 正常情况下用户无感。
    """
    summary = {
        "input_removed": 0,
        "incoming_removed": 0,
        "temp_removed": 0,
        "processed_removed": 0,
                "logs_removed": 0,
        "status_removed": 0,
        "output_json_removed": 0,
        "legacy_dirs_removed": 0,
    }

    video_suffixes = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    log_suffixes = (".log", ".txt")

    try:
        if startup:
            summary["input_removed"] += _clear_directory_files(INPUT_DIR, suffixes=video_suffixes)
        else:
            summary["input_removed"] += _cleanup_files_older_than(
                INPUT_DIR,
                CLEANUP_STALE_VIDEO_HOURS * 3600,
                suffixes=video_suffixes,
            )

        summary["incoming_removed"] += _cleanup_files_older_than(
            INCOMING_DIR,
            CLEANUP_STALE_VIDEO_HOURS * 3600,
            suffixes=video_suffixes,
        )

        summary["temp_removed"] += _cleanup_files_older_than(
            RECORDING_TEMP_DIR,
            CLEANUP_TEMP_RECORDING_MINUTES * 60,
            suffixes=video_suffixes,
        )

        summary["processed_removed"] += _cleanup_keep_latest(
            PROCESSED_DIR,
            CLEANUP_PROCESSED_KEEP_COUNT,
            suffixes=video_suffixes,
        )
        summary["logs_removed"] += _cleanup_files_older_than(
            LOG_DIR,
            CLEANUP_LOG_KEEP_DAYS * 24 * 3600,
            suffixes=log_suffixes,
        )

        if startup and ANALYSIS_STATUS_FILE.exists():
            if _safe_unlink(ANALYSIS_STATUS_FILE):
                summary["status_removed"] += 1

        if startup and SHUTDOWN_FLAG.exists():
            _safe_unlink(SHUTDOWN_FLAG)

        # V45：用户不需要保留旧 JSON 快照，清理 output 下的 json；
        # 但不会动 config 里的 mat_config.json / camera_config.json。
        summary["output_json_removed"] += _cleanup_output_json_files()
        summary["legacy_dirs_removed"] += _remove_legacy_empty_output_dirs()

    except Exception:
        pass

    return summary



def manual_cleanup_old_system_files():
    """
    手动清理按钮使用。
    比启动时自动清理更直观，但仍然不删除用户版报告、不删除代码、不删除标定文件。
    """
    summary = cleanup_old_system_files(startup=True)

    video_suffixes = (".mp4", ".avi", ".mov", ".mkv", ".webm")

    try:
        # 手动清理时，input_videos / recording_temp 可以直接清空。
        summary["input_removed"] += _clear_directory_files(INPUT_DIR, suffixes=video_suffixes)
        summary["temp_removed"] += _clear_directory_files(RECORDING_TEMP_DIR, suffixes=video_suffixes)

        # incoming_videos 是录制器输出目录。
        # V45：手动清理也只清理 1 小时以上残留，不直接清空，避免误删刚录制视频。
        summary["incoming_removed"] += _cleanup_files_older_than(
            INCOMING_DIR,
            CLEANUP_STALE_VIDEO_HOURS * 3600,
            suffixes=video_suffixes,
        )

        # processed 保留最近一批，方便追溯最近测试。
        summary["processed_removed"] += _cleanup_keep_latest(
            PROCESSED_DIR,
            CLEANUP_PROCESSED_KEEP_COUNT,
            suffixes=video_suffixes,
        )
        # 清掉旧状态文件，避免旧结果状态干扰。
        if ANALYSIS_STATUS_FILE.exists():
            if _safe_unlink(ANALYSIS_STATUS_FILE):
                summary["status_removed"] += 1

        if SHUTDOWN_FLAG.exists():
            _safe_unlink(SHUTDOWN_FLAG)

        summary["output_json_removed"] += _cleanup_output_json_files()

    except Exception:
        pass

    return summary


# ============================================================
# 用户版：分析结果删除工具
# ============================================================
def _is_analysis_result_dir(path: Path) -> bool:
    """
    判断 output 下的子目录是否属于一次测试分析结果。
    只删除这些结果目录，避免误删其它系统文件。
    """
    try:
        if not path.exists() or not path.is_dir():
            return False

        name = path.name

        # 当前系统每次测试结果目录通常形如：20260612_194223_立定跳远
        if "立定跳远" in name:
            return True

        # 兼容其它命名，只要里面有报告或关键数据，也认为是分析结果。
        markers = [
            "用户版动作分析报告.txt",
            "成绩与关键数据.csv",
        ]
        for m in markers:
            if (path / m).exists():
                return True

        return False
    except Exception:
        return False


def list_analysis_result_dirs():
    """
    返回 output 下所有一次测试结果文件夹，按修改时间倒序。
    """
    dirs = []
    try:
        if not OUTPUT_DIR.exists():
            return []
        for p in OUTPUT_DIR.iterdir():
            if _is_analysis_result_dir(p):
                dirs.append(p)
        dirs.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    except Exception:
        pass
    return dirs


def delete_analysis_result_dir(path: Path) -> bool:
    """
    删除单个分析结果目录。
    """
    try:
        path = Path(path)
        if not _is_analysis_result_dir(path):
            return False
        shutil.rmtree(str(path), ignore_errors=True)
        return not path.exists()
    except Exception:
        return False


def delete_all_analysis_results():
    """
    删除所有分析结果目录，返回删除数量。
    """
    removed = 0
    for p in list_analysis_result_dirs():
        try:
            if delete_analysis_result_dir(p):
                removed += 1
        except Exception:
            pass
    return removed




def file_mtime(path: Path) -> float:
    try:
        if path and path.exists():
            return path.stat().st_mtime
    except Exception:
        pass
    return 0.0


def file_size(path: Path) -> int:
    try:
        if path and path.exists():
            return path.stat().st_size
    except Exception:
        pass
    return 0





def _calib_point_xy(p):
    return float(p.get("x")), float(p.get("y"))


def _distance_xy(a, b):
    ax, ay = _calib_point_xy(a)
    bx, by = _calib_point_xy(b)
    return float(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)


def _polygon_area(points):
    pts = []
    for p in points:
        pts.append(_calib_point_xy(p))
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _point_to_segment_distance_xy(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-9:
        return float(((px - ax) ** 2 + (py - ay) ** 2) ** 0.5)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / denom))
    cx, cy = ax + t * vx, ay + t * vy
    return float(((px - cx) ** 2 + (py - cy) ** 2) ** 0.5)


def _line_midpoint(line):
    left = line.get("left", {})
    right = line.get("right", {})
    lx, ly = _calib_point_xy(left)
    rx, ry = _calib_point_xy(right)
    return (lx + rx) / 2.0, (ly + ry) / 2.0


def check_mat_calibration_config():
    """
    后台检查垫子标定文件。
    正常返回 (True, "")。
    异常返回 (False, "用户能看懂的提示")。
    注意：这里只做几何有效性检查，不做复杂技术提示，避免用户操作变冗杂。
    """
    try:
        if not MAT_CONFIG_PATH.exists():
            return False, "未找到垫子标定文件，请先完成垫子标定后再开始测试。"

        try:
            with open(MAT_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            return False, "垫子标定文件无法读取，请重新进行垫子标定。"

        known_cm = float(cfg.get("known_distance_cm", 0))
        if not (200.0 <= known_cm <= 350.0):
            return False, "垫子标定距离异常，请重新进行垫子标定。"

        polygon = cfg.get("mat_polygon", [])
        if not isinstance(polygon, list) or len(polygon) != 4:
            return False, "垫子四个角点标定不完整，请重新进行垫子标定。"

        for p in polygon:
            if "x" not in p or "y" not in p:
                return False, "垫子角点数据异常，请重新进行垫子标定。"
            x, y = _calib_point_xy(p)
            if not (-10000 <= x <= 10000 and -10000 <= y <= 10000):
                return False, "垫子角点位置异常，请重新进行垫子标定。"

        # 面积太小基本说明点重合或标错。
        area = _polygon_area(polygon)
        if area < 8000:
            return False, "垫子标定区域过小，请重新进行垫子标定。"

        # 任意两点过近，也说明误点。
        for i in range(len(polygon)):
            for j in range(i + 1, len(polygon)):
                if _distance_xy(polygon[i], polygon[j]) < 35:
                    return False, "垫子标定点过于接近，请重新进行垫子标定。"

        zero_line = cfg.get("zero_line", {})
        known_line = cfg.get("known_line", {})
        for name, line in [("起跳线", zero_line), ("终点线", known_line)]:
            if not isinstance(line, dict) or "left" not in line or "right" not in line:
                return False, f"{name}标定不完整，请重新进行垫子标定。"
            if _distance_xy(line["left"], line["right"]) < 30:
                return False, f"{name}标定长度过短，请重新进行垫子标定。"

        # 0cm 线和 270cm 线不能太近。
        z_mid = _line_midpoint(zero_line)
        k_mid = _line_midpoint(known_line)
        line_gap = float(((z_mid[0] - k_mid[0]) ** 2 + (z_mid[1] - k_mid[1]) ** 2) ** 0.5)
        if line_gap < 120:
            return False, "起跳线和终点线距离过近，请重新进行垫子标定。"

        # 标定线应大致靠近垫子区域，避免点到画面外。
        poly_xy = [_calib_point_xy(p) for p in polygon]
        for line_name, line in [("起跳线", zero_line), ("终点线", known_line)]:
            for end_name in ["left", "right"]:
                px, py = _calib_point_xy(line[end_name])
                min_dist = 1e18
                for i in range(len(poly_xy)):
                    ax, ay = poly_xy[i]
                    bx, by = poly_xy[(i + 1) % len(poly_xy)]
                    min_dist = min(min_dist, _point_to_segment_distance_xy(px, py, ax, ay, bx, by))
                if min_dist > 160:
                    return False, f"{line_name}位置偏离垫子区域，请重新进行垫子标定。"

        return True, ""

    except Exception:
        return False, "垫子标定检查失败，请重新进行垫子标定。"



def is_system_script_running(script_name: str) -> bool:
    """
    V45：不再在界面线程里用 PowerShell 实时扫描进程。
    旧版点击“清理旧临时文件”或刷新状态时可能卡死，就是这里阻塞导致的。
    当前版本依靠 self.xxx_proc 和按钮启动锁防重复启动。
    """
    return False


def kill_recorder_python_script_only():
    """
    只兜底关闭 recorder.py。
    用于摄像头界面完全卡死时，由主控面板强制重启录制器。
    """
    if os.name != "nt":
        return
    try:
        import subprocess
        ps_script = (
            "$ErrorActionPreference='SilentlyContinue';"
            "Get-CimInstance Win32_Process | "
            "Where-Object {$_.CommandLine -like '*Jumping System*' -and $_.CommandLine -like '*recorder.py*'} | "
            "ForEach-Object { Stop-Process -Id $_.ProcessId -Force };"
        )
        subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        pass


def kill_known_system_python_scripts():
    """
    兜底关闭本系统相关 Python 脚本。
    当主控面板对子进程对象记录丢失时，仍可通过命令行特征关闭 recorder/result_viewer/analyzer_service。
    只匹配 Jumping System\\code 下的指定脚本，避免误关其它 Python 程序。
    """
    if os.name != "nt":
        return

    script_names = [
        "recorder.py",
        "result_viewer.py",
        "camera_setup_tool.py",
        "analyzer_service.py",
    ]

    try:
        import subprocess
        ps_script = "$ErrorActionPreference='SilentlyContinue';"
        for name in script_names:
            # 同时要求 CommandLine 中包含 Jumping System 和脚本名，避免误杀其它项目。
            ps_script += (
                f"Get-CimInstance Win32_Process | "
                f"Where-Object {{$_.CommandLine -like '*Jumping System*' -and $_.CommandLine -like '*{name}*'}} | "
                f"ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force }};"
            )

        subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        pass


# ============================================================
# 7. 主控面板
# ============================================================
ensure_usb_camera_config()

class MainLauncher:
    def __init__(self, root):
        self.root = root
        self.root.title("立定跳远智能测试系统")
        self.root.geometry("980x680")
        self.root.minsize(900, 620)

        try:
            self.root.state("zoomed")
        except Exception:
            pass

        self.font_family = "Microsoft YaHei UI"

        self.analyzer_proc = None
        self.recorder_proc = None
        self.viewer_proc = None
        self.camera_setup_proc = None

        self.closing = False
        self.monitoring_recorder = False
        self.monitoring_result = False
        self.ui_queue = queue.Queue()

        # V45：按钮防连点/启动锁。
        # 防止用户连续点击导致多个录制器、结果窗口或标定工具同时弹出。
        self.starting_full_system = False
        self.starting_recorder = False
        self.starting_viewer = False
        self.starting_camera_setup = False
        self.restarting_recorder = False
        self.action_guard_until = {}

        self.session_report_baseline = 0.0
        self.session_video_baseline = 0.0
        self.last_handled_video_key = None
        self.last_analysis_status_done_epoch = 0.0

        self.header_status = None
        self.content = None
        self.footer_label = None
        self.status_box = None

        self._build_base_ui()
        self.show_home_page()

        # V45：启动后后台自动清理旧临时文件。
        # 正常情况下用户无感，不删除用户版报告。
        self.root.after(300, self._run_startup_cleanup)

        self.root.protocol("WM_DELETE_WINDOW", self.exit_system)
        self.root.after(500, self._poll_ui_queue)
        self.root.after(1000, self._refresh_process_status)

        # V13：主控面板打开后预加载分析服务，让 YOLO 模型尽量提前加载完成。
        self.root.after(800, self.ensure_analyzer_service_running)

    # --------------------------------------------------------
    # 基础界面
    # --------------------------------------------------------
    def _build_base_ui(self):
        """
        V45：更像正式产品的一体机首页风格。
        - 深色顶部栏
        - 浅灰背景
        - 白色功能卡片
        - 普通用户只看到必要按钮
        """
        self.root.configure(bg="#edf2f7")

        header = tk.Frame(self.root, bg="#0f172a", height=106)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        title_box = tk.Frame(header, bg="#0f172a")
        title_box.pack(side=tk.LEFT, padx=34, pady=18)

        tk.Label(
            title_box,
            text="立定跳远智能测试系统",
            font=(self.font_family, 30, "bold"),
            bg="#0f172a",
            fg="white",
        ).pack(anchor="w")

        tk.Label(
            title_box,
            text="Standing Long Jump Test System",
            font=(self.font_family, 10),
            bg="#0f172a",
            fg="#94a3b8",
        ).pack(anchor="w", pady=(2, 0))

        self.header_status = tk.Label(
            header,
            text="系统待机",
            font=(self.font_family, 17, "bold"),
            bg="#0f172a",
            fg="#22c55e",
            padx=0,
            pady=0,
        )
        self.header_status.pack(side=tk.RIGHT, padx=34)

        self.content = tk.Frame(self.root, bg="#edf2f7")
        self.content.pack(fill=tk.BOTH, expand=True, padx=28, pady=24)

        footer = tk.Frame(self.root, bg="#dbe4ee", height=40)
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        footer.pack_propagate(False)

        self.footer_label = tk.Label(
            footer,
            text="准备就绪：点击“开始测试”进入录制界面，测试结束后系统会自动显示成绩。",
            font=(self.font_family, 11),
            bg="#dbe4ee",
            fg="#475569",
        )
        self.footer_label.pack(side=tk.LEFT, padx=24)

    def _clear_content(self):
        for child in self.content.winfo_children():
            child.destroy()

    def _make_button(self, parent, text, color, command, big=False):
        return tk.Button(
            parent,
            text=text,
            font=(self.font_family, 20 if big else 16, "bold"),
            bg=color,
            fg="white",
            activebackground=color,
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            height=2 if big else 1,
            padx=18,
            pady=14 if big else 10,
            cursor="hand2",
            command=command,
        )

    def _set_header_status(self, text, color="#facc15"):
        try:
            self.header_status.config(text=text, fg=color)
        except Exception:
            pass

    def _check_camera_or_show_error(self) -> bool:
        """
        V45：不再强制做摄像头连接预检查。
        系统已改为 USB 摄像头专用，不做手机 IP 检查。
        真正能否读取画面，交给 recorder.py 或 camera_setup_tool.py 自己显示。
        """
        try:
            self._set_header_status("USB摄像头由录制器自动识别", "#22c55e")
        except Exception:
            pass
        return True


    # --------------------------------------------------------
    # 页面：主界面
    # --------------------------------------------------------
    def show_home_page(self):
        """
        V45：美化后的用户使用版首页。
        左侧：测试入口。
        右侧：常用功能 + 运行状态。
        """
        self._clear_content()

        self.content.grid_columnconfigure(0, weight=3)
        self.content.grid_columnconfigure(1, weight=2)
        self.content.grid_rowconfigure(0, weight=1)

        # ----------------------------------------------------
        # 左侧：测试主卡片
        # ----------------------------------------------------
        left = tk.Frame(self.content, bg="white", highlightthickness=1, highlightbackground="#d8dee9")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(4, weight=1)

        top_line = tk.Frame(left, bg="#2563eb", height=6)
        top_line.grid(row=0, column=0, sticky="ew")

        tk.Label(
            left,
            text="立定跳远测试",
            font=(self.font_family, 36, "bold"),
            bg="white",
            fg="#0f172a",
        ).grid(row=1, column=0, sticky="w", padx=42, pady=(36, 10))

        tk.Label(
            left,
            text=(
                "站到 0cm 起跳线附近，点击开始测试。\n"
                "录制完成后系统会自动分析，并显示成绩与动作建议。"
            ),
            font=(self.font_family, 18),
            bg="white",
            fg="#475569",
            justify="left",
            wraplength=820,
        ).grid(row=2, column=0, sticky="w", padx=42, pady=(0, 28))

        # 三个流程提示
        steps = tk.Frame(left, bg="white")
        steps.grid(row=3, column=0, sticky="new", padx=42, pady=(0, 26))
        for i in range(3):
            steps.grid_columnconfigure(i, weight=1)

        step_data = [
            ("1", "开始录制", "进入录制界面"),
            ("2", "完成跳远", "停止后自动分析"),
            ("3", "查看结果", "成绩与动作建议"),
        ]

        for col, (num, title, desc) in enumerate(step_data):
            card = tk.Frame(steps, bg="#f8fafc", highlightthickness=1, highlightbackground="#e2e8f0")
            card.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 8, 0 if col == 2 else 8))
            tk.Label(
                card,
                text=num,
                font=(self.font_family, 16, "bold"),
                bg="#2563eb",
                fg="white",
                width=3,
            ).pack(side=tk.LEFT, fill=tk.Y)
            text_box = tk.Frame(card, bg="#f8fafc")
            text_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=12, pady=10)
            tk.Label(
                text_box,
                text=title,
                font=(self.font_family, 13, "bold"),
                bg="#f8fafc",
                fg="#0f172a",
            ).pack(anchor="w")
            tk.Label(
                text_box,
                text=desc,
                font=(self.font_family, 10),
                bg="#f8fafc",
                fg="#64748b",
            ).pack(anchor="w", pady=(2, 0))

        main_area = tk.Frame(left, bg="white")
        main_area.grid(row=4, column=0, sticky="new", padx=105, pady=(24, 0))
        main_area.grid_columnconfigure(0, weight=1)

        tk.Button(
            main_area,
            text="开始测试",
            font=(self.font_family, 29, "bold"),
            bg="#16a34a",
            fg="white",
            activebackground="#15803d",
            activeforeground="white",
            relief=tk.RAISED,
            bd=3,
            height=2,
            cursor="hand2",
            command=self.start_full_system,
        ).grid(row=0, column=0, sticky="ew", pady=(0, 14), padx=0)

        tk.Button(
            main_area,
            text="退出系统",
            font=(self.font_family, 19, "bold"),
            bg="#334155",
            fg="white",
            activebackground="#1e293b",
            activeforeground="white",
            relief=tk.RAISED,
            bd=3,
            height=1,
            cursor="hand2",
            command=self.exit_system,
        ).grid(row=1, column=0, sticky="ew", padx=0)

        # ----------------------------------------------------
        # 右侧：功能与状态
        # ----------------------------------------------------
        right = tk.Frame(self.content, bg="white", highlightthickness=1, highlightbackground="#d8dee9")
        right.grid(row=0, column=1, sticky="nsew", padx=(14, 0))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(4, weight=1)

        top_line_r = tk.Frame(right, bg="#16a34a", height=6)
        top_line_r.grid(row=0, column=0, sticky="ew")

        tk.Label(
            right,
            text="系统功能",
            font=(self.font_family, 27, "bold"),
            bg="white",
            fg="#0f172a",
        ).grid(row=1, column=0, sticky="w", padx=32, pady=(30, 8))

        tk.Label(
            right,
            text="常用操作",
            font=(self.font_family, 12),
            bg="white",
            fg="#64748b",
        ).grid(row=2, column=0, sticky="w", padx=32, pady=(0, 16))

        buttons = tk.Frame(right, bg="white")
        buttons.grid(row=3, column=0, sticky="ew", padx=70)
        buttons.grid_columnconfigure(0, weight=1)

        def feature_button(text, color, command):
            box = tk.Button(
                buttons,
                text=text,
                font=(self.font_family, 15, "bold"),
                bg=color,
                fg="white",
                activebackground=color,
                activeforeground="white",
                relief=tk.RAISED,
                bd=3,
                height=1,
                justify="center",
                cursor="hand2",
                command=command,
            )
            box.pack(fill=tk.X, pady=(0, 10))
            return box

        feature_button("机位校准与标定", "#16a34a", self.show_camera_setup_page)
        feature_button("打开分析结果目录", "#2563eb", lambda: open_folder(OUTPUT_DIR))
        feature_button("删除分析结果", "#f59e0b", self.show_delete_results_dialog)

        tk.Frame(right, bg="#e2e8f0", height=1).grid(row=4, column=0, sticky="ew", padx=34, pady=(18, 18))

        tk.Label(
            right,
            text="运行状态",
            font=(self.font_family, 20, "bold"),
            bg="white",
            fg="#0f172a",
        ).grid(row=5, column=0, sticky="w", padx=32, pady=(0, 10))

        self.status_box = tk.Label(
            right,
            text="",
            font=(self.font_family, 13),
            bg="#f8fafc",
            fg="#0f172a",
            justify="left",
            anchor="nw",
            padx=18,
            pady=16,
            wraplength=430,
            highlightthickness=1,
            highlightbackground="#e2e8f0",
        )
        self.status_box.grid(row=6, column=0, sticky="nsew", padx=32, pady=(0, 16))
        right.grid_rowconfigure(6, weight=1)

        tk.Label(
            right,
            text="删除分析结果不会删除代码、标定文件或摄像头设置。",
            font=(self.font_family, 11),
            bg="white",
            fg="#64748b",
            justify="left",
            wraplength=430,
        ).grid(row=7, column=0, sticky="w", padx=32, pady=(0, 24))

        self._refresh_process_status()

    # --------------------------------------------------------
    # 页面：机位模式选择，左右严格对齐
    # --------------------------------------------------------
    def show_camera_setup_page(self):
        self._clear_content()

        page = tk.Frame(self.content, bg="white", highlightthickness=1, highlightbackground="#d1d5db")
        page.pack(fill=tk.BOTH, expand=True)

        top = tk.Frame(page, bg="white", height=90)
        top.pack(fill=tk.X, padx=34, pady=(30, 8))
        top.pack_propagate(False)

        tk.Label(
            top,
            text="机位校准与标定",
            font=(self.font_family, 28, "bold"),
            bg="white",
            fg="#111827",
        ).pack(side=tk.LEFT)

        tk.Button(
            top,
            text="返回主界面",
            font=(self.font_family, 16, "bold"),
            bg="#374151",
            fg="white",
            activebackground="#111827",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            padx=28,
            pady=10,
            cursor="hand2",
            command=self.show_home_page,
        ).pack(side=tk.RIGHT, pady=10)

        tk.Label(
            page,
            text="请根据当前使用场景选择模式。机位校准不会修改标定文件；手动标定会在保存后更新 mat_config.json。",
            font=(self.font_family, 15),
            bg="white",
            fg="#4b5563",
            justify="left",
            wraplength=1100,
        ).pack(anchor="w", padx=34, pady=(0, 18))

        cards = tk.Frame(page, bg="white")
        cards.pack(fill=tk.BOTH, expand=True, padx=34, pady=(0, 28))
        cards.grid_columnconfigure(0, weight=1, uniform="cards")
        cards.grid_columnconfigure(1, weight=1, uniform="cards")
        cards.grid_rowconfigure(0, weight=1)

        self._make_mode_card(
            cards,
            row=0,
            col=0,
            title="机位校准模式",
            desc=(
                "用于日常测试前调整摄像头位置。\n\n"
                "系统会把已有垫子模板叠加到实时画面中，你只需要移动摄像头，"
                "让真实垫子与模板线尽量重合。\n\n"
                "此模式不会修改当前标定文件。"
            ),
            button_text="进入机位校准",
            color="#16a34a",
            command=lambda: self.start_camera_setup_with_mode("1"),
            padx=(0, 14),
        )

        self._make_mode_card(
            cards,
            row=0,
            col=1,
            title="手动标定模式",
            desc=(
                "用于更换场地、移动摄像头或模板明显对不上的情况。\n\n"
                "进入后按提示依次点击垫子有效区域、起跳线和终点线。"
                "保存后会更新新的 mat_config.json。\n\n"
                "此模式会影响后续距离测量。"
            ),
            button_text="进入手动标定",
            color="#2563eb",
            command=lambda: self.start_camera_setup_with_mode("2"),
            padx=(14, 0),
        )

    def _make_mode_card(self, parent, row, col, title, desc, button_text, color, command, padx):
        card = tk.Frame(parent, bg="#f9fafb", highlightthickness=1, highlightbackground="#d1d5db")
        card.grid(row=row, column=col, sticky="nsew", padx=padx)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(0, weight=0)
        card.grid_rowconfigure(1, weight=1)
        card.grid_rowconfigure(2, weight=0)

        title_box = tk.Frame(card, bg="#f9fafb", height=92)
        title_box.grid(row=0, column=0, sticky="ew", padx=28, pady=(28, 0))
        title_box.grid_propagate(False)

        tk.Label(
            title_box,
            text=title,
            font=(self.font_family, 25, "bold"),
            bg="#f9fafb",
            fg="#111827",
        ).pack(anchor="w")

        desc_label = tk.Label(
            card,
            text=desc,
            font=(self.font_family, 16),
            bg="#f9fafb",
            fg="#374151",
            justify="left",
            anchor="nw",
            wraplength=500,
        )
        desc_label.grid(row=1, column=0, sticky="nsew", padx=28, pady=(0, 20))

        btn = tk.Button(
            card,
            text=button_text,
            font=(self.font_family, 18, "bold"),
            bg=color,
            fg="white",
            activebackground=color,
            activeforeground="white",
            relief=tk.RAISED,
            bd=5,
            width=18,
            height=2,
            cursor="hand2",
            command=command,
        )
        btn.grid(row=2, column=0, sticky="", padx=28, pady=(0, 28))

    # --------------------------------------------------------
    # 页面：IP 设置
    # --------------------------------------------------------
    def show_ip_setting_page(self):
        self._clear_content()

        page = tk.Frame(self.content, bg="white", highlightthickness=1, highlightbackground="#d1d5db")
        page.pack(fill=tk.BOTH, expand=True)

        top = tk.Frame(page, bg="white")
        top.pack(fill=tk.X, padx=34, pady=(30, 8))

        tk.Label(top, text="USB摄像头 IP 设置", font=(self.font_family, 28, "bold"), bg="white", fg="#111827").pack(side=tk.LEFT)

        tk.Button(
            top,
            text="返回主界面",
            font=(self.font_family, 16, "bold"),
            bg="#374151",
            fg="white",
            activebackground="#111827",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            padx=28,
            pady=10,
            command=self.show_home_page,
        ).pack(side=tk.RIGHT)

        tk.Label(
            page,
            text=(
                "这里填写 USB摄像头 手机端显示的视频地址。通常格式为：\n"
                "http://手机IP:4747/video\n\n"
                "如果使用电脑本地摄像头，可以填写 0 或 1。"
            ),
            font=(self.font_family, 16),
            bg="white",
            fg="#374151",
            justify="left",
            wraplength=900,
        ).pack(anchor="w", padx=34, pady=(14, 20))

        self.ip_var = tk.StringVar(value=load_camera_source_text())

        entry = tk.Entry(page, textvariable=self.ip_var, font=(self.font_family, 20), bd=1, relief=tk.SOLID)
        entry.pack(fill=tk.X, padx=34, pady=(0, 20), ipady=12)
        entry.focus_set()

        btns = tk.Frame(page, bg="white")
        btns.pack(fill=tk.X, padx=34)

        tk.Button(
            btns,
            text="保存 IP 设置",
            font=(self.font_family, 17, "bold"),
            bg="#16a34a",
            fg="white",
            activebackground="#15803d",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            padx=30,
            pady=12,
            command=self.save_ip_setting,
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Button(
            btns,
            text="测试连接",
            font=(self.font_family, 17, "bold"),
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            padx=30,
            pady=12,
            command=self.test_ip_setting,
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Button(
            btns,
            text="恢复示例地址",
            font=(self.font_family, 17, "bold"),
            bg="#6b7280",
            fg="white",
            activebackground="#4b5563",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            padx=30,
            pady=12,
            command=lambda: self.ip_var.set(DEFAULT_CAMERA_SOURCE),
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Button(
            btns,
            text="返回主界面",
            font=(self.font_family, 17, "bold"),
            bg="#374151",
            fg="white",
            activebackground="#111827",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            padx=30,
            pady=12,
            command=self.show_home_page,
        ).pack(side=tk.LEFT)

        tk.Label(
            page,
            text=f"配置文件：{CAMERA_CONFIG}",
            font=(self.font_family, 12),
            bg="white",
            fg="#6b7280",
            justify="left",
            wraplength=900,
        ).pack(anchor="w", padx=34, pady=(28, 0))

    def save_ip_setting(self):
        try:
            save_camera_source_text(self.ip_var.get())
            self._set_header_status("USB摄像头 IP 设置已保存", "#22c55e")
            self.show_home_page()
        except Exception as e:
            messagebox.showerror("保存失败", str(e))

    def test_ip_setting(self):
        src = self.ip_var.get().strip()
        ok, msg = check_camera_source_once(src)
        if ok:
            messagebox.showinfo("连接正常", "USB摄像头视频流连接正常。")
        else:
            messagebox.showerror("连接失败", msg)

    # --------------------------------------------------------
    # 启动脚本
    # --------------------------------------------------------
    def _check_script(self, path: Path, name: str) -> bool:
        if path.exists():
            return True
        messagebox.showerror("文件不存在", f"{name} 不存在：\n{path}")
        return False

    def _start_script_hidden_with_log(self, path: Path, name: str):
        if not self._check_script(path, name):
            return None

        log_path = LOG_DIR / f"{path.stem}.log"

        try:
            # V45：使用 utf-8-sig 写日志。
            # 比纯 utf-8 多一个 BOM 标记，Windows 记事本/部分日志查看器更容易自动识别中文，避免显示成乱码。
            log_file = open(log_path, "w", encoding="utf-8-sig", errors="replace", newline="")
            log_file.write(f"Start {name}\nScript: {path}\nPython: {PYTHON_EXE}\nEncoding: utf-8-sig\n\n")
            log_file.flush()

            kwargs = {
                "cwd": str(CODE_DIR),
                "env": base_env(),
                "stdout": log_file,
                "stderr": subprocess.STDOUT,
            }

            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            proc = subprocess.Popen([PYTHON_EXE, str(path)], **kwargs)
            self.root.after(1800, lambda: self._check_quick_exit(proc, name, log_path))
            return proc

        except Exception as e:
            messagebox.showerror("启动失败", f"{name} 启动失败：\n{e}")
            return None

    def _check_quick_exit(self, proc, name, log_path: Path):
        if proc is None:
            return

        code = proc.poll()
        if code is not None and code != 0:
            msg = self._read_log_tail(log_path)
            messagebox.showerror(
                f"{name} 启动后退出",
                f"{name} 启动后很快退出，退出码：{code}\n\n日志文件：\n{log_path}\n\n最后日志：\n{msg}"
            )

    def _check_camera_setup_started(self, proc, log_path: Path, mode_name: str):
        if proc is None:
            return

        code = proc.poll()

        if code is None:
            self._set_header_status(f"{mode_name}已启动", "#22c55e")
            self.show_home_page()
            return

        msg = self._read_log_tail(log_path)
        self.camera_setup_proc = None

        messagebox.showerror(
            "机位工具启动失败",
            f"机位工具启动后立即退出，退出码：{code}\n\n"
            f"日志文件：\n{log_path}\n\n"
            f"最后日志：\n{msg}"
        )

    def _read_log_tail(self, log_path: Path, max_chars=1800) -> str:
        try:
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            if len(text) > max_chars:
                return "...\n" + text[-max_chars:]
            return text
        except Exception as e:
            return f"无法读取日志：{e}"

    # --------------------------------------------------------
    # 机位工具
    # --------------------------------------------------------
    def start_camera_setup_with_mode(self, mode_text: str):
        if not self._guard_action("start_camera_setup", 1200):
            return

        if self.starting_camera_setup:
            self._set_header_status("正在启动机位工具，请稍候...", "#facc15")
            return

        # V45：暂时不要求必须检测到摄像头连接才打开机位/标定工具。
        # 这样没有手机、没有同 WiFi 时，也可以先打开界面继续调试系统流程。
        if self.camera_setup_proc is not None and self.camera_setup_proc.poll() is not None:
            self.camera_setup_proc = None

        if is_running(self.camera_setup_proc):
            self._set_header_status("机位工具正在运行", "#facc15")
            return

        self.starting_camera_setup = True

        if not self._check_script(CAMERA_SETUP_SCRIPT, "camera_setup_tool.py"):
            return

        mode_name = "机位校准模式" if mode_text == "1" else "手动标定模式"
        log_path = LOG_DIR / "camera_setup_tool.log"

        try:
            log_file = open(log_path, "w", encoding="utf-8", errors="ignore")
            log_file.write(f"Start 机位工具 - {mode_name}\n")
            log_file.write(f"Script: {CAMERA_SETUP_SCRIPT}\n")
            log_file.write(f"Python: {PYTHON_EXE}\n")
            log_file.write(f"Auto input mode: {mode_text}\n\n")
            log_file.flush()

            kwargs = {
                "cwd": str(CODE_DIR),
                "env": base_env(),
                "stdin": subprocess.PIPE,
                "stdout": log_file,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "ignore",
            }

            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            proc = subprocess.Popen([PYTHON_EXE, str(CAMERA_SETUP_SCRIPT)], **kwargs)

            try:
                proc.stdin.write(mode_text + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            except Exception:
                pass

            self.camera_setup_proc = proc
            self._set_header_status(f"正在启动{mode_name}...", "#facc15")
            self.root.after(2000, lambda: self._check_camera_setup_started(proc, log_path, mode_name))
            self.root.after(2500, lambda: setattr(self, "starting_camera_setup", False))
            return proc

        except Exception as e:
            self.starting_camera_setup = False
            messagebox.showerror("启动失败", f"机位工具启动失败：\n{e}")
            return None

    # --------------------------------------------------------
    # 测试系统启动
    # --------------------------------------------------------
    def ensure_analyzer_service_running(self):
        """
        V13：分析服务常驻。
        主控面板打开后预加载 analyzer_service.py；
        后续每次测试都复用同一个服务，不再每次录制都重新加载 YOLO 模型。
        """
        if self.closing:
            return

        remove_shutdown_flag()

        if is_running(self.analyzer_proc):
            return

        if not self._check_script(ANALYZER_SCRIPT, "analyzer_service.py"):
            return

        self._set_header_status("正在预加载分析服务...", "#facc15")
        self.analyzer_proc = self._start_script_hidden_with_log(ANALYZER_SCRIPT, "分析服务")

        # 服务加载模型需要一点时间，这里只提示，不阻塞主界面。
        self.root.after(5000, lambda: self._set_header_status(
            "分析服务已在后台运行，可开始测试" if is_running(self.analyzer_proc) else "分析服务未运行",
            "#22c55e" if is_running(self.analyzer_proc) else "#ef4444"
        ))


    def start_full_system(self):
        # V45：开始测试防连点。
        if not self._guard_action("start_full_system", 1200):
            return

        if self.starting_full_system or self.starting_recorder:
            self._set_header_status("正在打开录制界面，请稍候...", "#facc15")
            return

        # 如果上一次 recorder 进程已经退出，先清空记录，避免状态错误。
        if self.recorder_proc is not None and self.recorder_proc.poll() is not None:
            self.recorder_proc = None

        # V45：如果 recorder.py 已经存在，即使 self.recorder_proc 没记录到，也不要再开一个。
        # is_system_script_running 已修复，不再把 powershell 查询进程误判为 recorder.py。
        if is_running(self.recorder_proc):
            self._set_header_status("测试系统正在运行", "#22c55e")
            self.focus_recorder_window()
            return

        # V45：后台标定检查。正常时用户无感；异常时才阻止开始测试。
        if not self._check_calibration_before_start():
            return

        """
        V13：直接启动录制器，但分析服务保持常驻。
        不做摄像头检查，不做系统自检；摄像头由 recorder.py 自己处理。
        """

        # V45：开始测试前轻量清理旧残留。
        self._run_quick_cleanup_before_test()

        remove_shutdown_flag()

        # 只做最基础的文件存在检查，避免点了没反应。
        if not self._check_script(ANALYZER_SCRIPT, "analyzer_service.py"):
            return
        if not self._check_script(RECORDER_SCRIPT, "recorder.py"):
            return
        if not self._check_script(VIEWER_SCRIPT, "result_viewer.py"):
            return

        # 分析服务只启动一次；已经运行就复用，不再重复加载 YOLO。
        if not is_running(self.analyzer_proc):
            self._set_header_status("正在启动分析服务...", "#facc15")
            self.analyzer_proc = self._start_script_hidden_with_log(ANALYZER_SCRIPT, "分析服务")
            delay_ms = 3000
        else:
            delay_ms = 500

        # 开始新测试前关闭旧结果窗口，避免挡住录制器。
        kill_process_tree(self.viewer_proc, "结果窗口")
        self.viewer_proc = None

        latest_report = find_latest_report()
        latest_video = find_latest_video_file()
        self.session_report_baseline = file_mtime(latest_report) if latest_report else 0.0
        self.session_video_baseline = file_mtime(latest_video) if latest_video else 0.0
        self.last_handled_video_key = None
        self.last_analysis_status_done_epoch = 0.0

        self.starting_full_system = True
        self.starting_recorder = True
        self._set_header_status("正在打开录制界面...", "#facc15")

        self.root.after(delay_ms, self._start_recorder_after_analyzer)

    def _start_recorder_after_analyzer(self):
        if self.closing:
            self.starting_full_system = False
            self.starting_recorder = False
            return

        try:
            if is_running(self.recorder_proc):
                self._set_header_status("录制界面已打开", "#22c55e")
                self.focus_recorder_window()
                return

            self.recorder_proc = self._start_script_hidden_with_log(RECORDER_SCRIPT, "录制器")
            if self.recorder_proc is None:
                self._set_header_status("录制器启动失败，请检查 recorder.py", "#ef4444")
                return

            self._set_header_status("录制器已启动，请完成测试录制", "#22c55e")

            self._start_monitor_recorder()
            self._start_monitor_result()

            self.root.after(1200, self.focus_recorder_window)
            self.root.after(2600, self.focus_recorder_window)
        finally:
            self.starting_full_system = False
            self.starting_recorder = False

    def start_result_viewer_manual(self):
        if not self._guard_action("start_result_viewer_manual", 1000):
            return
        remove_shutdown_flag()
        self.start_result_viewer(auto=False)

    def start_result_viewer(self, auto=True):
        if self.starting_viewer:
            self._set_header_status("正在打开分析报告，请稍候...", "#facc15")
            return self.viewer_proc

        if is_running(self.viewer_proc):
            bring_window_to_front_by_keywords(["立定跳远", "分析结果"])
            return self.viewer_proc

        self.starting_viewer = True
        try:
            self.viewer_proc = self._start_script_hidden_with_log(VIEWER_SCRIPT, "结果窗口")

            if auto:
                self._set_header_status("分析结果已生成，正在打开报告", "#22c55e")
            else:
                self._set_header_status("已打开历史结果窗口", "#22c55e")

            return self.viewer_proc
        finally:
            self.root.after(1500, lambda: setattr(self, "starting_viewer", False))

    def show_delete_results_dialog(self):
        """
        兼容旧按钮名：现在不再弹新窗口，直接切换到主界面内的删除结果页面。
        """
        self.show_delete_results_page()

    def show_delete_results_page(self):
        """
        V45：删除分析结果页面。
        - Treeview 文件夹式选择
        - 时间列与名称列加宽对齐
        - 一行白、一行浅灰
        - 全部删除移到右上角
        - 底部按钮缩小，不再横向撑满
        """
        if not self._guard_action("delete_results_page", 600):
            return

        self._clear_content()

        page = tk.Frame(self.content, bg="white", highlightthickness=1, highlightbackground="#d8dee9")
        page.pack(fill=tk.BOTH, expand=True)

        # 顶部标题栏
        top = tk.Frame(page, bg="white", height=78)
        top.pack(fill=tk.X, padx=34, pady=(24, 8))
        top.pack_propagate(False)

        tk.Label(
            top,
            text="删除分析结果",
            font=(self.font_family, 30, "bold"),
            bg="white",
            fg="#0f172a",
        ).place(x=0, rely=0.5, anchor="w")

        # “全部删除”放到右上角，不再放在底部。
        def delete_all_from_top():
            count = len(list_analysis_result_dirs())
            if count <= 0:
                messagebox.showinfo("删除分析结果", "当前没有可删除的分析结果。")
                return

            if not messagebox.askyesno(
                "确认全部删除",
                f"确定删除全部 {count} 个历史分析结果吗？\n\n"
                "删除后不可恢复；不会删除代码、标定文件或摄像头设置。"
            ):
                return

            removed = delete_all_analysis_results()
            self._set_header_status(f"已删除全部历史分析结果：{removed} 个", "#22c55e")
            if self.footer_label is not None:
                self.footer_label.config(text=f"已删除全部历史分析结果：{removed} 个。")
            self.show_delete_results_page()

        tk.Button(
            top,
            text="全部删除",
            font=(self.font_family, 17, "bold"),
            bg="#dc2626",
            fg="white",
            activebackground="#b91c1c",
            activeforeground="white",
            relief=tk.RAISED,
            bd=5,
            width=14,
            height=1,
            cursor="hand2",
            command=delete_all_from_top,
        ).pack(side=tk.RIGHT, pady=10)

        # 旧结果在上，新结果在下。
        result_dirs = list(reversed(list_analysis_result_dirs()))

        # 中间列表区域
        content = tk.Frame(page, bg="white")
        content.pack(fill=tk.BOTH, expand=True, padx=34, pady=(4, 14))
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=1)

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            "DeleteResults.Treeview",
            font=(self.font_family, 13),
            rowheight=38,
            background="white",
            fieldbackground="white",
            borderwidth=0,
            relief="flat",
        )
        style.configure(
            "DeleteResults.Treeview.Heading",
            font=(self.font_family, 12, "bold"),
            background="#f1f5f9",
            foreground="#334155",
            relief="flat",
            padding=(8, 8),
        )
        style.map(
            "DeleteResults.Treeview",
            background=[("selected", "#2563eb")],
            foreground=[("selected", "white")],
        )

        list_frame = tk.Frame(content, bg="white", highlightthickness=1, highlightbackground="#d8dee9")
        list_frame.grid(row=0, column=0, sticky="nsew")
        list_frame.grid_rowconfigure(0, weight=1)
        list_frame.grid_columnconfigure(0, weight=1)

        tree = ttk.Treeview(
            list_frame,
            columns=("time", "gap", "name"),
            show="headings",
            selectmode="extended",
            style="DeleteResults.Treeview",
        )
        tree.heading("time", text="时间", anchor="w")
        tree.heading("gap", text="", anchor="center")
        tree.heading("name", text="分析结果名称", anchor="w")

        # 时间列加宽，增加一个小间隔列，避免时间和文件名挤在一起。
        tree.column("time", width=270, minwidth=260, stretch=False, anchor="w")
        tree.column("gap", width=18, minwidth=18, stretch=False, anchor="center")
        tree.column("name", width=920, minwidth=500, stretch=True, anchor="w")

        ybar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=ybar.set)

        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")

        # 一白一灰，减少两条结果之间粘在一起的感觉。
        tree.tag_configure("oddrow", background="#ffffff")
        tree.tag_configure("evenrow", background="#f3f6fa")

        item_to_path = {}

        if not result_dirs:
            tree.insert("", "end", iid="__empty__", values=("", "", "当前没有可删除的历史分析结果"), tags=("oddrow",))
        else:
            for idx, p in enumerate(result_dirs):
                try:
                    mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))
                except Exception:
                    mtime = ""

                iid = f"item_{idx}"
                tag = "evenrow" if idx % 2 else "oddrow"
                tree.insert("", "end", iid=iid, values=(mtime, "", p.name), tags=(tag,))
                item_to_path[iid] = p

        # 文件夹式选择体验：单击、Ctrl、Shift、拖拽都支持。
        drag_state = {"active": False}

        def on_tree_press(event):
            row = tree.identify_row(event.y)
            if not row or row == "__empty__":
                return
            drag_state["active"] = True

        def on_tree_motion(event):
            if not drag_state.get("active"):
                return
            row = tree.identify_row(event.y)
            if row and row != "__empty__":
                try:
                    tree.selection_add(row)
                except Exception:
                    pass

        def on_tree_release(_event=None):
            drag_state["active"] = False

        tree.bind("<ButtonPress-1>", on_tree_press, add="+")
        tree.bind("<B1-Motion>", on_tree_motion, add="+")
        tree.bind("<ButtonRelease-1>", on_tree_release, add="+")

        def open_selected_result(_event=None):
            try:
                sel = tree.selection()
                if not sel:
                    return
                p = item_to_path.get(sel[0])
                if p:
                    open_folder(p)
            except Exception:
                pass

        tree.bind("<Double-1>", open_selected_result, add="+")

        # 底部按钮：不再无脑放大，只保留合适大小。
        bottom = tk.Frame(page, bg="white")
        bottom.pack(fill=tk.X, padx=34, pady=(0, 24))

        def get_selected_paths():
            paths = []
            try:
                for iid in tree.selection():
                    p = item_to_path.get(iid)
                    if p:
                        paths.append(p)
            except Exception:
                pass
            return paths

        def delete_selected():
            paths = get_selected_paths()
            if not paths:
                messagebox.showwarning("未选择结果", "请先选择要删除的分析结果。")
                return

            names = [p.name for p in paths]
            msg = "确定删除选中的分析结果吗？\n\n" + "\n".join(names[:8])
            if len(names) > 8:
                msg += f"\n……等 {len(names)} 个结果"

            if not messagebox.askyesno("确认删除", msg):
                return

            removed = 0
            for p in paths:
                try:
                    if delete_analysis_result_dir(p):
                        removed += 1
                except Exception:
                    pass

            self._set_header_status(f"已删除 {removed} 个分析结果", "#22c55e")
            if self.footer_label is not None:
                self.footer_label.config(text=f"已删除 {removed} 个历史分析结果。")
            self.show_delete_results_page()

        tk.Button(
            bottom,
            text="返回主界面",
            font=(self.font_family, 16, "bold"),
            bg="#334155",
            fg="white",
            activebackground="#1e293b",
            activeforeground="white",
            relief=tk.RAISED,
            bd=5,
            width=16,
            height=1,
            cursor="hand2",
            command=self.show_home_page,
        ).pack(side=tk.LEFT, padx=(0, 14), pady=2)

        tk.Button(
            bottom,
            text="删除",
            font=(self.font_family, 16, "bold"),
            bg="#f59e0b",
            fg="white",
            activebackground="#d97706",
            activeforeground="white",
            relief=tk.RAISED,
            bd=5,
            width=14,
            height=1,
            cursor="hand2",
            command=delete_selected,
        ).pack(side=tk.LEFT, pady=2)

    def manual_cleanup_files_from_ui(self):
        """
        兼容旧按钮名：现在改为删除分析结果页面。
        """
        self.show_delete_results_page()

    def _run_startup_cleanup(self):
        """
        启动后自动清理旧文件。
        不弹窗，不增加用户操作。
        """
        def worker():
            summary = cleanup_old_system_files(startup=True)

            # V45：把旧日志转换为 utf-8-sig，减少中文乱码。
            try:
                summary["logs_bom_rewritten"] = rewrite_existing_logs_with_bom()
            except Exception:
                summary["logs_bom_rewritten"] = 0

            try:
                self.ui_queue.put(("cleanup_done", summary))
            except Exception:
                pass

        try:
            threading.Thread(target=worker, daemon=True).start()
        except Exception:
            pass

    def _run_quick_cleanup_before_test(self):
        """
        开始测试前做一次轻量清理。
        不删除用户报告，只处理残留临时视频和旧日志。
        """
        try:
            cleanup_old_system_files(startup=False)
        except Exception:
            pass

    def _guard_action(self, key, ms=900):
        """
        通用按钮防连点。
        正常用户单击不受影响；连续狂点时只响应第一次。
        """
        try:
            now = time.time() * 1000.0
            until = float(self.action_guard_until.get(key, 0.0))
            if now < until:
                return False
            self.action_guard_until[key] = now + float(ms)
            return True
        except Exception:
            return True

    def _show_calibration_error(self, message):
        """
        标定异常才提示；正常时用户完全无感。
        """
        try:
            self._set_header_status("垫子标定异常", "#ef4444")
        except Exception:
            pass

        try:
            messagebox.showwarning(
                "垫子标定异常",
                str(message or "垫子标定异常，请重新进行垫子标定后再开始测试。")
            )
        except Exception:
            pass

    def _check_calibration_before_start(self):
        """
        开始测试前的隐形标定检查。
        正常不弹窗、不增加用户步骤。
        """
        ok, msg = check_mat_calibration_config()
        if ok:
            return True

        self._show_calibration_error(msg)
        return False

    def restart_recorder_window(self):
        """
        一体机现场兜底：
        如果摄像头界面卡死、按键按钮都不响应，不必退出整个系统。
        直接强制关闭 recorder.py，然后重新打开录制界面。
        """
        if not self._guard_action("restart_recorder_window", 1800):
            return

        if self.restarting_recorder:
            self._set_header_status("正在重启录制界面，请稍候...", "#facc15")
            return

        self.restarting_recorder = True
        self._set_header_status("正在重启录制界面...", "#facc15")

        try:
            kill_process_tree(self.recorder_proc, "录制器")
        except Exception:
            pass
        self.recorder_proc = None

        try:
            kill_recorder_python_script_only()
        except Exception:
            pass

        def start_again():
            try:
                remove_shutdown_flag()
                if not is_running(self.analyzer_proc):
                    self.ensure_analyzer_service_running()

                if not self._check_script(RECORDER_SCRIPT, "recorder.py"):
                    return

                if is_running(self.recorder_proc):
                    self.focus_recorder_window()
                    self._set_header_status("录制界面已打开", "#22c55e")
                    return

                self.recorder_proc = self._start_script_hidden_with_log(RECORDER_SCRIPT, "录制器")
                self._start_monitor_recorder()
                self.root.after(1200, self.focus_recorder_window)
                self._set_header_status("录制界面已重启", "#22c55e")
            finally:
                self.restarting_recorder = False

        self.root.after(1200, start_again)

    def focus_recorder_window(self):
        if not self._guard_action("focus_recorder_window", 350):
            return
        ok = bring_window_to_front_by_keywords(["立定跳远录制器"])
        if not ok:
            ok = bring_window_to_front_by_keywords(["Recorder"])

        if ok:
            self._set_header_status("已返回录制界面", "#22c55e")
        else:
            self._set_header_status("未找到录制器窗口", "#facc15")

    # --------------------------------------------------------
    # 监控录制器关闭
    # --------------------------------------------------------
    def _start_monitor_recorder(self):
        if self.monitoring_recorder or not is_running(self.recorder_proc):
            return

        self.monitoring_recorder = True
        threading.Thread(target=self._monitor_recorder_loop, daemon=True).start()

    def _monitor_recorder_loop(self):
        try:
            while not self.closing and is_running(self.recorder_proc):
                time.sleep(0.5)
            if self.closing:
                return
            self.ui_queue.put(("recorder_closed", None))
        finally:
            self.monitoring_recorder = False

    def _on_recorder_closed(self):
        """
        V13：录制器关闭不再停止 analyzer_service。
        分析服务继续常驻，下一次测试不用重新加载 YOLO 模型。
        真正退出系统时再统一关闭后台服务。
        """
        self.recorder_proc = None
        self._set_header_status("录制界面已关闭，分析服务保持后台运行", "#facc15")
        self._refresh_process_status()

    def _read_analysis_status(self):
        try:
            if not ANALYSIS_STATUS_FILE.exists():
                return None
            return json.loads(ANALYSIS_STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _try_open_result_from_analysis_status(self):
        """
        V17：只有 analyzer_service 明确给出 report_path，并且该报告文件真实存在，
        才打开结果窗口。

        不再因为 done/failed 或“暂无成绩”提前启动 result_viewer。
        """
        data = self._read_analysis_status()
        if not data:
            return False

        state = str(data.get("state", "")).strip().lower()
        if state != "done":
            return False

        updated = float(data.get("updated_at_epoch", 0) or 0)
        if updated <= 0 or updated <= self.last_analysis_status_done_epoch:
            return False

        report_path_text = str(data.get("report_path", "")).strip()
        if not report_path_text:
            return False

        report_path = Path(report_path_text)
        if not report_path.exists():
            return False

        r_mtime = file_mtime(report_path)
        if r_mtime <= self.session_report_baseline + 1:
            return False

        self.last_analysis_status_done_epoch = updated
        self.session_report_baseline = r_mtime

        self._set_header_status("分析报告已生成，正在打开报告...", "#22c55e")
        self.start_result_viewer(auto=True)
        return True


    def _start_monitor_result(self):
        if self.monitoring_result:
            return
        self.monitoring_result = True
        threading.Thread(target=self._monitor_result_loop, daemon=True).start()

    def _monitor_result_loop(self):
        """
        V17：监控结果时不再打开空白 result_viewer。
        优先看 analyzer_service 的 report_path；其次直接看新报告文件。
        没有真实报告文件，就一直不弹分析报告窗口。
        """
        try:
            while not self.closing and is_running(self.recorder_proc):
                time.sleep(0.25)

                if self._try_open_result_from_analysis_status():
                    continue

                latest_report = find_latest_report()
                r_mtime = file_mtime(latest_report) if latest_report else 0.0

                if latest_report and r_mtime > self.session_report_baseline + 1:
                    self.session_report_baseline = r_mtime
                    self.ui_queue.put(("result_ready", None))
                    continue

        finally:
            self.monitoring_result = False

    def _on_result_ready(self):
        self.start_result_viewer(auto=True)

    # --------------------------------------------------------
    # 停止 / 退出
    # --------------------------------------------------------
    def stop_child_processes(self):
        create_shutdown_flag()

        kill_process_tree(self.camera_setup_proc, "机位工具")
        self.camera_setup_proc = None

        kill_process_tree(self.viewer_proc, "结果窗口")
        self.viewer_proc = None

        kill_process_tree(self.recorder_proc, "录制器")
        self.recorder_proc = None

        kill_process_tree(self.analyzer_proc, "分析服务")
        self.analyzer_proc = None

    def exit_system(self):
        if not self._guard_action("exit_system", 1500):
            return

        """
        V14：快速退出。
        点击“退出系统”后主控面板立即关闭；
        录制器、结果窗口、分析服务在后台线程中清理，避免界面卡几秒。
        """
        if self.closing:
            return

        self.closing = True

        try:
            self._set_header_status("正在退出系统...", "#facc15")
        except Exception:
            pass

        # 先写 shutdown.flag，让 analyzer_service 自己知道要退出。
        try:
            create_shutdown_flag()
        except Exception:
            pass

        procs = [
            (self.viewer_proc, "结果窗口"),
            (self.recorder_proc, "录制器"),
            (self.camera_setup_proc, "机位工具"),
            (self.analyzer_proc, "分析服务"),
        ]

        def cleanup_background():
            for proc, name in procs:
                try:
                    kill_process_tree(proc, name)
                except Exception:
                    pass

            # 兜底：如果某些窗口不是由当前主控面板记录的 proc 启动，
            # 也通过脚本名把本系统相关 Python 进程关掉。
            try:
                kill_known_system_python_scripts()
            except Exception:
                pass

        try:
            threading.Thread(target=cleanup_background, daemon=True).start()
        except Exception:
            # 如果线程启动失败，就不等待，直接关闭主界面。
            pass

        # 立即关闭主控面板，避免用户感觉卡住。
        try:
            self.root.after(80, self.root.destroy)
        except Exception:
            try:
                self.root.destroy()
            except Exception:
                pass


    def _poll_ui_queue(self):
        try:
            while True:
                event, data = self.ui_queue.get_nowait()
                if event == "recorder_closed":
                    self._on_recorder_closed()
                elif event == "result_ready":
                    self._on_result_ready()
                elif event == "cleanup_done":
                    # 后台清理完成不弹窗，只在底部状态栏轻量显示一次。
                    try:
                        total = sum(int(v or 0) for v in (data or {}).values())
                        if total > 0 and self.footer_label is not None:
                            self.footer_label.config(text=f"系统已自动清理 {total} 个旧临时文件。")
                    except Exception:
                        pass
                elif event == "manual_cleanup_done":
                    try:
                        total = sum(int(v or 0) for v in (data or {}).values())
                        self._set_header_status("旧文件清理完成", "#22c55e")
                        if self.footer_label is not None:
                            self.footer_label.config(text=f"已清理 {total} 个旧临时文件。用户版报告、结果文件夹和标定文件不会被删除。")
                        messagebox.showinfo(
                            "清理完成",
                            f"旧文件清理完成。\n\n本次共清理：{total} 个文件。\n\n用户版报告、结果文件夹、标定文件和代码文件不会被删除；旧空文件夹和 failed_videos 旧目录会被清理。"
                        )
                    except Exception:
                        pass
        except queue.Empty:
            pass

        if not self.closing:
            self.root.after(500, self._poll_ui_queue)

    def _refresh_process_status(self):
        if self.closing:
            return

        if self.camera_setup_proc is not None and self.camera_setup_proc.poll() is not None:
            self.camera_setup_proc = None

        analyzer = "运行中" if is_running(self.analyzer_proc) else "未启动"
        recorder = "运行中" if is_running(self.recorder_proc) else "未启动"
        viewer = "运行中" if is_running(self.viewer_proc) else "未启动"
        camera_setup = "运行中" if is_running(self.camera_setup_proc) else "未启动"

        system_status = "运行中" if any([
            is_running(self.analyzer_proc),
            is_running(self.recorder_proc),
            is_running(self.viewer_proc),
            is_running(self.camera_setup_proc),
        ]) else "待机"

        camera_source = load_camera_source_text()

        if self.status_box is not None:
            self.status_box.config(
                text=(
                    f"系统状态：{system_status}\n\n"
                    f"分析服务：{analyzer}\n"
                    f"录制界面：{recorder}\n"
                    f"结果窗口：{viewer}\n"
                    f"机位校准：{camera_setup}\n\n"
                    f"USB摄像头编号：{camera_source}"
                )
            )

        try:
            self.root.after(1000, self._refresh_process_status)
        except Exception:
            pass


def main():
    root = tk.Tk()
    app = MainLauncher(root)
    root.mainloop()


if __name__ == "__main__":
    main()
