# -*- coding: utf-8 -*-
"""
立定跳远 Web 一体机版 - 第 3 步
功能：
1. C922 摄像头 Web 预览
2. 网页开始录制 / 停止录制
3. 停止后保存视频到 incoming_videos
4. 自动启动 analyzer_service.py
5. 自动等待分析结果，并在网页显示最新报告

说明：
- analyzer.py / distance_meter.py 不改。
- 继续复用你原来的 analyzer_service.py 监控 incoming_videos 的流程。
"""

import os
import json
import time
import re
import subprocess
import threading
import shutil
import urllib.parse
import queue
import hashlib

import cv2
import numpy as np
from pathlib import Path
from typing import Generator, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles


# ============================================================
# 路径配置
# ============================================================
APP_ROOT = Path(__file__).resolve().parent.parent

env_root = os.environ.get("JUMPING_SYSTEM_ROOT", "").strip()
if env_root:
    SYSTEM_ROOT = Path(env_root).resolve()
elif APP_ROOT.name.lower().startswith("jumping_web_step"):
    SYSTEM_ROOT = APP_ROOT.parent
else:
    SYSTEM_ROOT = APP_ROOT

PROJECT_ROOT = SYSTEM_ROOT
CODE_DIR = SYSTEM_ROOT / "code"
CONFIG_DIR = SYSTEM_ROOT / "config"
OUTPUT_DIR = SYSTEM_ROOT / "output"
INCOMING_DIR = SYSTEM_ROOT / "incoming_videos"
INPUT_DIR = SYSTEM_ROOT / "input_videos"
RECORDING_TEMP_DIR = SYSTEM_ROOT / "recording_temp"
RECORDING_JOBS_DIR = SYSTEM_ROOT / "recording_jobs"
LOG_DIR = SYSTEM_ROOT / "logs"
STATUS_DIR = SYSTEM_ROOT / "status"
SHUTDOWN_FLAG = SYSTEM_ROOT / "shutdown.flag"
LATEST_RESULT_FILE = STATUS_DIR / "latest_result.json"
OUTPUT_LATEST_RESULT_FILE = OUTPUT_DIR / "latest_result.json"
# v30：无效测试视频也保留。
# analyzer_service 可能把 incoming_videos 里的原视频移动/归档；
# 这里在停止录制后立即备份一份到 output/录制视频备份，
# 即使后续分析无效、没有成绩，也能找回本次原始视频。
RECORDING_ARCHIVE_DIR = OUTPUT_DIR / "录制视频备份"
LAST_RECORDING_BACKUP_FILE = STATUS_DIR / "last_recording_backup.json"

WEB_FRONTEND_DIR = APP_ROOT / "web_frontend"
if not WEB_FRONTEND_DIR.exists():
    WEB_FRONTEND_DIR = SYSTEM_ROOT / "web_frontend"

CAMERA_CONFIG = CONFIG_DIR / "camera_config.json"
MAT_CONFIG_FILE = CONFIG_DIR / "mat_config.json"
MAT_CONFIG_BACKUP_FILE = CONFIG_DIR / "mat_config_backup.json"
CALIBRATION_DIR = SYSTEM_ROOT / "calibration"
MANUAL_CALIBRATION_FRAME = CALIBRATION_DIR / "manual_calibration_frame.jpg"
EMPTY_MAT_IMAGE = CALIBRATION_DIR / "empty_mat.jpg"
MANUAL_CALIBRATION_CHECK = CALIBRATION_DIR / "manual_calibration_check.jpg"
APRILTAG_DETECT_CHECK = CALIBRATION_DIR / "apriltag_detect_check.jpg"
APRILTAG_DETECT_FRAME = CALIBRATION_DIR / "apriltag_detect_preview.jpg"
MAT_CONFIG_SELF_CHECK_JSON = CALIBRATION_DIR / "mat_config_self_check.json"
MAT_CONFIG_SELF_CHECK_IMAGE = CALIBRATION_DIR / "mat_config_self_check.jpg"
CALIBRATION_HISTORY_DIR = CALIBRATION_DIR / "history"
ANALYZER_SERVICE_SCRIPT = CODE_DIR / "analyzer_service.py"
WEB_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv"}

for d in [CONFIG_DIR, OUTPUT_DIR, INCOMING_DIR, RECORDING_TEMP_DIR, RECORDING_JOBS_DIR, LOG_DIR, STATUS_DIR, CALIBRATION_DIR, CALIBRATION_HISTORY_DIR, RECORDING_ARCHIVE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEFAULT_DSHOW_CAMERA_NAME = "c922 Pro Stream Webcam"
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 60
APRILTAG_PHOTO_WIDTH = 1920
APRILTAG_PHOTO_HEIGHT = 1080
APRILTAG_PHOTO_FPS_LIST = [5, 10, 15, 30]
APRILTAG_CAPTURE_FRAME_COUNT = 10
APRILTAG_COMPLETE_CACHE_SECONDS = 20.0

# v21：录制速度修正。
# 录制帧来自网页 MJPEG 预览流，浏览器/网络管线有时只能稳定消费约 30fps。
# 旧版仍按 60fps 写入 MP4，就会出现“播放速度约 2 倍”的现象。
# 停止录制时用 实际写入帧数 / 实际录制时长 估算真实 fps，必要时重写时间戳。
RECORD_SPEED_FIX_ENABLE = True
RECORD_SPEED_FIX_MIN_DIFF_RATIO = 0.10
RECORD_SPEED_FIX_MIN_FRAMES = 12
RECORD_SPEED_FIX_MIN_FPS = 8.0
RECORD_SPEED_FIX_MAX_FPS = 90.0

# v27：录制清晰度修复。
# 之前没有显式设置 CRF，FFmpeg/libx264 会使用默认约 CRF 23；
# 再经过速度修正二次编码后，画面容易明显变糊。
# 立定跳远每段视频较短，优先保证清晰度，文件稍大可以接受。
RECORD_ENCODE_CRF = 12
RECORD_ENCODE_PRESET = "fast"

# v29：录制方式回到 Tkinter recorder.py 的路线。
# 不再把 MJPEG 先封装再用 H.264/CRF 转码，而是：
# C922 MJPEG -> 后台队列 -> cv2.VideoWriter(mp4v)。
# 这样更接近旧 Tkinter 版清晰录制效果，也避免 Web 结果页刚出现视频但成绩/报告还没写完。
RECORD_RAW_CONTAINER_EXT = ".raw.mkv"
WEB_RECORD_MODE = "backend_camera_hub_ffmpeg_mjpeg_pipe_v34"
# v32：摄像头采集与浏览器预览解耦。后台线程全速读取 C922 MJPEG，录制队列不再受网页刷新/预览速度影响。
RECORD_QUEUE_MAXSIZE = 2400
PREVIEW_STREAM_MAX_FPS = 30
CAMERA_STARTUP_WAIT_SECONDS = 3.5
MAX_RECORD_SECONDS = 20.0


# ============================================================
# Python 工具
# ============================================================
def find_python_exe() -> str:
    candidates = [
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        Path(os.sys.executable),
    ]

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
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONWARNINGS"] = "ignore::SyntaxWarning"
    env["OPENCV_LOG_LEVEL"] = "ERROR"
    env["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    return env


# ============================================================
# FastAPI
# ============================================================
app = FastAPI(title="Standing Long Jump Web Kiosk", version="step8-v62-apriltag-hq-snapshot-keep-manual")

if not WEB_FRONTEND_DIR.exists():
    raise RuntimeError(f"Web 前端目录不存在：{WEB_FRONTEND_DIR}")

app.mount("/static", StaticFiles(directory=str(WEB_FRONTEND_DIR)), name="static")


@app.middleware("http")
async def no_cache_static_pages(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.on_event("startup")
def on_startup():
    start_analyzer_service()


@app.on_event("shutdown")
def on_shutdown():
    stop_analyzer_service()
    stop_recording_process_silently()
    try:
        stop_active_camera_process("server shutdown")
    except Exception:
        pass


@app.get("/")
def index():
    index_path = WEB_FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail=f"index.html 不存在：{index_path}")
    return FileResponse(str(index_path))


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/status")
def api_status():
    return {
        "ok": True,
        "project_root": str(PROJECT_ROOT),
        "web_app_root": str(APP_ROOT),
        "web_frontend_dir": str(WEB_FRONTEND_DIR),
        "camera_name": get_camera_name(),
        "camera_devices": list_dshow_video_devices(),
        "ffmpeg": find_ffmpeg() or "",
        "python": PYTHON_EXE,
        "output_dir": str(OUTPUT_DIR),
        "incoming_dir": str(INCOMING_DIR),
        "analyzer_service": get_analyzer_service_status(),
        "shutdown_flag_exists": SHUTDOWN_FLAG.exists(),
        "recording": get_recording_status(),
        "analysis": get_analysis_status_data(),
        "record_archive_dir": str(RECORDING_ARCHIVE_DIR),
        "record_quality": {
            "mode": WEB_RECORD_MODE,
            "crf": RECORD_ENCODE_CRF,
            "preset": RECORD_ENCODE_PRESET,
            "width": DEFAULT_WIDTH,
            "height": DEFAULT_HEIGHT,
            "fps": DEFAULT_FPS,
            "max_record_seconds": MAX_RECORD_SECONDS,
        },
        "message": "Web 后端运行正常",
    }


# ============================================================
# FFmpeg 工具
# ============================================================
def run_cmd(cmd: List[str], timeout: int = 6) -> str:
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
        return (p.stdout or "") + "\n" + (p.stderr or "")
    except Exception as e:
        return str(e)


def is_modern_ffmpeg(path: Path) -> bool:
    try:
        low = str(path).lower().replace("\\", "/")
        if "anaconda" in low or "miniconda" in low or "/conda" in low:
            return False

        text = run_cmd([str(path), "-version"], timeout=4).lower()
        if "ffmpeg version" not in text:
            return False
        if "n-55702" in text or "copyright (c) 2000-2013" in text:
            return False
        return True
    except Exception:
        return False


def find_ffmpeg() -> str:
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

    for c in candidates:
        if is_modern_ffmpeg(Path(c)):
            return c

    return ""


def list_dshow_video_devices() -> List[str]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return []

    text = run_cmd([
        ffmpeg,
        "-hide_banner",
        "-list_devices", "true",
        "-f", "dshow",
        "-i", "dummy",
    ], timeout=8)

    devices = []
    in_video_section = False

    for line in text.splitlines():
        low = line.lower()

        if "directshow video devices" in low:
            in_video_section = True
            continue

        if "directshow audio devices" in low:
            in_video_section = False
            continue

        if not in_video_section:
            continue

        m = re.search(r'"([^"]+)"', line)
        if not m:
            continue

        name = m.group(1).strip()
        if not name:
            continue

        if name.startswith("@device_"):
            continue

        if name not in devices:
            devices.append(name)

    return devices


def get_camera_name() -> str:
    configured = ""

    try:
        if CAMERA_CONFIG.exists():
            data = json.loads(CAMERA_CONFIG.read_text(encoding="utf-8"))
            configured = str(data.get("dshow_device_name", "")).strip()
    except Exception:
        configured = ""

    if configured and "droidcam" not in configured.lower():
        return configured

    devices = list_dshow_video_devices()

    for name in devices:
        if "c922" in name.lower():
            return name

    for name in devices:
        low = name.lower()
        if ("logitech" in low or "webcam" in low) and "droidcam" not in low:
            return name

    if configured:
        return configured

    return DEFAULT_DSHOW_CAMERA_NAME


# ============================================================
# analyzer_service 管理
# ============================================================
analyzer_proc = None
analyzer_log_file_handle = None
analyzer_last_error = ""


def start_analyzer_service():
    global analyzer_proc, analyzer_log_file_handle, analyzer_last_error

    if analyzer_proc is not None and analyzer_proc.poll() is None:
        return True

    if not ANALYZER_SERVICE_SCRIPT.exists():
        analyzer_last_error = f"找不到 analyzer_service.py：{ANALYZER_SERVICE_SCRIPT}"
        print("[WebAnalyzer]", analyzer_last_error, flush=True)
        return False

    try:
        # Web v9 修复：
        # 旧 Tkinter 主程序退出时可能会留下 shutdown.flag。
        # analyzer_service.py 一看到这个文件就会立刻退出，导致网页一直“正在分析”。
        # 所以每次启动分析服务前必须先删除它。
        try:
            if SHUTDOWN_FLAG.exists():
                SHUTDOWN_FLAG.unlink()
                print(f"[WebAnalyzer] 已删除旧 shutdown.flag：{SHUTDOWN_FLAG}", flush=True)
        except Exception as e:
            print(f"[WebAnalyzer] 删除 shutdown.flag 失败，但继续尝试启动：{e}", flush=True)

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / "web_analyzer_service.log"
        analyzer_log_file_handle = open(log_path, "a", encoding="utf-8", errors="ignore")

        analyzer_log_file_handle.write("\n\n================ WEB START ANALYZER SERVICE V10_KEEP_REPORTS ================\n")
        analyzer_log_file_handle.flush()

        analyzer_proc = subprocess.Popen(
            [PYTHON_EXE, str(ANALYZER_SERVICE_SCRIPT)],
            cwd=str(PROJECT_ROOT),
            env=base_env(),
            stdout=analyzer_log_file_handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )

        analyzer_last_error = ""
        print(f"[WebAnalyzer] analyzer_service 已启动，PID={analyzer_proc.pid}", flush=True)
        return True

    except Exception as e:
        analyzer_last_error = f"启动 analyzer_service 失败：{e}"
        print("[WebAnalyzer]", analyzer_last_error, flush=True)
        return False


def stop_analyzer_service():
    global analyzer_proc, analyzer_log_file_handle

    if analyzer_proc is not None:
        try:
            if analyzer_proc.poll() is None:
                analyzer_proc.terminate()
                try:
                    analyzer_proc.wait(timeout=3)
                except Exception:
                    analyzer_proc.kill()
        except Exception:
            pass
        analyzer_proc = None

    if analyzer_log_file_handle is not None:
        try:
            analyzer_log_file_handle.close()
        except Exception:
            pass
        analyzer_log_file_handle = None


def get_analyzer_service_status():
    running = analyzer_proc is not None and analyzer_proc.poll() is None
    return {
        "running": running,
        "pid": analyzer_proc.pid if running else None,
        "script": str(ANALYZER_SERVICE_SCRIPT),
        "exists": ANALYZER_SERVICE_SCRIPT.exists(),
        "last_error": analyzer_last_error,
        "log": str(LOG_DIR / "web_analyzer_service.log"),
        "shutdown_flag_exists": SHUTDOWN_FLAG.exists(),
    }


@app.post("/api/analyzer/restart")
def api_analyzer_restart():
    stop_analyzer_service()
    ok = start_analyzer_service()
    return {"ok": ok, "analyzer_service": get_analyzer_service_status()}


# ============================================================
# 系统关闭
# ============================================================
def _kill_related_project_processes():
    """
    兜底关闭 Jumping System 相关的残留 python / ffmpeg / cmd 进程。
    只按当前项目路径匹配，不会直接 taskkill 所有 python.exe。
    """
    if os.name != "nt":
        return

    try:
        current_pid = os.getpid()
        root = str(PROJECT_ROOT)
        # PowerShell 字符串转义
        root_ps = root.replace("'", "''")
        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-Command",
            (
                "$root = '" + root_ps + "'; "
                "$self = " + str(current_pid) + "; "
                "Get-CimInstance Win32_Process | "
                "Where-Object { $_.ProcessId -ne $self -and $_.CommandLine -and $_.CommandLine.Contains($root) } | "
                "ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } catch {} }"
            ),
        ]
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        pass


def _shutdown_after_response():
    """先让接口返回，再在后台真正退出当前 Web 后端。"""
    time.sleep(0.8)

    try:
        SHUTDOWN_FLAG.write_text("shutdown by web button\n", encoding="utf-8")
    except Exception:
        pass

    try:
        stop_recording_process_silently()
    except Exception:
        pass

    try:
        stop_analyzer_service()
    except Exception:
        pass

    try:
        stop_active_camera_process("system shutdown button")
    except Exception:
        pass

    try:
        _kill_related_project_processes()
    except Exception:
        pass

    time.sleep(0.3)
    os._exit(0)


@app.post("/api/system/shutdown")
def api_system_shutdown():
    threading.Thread(target=_shutdown_after_response, daemon=True).start()
    return {
        "ok": True,
        "message": "正在关闭系统。请等待 2 秒后再确认任务管理器里没有残留 python.exe。",
    }


# ============================================================
# 录制状态
# ============================================================
record_lock = threading.RLock()
recording_active = False

# v34：录制不再用 OpenCV VideoWriter 解码再写入。
# 后台 C922 MJPEG 采集线程会把原始 JPEG 帧直接写入 FFmpeg stdin：
#   C922 MJPEG -> Python 解析 JPEG -> FFmpeg pipe copy 到 MKV -> 停止后离线高清 MP4
# 这样避开 OpenCV/mp4v 写入瓶颈，更接近诊断里 720p60_mjpeg_copy 的效果。
record_proc = None
record_queue = None
record_thread = None
record_stop_event = None
record_raw_path = None
record_tmp_path = None
record_final_path = None
record_started_at = None
record_frame_count = 0
record_dropped_count = 0
record_write_fps = float(DEFAULT_FPS)
record_last_error = ""
record_last_file = ""
record_last_speed_fix = ""
record_last_actual_fps = 0.0
record_last_backup_file = ""
record_calibration_binding = None


analysis_lock = threading.RLock()
analysis_waiting = False
analysis_started_at = 0.0
analysis_video_file = ""
analysis_video_backup_file = ""
analysis_done_folder = ""


def get_recording_status():
    global recording_active, record_started_at, record_frame_count, record_last_error, record_last_file
    global record_last_speed_fix, record_last_actual_fps, record_raw_path, record_tmp_path, record_final_path
    global record_dropped_count, record_write_fps, record_last_backup_file

    with record_lock:
        recording = bool(recording_active)
        elapsed = 0
        if recording and record_started_at:
            elapsed = int(time.time() - record_started_at)

        return {
            "recording": recording,
            "is_recording": recording,  # 兼容旧前端字段
            "elapsed_seconds": elapsed,
            "frame_count": record_frame_count,
            "dropped_count": record_dropped_count,
            "write_fps": round(float(record_write_fps or 0.0), 2),
            "last_error": record_last_error,
            "last_file": record_last_file,
            "last_speed_fix": record_last_speed_fix,
            "last_actual_fps": round(float(record_last_actual_fps or 0.0), 2),
            "raw_temp_file": str(record_raw_path) if record_raw_path else "",
            "temp_file": str(record_tmp_path) if record_tmp_path else "",
            "target_file": str(record_final_path) if record_final_path else "",
            "last_backup_file": record_last_backup_file,
            "record_mode": WEB_RECORD_MODE,
        }


def unique_record_path(folder: Path, filename: str) -> Path:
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


def _decode_jpeg_frame(jpg: bytes):
    if not jpg:
        return None
    arr = np.frombuffer(jpg, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _make_ffmpeg_mjpeg_pipe_writer(fps: float = None):
    """
    v34：创建 FFmpeg 录制进程。
    输入是后台采集线程解析出来的原始 JPEG 帧，FFmpeg 只负责 copy 到 MKV，录制阶段不做 H.264 实时压缩。
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("没有找到可用的新版 ffmpeg.exe，无法录制。")

    fps = float(fps or DEFAULT_FPS)
    ts = time.strftime("%Y%m%d_%H%M%S")
    raw_path = unique_record_path(RECORDING_TEMP_DIR, f"{ts}_web_recording_raw_mjpeg.mkv")
    temp_mp4 = unique_record_path(RECORDING_TEMP_DIR, f"{ts}_web_recording_hq.tmp.mp4")
    final_mp4 = unique_record_path(INCOMING_DIR, f"{ts}_web_jump.mp4")

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel", "warning",
        "-f", "mjpeg",
        "-framerate", str(int(round(fps))),
        "-i", "pipe:0",
        "-an",
        "-c:v", "copy",
        "-f", "matroska",
        str(raw_path),
    ]

    print("[WebRecord] 启动 v34 FFmpeg MJPEG pipe 录制：", " ".join([f'\"{x}\"' if " " in str(x) else str(x) for x in cmd]), flush=True)

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        bufsize=0,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )
    return proc, raw_path, temp_mp4, final_mp4


def _record_worker_loop():
    global record_proc, record_queue, record_stop_event
    global record_frame_count, record_dropped_count, record_last_error

    while True:
        with record_lock:
            q = record_queue
            stop_event = record_stop_event
            proc = record_proc

        should_stop = stop_event is not None and stop_event.is_set()
        try:
            queue_empty = q is None or q.empty()
        except Exception:
            queue_empty = True

        if should_stop and queue_empty:
            break

        try:
            jpg = q.get(timeout=0.1) if q is not None else None
        except queue.Empty:
            continue
        except Exception:
            break

        if not jpg:
            continue

        try:
            with record_lock:
                proc = record_proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                continue
            proc.stdin.write(jpg)
            with record_lock:
                record_frame_count += 1
        except Exception as e:
            with record_lock:
                record_last_error = f"写入 FFmpeg 录制管道失败：{e}"
            break


def start_record_process(calibration_binding=None):
    global recording_active, record_proc, record_queue, record_thread, record_stop_event
    global record_raw_path, record_tmp_path, record_final_path, record_started_at, record_frame_count, record_last_error
    global record_last_speed_fix, record_last_actual_fps, record_dropped_count, record_write_fps
    global record_calibration_binding

    ensure_camera_capture_running()

    first_jpg = None
    wait_start = time.time()
    while time.time() - wait_start < CAMERA_STARTUP_WAIT_SECONDS:
        with camera_frame_lock:
            first_jpg = camera_latest_jpg
            age = time.time() - camera_latest_at if camera_latest_jpg is not None and camera_latest_at else 999
        if first_jpg and age < 2.5:
            break
        time.sleep(0.03)

    if not first_jpg:
        raise RuntimeError("还没有可用的摄像头画面，无法开始录制。请先等待预览画面稳定，或点击重启摄像头。")

    try:
        input_fps = float(camera_input_fps or 0.0)
    except Exception:
        input_fps = 0.0

    # 诊断结果已经证明 C922 的 MJPEG COPY 可以到 60fps；这里优先按 60fps 写入时间戳。
    # 如果实际写入不足 60，停止时会按真实帧数/时长用 setpts 修正播放速度。
    fps = float(DEFAULT_FPS)

    proc, raw_path, temp_mp4, final_mp4 = _make_ffmpeg_mjpeg_pipe_writer(fps)

    q = queue.Queue(maxsize=RECORD_QUEUE_MAXSIZE)
    stop_event = threading.Event()

    with record_lock:
        record_proc = proc
        record_queue = q
        record_stop_event = stop_event
        record_raw_path = raw_path
        record_tmp_path = temp_mp4
        record_final_path = final_mp4
        record_started_at = time.time()
        record_frame_count = 0
        record_dropped_count = 0
        record_last_error = ""
        record_last_speed_fix = f"v34原始MJPEG管道录制：目标fps={fps:.1f}, camera_input_fps={input_fps:.1f}"
        record_last_actual_fps = input_fps
        globals()["record_last_backup_file"] = ""
        record_write_fps = fps
        record_calibration_binding = dict(calibration_binding or {})
        record_calibration_binding["recording_started_at_epoch"] = float(record_started_at)
        record_calibration_binding["recording_started_at"] = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(record_started_at)
        )
        recording_active = True

    try:
        q.put_nowait(first_jpg)
    except Exception:
        pass

    t = threading.Thread(target=_record_worker_loop, daemon=True)
    with record_lock:
        record_thread = t
    t.start()

    print(f"[WebRecord] 开始 v34 原始MJPEG管道录制：{raw_path}, target_fps={fps:.1f}, input_fps={input_fps:.1f}", flush=True)


def write_record_frame(jpg: bytes):
    global record_queue, record_dropped_count

    with record_lock:
        if not recording_active or record_queue is None:
            return
        q = record_queue

    try:
        q.put_nowait(jpg)
    except queue.Full:
        # 队列满时丢掉最旧帧，尽量保留最新动作，避免后台完全卡死。
        try:
            q.get_nowait()
            q.put_nowait(jpg)
        except Exception:
            pass
        with record_lock:
            record_dropped_count += 1
    except Exception as e:
        with record_lock:
            globals()["record_last_error"] = f"写入录制队列失败：{e}"


def finalize_mjpeg_pipe_recording(raw_path: Path, mp4_path: Path, elapsed_real: float, frame_count: int):
    """
    v34：把录制阶段 copy 出来的 MJPEG MKV 离线转成高清 MP4。
    录制时不实时 H.264 压缩，停止后再用 CRF12 高清编码。
    """
    global record_last_speed_fix, record_last_actual_fps

    raw_path = Path(raw_path)
    mp4_path = Path(mp4_path)

    if not raw_path.exists():
        raise RuntimeError(f"原始 MJPEG 录制文件不存在：{raw_path}")

    actual_fps = float(frame_count) / max(0.001, float(elapsed_real or 0.001)) if frame_count else float(DEFAULT_FPS)
    record_last_actual_fps = actual_fps

    if actual_fps < RECORD_SPEED_FIX_MIN_FPS or actual_fps > RECORD_SPEED_FIX_MAX_FPS:
        pts_scale = 1.0
        speed_note = f"actual_fps异常 {actual_fps:.2f}，按原始时间戳生成"
    else:
        pts_scale = float(DEFAULT_FPS) / max(actual_fps, 0.001)
        speed_note = f"actual_fps={actual_fps:.2f}, setpts={pts_scale:.3f}"

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("找不到 ffmpeg，无法生成最终 MP4。")

    if mp4_path.exists():
        try:
            mp4_path.unlink()
        except Exception:
            pass

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel", "warning",
        "-i", str(raw_path),
        "-filter:v", f"setpts={pts_scale:.6f}*PTS",
        "-fps_mode", "vfr",
        "-an",
        "-c:v", "libx264",
        "-preset", RECORD_ENCODE_PRESET,
        "-crf", str(RECORD_ENCODE_CRF),
        "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_path),
    ]

    print(
        f"[WebRecord] v34 MJPEG MKV 转高清 MP4：frames={frame_count}, elapsed={elapsed_real:.2f}s, {speed_note}, crf={RECORD_ENCODE_CRF}",
        flush=True,
    )

    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
        timeout=240,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )

    if p.returncode != 0 or not mp4_path.exists() or mp4_path.stat().st_size < 50_000:
        msg = (p.stderr or p.stdout or "").strip().splitlines()[-1:] or ["未知错误"]
        raise RuntimeError(f"生成高清 MP4 失败：{msg[0]}")

    # 不删除 raw_path，先保留一份原始 MJPEG，方便如果 MP4 仍有问题可以回查。
    record_last_speed_fix = f"v34高清录制完成：frames={frame_count}, real_seconds={elapsed_real:.2f}, {speed_note}, crf={RECORD_ENCODE_CRF}"
    print(f"[WebRecord] {record_last_speed_fix}", flush=True)
    return mp4_path, record_last_speed_fix


def finalize_raw_mjpeg_recording(raw_path: Path, mp4_path: Path, elapsed_real: float, frame_count: int):
    """
    v28：把原始 MJPEG 临时文件转换成最终 MP4。

    录制时只做 MJPEG copy，不做有损压缩；停止录制时：
    1. 用 frame_count / elapsed_real 估算真实写入帧率；
    2. 用 setpts 修正 60fps 时间戳造成的快放/慢放；
    3. 从原始 JPEG 帧只做一次 H.264 高清编码。
    """
    global record_last_speed_fix, record_last_actual_fps

    record_last_speed_fix = ""
    record_last_actual_fps = 0.0

    raw_path = Path(raw_path)
    mp4_path = Path(mp4_path)

    if not raw_path.exists():
        raise RuntimeError(f"原始录制文件不存在：{raw_path}")

    if frame_count <= 0 or elapsed_real <= 0:
        actual_fps = float(DEFAULT_FPS)
        pts_scale = 1.0
        record_last_speed_fix = "未能估算真实fps，按60fps生成视频。"
    else:
        actual_fps = float(frame_count) / max(0.001, float(elapsed_real))
        record_last_actual_fps = actual_fps

        if actual_fps < RECORD_SPEED_FIX_MIN_FPS or actual_fps > RECORD_SPEED_FIX_MAX_FPS:
            pts_scale = 1.0
            record_last_speed_fix = f"估算fps异常 actual_fps={actual_fps:.2f}，按60fps生成视频。"
        else:
            # 原始 MKV 内部按 DEFAULT_FPS 写时间戳；实际速度应按 actual_fps 回放。
            pts_scale = float(DEFAULT_FPS) / max(actual_fps, 0.001)
            record_last_speed_fix = (
                f"原始MJPEG高清录制，已按真实速度生成："
                f"actual_fps={actual_fps:.2f}, setpts={pts_scale:.3f}, crf={RECORD_ENCODE_CRF}"
            )

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("找不到 ffmpeg，无法生成最终 MP4。")

    if mp4_path.exists():
        try:
            mp4_path.unlink()
        except Exception:
            pass

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel", "warning",
        "-i", str(raw_path),
        "-filter:v", f"setpts={pts_scale:.6f}*PTS",
        "-vsync", "vfr",
        "-an",
        "-c:v", "libx264",
        "-preset", RECORD_ENCODE_PRESET,
        "-crf", str(RECORD_ENCODE_CRF),
        "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_path),
    ]

    print(
        f"[WebRecord] 原始 MJPEG 转高清 MP4：frames={frame_count}, elapsed={elapsed_real:.2f}s, "
        f"actual_fps={actual_fps:.2f}, setpts={pts_scale:.3f}, crf={RECORD_ENCODE_CRF}",
        flush=True,
    )

    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
        timeout=240,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )

    if p.returncode != 0 or not mp4_path.exists() or mp4_path.stat().st_size < 50_000:
        msg = (p.stderr or p.stdout or "").strip().splitlines()[-1:] or ["未知错误"]
        raise RuntimeError(f"生成高清 MP4 失败：{msg[0]}")

    try:
        raw_path.unlink()
    except Exception:
        pass

    print(f"[WebRecord] {record_last_speed_fix}", flush=True)
    return mp4_path, record_last_speed_fix


def save_recording_backup(video_path: Path) -> str:
    """
    v30：录制停止后立刻把原视频备份到 output/录制视频备份。

    这样即使后续 analyzer 判定为无效测试、没有测出成绩，或者结果目录里没有复制原始视频，
    也能通过这个备份找回本次录制视频。
    """
    global record_last_backup_file

    try:
        src = Path(video_path)
        if not src.exists() or not src.is_file():
            return ""

        RECORDING_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        # 文件名保留原始 stem，前面加时间，避免同名覆盖。
        backup_name = f"{ts}_{src.stem}_原始录制备份{src.suffix}"
        dst = unique_record_path(RECORDING_ARCHIVE_DIR, backup_name)
        shutil.copy2(str(src), str(dst))

        payload = {
            "ok": True,
            "source_video": str(src),
            "backup_path": str(dst),
            "backup_name": dst.name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "created_at_epoch": time.time(),
        }
        try:
            LAST_RECORDING_BACKUP_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

        record_last_backup_file = str(dst)
        print(f"[WebRecord] 已备份本次录制视频：{dst}", flush=True)
        return str(dst)
    except Exception as e:
        print(f"[WebRecord] 备份录制视频失败：{e}", flush=True)
        return ""


def load_last_recording_backup(after_ts: float = 0.0) -> str:
    try:
        if not LAST_RECORDING_BACKUP_FILE.exists():
            return ""
        data = json.loads(LAST_RECORDING_BACKUP_FILE.read_text(encoding="utf-8", errors="ignore"))
        created = float(data.get("created_at_epoch") or 0)
        if after_ts and created and created < after_ts - 10:
            return ""
        p = Path(str(data.get("backup_path") or ""))
        if p.exists() and p.is_file():
            return str(p)
    except Exception:
        pass
    return ""


def choose_saved_video_for_current_analysis(after_ts: float = 0.0) -> str:
    """优先使用当前录制备份，其次使用原 incoming/input 路径。"""
    candidates = []
    try:
        if analysis_video_backup_file:
            candidates.append(analysis_video_backup_file)
    except Exception:
        pass
    try:
        candidates.append(load_last_recording_backup(after_ts))
    except Exception:
        pass
    try:
        if analysis_video_file:
            candidates.append(analysis_video_file)
    except Exception:
        pass

    for raw in candidates:
        try:
            if raw and Path(raw).exists() and Path(raw).is_file():
                return str(Path(raw))
        except Exception:
            pass
    return ""


def attach_saved_video_to_result_payload(data: dict, after_ts: float = 0.0) -> dict:
    """
    v30：如果结果目录里没有原始视频，就把录制备份补进去。
    - 对有效测试：结果页仍显示原始视频；
    - 对无效测试：也能保留并回看当次录制视频。
    """
    if not isinstance(data, dict):
        return data

    try:
        if data.get("video_url"):
            return data

        folder = None
        raw_folder = data.get("path") or data.get("result_dir") or ""
        if raw_folder:
            try:
                f = Path(raw_folder)
                if f.exists() and f.is_dir():
                    folder = f
            except Exception:
                folder = None

        # 先看结果目录里是否已经有视频。
        if folder is not None:
            video = find_first_video_in_result(folder)
            if video:
                data["video_name"] = video.name
                data["video_path"] = str(video)
                data["video_url"] = output_file_url_for_path(video)
                return data

        saved_video = choose_saved_video_for_current_analysis(after_ts)
        if not saved_video:
            return data

        src = Path(saved_video)
        target_for_url = src

        # 如果有本次结果目录，把备份视频复制进去，命名为“原始视频”。
        if folder is not None:
            try:
                suffix = src.suffix or ".mp4"
                dst = folder / f"原始视频{suffix}"
                if not dst.exists():
                    shutil.copy2(str(src), str(dst))
                target_for_url = dst
            except Exception:
                target_for_url = src

        data["video_name"] = target_for_url.name
        data["video_path"] = str(target_for_url)
        # 如果视频在 output 目录内，使用 /api/output-file；否则只记录路径，不强行暴露。
        try:
            url = output_file_url_for_path(target_for_url)
            if url:
                data["video_url"] = url
        except Exception:
            pass
        data["saved_video_backup_path"] = str(src)
    except Exception:
        pass
    return data

def stop_recording_process_silently():
    global recording_active, record_proc, record_queue, record_thread, record_stop_event
    with record_lock:
        recording_active = False
        stop_event = record_stop_event
        thread = record_thread
        proc = record_proc
        record_stop_event = None
        record_thread = None
        record_queue = None
        record_proc = None

    try:
        if stop_event is not None:
            stop_event.set()
    except Exception:
        pass
    try:
        if thread is not None:
            thread.join(timeout=2)
    except Exception:
        pass
    try:
        if proc is not None and proc.stdin:
            proc.stdin.close()
    except Exception:
        pass
    try:
        if proc is not None and proc.poll() is None:
            proc.terminate()
    except Exception:
        pass


@app.post("/api/record/start")
def api_record_start():
    with record_lock:
        if recording_active:
            return {"ok": True, "message": "已经在录制中", "recording": get_recording_status()}

    if not calibration_commit_lock.acquire(blocking=False):
        return {"ok": False, "message": "自动标定正在保存，请稍后再开始录制。", "recording": get_recording_status()}
    try:
        calibration_ok, calibration_message, calibration_info = _validate_current_auto_calibration_for_recording()
        if not calibration_ok:
            return {
                "ok": False,
                "message": calibration_message,
                "recording": get_recording_status(),
                "calibration": calibration_info,
            }

        start_record_process(calibration_binding=calibration_info)
        queue_state = _analysis_queue_snapshot()
        queue_note = ""
        if queue_state["busy"]:
            queue_note = f"；后台仍有 {queue_state['pending_count']} 段视频正在分析或排队，本次录制完成后会继续排队"
        return {
            "ok": True,
            "message": f"已使用自动标定 {calibration_info.get('calibration_id', '')} 开始录制{queue_note}。",
            "recording": get_recording_status(),
            "calibration": calibration_info,
            "analysis_queue": queue_state,
        }
    except Exception as e:
        return {"ok": False, "message": str(e), "recording": get_recording_status()}
    finally:
        calibration_commit_lock.release()


@app.post("/api/record/stop")
def api_record_stop():
    global recording_active, record_proc, record_queue, record_thread, record_stop_event
    global record_raw_path, record_tmp_path, record_final_path, record_last_file, record_last_error
    global record_started_at, record_frame_count, record_last_speed_fix, record_last_actual_fps
    global record_calibration_binding
    global analysis_waiting, analysis_started_at, analysis_video_file, analysis_video_backup_file, analysis_done_folder

    with record_lock:
        if not recording_active:
            return {"ok": False, "message": "当前没有正在录制的视频", "recording": get_recording_status()}

        recording_active = False
        proc = record_proc
        stop_event = record_stop_event
        thread = record_thread
        raw_path = record_raw_path
        tmp_path = record_tmp_path
        final_path = record_final_path
        started_at = record_started_at
        calibration_binding = dict(record_calibration_binding or {})
        record_calibration_binding = None

    try:
        try:
            if stop_event is not None:
                stop_event.set()
        except Exception:
            pass

        try:
            if thread is not None:
                thread.join(timeout=8)
        except Exception:
            pass

        with record_lock:
            frame_count_at_stop = int(record_frame_count or 0)

        try:
            if proc is not None and proc.stdin:
                proc.stdin.close()
        except Exception:
            pass

        try:
            if proc is not None:
                proc.wait(timeout=8)
        except Exception:
            try:
                if proc is not None:
                    proc.kill()
            except Exception:
                pass

        with record_lock:
            record_proc = None
            record_queue = None
            record_thread = None
            record_stop_event = None

        if not raw_path or not Path(raw_path).exists():
            record_last_error = "停止录制失败：没有生成原始 MJPEG 文件。请确认摄像头预览画面是否打开。"
            return {"ok": False, "message": record_last_error, "recording": get_recording_status()}

        raw_size = Path(raw_path).stat().st_size
        if raw_size < 50_000:
            record_last_error = f"停止录制失败：原始 MJPEG 文件太小（{raw_size} 字节）。请确认摄像头预览画面是否打开。"
            return {"ok": False, "message": record_last_error, "recording": get_recording_status()}

        elapsed_real = max(0.1, time.time() - float(started_at or time.time()))
        if elapsed_real > MAX_RECORD_SECONDS:
            for p in [raw_path, tmp_path, final_path]:
                try:
                    if p and Path(p).exists():
                        Path(p).unlink()
                except Exception:
                    pass
            record_last_error = f"录制时间过长：{elapsed_real:.1f}秒，超过 {MAX_RECORD_SECONDS:.0f} 秒上限。请重新录制较短视频。"
            return {
                "ok": False,
                "message": record_last_error,
                "recording": get_recording_status(),
                "max_record_seconds": MAX_RECORD_SECONDS,
                "elapsed_seconds": elapsed_real,
            }
        tmp_path, speed_fix_msg = finalize_mjpeg_pipe_recording(
            Path(raw_path),
            Path(tmp_path),
            elapsed_real,
            int(frame_count_at_stop or 0),
        )

        size = Path(tmp_path).stat().st_size
        if size < 50_000:
            record_last_error = f"停止录制失败：高清 MP4 文件太小（{size} 字节）。"
            return {"ok": False, "message": record_last_error, "recording": get_recording_status()}

        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        final_path = unique_record_path(Path(final_path).parent, Path(final_path).name)
        # Publish the binding before the video enters incoming_videos. An
        # already-running analyzer service can therefore never observe this
        # Web recording without its recording-time calibration job.
        recording_job_path = _save_recording_job_manifest(Path(final_path), calibration_binding, time.time())

        try:
            Path(tmp_path).replace(final_path)
        except Exception:
            try:
                shutil.move(str(tmp_path), str(final_path))
            except Exception:
                recording_job_path.unlink(missing_ok=True)
                raise

        record_last_file = str(final_path)
        backup_path = save_recording_backup(Path(final_path))
        record_last_error = ""

        start_analyzer_service()

        with analysis_lock:
            analysis_waiting = True
            analysis_started_at = time.time()
            analysis_video_file = str(final_path)
            analysis_video_backup_file = backup_path or ""
            analysis_done_folder = ""

        analysis_status = get_analysis_status_data()
        pending_count = int(analysis_status.get("pending_count") or 0)
        queue_message = (
            f"已加入后台分析队列，目前共有 {pending_count} 段待分析/正在分析。"
            if pending_count > 1 else "已开始后台自动分析。"
        )
        return {
            "ok": True,
            "message": f"录制完成，已保存：{final_path}。{queue_message} 可直接继续录制下一次测试。{speed_fix_msg}",
            "file": str(final_path),
            "raw_file": str(raw_path),
            "backup_file": backup_path or "",
            "recording_job": str(recording_job_path),
            "speed_fix": speed_fix_msg,
            "recording": get_recording_status(),
            "analysis": analysis_status,
        }

    except Exception as e:
        record_last_error = f"停止录制异常：{e}"
        return {"ok": False, "message": record_last_error, "recording": get_recording_status()}


@app.get("/api/record/status")
def api_record_status():
    return {"ok": True, "recording": get_recording_status()}


# ============================================================
# 分析结果读取
# ============================================================
def is_result_dir(p: Path) -> bool:
    if not p.is_dir():
        return False
    # v29：不要只因为目录名包含“立定跳远”就当成历史结果。
    # 分析刚开始时会先创建一个结果目录，此时可能只有原始视频、没有成绩/报告；
    # 旧逻辑会把它提前显示成“无效测试”，导致历史里总多一条无效记录。
    if list(p.glob("*报告*.txt")):
        return True
    if list(p.glob("*成绩*.csv")) or list(p.glob("*关键数据*.csv")):
        return True
    return False


def find_latest_result(after_ts: float = 0.0) -> Optional[Path]:
    if not OUTPUT_DIR.exists():
        return None

    candidates = []
    for p in OUTPUT_DIR.iterdir():
        if not is_result_dir(p):
            continue
        try:
            mt = p.stat().st_mtime
        except Exception:
            continue

        if after_ts > 0 and mt < after_ts - 5:
            continue

        candidates.append((mt, p))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def read_text_file(path: Path, max_chars: int = 6000) -> str:
    for enc in ("utf-8", "utf-8-sig", "gbk", "ansi"):
        try:
            return path.read_text(encoding=enc, errors="ignore")[:max_chars]
        except Exception:
            pass
    return ""



def extract_score_from_text(text: str) -> str:
    text = text or ""
    patterns = [
        r"本次成绩[：:]\s*(约?\s*[0-9]+(?:\.[0-9]+)?\s*米)",
        r"成绩[：:]\s*(约?\s*[0-9]+(?:\.[0-9]+)?\s*米)",
        r"约\s*([0-9]+(?:\.[0-9]+)?)\s*米",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            if len(m.groups()) >= 1 and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", m.group(1).strip()):
                return f"约 {m.group(1).strip()} 米"
            return m.group(1).strip().replace("约", "约 ")
    return ""


def result_payload_ready(data: dict) -> bool:
    """判断结果是否真的可展示，避免结果页先出现视频，成绩/报告需要刷新才出来。"""
    if not data:
        return False
    state = str(data.get("state") or "").lower()
    report_text = str(data.get("report_text") or data.get("report") or data.get("analysis_report") or "").strip()
    score = str(data.get("score") or data.get("score_text") or "").strip()

    if not score and report_text:
        score = extract_score_from_text(report_text)
        if score:
            data["score"] = score

    has_report = bool(report_text)
    has_score = bool(score) and score not in ("--", "暂无", "暂未测量")

    if state in ("failed",):
        return has_report or bool(data.get("message"))
    if state in ("invalid",):
        # 无效测试也必须等报告/说明文字生成后再展示，不再只显示一个视频。
        return has_report or bool(data.get("message")) or has_score

    return has_report or has_score


def find_first_video_in_result(folder: Path):
    """在单次结果目录中查找原始录制视频，供 Web 报告页直接回看。"""
    try:
        if not folder or not folder.exists() or not folder.is_dir():
            return None
        videos = []
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
            videos.extend(folder.glob(ext))
        if not videos:
            videos = []
            for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
                videos.extend(folder.rglob(ext))
        if not videos:
            return None
        # 优先原始视频，其次按修改时间最新
        videos.sort(key=lambda x: (("原始" not in x.name), -(x.stat().st_mtime if x.exists() else 0)))
        return videos[0]
    except Exception:
        return None


def output_file_url_for_path(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(OUTPUT_DIR.resolve())
        return "/api/output-file?p=" + urllib.parse.quote(str(rel).replace("\\", "/"))
    except Exception:
        return ""


def load_latest_result_json(after_ts: float = 0.0):
    """
    优先读取 analyzer_service 写出的 latest_result.json。
    这样 Web 不再靠猜 output 最新文件夹判断分析是否完成。
    """
    for p in [LATEST_RESULT_FILE, OUTPUT_LATEST_RESULT_FILE]:
        try:
            if not p.exists() or not p.is_file():
                continue
            data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            updated = float(data.get("updated_at_epoch") or 0)
            if after_ts > 0 and updated < after_ts - 5:
                continue

            # 兼容前端字段：images 里如果只有 relative_path，则补 url
            images = []
            for img in data.get("images", []) or []:
                item = dict(img)
                rel = item.get("relative_path") or ""
                if rel and not item.get("url"):
                    item["url"] = "/api/output-file?p=" + urllib.parse.quote(str(rel).replace("\\", "/"))
                images.append(item)
            data["images"] = images[:8]

            # v26：latest_result.json 有时会先写入 report_text 字段，但内容为空，
            # 前端就会显示“暂无报告”。这里不只判断字段是否存在，
            # 还要在内容为空时继续从 report_path / 结果目录里兜底读取报告。
            if not str(data.get("report_text") or "").strip():
                rp = data.get("report_path") or ""
                if rp:
                    data["report_text"] = read_text_file(Path(rp))

            if not str(data.get("report_text") or "").strip():
                raw_folder = data.get("path") or data.get("result_dir") or ""
                try:
                    folder_for_report = Path(raw_folder) if raw_folder else None
                    if folder_for_report and folder_for_report.exists():
                        report_files = sorted(
                            list(folder_for_report.rglob("*用户版动作分析报告.txt")) +
                            list(folder_for_report.rglob("*动作分析报告.txt")) +
                            list(folder_for_report.rglob("*报告*.txt")),
                            key=lambda x: x.stat().st_mtime if x.exists() else 0,
                            reverse=True,
                        )
                        # 去重，避免同一个文件被多个规则重复命中
                        seen = set()
                        unique_reports = []
                        for rp2 in report_files:
                            key = str(rp2.resolve())
                            if key not in seen:
                                seen.add(key)
                                unique_reports.append(rp2)
                        if unique_reports:
                            data["report_text"] = read_text_file(unique_reports[0])
                            data["report_path"] = str(unique_reports[0])
                except Exception:
                    pass

            if "modified_time" not in data:
                data["modified_time"] = data.get("updated_at", "")

            if "score" not in data:
                data["score"] = ""

            if not str(data.get("score") or "").strip():
                data["score"] = extract_score_from_text(str(data.get("report_text") or ""))

            # v18：latest_result.json 可能只有报告/图片信息，补齐原始视频回放地址。
            if not data.get("video_url"):
                folder = None
                raw_folder = data.get("path") or data.get("result_dir") or ""
                try:
                    if raw_folder:
                        folder = Path(raw_folder)
                except Exception:
                    folder = None
                if folder and folder.exists():
                    video = find_first_video_in_result(folder)
                    if video:
                        data["video_name"] = video.name
                        data["video_path"] = str(video)
                        data["video_url"] = output_file_url_for_path(video)

            data = attach_saved_video_to_result_payload(data, after_ts)
            return data
        except Exception:
            continue
    return None


def build_result_payload(folder: Path):
    report_files = sorted(list(folder.rglob("*报告*.txt")), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True)
    report_text = read_text_file(report_files[0]) if report_files else ""

    score = extract_score_from_text(report_text)

    images = []
    for img in sorted(list(folder.rglob("*.jpg")) + list(folder.rglob("*.png"))):
        name = img.name
        # 优先展示关键帧，避免把杂图全部塞进页面
        if not (
            name.startswith("01_") or name.startswith("02_") or name.startswith("03_")
            or name.startswith("04_") or name.startswith("05_") or "预摆" in name
            or "下蹲" in name or "起跳" in name or "腾空" in name or "落地" in name
        ):
            continue
        rel = img.resolve().relative_to(OUTPUT_DIR.resolve())
        images.append({
            "name": name,
            "url": "/api/output-file?p=" + urllib.parse.quote(str(rel).replace("\\", "/")),
            "relative_path": str(rel).replace("\\", "/"),
            "path": str(img),
        })

    video = find_first_video_in_result(folder)
    video_url = output_file_url_for_path(video) if video else ""

    return {
        "name": folder.name,
        "path": str(folder),
        "modified_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(folder.stat().st_mtime)),
        "score": score,
        "report_text": report_text,
        "images": images[:8],
        "video_name": video.name if video else "",
        "video_path": str(video) if video else "",
        "video_url": video_url,
    }


def _video_names_in(folder: Path) -> list[str]:
    try:
        if not folder.exists():
            return []
        return sorted(
            [p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in WEB_VIDEO_EXTS],
            key=str.lower,
        )
    except Exception:
        return []


def _analysis_queue_snapshot() -> dict:
    """Return service/queue state without tying it to only the latest recording."""
    incoming = _video_names_in(INCOMING_DIR)
    in_progress_files = _video_names_in(INPUT_DIR)
    service_status = _load_json_file(STATUS_DIR / "analysis_status.json") or {}
    state = str(service_status.get("state") or "").strip().lower()
    service_analyzing = state in {"loading", "analyzing"}
    pending_count = len(incoming) + len(in_progress_files)
    busy = bool(service_analyzing or pending_count)
    current_video = str(service_status.get("video_name") or "")
    if not current_video and in_progress_files:
        current_video = in_progress_files[0]
    return {
        "busy": busy,
        "state": state or "unknown",
        "pending_count": pending_count,
        "queued_count": len(incoming),
        "in_progress_count": len(in_progress_files),
        "current_video": current_video,
        "queued_videos": incoming,
    }


def get_analysis_status_data():
    global analysis_waiting, analysis_started_at, analysis_video_file, analysis_done_folder

    queue_state = _analysis_queue_snapshot()
    latest = load_latest_result_json(0)
    if latest is None:
        latest_path = find_latest_result(0)
        if latest_path is not None and list(latest_path.rglob("*报告*.txt")):
            candidate = build_result_payload(latest_path)
            if result_payload_ready(candidate):
                latest = attach_saved_video_to_result_payload(candidate, 0)

    with analysis_lock:
        analysis_waiting = bool(queue_state["busy"])
        started = analysis_started_at
        submitted_video = analysis_video_file
        if latest is not None:
            analysis_done_folder = str(latest.get("path") or analysis_done_folder or "")
        done_folder = analysis_done_folder

    return {
        "waiting": bool(queue_state["busy"]),
        "done": latest is not None,
        "started_at": started,
        "video_file": queue_state["current_video"] or submitted_video,
        "done_folder": done_folder,
        "latest_result": latest,
        **queue_state,
    }


@app.get("/api/analysis/status")
def api_analysis_status():
    return {"ok": True, "analysis": get_analysis_status_data(), "analyzer_service": get_analyzer_service_status()}


@app.get("/api/result/latest")
def api_result_latest():
    latest_json = load_latest_result_json(0)
    if latest_json is not None and result_payload_ready(latest_json):
        return {"ok": True, "result": latest_json}

    latest = find_latest_result(0)
    if latest is None:
        return {"ok": False, "message": "暂无完整分析结果"}
    payload = build_result_payload(latest)
    if not result_payload_ready(payload):
        return {"ok": False, "message": "分析结果还在生成中，请稍候。"}
    return {"ok": True, "result": payload}


@app.get("/api/results")
def api_results():
    results = []
    if OUTPUT_DIR.exists():
        for p in sorted(OUTPUT_DIR.iterdir(), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
            if not is_result_dir(p):
                continue

            report_files = list(p.rglob("*报告*.txt"))

            video = find_first_video_in_result(p)

            results.append({
                "name": p.name,
                "path": str(p),
                "modified_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)),
                "has_report": bool(report_files),
                "report_name": report_files[0].name if report_files else "",
                "has_video": bool(video),
                "video_name": video.name if video else "",
                "video_url": output_file_url_for_path(video) if video else "",
            })

    return {"ok": True, "results": results, "count": len(results)}




def _safe_result_dir_from_name_or_path(raw: str) -> Path:
    """只允许删除 OUTPUT_DIR 下面被识别为结果目录的文件夹。"""
    raw = str(raw or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="缺少结果名称")

    candidate = Path(raw)
    if candidate.is_absolute():
        target = candidate.resolve()
    else:
        # 前端传结果目录名即可。这里强制取 name，避免 ../ 之类路径穿越。
        target = (OUTPUT_DIR / candidate.name).resolve()

    root = OUTPUT_DIR.resolve()
    if not target.is_relative_to(root):
        raise HTTPException(status_code=403, detail="只能操作 output 目录内的结果")
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail="结果目录不存在")
    if not is_result_dir(target):
        raise HTTPException(status_code=400, detail="该目录不是立定跳远结果目录，已拒绝删除")
    return target


def _clear_latest_json_if_matches(folder: Path = None, force: bool = False):
    targets = [LATEST_RESULT_FILE, OUTPUT_LATEST_RESULT_FILE]
    folder_resolved = None
    try:
        folder_resolved = folder.resolve() if folder else None
    except Exception:
        folder_resolved = None

    for p in targets:
        try:
            if not p.exists():
                continue
            if force:
                p.unlink(missing_ok=True)
                continue

            matched = False
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                raw_path = data.get("path") or data.get("result_dir") or ""
                raw_name = data.get("name") or ""
                if folder_resolved and raw_path:
                    try:
                        matched = Path(raw_path).resolve() == folder_resolved
                    except Exception:
                        matched = False
                if folder and raw_name and raw_name == folder.name:
                    matched = True
            except Exception:
                matched = False

            if matched:
                p.unlink(missing_ok=True)
        except Exception:
            pass


def _reset_analysis_if_deleted(folder: Path = None, force: bool = False):
    global analysis_waiting, analysis_started_at, analysis_video_file, analysis_video_backup_file, analysis_done_folder
    try:
        folder_resolved = folder.resolve() if folder else None
    except Exception:
        folder_resolved = None

    with analysis_lock:
        if force:
            analysis_waiting = False
            analysis_started_at = 0.0
            analysis_video_file = ""
            analysis_done_folder = ""
            return

        if folder_resolved and analysis_done_folder:
            try:
                if Path(analysis_done_folder).resolve() == folder_resolved:
                    analysis_done_folder = ""
            except Exception:
                pass


@app.get("/api/result/by-name")
def api_result_by_name(name: str):
    folder = _safe_result_dir_from_name_or_path(name)
    return {"ok": True, "result": build_result_payload(folder)}


@app.post("/api/result/delete")
def api_result_delete(payload: dict):
    with analysis_lock:
        if analysis_waiting:
            raise HTTPException(status_code=409, detail="正在分析中，暂时不能删除结果")

    raw = payload.get("name") or payload.get("path") or ""
    folder = _safe_result_dir_from_name_or_path(raw)
    folder_name = folder.name

    try:
        shutil.rmtree(folder)
        _clear_latest_json_if_matches(folder, force=False)
        _reset_analysis_if_deleted(folder, force=False)
        return {"ok": True, "message": f"已删除结果：{folder_name}", "deleted": folder_name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除失败：{e}")


@app.post("/api/results/clear")
def api_results_clear():
    with analysis_lock:
        if analysis_waiting:
            raise HTTPException(status_code=409, detail="正在分析中，暂时不能清空历史结果")

    deleted = []
    errors = []
    if OUTPUT_DIR.exists():
        for p in list(OUTPUT_DIR.iterdir()):
            try:
                if not is_result_dir(p):
                    continue
                name = p.name
                shutil.rmtree(p)
                deleted.append(name)
            except Exception as e:
                errors.append(f"{p.name}: {e}")

    _clear_latest_json_if_matches(force=True)
    _reset_analysis_if_deleted(force=True)

    msg = f"已清空 {len(deleted)} 条历史结果。"
    if errors:
        msg += f" 其中 {len(errors)} 条删除失败。"
    return {"ok": True, "message": msg, "deleted_count": len(deleted), "errors": errors[:10]}


@app.get("/api/output-file")
def api_output_file(p: str):
    try:
        rel = Path(p)
        target = (OUTPUT_DIR / rel).resolve()
        root = OUTPUT_DIR.resolve()
        if not target.is_relative_to(root):
            raise HTTPException(status_code=403, detail="非法路径")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        return FileResponse(str(target))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))



# ============================================================
# Web 手动标定：垫子区域 / 0cm 起跳线 / 270cm 终点线
# ============================================================
CALIBRATION_POINT_NAMES = [
    "M1_top_left",
    "M2_top_right",
    "M3_bottom_right",
    "M4_bottom_left",
    "0cm_left",
    "0cm_right",
    "known_left",
    "known_right",
]


def _load_json_file(path: Path):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        pass
    return None


def _safe_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        if default is None:
            return None
        return float(default)


def _point_obj(name: str, p: dict):
    return {
        "name": name,
        "x": _safe_float(p.get("x")),
        "y": _safe_float(p.get("y")),
    }


def _build_mat_config(points: list, known_distance_cm: float):
    if not isinstance(points, list) or len(points) != 8:
        raise HTTPException(status_code=400, detail="必须提供 8 个标定点")

    pts = []
    for i, p in enumerate(points):
        if not isinstance(p, dict):
            raise HTTPException(status_code=400, detail=f"第 {i + 1} 个标定点格式错误")
        x = _safe_float(p.get("x"), None)
        y = _safe_float(p.get("y"), None)
        if x is None or y is None:
            raise HTTPException(status_code=400, detail=f"第 {i + 1} 个标定点坐标无效")
        pts.append({"x": x, "y": y})

    known = _safe_float(known_distance_cm, 270.0)
    if known <= 0:
        known = 270.0

    return {
        "schema_version": "1.0",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created_by": "web_calibration_v23",
        "source_image": str(MANUAL_CALIBRATION_FRAME),
        "known_distance_cm": known,
        "mat_polygon": [
            _point_obj("M1_top_left", pts[0]),
            _point_obj("M2_top_right", pts[1]),
            _point_obj("M3_bottom_right", pts[2]),
            _point_obj("M4_bottom_left", pts[3]),
        ],
        "zero_line": {
            "name": "0cm_takeoff_line",
            "distance_cm": 0.0,
            "left": {"x": pts[4]["x"], "y": pts[4]["y"]},
            "right": {"x": pts[5]["x"], "y": pts[5]["y"]},
        },
        "known_line": {
            "name": "known_end_line",
            "distance_cm": known,
            "left": {"x": pts[6]["x"], "y": pts[6]["y"]},
            "right": {"x": pts[7]["x"], "y": pts[7]["y"]},
        },
    }


def _draw_calibration_check(cfg: dict):
    """生成一张检查图，方便确认标定点是否保存正确。失败不影响保存。"""
    try:
        import cv2
        import numpy as np

        src = MANUAL_CALIBRATION_FRAME if MANUAL_CALIBRATION_FRAME.exists() else EMPTY_MAT_IMAGE
        if not src.exists():
            return False, "没有标定原图"

        img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return False, "无法读取标定原图"

        def xy(p):
            return int(round(float(p["x"]))), int(round(float(p["y"])))

        poly = cfg.get("mat_polygon", [])
        if len(poly) >= 4:
            arr = np.array([xy(p) for p in poly], dtype=np.int32)
            cv2.polylines(img, [arr], True, (0, 220, 255), 3)
            for i, p in enumerate(poly, 1):
                cv2.circle(img, xy(p), 7, (0, 220, 255), -1)
                cv2.putText(img, f"M{i}", (xy(p)[0] + 8, xy(p)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)

        zero = cfg.get("zero_line", {})
        known = cfg.get("known_line", {})
        if zero.get("left") and zero.get("right"):
            cv2.line(img, xy(zero["left"]), xy(zero["right"]), (0, 80, 255), 4)
            cv2.putText(img, "0cm", xy(zero["left"]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 80, 255), 2)
        if known.get("left") and known.get("right"):
            cv2.line(img, xy(known["left"]), xy(known["right"]), (50, 255, 80), 4)
            cv2.putText(img, f"{int(round(float(known.get('distance_cm', 270))))}cm", xy(known["left"]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 255, 80), 2)

        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return False, "检查图编码失败"
        MANUAL_CALIBRATION_CHECK.write_bytes(buf.tobytes())
        return True, str(MANUAL_CALIBRATION_CHECK)
    except Exception as e:
        return False, str(e)


def _run_mat_config_self_check():
    """Run geometry self-check for the current mat_config.json."""
    try:
        import importlib.util

        checker_path = CODE_DIR / "mat_config_self_check.py"
        if not checker_path.exists():
            return {
                "ok": False,
                "status": "warn",
                "message": f"找不到自检脚本：{checker_path}",
                "issues": [{"level": "warn", "code": "checker_missing", "message": "找不到标定自检脚本"}],
            }

        spec = importlib.util.spec_from_file_location("mat_config_self_check_web", str(checker_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        cfg = _load_json_file(MAT_CONFIG_FILE)
        if not cfg:
            return {
                "ok": False,
                "status": "fail",
                "message": "mat_config.json 不存在或无法读取",
                "issues": [{"level": "fail", "code": "config_missing", "message": "mat_config.json 不存在或无法读取"}],
            }

        img = None
        image_source = ""
        src = _resolve_project_path(cfg.get("source_image", ""), fallback=EMPTY_MAT_IMAGE)
        if src is not None and src.exists():
            img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                image_source = str(src)

        result = module.check_config(cfg, image_shape=img.shape if img is not None else None)
        result.update({
            "check_version": "mat_config_self_check_web_v1",
            "calibration_id": str(cfg.get("calibration_id") or ""),
            "config_path": str(MAT_CONFIG_FILE),
            "image_source": image_source,
        })

        if img is not None:
            overlay = module._draw_overlay(img, cfg, result)
            if overlay is not None:
                ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok:
                    _write_bytes_atomic(MAT_CONFIG_SELF_CHECK_IMAGE, buf.tobytes())
                    result["overlay_path"] = str(MAT_CONFIG_SELF_CHECK_IMAGE)

        _write_json_atomic(MAT_CONFIG_SELF_CHECK_JSON, result)

        return {
            "ok": True,
            "status": result.get("status", "warn"),
            "message": "标定几何自检完成",
            "issues": result.get("issues", []),
            "metrics": result.get("metrics", {}),
            "json_path": str(MAT_CONFIG_SELF_CHECK_JSON),
            "image_path": str(MAT_CONFIG_SELF_CHECK_IMAGE) if MAT_CONFIG_SELF_CHECK_IMAGE.exists() else "",
            "image_url": f"/api/calibration/self-check-image?t={int(time.time())}" if MAT_CONFIG_SELF_CHECK_IMAGE.exists() else "",
        }
    except Exception as e:
        result = {
            "status": "warn",
            "issues": [{"level": "warn", "code": "self_check_exception", "message": str(e)}],
            "message": f"标定自检失败：{e}",
        }
        try:
            _write_json_atomic(MAT_CONFIG_SELF_CHECK_JSON, result)
        except Exception:
            pass
        return {"ok": False, **result}


def _config_points_for_frontend(cfg: dict):
    if not cfg:
        return []
    try:
        pts = []
        poly = cfg.get("mat_polygon") or []
        for p in poly[:4]:
            pts.append({"x": float(p["x"]), "y": float(p["y"]), "label": p.get("name", "")})
        zero = cfg.get("zero_line") or {}
        known = cfg.get("known_line") or {}
        if zero.get("left"):
            pts.append({"x": float(zero["left"]["x"]), "y": float(zero["left"]["y"]), "label": "0cm_left"})
        if zero.get("right"):
            pts.append({"x": float(zero["right"]["x"]), "y": float(zero["right"]["y"]), "label": "0cm_right"})
        if known.get("left"):
            pts.append({"x": float(known["left"]["x"]), "y": float(known["left"]["y"]), "label": "known_left"})
        if known.get("right"):
            pts.append({"x": float(known["right"]["x"]), "y": float(known["right"]["y"]), "label": "known_right"})
        return pts[:8]
    except Exception:
        return []


@app.get("/api/calibration/config")
def api_calibration_config():
    cfg = _load_json_file(MAT_CONFIG_FILE)
    self_check = _load_json_file(MAT_CONFIG_SELF_CHECK_JSON)
    with camera_frame_lock:
        latest_age = time.time() - camera_latest_at if camera_latest_jpg is not None and camera_latest_at else None
    return {
        "ok": True,
        "config_exists": MAT_CONFIG_FILE.exists(),
        "config_path": str(MAT_CONFIG_FILE),
        "calibration_dir": str(CALIBRATION_DIR),
        "frame_exists": MANUAL_CALIBRATION_FRAME.exists(),
        "empty_mat_exists": EMPTY_MAT_IMAGE.exists(),
        "check_exists": MANUAL_CALIBRATION_CHECK.exists(),
        "self_check_exists": MAT_CONFIG_SELF_CHECK_JSON.exists(),
        "self_check_image_exists": MAT_CONFIG_SELF_CHECK_IMAGE.exists(),
        "apriltag_check_exists": APRILTAG_DETECT_CHECK.exists(),
        "apriltag_check_url": f"/api/calibration/apriltag-check-image?t={int(APRILTAG_DETECT_CHECK.stat().st_mtime) if APRILTAG_DETECT_CHECK.exists() else 0}",
        "frame_url": f"/api/calibration/frame?t={int(MANUAL_CALIBRATION_FRAME.stat().st_mtime) if MANUAL_CALIBRATION_FRAME.exists() else 0}",
        "check_url": f"/api/calibration/check-image?t={int(MANUAL_CALIBRATION_CHECK.stat().st_mtime) if MANUAL_CALIBRATION_CHECK.exists() else 0}",
        "self_check_url": f"/api/calibration/self-check?t={int(MAT_CONFIG_SELF_CHECK_JSON.stat().st_mtime) if MAT_CONFIG_SELF_CHECK_JSON.exists() else 0}",
        "self_check_image_url": f"/api/calibration/self-check-image?t={int(MAT_CONFIG_SELF_CHECK_IMAGE.stat().st_mtime) if MAT_CONFIG_SELF_CHECK_IMAGE.exists() else 0}",
        "latest_camera_frame_age": latest_age,
        "known_distance_cm": (cfg or {}).get("known_distance_cm", 270.0),
        "points": _config_points_for_frontend(cfg),
        "self_check": self_check,
        "config": cfg,
    }


@app.post("/api/calibration/capture")
def api_calibration_capture():
    with camera_frame_lock:
        jpg = camera_latest_jpg
        age = time.time() - camera_latest_at if camera_latest_jpg is not None and camera_latest_at else None

    if not jpg or age is None or age > 8:
        return {
            "ok": False,
            "message": "当前还没有可用摄像头画面。请先回到录制页等画面稳定显示，再重新拍摄标定图。",
            "latest_camera_frame_age": age,
        }

    try:
        CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        MANUAL_CALIBRATION_FRAME.write_bytes(jpg)
        # distance_meter.py 的图像接触点测距会优先使用 empty_mat.jpg；
        # Web 标定时把这张静态标定图同步保存为 empty_mat.jpg，保持与旧 Tkinter 标定流程兼容。
        EMPTY_MAT_IMAGE.write_bytes(jpg)
        return {
            "ok": True,
            "message": "已拍摄当前画面作为标定图。请确认垫子上没有人或遮挡物，再开始点选。",
            "frame_url": f"/api/calibration/frame?t={int(time.time())}",
            "empty_mat_path": str(EMPTY_MAT_IMAGE),
            "frame_path": str(MANUAL_CALIBRATION_FRAME),
        }
    except Exception as e:
        return {"ok": False, "message": f"保存标定图失败：{e}"}


@app.post("/api/calibration/save")
def api_calibration_save(payload: dict):
    points = payload.get("points") or []
    known_distance_cm = payload.get("known_distance_cm", 270.0)
    cfg = _build_mat_config(points, known_distance_cm)

    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        if MAT_CONFIG_FILE.exists():
            try:
                MAT_CONFIG_BACKUP_FILE.write_text(MAT_CONFIG_FILE.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
            except Exception:
                pass
        MAT_CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        check_ok, check_msg = _draw_calibration_check(cfg)
        self_check = _run_mat_config_self_check()
        return {
            "ok": True,
            "message": "标定已保存。后续分析会使用新的垫子区域、起跳线和已知距离线。",
            "config_path": str(MAT_CONFIG_FILE),
            "backup_path": str(MAT_CONFIG_BACKUP_FILE),
            "check_ok": check_ok,
            "check_message": check_msg,
            "check_url": f"/api/calibration/check-image?t={int(time.time())}",
            "self_check": self_check,
            "self_check_ok": self_check.get("status") == "pass",
            "self_check_status": self_check.get("status", "warn"),
            "self_check_url": f"/api/calibration/self-check?t={int(time.time())}",
            "self_check_image_url": self_check.get("image_url", ""),
            "config": cfg,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存标定失败：{e}")


@app.get("/api/calibration/frame")
def api_calibration_frame():
    if not MANUAL_CALIBRATION_FRAME.exists():
        raise HTTPException(status_code=404, detail="还没有标定图，请先拍摄当前画面")
    return FileResponse(str(MANUAL_CALIBRATION_FRAME), media_type="image/jpeg")


@app.get("/api/calibration/check-image")
def api_calibration_check_image():
    if not MANUAL_CALIBRATION_CHECK.exists():
        raise HTTPException(status_code=404, detail="还没有标定检查图，请先保存标定")
    return FileResponse(str(MANUAL_CALIBRATION_CHECK), media_type="image/jpeg")


@app.get("/api/calibration/self-check")
def api_calibration_self_check():
    if MAT_CONFIG_SELF_CHECK_JSON.exists():
        return _load_json_file(MAT_CONFIG_SELF_CHECK_JSON) or {}
    if not MAT_CONFIG_FILE.exists():
        raise HTTPException(status_code=404, detail="mat_config.json not found")
    return _run_mat_config_self_check()


@app.get("/api/calibration/self-check-image")
def api_calibration_self_check_image():
    if not MAT_CONFIG_SELF_CHECK_IMAGE.exists():
        raise HTTPException(status_code=404, detail="mat config self-check image not found")
    return FileResponse(str(MAT_CONFIG_SELF_CHECK_IMAGE), media_type="image/jpeg")


# ============================================================
# v62：AprilTag 自动识别标定增强版
# 说明：保留原来的手动 8 点标定；这里作为新增标定方式。
# 增强：同分辨率低帧率高清抓帧 + 多帧择优 + 灰度增强 + 多尺度检测。
# ============================================================
def _decode_jpeg_to_bgr(jpg: bytes):
    arr = np.frombuffer(jpg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码当前摄像头画面")
    return img


def _make_aruco_params_v52(profile: str = "normal"):
    """v52：构造 AprilTag/ArUco 检测参数，兼容不同 OpenCV 版本。"""
    try:
        params = cv2.aruco.DetectorParameters()
    except Exception:
        params = cv2.aruco.DetectorParameters_create()

    # 角点细化：提高后续自动标定角点稳定性。
    try:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.01
    except Exception:
        pass

    # 自适应阈值窗口：OpenCV 内部会二值化；这里扩大窗口范围，适应阴影/曝光不均。
    for name, value in [
        ("adaptiveThreshWinSizeMin", 3),
        ("adaptiveThreshWinSizeMax", 53 if profile == "normal" else 83),
        ("adaptiveThreshWinSizeStep", 4),
        ("adaptiveThreshConstant", 7),
        ("polygonalApproxAccuracyRate", 0.04 if profile == "normal" else 0.06),
        ("minCornerDistanceRate", 0.03),
        ("minDistanceToBorder", 2),
    ]:
        try:
            setattr(params, name, value)
        except Exception:
            pass

    # 小标签/远距离时，允许更小的 marker 周长占比。
    try:
        params.minMarkerPerimeterRate = 0.01 if profile == "small" else 0.02
        params.maxMarkerPerimeterRate = 4.0
    except Exception:
        pass

    # OpenCV 新版 AprilTag 专用参数，有些版本不存在，存在就设置。
    for name, value in [
        ("aprilTagQuadDecimate", 1.0),
        ("aprilTagQuadSigma", 0.0),
        ("aprilTagMinClusterPixels", 5),
        ("aprilTagMaxNmaxima", 10),
        ("aprilTagCriticalRad", 10 * np.pi / 180),
        ("aprilTagMaxLineFitMse", 10.0),
        ("aprilTagMinWhiteBlackDiff", 5),
        ("aprilTagDeglitch", 0),
    ]:
        try:
            setattr(params, name, value)
        except Exception:
            pass
    return params


def _quad_area_from_corners(corners_arr) -> float:
    try:
        pts = np.asarray(corners_arr, dtype=float).reshape(4, 2)
        s = 0.0
        for i in range(4):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % 4]
            s += x1 * y2 - x2 * y1
        return abs(float(s)) * 0.5
    except Exception:
        return 0.0


def _gray_variants_v52(img):
    """
    v52：AprilTag 灰度增强预处理。
    不是机器学习，也不是二维码扫码；只是让黑白标记在不同光照下更容易被 OpenCV 找到。
    返回：(name, gray_image, scale)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    variants = [("gray_raw", gray, 1.0)]

    # 轻微降噪：去掉摄像头噪点，但不把黑白边界糊掉。
    try:
        denoise = cv2.medianBlur(gray, 3)
        variants.append(("gray_median3", denoise, 1.0))
    except Exception:
        denoise = gray

    # 局部对比度增强：对光线不均、反光、阴影更稳。
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoise)
        variants.append(("gray_clahe", clahe, 1.0))
    except Exception:
        clahe = denoise

    # 轻微锐化：增强 AprilTag 黑白格子的边界。
    try:
        blur = cv2.GaussianBlur(clahe, (0, 0), 1.0)
        sharp = cv2.addWeighted(clahe, 1.65, blur, -0.65, 0)
        variants.append(("gray_clahe_sharp", sharp, 1.0))
    except Exception:
        sharp = clahe

    # 全局均衡：有时比 CLAHE 更适合均匀暗光。
    try:
        eq = cv2.equalizeHist(gray)
        variants.append(("gray_equalize", eq, 1.0))
    except Exception:
        pass

    # 小标签/远距离：放大后检测，再把角点坐标缩回原图。
    h, w = gray.shape[:2]
    if max(h, w) <= 1920:
        for base_name, base_img in [("raw", gray), ("clahe", clahe), ("sharp", sharp)]:
            for scale in (1.5, 2.0):
                try:
                    up = cv2.resize(base_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    variants.append((f"gray_{base_name}_x{scale:g}", up, float(scale)))
                except Exception:
                    pass

    return variants


def _detect_one_apriltag_variant_v52(gray, dictionary, params):
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        return detector.detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


def _detect_apriltags_36h11(img):
    """
    v52：返回 {id: corners(4,2)}, rejected_count, debug_info。
    OpenCV 角点顺序通常为：左上、右上、右下、左下。

    识别流程：
    1. 原始灰度图检测
    2. 中值滤波灰度图检测
    3. CLAHE 对比度增强检测
    4. CLAHE + 轻微锐化检测
    5. 1.5x / 2.0x 放大后检测，小标签更稳
    6. 多轮结果按 ID 合并，优先保留面积更大的稳定角点
    """
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("当前 OpenCV 不包含 aruco 模块，请安装 opencv-contrib-python")

    if not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        raise RuntimeError(f"当前 OpenCV aruco 不支持 DICT_APRILTAG_36h11，OpenCV={cv2.__version__}")

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    variants = _gray_variants_v52(img)

    found = {}
    found_meta = {}
    total_rejected = 0
    attempts = []

    # 两套参数：normal 优先，small 兜底。
    param_profiles = [("normal", _make_aruco_params_v52("normal")), ("small", _make_aruco_params_v52("small"))]

    for variant_name, gray_img, scale in variants:
        for profile_name, params in param_profiles:
            try:
                corners, ids, rejected = _detect_one_apriltag_variant_v52(gray_img, dictionary, params)
                rej_n = len(rejected) if rejected is not None else 0
                total_rejected += rej_n
                got = []
                if ids is not None:
                    ids_flat = ids.flatten().tolist()
                    for marker_id, c in zip(ids_flat, corners):
                        marker_id = int(marker_id)
                        pts = np.asarray(c, dtype=float).reshape(4, 2)
                        if scale and abs(scale - 1.0) > 1e-6:
                            pts = pts / float(scale)
                        area = _quad_area_from_corners(pts)
                        got.append(marker_id)
                        old_area = found_meta.get(marker_id, {}).get("area", -1.0)
                        # 同一个 ID 多次被识别时，保留面积更大的一组角点，通常更稳定。
                        if marker_id not in found or area > old_area:
                            found[marker_id] = pts
                            found_meta[marker_id] = {"area": area, "variant": variant_name, "profile": profile_name, "scale": scale}

                attempts.append({
                    "variant": variant_name,
                    "profile": profile_name,
                    "scale": scale,
                    "ids": sorted(set(got)),
                    "rejected": rej_n,
                })

                # 已经拿到 0~3 后仍继续跑几轮意义不大，但为了角点更稳，至少跑完当前 variant 的两套参数。
                if all(i in found for i in [0, 1, 2, 3]) and variant_name in ("gray_clahe_sharp", "gray_sharp_x1.5", "gray_sharp_x2"):
                    pass
            except Exception as e:
                attempts.append({"variant": variant_name, "profile": profile_name, "scale": scale, "error": str(e)[:120]})

    debug_info = {
        "version": "apriltag_detect_v62_gray_enhance_multi_try",
        "attempt_count": len(attempts),
        "attempts": attempts,
        "found_meta": found_meta,
        "preprocess_summary": "gray_raw + median3 + CLAHE + sharpen + equalize + 1.5x/2.0x multi-scale",
    }
    return found, total_rejected, debug_info


def _pt_from_arr(arr):
    return {"x": float(arr[0]), "y": float(arr[1])}


def _polygon_area(points):
    s = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]["x"], points[i]["y"]
        x2, y2 = points[(i + 1) % n]["x"], points[(i + 1) % n]["y"]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _apriltag_center(corners):
    pts = np.asarray(corners, dtype=float).reshape(4, 2)
    c = pts.mean(axis=0)
    return {"x": float(c[0]), "y": float(c[1])}


def _apriltag_capture_metadata(det: dict) -> dict:
    """Small reproducibility record for the coordinate source used by calibration."""
    det = det or {}
    return {
        "source": str(det.get("source") or ""),
        "frame_index": int(det.get("frame_index") or 0),
        "capture_width": int(det.get("capture_width") or DEFAULT_WIDTH),
        "capture_height": int(det.get("capture_height") or DEFAULT_HEIGHT),
        "config_width": int(det.get("config_width") or DEFAULT_WIDTH),
        "config_height": int(det.get("config_height") or DEFAULT_HEIGHT),
        "coordinate_scale": det.get("coordinate_scale") or {},
        "cross_mode_alignment": det.get("cross_mode_alignment") or {},
        "hq_to_recording_homography": det.get("hq_to_recording_homography") or [],
    }


def _line_side_bounds_polygon_from_tags(found: dict, m1: dict, m2: dict, m3: dict, m4: dict, known_cm: float):
    src = np.array([
        [m1["x"], m1["y"]],
        [m2["x"], m2["y"]],
        [m4["x"], m4["y"]],
        [m3["x"], m3["y"]],
    ], dtype=np.float32)
    dst = np.array([
        [0.0, 0.0],
        [0.0, 100.0],
        [float(known_cm), 0.0],
        [float(known_cm), 100.0],
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src, dst)
    inv_H = cv2.getPerspectiveTransform(dst, src)
    all_corners = np.concatenate([
        np.asarray(found[i], dtype=np.float32).reshape(4, 2)
        for i in [0, 1, 2, 3]
    ], axis=0).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(all_corners, H).reshape(-1, 2)
    y_min = float(np.min(warped[:, 1]))
    y_max = float(np.max(warped[:, 1]))
    if not np.isfinite(y_min) or not np.isfinite(y_max) or abs(y_max - y_min) < 1.0:
        return [m1, m2, m3, m4]

    virtual_poly = np.array([
        [0.0, y_min],
        [0.0, y_max],
        [float(known_cm), y_max],
        [float(known_cm), y_min],
    ], dtype=np.float32).reshape(-1, 1, 2)
    img_poly = cv2.perspectiveTransform(virtual_poly, inv_H).reshape(-1, 2)
    return [_pt_from_arr(p) for p in img_poly]


def _build_mat_config_from_apriltags(found: dict, known_distance_cm: float = 270.0, layout: str = "line_side_bounds_v1"):
    """
    line_side_bounds_v1:
    ID0 = 0cm left outside marker, ID1 = 0cm right outside marker.
    ID2 = 270cm right outside marker, ID3 = 270cm left outside marker.
    Marker center lines are the measurement lines: ID0-ID1 is 0cm, ID3-ID2 is known distance.
    The effective landing boundary is estimated from the four marker outer corners.
    """
    missing = [i for i in [0, 1, 2, 3] if i not in found]
    if missing:
        raise ValueError(f"缺少 AprilTag ID：{missing}，需要同时识别 0、1、2、3")

    if layout not in ("line_side_bounds_v1", "external_corner_v1"):
        layout = "line_side_bounds_v1"

    if layout == "external_corner_v1":
        # Legacy test layout: marker corners touch the mat corners.
        m1 = _pt_from_arr(found[0][2])
        m2 = _pt_from_arr(found[1][3])
        m3 = _pt_from_arr(found[2][0])
        m4 = _pt_from_arr(found[3][1])
        created_by = "apriltag_auto_v62_hq_snapshot_external_corner_v1_keep_manual"
        apriltag_ids = {"top_left_zero": 0, "top_right_known": 1, "bottom_right_known": 2, "bottom_left_zero": 3}
    else:
        # Product layout: four marker centers frame the valid jump area.
        m1 = _apriltag_center(found[0])  # 0cm left
        m2 = _apriltag_center(found[1])  # 0cm right
        m3 = _apriltag_center(found[2])  # known right
        m4 = _apriltag_center(found[3])  # known left
        created_by = "apriltag_auto_v69_recording_mode_line_side_bounds_v1"
        apriltag_ids = {"zero_left": 0, "zero_right": 1, "known_right": 2, "known_left": 3}

    poly = [m1, m2, m3, m4]
    area = _polygon_area(poly)
    if area < 1000:
        raise ValueError(f"AprilTag 推算出的垫子区域过小，area={area:.1f}，请检查标签摆放顺序或拍摄画面")

    known = _safe_float(known_distance_cm, 270.0)
    if known <= 0:
        known = 270.0

    if layout == "line_side_bounds_v1":
        try:
            poly = _line_side_bounds_polygon_from_tags(found, m1, m2, m3, m4, known)
        except Exception:
            poly = [m1, m2, m3, m4]

    return {
        "schema_version": "1.0",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created_by": created_by,
        "source_image": "calibration/empty_mat.jpg",
        "known_distance_cm": known,
        "apriltag_layout": layout,
        "apriltag_ids": apriltag_ids,
        "apriltag_centers": {
            "id0_zero_left": {"x": m1["x"], "y": m1["y"]},
            "id1_zero_right": {"x": m2["x"], "y": m2["y"]},
            "id2_known_right": {"x": m3["x"], "y": m3["y"]},
            "id3_known_left": {"x": m4["x"], "y": m4["y"]},
        },
        "mat_polygon": [
            _point_obj("M1_zero_left_boundary", poly[0]),
            _point_obj("M2_zero_right_boundary", poly[1]),
            _point_obj("M3_known_right_boundary", poly[2]),
            _point_obj("M4_known_left_boundary", poly[3]),
        ],
        "zero_line": {
            "name": "0cm_takeoff_line",
            "distance_cm": 0.0,
            "left": {"x": m1["x"], "y": m1["y"]},
            "right": {"x": m2["x"], "y": m2["y"]},
        },
        "known_line": {
            "name": "known_end_line",
            "distance_cm": known,
            "left": {"x": m4["x"], "y": m4["y"]},
            "right": {"x": m3["x"], "y": m3["y"]},
        },
    }


def _draw_apriltag_distance_grid(out, cfg: dict, step_cm: float = 30.0):
    """Draw perspective-correct intermediate distance lines from the AprilTag calibration."""
    zero = cfg.get("zero_line") or {}
    known = cfg.get("known_line") or {}
    if not (zero.get("left") and zero.get("right") and known.get("left") and known.get("right")):
        return

    known_cm = _safe_float(known.get("distance_cm", cfg.get("known_distance_cm", 270.0)), 270.0)
    if known_cm <= 0 or step_cm <= 0:
        return

    def point_array(p):
        return [float(p["x"]), float(p["y"])]

    # Deterministic ID-side ordering for line_side_bounds_v1:
    # zero.left -> known.left and zero.right -> known.right are the two mat sides.
    image_quad = np.array([
        point_array(zero["left"]),
        point_array(zero["right"]),
        point_array(known["left"]),
        point_array(known["right"]),
    ], dtype=np.float32)
    mat_quad = np.array([
        [0.0, 0.0],
        [0.0, 100.0],
        [float(known_cm), 0.0],
        [float(known_cm), 100.0],
    ], dtype=np.float32)
    mat_to_image = cv2.getPerspectiveTransform(mat_quad, image_quad)

    distance_cm = float(step_cm)
    line_index = 1
    while distance_cm < known_cm - 1e-6:
        virtual_line = np.array(
            [[[distance_cm, 0.0]], [[distance_cm, 100.0]]],
            dtype=np.float32,
        )
        projected = cv2.perspectiveTransform(virtual_line, mat_to_image).reshape(2, 2)
        if np.all(np.isfinite(projected)):
            p_left = tuple(np.rint(projected[0]).astype(int))
            p_right = tuple(np.rint(projected[1]).astype(int))
            color = (255, 80, 220) if line_index % 2 else (255, 180, 40)
            cv2.line(out, p_left, p_right, color, 3, cv2.LINE_AA)

            label_x = int(round((p_left[0] + p_right[0]) * 0.5))
            label_y = int(round((p_left[1] + p_right[1]) * 0.5))
            label = f"{int(round(distance_cm))}cm"
            cv2.putText(
                out,
                label,
                (label_x + 6, label_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                color,
                2,
                cv2.LINE_AA,
            )
        distance_cm += float(step_cm)
        line_index += 1


def _draw_apriltag_check(img, found: dict, cfg: dict = None, message: str = "", publish_as_current: bool = False):
    out = img.copy()
    try:
        for marker_id, c in found.items():
            pts = c.astype(int)
            cv2.polylines(out, [pts], True, (255, 255, 0), 3)
            center = pts.mean(axis=0).astype(int)
            cv2.putText(out, f"ID{marker_id}", (int(center[0]) - 22, int(center[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        if cfg:
            def xy(p):
                return int(round(float(p["x"]))), int(round(float(p["y"])) )

            poly = cfg.get("mat_polygon") or []
            if len(poly) >= 4:
                arr = np.array([xy(p) for p in poly[:4]], dtype=np.int32)
                cv2.polylines(out, [arr], True, (0, 220, 255), 4)
                for i, p in enumerate(poly[:4], 1):
                    cv2.circle(out, xy(p), 7, (0, 220, 255), -1)
                    cv2.putText(out, f"M{i}", (xy(p)[0] + 8, xy(p)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
            zero = cfg.get("zero_line") or {}
            known = cfg.get("known_line") or {}
            if zero.get("left") and zero.get("right"):
                cv2.line(out, xy(zero["left"]), xy(zero["right"]), (0, 80, 255), 4)
                cv2.putText(out, "0cm", xy(zero["left"]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 80, 255), 2)
            if known.get("left") and known.get("right"):
                cv2.line(out, xy(known["left"]), xy(known["right"]), (50, 255, 80), 4)
                cv2.putText(out, f"{int(round(float(known.get('distance_cm', 270))))}cm", xy(known["left"]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 255, 80), 2)

            if cfg.get("apriltag_layout") == "line_side_bounds_v1":
                _draw_apriltag_distance_grid(out, cfg, step_cm=30.0)

        if message:
            cv2.putText(out, message[:70], (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            _write_bytes_atomic(APRILTAG_DETECT_CHECK, buf.tobytes())
            if publish_as_current:
                _write_bytes_atomic(MANUAL_CALIBRATION_CHECK, buf.tobytes())
            return True, str(APRILTAG_DETECT_CHECK)
        return False, "AprilTag 检查图编码失败"
    except Exception as e:
        return False, str(e)


def _write_json_atomic(path: Path, payload: dict):
    """Avoid exposing a partially written calibration JSON to the analyzer service."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _write_bytes_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _resolve_project_path(raw_path, fallback: Path = None):
    text = str(raw_path or "").strip()
    if text:
        p = Path(text)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.exists():
            return p
    if fallback is not None and Path(fallback).exists():
        return Path(fallback)
    return None


def _capture_file_state(paths):
    state = {}
    for path in paths:
        p = Path(path)
        try:
            state[p] = p.read_bytes() if p.exists() else None
        except Exception:
            state[p] = None
    return state


def _restore_file_state(state):
    for path, data in (state or {}).items():
        try:
            if data is None:
                path.unlink(missing_ok=True)
            else:
                _write_bytes_atomic(path, data)
        except Exception:
            pass


def _new_calibration_id() -> str:
    base = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    candidate = base
    suffix = 2
    while (CALIBRATION_HISTORY_DIR / candidate).exists():
        candidate = f"{base}_{suffix:02d}"
        suffix += 1
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_recording_calibration_binding(cfg: dict) -> dict:
    """Resolve the immutable calibration snapshot that a new recording will use."""
    calibration_id = str((cfg or {}).get("calibration_id") or "").strip()
    if not calibration_id:
        raise RuntimeError("当前自动标定没有 calibration_id，请重新标定。")

    snapshot_dir = (CALIBRATION_HISTORY_DIR / calibration_id).resolve()
    history_root = CALIBRATION_HISTORY_DIR.resolve()
    try:
        snapshot_dir.relative_to(history_root)
    except Exception as e:
        raise RuntimeError("自动标定历史路径无效，请重新标定。") from e

    snapshot_config = snapshot_dir / "mat_config.json"
    snapshot_empty_mat = snapshot_dir / "empty_mat.jpg"
    if not snapshot_config.exists() or not snapshot_empty_mat.exists():
        raise RuntimeError("当前自动标定缺少不可变历史快照，请重新执行一次自动标定。")

    snapshot_cfg = _load_json_file(snapshot_config) or {}
    if str(snapshot_cfg.get("calibration_id") or "").strip() != calibration_id:
        raise RuntimeError("自动标定历史快照与当前 calibration_id 不一致，请重新标定。")

    return {
        "calibration_id": calibration_id,
        "calibration_snapshot_dir": str(snapshot_dir.relative_to(PROJECT_ROOT.resolve())).replace("\\", "/"),
        "bound_mat_config": str(snapshot_config.relative_to(PROJECT_ROOT.resolve())).replace("\\", "/"),
        "mat_config_sha256": _sha256_file(snapshot_config),
        "current_mat_config_sha256": _sha256_file(MAT_CONFIG_FILE),
    }


def _save_recording_job_manifest(video_path: Path, binding: dict, stopped_at_epoch: float) -> Path:
    """Persist the recording-to-calibration binding before analysis can start."""
    video_path = Path(video_path).resolve()
    if not binding:
        raise RuntimeError("录制缺少自动标定绑定，已停止自动分析。")

    manifest_path = RECORDING_JOBS_DIR / f"{video_path.stem}.recording.json"
    payload = dict(binding)
    payload.update({
        "schema_version": "recording_calibration_binding_v1",
        "video_name": video_path.name,
        "video_path_at_commit": str(video_path.relative_to(PROJECT_ROOT.resolve())).replace("\\", "/"),
        "recording_stopped_at_epoch": float(stopped_at_epoch),
        "recording_stopped_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stopped_at_epoch)),
        "record_mode": WEB_RECORD_MODE,
        "binding_created_at_epoch": time.time(),
    })
    _write_json_atomic(manifest_path, payload)
    return manifest_path


def _validate_current_auto_calibration_for_recording():
    cfg = _load_json_file(MAT_CONFIG_FILE) or {}
    calibration_id = str(cfg.get("calibration_id") or "").strip()
    info = {
        "calibration_id": calibration_id,
        "layout": str(cfg.get("apriltag_layout") or ""),
        "created_by": str(cfg.get("created_by") or ""),
    }
    if not cfg:
        return False, "还没有自动标定，请先识别并保存四个 AprilTag。", info
    if info["layout"] != "line_side_bounds_v1" or not info["created_by"].startswith("apriltag_auto_"):
        return False, "当前不是正式 AprilTag 自动标定，请重新执行自动标定。", info
    if not calibration_id:
        return False, "当前标定缺少 calibration_id，请重新执行一次自动标定。", info

    self_check = _load_json_file(MAT_CONFIG_SELF_CHECK_JSON) or {}
    self_check_status = str(self_check.get("status") or "").lower()
    info["self_check_status"] = self_check_status
    if self_check_status == "fail" or not self_check_status:
        return False, "自动标定自检未通过，请调整摄像头或垫子后重新标定。", info
    check_id = str(self_check.get("calibration_id") or "").strip()
    if check_id != calibration_id:
        return False, "标定配置与自检结果不是同一版本，请重新执行自动标定。", info
    if _resolve_project_path(cfg.get("source_image", ""), fallback=EMPTY_MAT_IMAGE) is None:
        return False, "自动标定缺少空垫子源图，请重新执行自动标定。", info
    try:
        binding = _build_recording_calibration_binding(cfg)
        info.update(binding)
    except Exception as e:
        return False, str(e), info
    return True, "自动标定可用于录制。", info


def _calibration_save_block_reason() -> str:
    """Official automatic calibration must not change while recording/analysis is active."""
    try:
        if recording_active:
            return "正在录制，不能覆盖当前自动标定。请停止录制并等待分析完成。"
    except Exception:
        pass

    try:
        with analysis_lock:
            if analysis_waiting:
                return "视频正在等待或执行分析，不能覆盖当前自动标定。请等待本次分析完成。"
    except Exception:
        pass

    try:
        service_status = _load_json_file(STATUS_DIR / "analysis_status.json") or {}
        state = str(service_status.get("state") or "").strip().lower()
        if state in {"loading", "analyzing"}:
            return "正在分析视频，不能覆盖当前自动标定。请等待本次分析完成后再重新标定。"
    except Exception:
        pass
    return ""


def _save_apriltag_calibration_history(cfg: dict, detect_debug: dict = None) -> dict:
    """Keep an immutable, versioned snapshot for every successful automatic calibration."""
    calibration_id = str(cfg.get("calibration_id") or "").strip()
    if not calibration_id:
        calibration_id = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        cfg["calibration_id"] = calibration_id

    snapshot_dir = CALIBRATION_HISTORY_DIR / calibration_id
    suffix = 2
    while snapshot_dir.exists():
        snapshot_dir = CALIBRATION_HISTORY_DIR / f"{calibration_id}_{suffix:02d}"
        suffix += 1
    if snapshot_dir.name != calibration_id:
        calibration_id = snapshot_dir.name
        cfg["calibration_id"] = calibration_id

    snapshot_dir.mkdir(parents=True, exist_ok=False)
    snapshot_cfg = dict(cfg)
    # The history folder is self-contained. This guarantees that a later
    # calibration cannot change the empty-mat frame used by an older video.
    snapshot_cfg["source_image"] = "empty_mat.jpg"
    _write_json_atomic(snapshot_dir / "mat_config.json", snapshot_cfg)

    files_to_copy = [
        (MANUAL_CALIBRATION_FRAME, "calibration_frame.jpg"),
        (EMPTY_MAT_IMAGE, "empty_mat.jpg"),
        (MANUAL_CALIBRATION_CHECK, "apriltag_distance_overlay.jpg"),
        (MAT_CONFIG_SELF_CHECK_JSON, "self_check.json"),
        (MAT_CONFIG_SELF_CHECK_IMAGE, "self_check.jpg"),
    ]
    copied = []
    for src, name in files_to_copy:
        try:
            if src.exists():
                shutil.copy2(str(src), str(snapshot_dir / name))
                copied.append(name)
        except Exception:
            pass

    meta = {
        "calibration_id": calibration_id,
        "created_at": cfg.get("created_at", ""),
        "layout": cfg.get("apriltag_layout", ""),
        "known_distance_cm": cfg.get("known_distance_cm", 270.0),
        "mat_config_sha256": _sha256_file(snapshot_dir / "mat_config.json"),
        "files": copied,
        "apriltag_detect_debug": detect_debug or {},
    }
    _write_json_atomic(snapshot_dir / "snapshot_meta.json", meta)
    return {
        "calibration_id": calibration_id,
        "snapshot_dir": str(snapshot_dir),
        "snapshot_files": copied,
    }


def _get_latest_camera_jpg_for_apriltag():
    with camera_frame_lock:
        jpg = camera_latest_jpg
        age = time.time() - camera_latest_at if camera_latest_jpg is not None and camera_latest_at else None
    if not jpg or age is None or age > 8:
        return None, age, "当前还没有可用摄像头画面。请先回到录制页等画面稳定显示，再检测 AprilTag。"
    return jpg, age, ""


apriltag_detection_cache_lock = threading.RLock()
calibration_commit_lock = threading.Lock()
apriltag_last_complete_detection = None
apriltag_last_complete_at = 0.0


def _cache_complete_apriltag_detection(det: dict):
    global apriltag_last_complete_detection, apriltag_last_complete_at
    if not det or not _apriltag_complete(det.get("found") or {}):
        return
    with apriltag_detection_cache_lock:
        apriltag_last_complete_detection = det
        apriltag_last_complete_at = time.time()


def _get_cached_complete_apriltag_detection(max_age_seconds: float = APRILTAG_COMPLETE_CACHE_SECONDS):
    with apriltag_detection_cache_lock:
        det = apriltag_last_complete_detection
        age = time.time() - apriltag_last_complete_at if det is not None and apriltag_last_complete_at else None
    if det is None or age is None or age > float(max_age_seconds):
        return None, age
    if not _apriltag_complete(det.get("found") or {}):
        return None, age
    cached = dict(det)
    debug = dict(cached.get("detect_debug") or {})
    debug["used_cached_complete_detection"] = True
    debug["cached_age_seconds"] = float(age)
    cached["detect_debug"] = debug
    cached["source"] = f"cached_complete_{cached.get('source', 'unknown')}"
    cached["age"] = age
    return cached, age


def _apriltag_complete(found: dict) -> bool:
    return all(i in found for i in [0, 1, 2, 3])


def _apriltag_score_v62(found: dict, rejected_count: int = 0) -> float:
    """v62：给一次 AprilTag 识别结果打分，用于多帧择优。"""
    try:
        required = [0, 1, 2, 3]
        required_count = sum(1 for i in required if i in found)
        area_sum = sum(_quad_area_from_corners(found[i]) for i in required if i in found)
        total_count = len(found)
        return required_count * 1_000_000.0 + total_count * 10_000.0 + area_sum / 100.0 - float(rejected_count or 0) * 0.01
    except Exception:
        return 0.0


def _parse_jpeg_stream_v62(data: bytes, max_frames: int = 30):
    """从 FFmpeg 输出的 MJPEG 字节流里拆出单张 JPEG。"""
    frames = []
    if not data:
        return frames
    soi = b"\xff\xd8"
    eoi = b"\xff\xd9"
    pos = 0
    while len(frames) < max_frames:
        start = data.find(soi, pos)
        if start < 0:
            break
        end = data.find(eoi, start + 2)
        if end < 0:
            break
        frames.append(data[start:end + 2])
        pos = end + 2
    return frames


def _run_ffmpeg_hq_apriltag_capture_v62(width: int, height: int, fps: int, frame_count: int = 12, reencode: bool = False):
    """
    v62：AprilTag 标定专用高清抓帧。
    注意：为了保证标定坐标和正式录制视频一致，这里只使用 DEFAULT_WIDTH x DEFAULT_HEIGHT，
    不使用 1920x1080，避免不同分辨率导致裁切/FOV不同。
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return [], {"ok": False, "message": "没有找到 FFmpeg", "width": width, "height": height, "fps": fps}

    camera_name = get_camera_name()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-f", "dshow",
        "-rtbufsize", "128M",
        "-vcodec", "mjpeg",
        "-framerate", str(int(fps)),
        "-video_size", f"{int(width)}x{int(height)}",
        "-i", f"video={camera_name}",
        "-an",
        "-frames:v", str(int(frame_count)),
    ]
    if reencode:
        cmd += ["-q:v", "2", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"]
    else:
        cmd += ["-c:v", "copy", "-f", "mjpeg", "pipe:1"]

    info = {
        "ok": False,
        "mode": "reencode" if reencode else "copy",
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "frame_count_requested": int(frame_count),
        "cmd_preview": " ".join([str(x) for x in cmd[:18]]) + " ...",
    }
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=2.5,
            env=base_env(),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        frames = _parse_jpeg_stream_v62(proc.stdout or b"", max_frames=frame_count + 3)
        info.update({
            "ok": proc.returncode == 0 and len(frames) > 0,
            "returncode": proc.returncode,
            "frames_parsed": len(frames),
            "stderr": (proc.stderr or b"").decode("utf-8", errors="ignore")[-800:],
        })
        return frames, info
    except subprocess.TimeoutExpired as e:
        info.update({"ok": False, "error": "timeout", "stderr": str(e)[:500]})
        return [], info
    except Exception as e:
        info.update({"ok": False, "error": str(e)[:500]})
        return [], info


def _detect_on_jpg_v62(jpg: bytes, source: str, frame_index: int = 0, age: float = None):
    img = _decode_jpeg_to_bgr(jpg)
    found, rejected_count, detect_debug = _detect_apriltags_36h11(img)
    score = _apriltag_score_v62(found, rejected_count)
    return {
        "jpg": jpg,
        "img": img,
        "found": found,
        "rejected_count": rejected_count,
        "detect_debug": detect_debug,
        "score": score,
        "source": source,
        "frame_index": frame_index,
        "age": age,
        "detected_ids": sorted(found.keys()),
        "complete": _apriltag_complete(found),
    }


def _estimate_hq_to_recording_homography(nominal_hq_img, recording_img):
    """Register a resized HQ frame to the exact 1280x720 recording frame."""
    if nominal_hq_img is None or recording_img is None:
        raise ValueError("缺少高清帧或正式录像参考帧")
    if nominal_hq_img.shape[:2] != recording_img.shape[:2]:
        raise ValueError("配准前两张画面的尺寸必须一致")

    src_gray = cv2.cvtColor(nominal_hq_img, cv2.COLOR_BGR2GRAY)
    dst_gray = cv2.cvtColor(recording_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    src_gray = clahe.apply(src_gray)
    dst_gray = clahe.apply(dst_gray)

    orb = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8, fastThreshold=8)
    src_kp, src_desc = orb.detectAndCompute(src_gray, None)
    dst_kp, dst_desc = orb.detectAndCompute(dst_gray, None)
    if src_desc is None or dst_desc is None or len(src_kp) < 20 or len(dst_kp) < 20:
        raise ValueError("高清帧与录像帧的可匹配特征不足")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(src_desc, dst_desc, k=2)
    good = []
    for pair in pairs:
        if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 18:
        raise ValueError(f"高清帧与录像帧只有 {len(good)} 个可靠匹配点")

    src_pts = np.float32([src_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([dst_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
    if H is None or mask is None:
        raise ValueError("无法计算高清帧到录像帧的配准变换")

    inlier_mask = mask.reshape(-1).astype(bool)
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_ratio = float(inlier_count) / max(1, len(good))
    projected = cv2.perspectiveTransform(src_pts, H)
    errors = np.linalg.norm(projected.reshape(-1, 2) - dst_pts.reshape(-1, 2), axis=1)
    median_error = float(np.median(errors[inlier_mask])) if inlier_count else 999.0

    h, w = src_gray.shape[:2]
    image_corners = np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
    mapped_corners = cv2.perspectiveTransform(image_corners, H).reshape(4, 2)
    mapped_area = abs(float(cv2.contourArea(mapped_corners.astype(np.float32))))
    image_area = float(max(1, (w - 1) * (h - 1)))
    area_ratio = mapped_area / image_area

    if inlier_count < 12 or inlier_ratio < 0.45:
        raise ValueError(f"高清/录像画面配准不稳定：内点 {inlier_count}/{len(good)}")
    if median_error > 3.0:
        raise ValueError(f"高清/录像画面配准误差过大：{median_error:.2f}px")
    if not 0.70 <= area_ratio <= 1.40:
        raise ValueError(f"高清/录像画面视野差异过大：面积比 {area_ratio:.3f}")
    if not np.all(np.isfinite(mapped_corners)):
        raise ValueError("高清/录像画面配准产生了无效坐标")

    return H, {
        "method": "orb_ransac_homography",
        "good_matches": len(good),
        "inliers": inlier_count,
        "inlier_ratio": inlier_ratio,
        "median_reprojection_error_px": median_error,
        "mapped_frame_area_ratio": area_ratio,
        "passed": True,
    }


def _scale_detection_to_default_resolution_v63(det: dict, recording_reference_img=None):
    """
    AprilTag can be detected from a high-resolution still photo, but mat_config.json
    must stay in the same coordinate system as recorded/analyzed video.
    """
    if not det or det.get("img") is None:
        return det

    img = det["img"]
    h, w = img.shape[:2]
    target_w = int(DEFAULT_WIDTH)
    target_h = int(DEFAULT_HEIGHT)
    det["capture_width"] = int(w)
    det["capture_height"] = int(h)
    det["config_width"] = target_w
    det["config_height"] = target_h

    is_hq_source = str(det.get("source") or "").startswith(("hq_", "photo_"))
    if int(w) == target_w and int(h) == target_h:
        det["coordinate_scale"] = {"x": 1.0, "y": 1.0, "applied": False}
        det["cross_mode_alignment"] = {
            "method": "same_resolution_identity",
            "passed": True,
        }
        if is_hq_source and recording_reference_img is not None:
            det = dict(det)
            det["img"] = recording_reference_img.copy()
            ok, buf = cv2.imencode(".jpg", det["img"], [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            if ok:
                det["jpg"] = buf.tobytes()
        return det

    sx = float(target_w) / max(1.0, float(w))
    sy = float(target_h) / max(1.0, float(h))
    if is_hq_source and recording_reference_img is None:
        raise ValueError("高清抓帧缺少正式录像参考帧，不能安全换算标定坐标")
    nominal_found = {}
    for marker_id, pts in (det.get("found") or {}).items():
        arr = np.asarray(pts, dtype=float).reshape(4, 2).copy()
        arr[:, 0] *= sx
        arr[:, 1] *= sy
        nominal_found[int(marker_id)] = arr

    det = dict(det)
    nominal_img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    scaled_found = nominal_found
    alignment = {
        "method": "resolution_scale_only",
        "passed": recording_reference_img is None,
    }
    if recording_reference_img is not None:
        reference = recording_reference_img
        if reference.shape[1] != target_w or reference.shape[0] != target_h:
            reference = cv2.resize(reference, (target_w, target_h), interpolation=cv2.INTER_AREA)
        H_align, alignment = _estimate_hq_to_recording_homography(nominal_img, reference)
        scaled_found = {}
        for marker_id, pts in nominal_found.items():
            mapped = cv2.perspectiveTransform(
                np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2), H_align
            ).reshape(4, 2)
            scaled_found[int(marker_id)] = mapped
        det["img"] = reference.copy()
        det["hq_to_recording_homography"] = np.asarray(H_align, dtype=float).tolist()
    else:
        det["img"] = nominal_img
    ok, buf = cv2.imencode(".jpg", det["img"], [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    if ok:
        det["jpg"] = buf.tobytes()
    det["found"] = scaled_found
    det["score"] = _apriltag_score_v62(scaled_found, det.get("rejected_count", 0))
    det["detected_ids"] = sorted(scaled_found.keys())
    det["complete"] = _apriltag_complete(scaled_found)
    det["coordinate_scale"] = {"x": sx, "y": sy, "applied": True}
    det["cross_mode_alignment"] = alignment

    debug = dict(det.get("detect_debug") or {})
    debug["coordinate_scale_to_analysis_resolution"] = det["coordinate_scale"]
    debug["cross_mode_alignment"] = alignment
    debug["capture_resolution"] = {"width": int(w), "height": int(h)}
    debug["config_resolution"] = {"width": target_w, "height": target_h}
    det["detect_debug"] = debug
    return det


def _get_best_apriltag_detection_v62(payload: dict = None):
    """
    v62：AprilTag 识别统一入口。
    Prefer a high-resolution still capture for AprilTag detection, then scale
    coordinates back to the recorded-video resolution before saving mat_config.
    """
    payload = payload or {}
    # Use the live preview frame first. If it is incomplete, try a high-res
    # still capture. This avoids reporting "no camera frame" when preview is
    # visible but the temporary DirectShow high-res capture fails.
    force_hq = bool(payload.get("force_hq", False))
    allow_hq = bool(payload.get("allow_hq", True))
    photo_width = int(payload.get("photo_width", APRILTAG_PHOTO_WIDTH) or APRILTAG_PHOTO_WIDTH)
    photo_height = int(payload.get("photo_height", APRILTAG_PHOTO_HEIGHT) or APRILTAG_PHOTO_HEIGHT)
    frame_count = int(payload.get("frame_count", APRILTAG_CAPTURE_FRAME_COUNT) or APRILTAG_CAPTURE_FRAME_COUNT)
    max_hq_attempts = int(payload.get("max_hq_attempts", 4) or 4)
    attempts = []
    best = None

    jpg, age, err = _get_latest_camera_jpg_for_apriltag()
    recording_reference_img = None
    if jpg and not err:
        try:
            recording_reference_img = _decode_jpeg_to_bgr(jpg)
        except Exception:
            recording_reference_img = None
    if jpg and not err and not force_hq:
        try:
            best = _scale_detection_to_default_resolution_v63(_detect_on_jpg_v62(jpg, "latest_preview_frame", 0, age))
            attempts.append({
                "source": best["source"],
                "frame_index": 0,
                "ids": best["detected_ids"],
                "complete": best["complete"],
                "score": best["score"],
                "age": age,
            })
        except Exception as e:
            attempts.append({"source": "latest_preview_frame", "error": str(e)[:200]})
    elif err and not force_hq:
        attempts.append({"source": "latest_preview_frame", "error": err, "age": age})

    if best is not None and best["complete"] and not force_hq:
        best["v62_capture_debug"] = {
            "version": "apriltag_v62_preview_first",
            "used_high_quality_capture": False,
            "reason": "preview frame already detected all 0/1/2/3",
            "attempts": attempts,
        }
        return best

    # 如果正在录制，不抢占摄像头，避免破坏录制。
    try:
        if recording_active:
            if best is None:
                raise RuntimeError("正在录制，不能临时切换摄像头进行 AprilTag 高清抓帧")
            best["v62_capture_debug"] = {
                "version": "apriltag_v62_preview_only_recording_active",
                "used_high_quality_capture": False,
                "reason": "recording_active",
                "attempts": attempts,
            }
            return best
    except NameError:
        pass

    if not allow_hq:
        if best is None:
            raise RuntimeError("当前没有可用预览帧，且未允许高清抓帧")
        best["v62_capture_debug"] = {
            "version": "apriltag_v62_preview_only",
            "used_high_quality_capture": False,
            "reason": "allow_hq=false",
            "attempts": attempts,
        }
        return best

    hq_infos = []
    was_running = False
    with camera_process_lock:
        was_running = active_camera_proc is not None and active_camera_proc.poll() is None

    try:
        # 释放摄像头，避免 DirectShow 同一设备被两个 FFmpeg 同时占用。
        globals()["apriltag_hq_capture_active"] = True
        stop_active_camera_process("v62 apriltag high quality snapshot")
        time.sleep(0.25)

        requested_fps = list(payload.get("photo_fps_list", []) or [])
        fps_source = requested_fps if requested_fps else list(APRILTAG_PHOTO_FPS_LIST) + [30, 15, int(DEFAULT_FPS)]
        fps_list = []
        for fps in fps_source:
            if fps not in fps_list:
                fps_list.append(int(fps))

        requested_resolutions = list(payload.get("photo_resolutions", []) or [])
        resolution_list = []
        for item in requested_resolutions:
            try:
                ww, hh = int(item[0]), int(item[1])
                if ww > 0 and hh > 0 and (ww, hh) not in resolution_list:
                    resolution_list.append((ww, hh))
            except Exception:
                pass
        if not resolution_list:
            for item in [(photo_width, photo_height), (1920, 1080), (1600, 900), (int(DEFAULT_WIDTH), int(DEFAULT_HEIGHT))]:
                if item not in resolution_list:
                    resolution_list.append(item)

        stop_more = False
        hq_attempt_count = 0
        for width, height in resolution_list:
            if stop_more:
                break
            for fps in fps_list:
                if stop_more:
                    break
                for reencode in [False, True]:
                    if hq_attempt_count >= max(1, max_hq_attempts):
                        stop_more = True
                        break
                    hq_attempt_count += 1
                    frames, cap_info = _run_ffmpeg_hq_apriltag_capture_v62(width, height, fps, frame_count=frame_count, reencode=reencode)
                    hq_infos.append(cap_info)
                    if not frames:
                        continue
                    for idx, frame_jpg in enumerate(frames):
                        try:
                            raw_cand = _detect_on_jpg_v62(frame_jpg, f"photo_{width}x{height}_{fps}fps_{cap_info.get('mode')}", idx, None)
                            if not raw_cand.get("found"):
                                attempts.append({
                                    "source": raw_cand["source"],
                                    "frame_index": idx,
                                    "ids": [],
                                    "complete": False,
                                    "score": raw_cand["score"],
                                    "capture_width": int(raw_cand["img"].shape[1]),
                                    "capture_height": int(raw_cand["img"].shape[0]),
                                    "alignment_skipped": "no_tags_detected",
                                })
                                continue
                            cand = _scale_detection_to_default_resolution_v63(
                                raw_cand,
                                recording_reference_img=recording_reference_img,
                            )
                            attempts.append({
                                "source": cand["source"],
                                "frame_index": idx,
                                "ids": cand["detected_ids"],
                                "complete": cand["complete"],
                                "score": cand["score"],
                                "capture_width": cand.get("capture_width"),
                                "capture_height": cand.get("capture_height"),
                                "coordinate_scale": cand.get("coordinate_scale"),
                                "cross_mode_alignment": cand.get("cross_mode_alignment"),
                            })
                            if best is None or cand["score"] > best.get("score", 0):
                                best = cand
                        except Exception as e:
                            attempts.append({"source": f"photo_{width}x{height}_{fps}fps", "frame_index": idx, "error": str(e)[:200]})
                    if best is not None and best["complete"]:
                        # 已有完整识别，不继续耗时尝试后续模式。
                        stop_more = True
                        break
    finally:
        # 标定检测结束后恢复预览摄像头。
        try:
            globals()["apriltag_hq_capture_active"] = False
            ensure_camera_capture_running(restart=True if was_running else False)
        except Exception:
            pass

    if best is None:
        last_hq = hq_infos[-1] if hq_infos else {}
        last_msg = str(last_hq.get("stderr") or last_hq.get("error") or last_hq.get("message") or "")[-240:]
        if last_msg:
            raise RuntimeError(f"AprilTag 检测失败：没有可用摄像头帧；高清抓帧失败：{last_msg}")
        raise RuntimeError("AprilTag 检测失败：没有可用摄像头帧")

    best_detect_debug = dict(best.get("detect_debug") or {})
    best_detect_debug["v62_capture_debug"] = {
        "version": "apriltag_v63_high_resolution_photo_scaled_to_analysis",
        "used_high_quality_capture": best.get("source", "").startswith(("hq_", "photo_")),
        "best_source": best.get("source"),
        "best_frame_index": best.get("frame_index"),
        "best_ids": best.get("detected_ids"),
        "best_complete": best.get("complete"),
        "best_score": best.get("score"),
        "best_capture_width": best.get("capture_width"),
        "best_capture_height": best.get("capture_height"),
        "coordinate_scale": best.get("coordinate_scale"),
        "cross_mode_alignment": best.get("cross_mode_alignment"),
        "hq_capture_modes": hq_infos,
        "attempts": attempts[-80:],
        "important_note": "HQ is used for decoding; corners are registered onto the exact recording-mode reference frame before mat_config is written.",
    }
    best["detect_debug"] = best_detect_debug
    best["v62_capture_debug"] = best_detect_debug["v62_capture_debug"]
    return best


@app.post("/api/calibration/apriltag-detect")
def api_calibration_apriltag_detect(payload: dict = None):
    payload = payload or {}
    try:
        capture_payload = dict(payload)
        capture_payload.update({"force_hq": False, "allow_hq": True})
        det = _get_best_apriltag_detection_v62(capture_payload)
        jpg = det["jpg"]
        img = det["img"]
        found = det["found"]
        rejected_count = det["rejected_count"]
        detect_debug = det["detect_debug"]
        age = det.get("age")
        detected_ids = sorted(found.keys())
        if _apriltag_complete(found):
            _cache_complete_apriltag_detection(det)
        cfg = None
        build_message = "仅检测，未保存标定"
        if all(i in found for i in [0, 1, 2, 3]):
            try:
                cfg = _build_mat_config_from_apriltags(found, payload.get("known_distance_cm", 270.0), payload.get("layout", "line_side_bounds_v1"))
                cfg["apriltag_capture"] = _apriltag_capture_metadata(det)
                build_message = f"已识别 0、1、2、3，角点已映射到正式录像画面，可进行自动保存（来源：{det.get('source')}）"
            except Exception as e:
                build_message = f"识别到4个Tag，但生成标定失败：{e}"

        CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        _write_bytes_atomic(APRILTAG_DETECT_FRAME, jpg)
        ok_draw, draw_msg = _draw_apriltag_check(img, found, cfg, build_message)

        missing = [i for i in [0, 1, 2, 3] if i not in found]
        return {
            "ok": len(missing) == 0 and cfg is not None,
            "message": build_message if not missing else f"已识别 ID={detected_ids}，还缺少 ID={missing}（v62已尝试高清抓帧/多帧择优）",
            "detected_ids": detected_ids,
            "missing_ids": missing,
            "rejected_count": rejected_count,
            "apriltag_detect_debug": detect_debug,
            "latest_camera_frame_age": age,
            "selected_frame_source": det.get("source"),
            "selected_frame_index": det.get("frame_index"),
            "check_ok": ok_draw,
            "check_message": draw_msg,
            "check_url": f"/api/calibration/check-image?t={int(time.time())}",
            "apriltag_check_url": f"/api/calibration/apriltag-check-image?t={int(time.time())}",
            "config_preview": cfg,
        }
    except Exception as e:
        return {"ok": False, "message": f"AprilTag 检测失败：{e}", "latest_camera_frame_age": None}


@app.post("/api/calibration/apriltag-auto-save")
def api_calibration_apriltag_auto_save(payload: dict = None):
    payload = payload or {}
    transaction_backup = None
    pending_calibration_id = ""
    if not calibration_commit_lock.acquire(blocking=False):
        return {"ok": False, "message": "另一项自动标定正在保存，请稍后重试。", "blocked": True}
    try:
        block_reason = _calibration_save_block_reason()
        if block_reason:
            return {"ok": False, "message": block_reason, "blocked": True}

        # A formal save always performs a fresh detection. HQ may decode small
        # tags, but its corners must be registered onto the recording frame.
        capture_payload = dict(payload)
        capture_payload.update({"force_hq": False, "allow_hq": True})
        cache_age = None
        det = _get_best_apriltag_detection_v62(capture_payload)
        jpg = det["jpg"]
        img = det["img"]
        found = det["found"]
        rejected_count = det["rejected_count"]
        detect_debug = det["detect_debug"]
        age = det.get("age")
        detected_ids = sorted(found.keys())
        missing = [i for i in [0, 1, 2, 3] if i not in found]
        if missing:
            ok_draw, draw_msg = _draw_apriltag_check(img, found, None, f"missing {missing}")
            return {
                "ok": False,
                "message": f"不能保存：已识别 ID={detected_ids}，还缺少 ID={missing}（v62已尝试高清抓帧/多帧择优）",
                "detected_ids": detected_ids,
                "missing_ids": missing,
                "rejected_count": rejected_count,
                "apriltag_detect_debug": detect_debug,
                "selected_frame_source": det.get("source"),
                "selected_frame_index": det.get("frame_index"),
                "check_ok": ok_draw,
                "check_message": draw_msg,
                "check_url": f"/api/calibration/check-image?t={int(time.time())}",
            }

        if _apriltag_complete(found):
            _cache_complete_apriltag_detection(det)

        cfg = _build_mat_config_from_apriltags(found, payload.get("known_distance_cm", 270.0), payload.get("layout", "line_side_bounds_v1"))
        cfg["apriltag_capture"] = _apriltag_capture_metadata(det)
        pending_calibration_id = _new_calibration_id()
        cfg["calibration_id"] = pending_calibration_id

        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        transaction_paths = [
            MAT_CONFIG_FILE, MAT_CONFIG_BACKUP_FILE, MANUAL_CALIBRATION_FRAME,
            EMPTY_MAT_IMAGE, MANUAL_CALIBRATION_CHECK, APRILTAG_DETECT_CHECK,
            MAT_CONFIG_SELF_CHECK_JSON, MAT_CONFIG_SELF_CHECK_IMAGE,
        ]
        transaction_backup = _capture_file_state(transaction_paths)
        _write_bytes_atomic(MANUAL_CALIBRATION_FRAME, jpg)
        _write_bytes_atomic(EMPTY_MAT_IMAGE, jpg)

        if MAT_CONFIG_FILE.exists():
            try:
                _write_bytes_atomic(MAT_CONFIG_BACKUP_FILE, MAT_CONFIG_FILE.read_bytes())
            except Exception:
                pass
        _write_json_atomic(MAT_CONFIG_FILE, cfg)
        ok_draw, draw_msg = _draw_apriltag_check(img, found, cfg, "AprilTag auto calibration saved", publish_as_current=True)
        if not ok_draw:
            raise RuntimeError(f"自动标定检查图生成失败：{draw_msg}")
        self_check = _run_mat_config_self_check()
        if not self_check.get("ok") or str(self_check.get("status") or "").lower() == "fail":
            raise RuntimeError("自动标定几何自检失败，未更新正式标定")
        history_info = _save_apriltag_calibration_history(cfg, detect_debug)

        return {
            "ok": True,
            "message": "AprilTag 自动标定已保存并建立独立历史快照。请检查每30cm透视刻度线、红色0cm线和绿色270cm线是否与垫子一致。",
            "detected_ids": detected_ids,
            "missing_ids": [],
            "rejected_count": rejected_count,
            "apriltag_detect_debug": detect_debug,
            "selected_frame_source": det.get("source"),
            "selected_frame_index": det.get("frame_index"),
            "used_cached_detection": bool(cache_age is not None),
            "cached_detection_age_seconds": cache_age,
            "config_path": str(MAT_CONFIG_FILE),
            "backup_path": str(MAT_CONFIG_BACKUP_FILE),
            "calibration_id": history_info.get("calibration_id", ""),
            "calibration_snapshot_dir": history_info.get("snapshot_dir", ""),
            "frame_path": str(MANUAL_CALIBRATION_FRAME),
            "empty_mat_path": str(EMPTY_MAT_IMAGE),
            "check_ok": ok_draw,
            "check_message": draw_msg,
            "check_url": f"/api/calibration/check-image?t={int(time.time())}",
            "apriltag_check_url": f"/api/calibration/apriltag-check-image?t={int(time.time())}",
            "self_check": self_check,
            "self_check_ok": self_check.get("status") == "pass",
            "self_check_status": self_check.get("status", "warn"),
            "self_check_url": f"/api/calibration/self-check?t={int(time.time())}",
            "self_check_image_url": self_check.get("image_url", ""),
            "config": cfg,
        }
    except Exception as e:
        if transaction_backup is not None:
            _restore_file_state(transaction_backup)
        if pending_calibration_id:
            try:
                failed_history = CALIBRATION_HISTORY_DIR / pending_calibration_id
                if failed_history.exists():
                    shutil.rmtree(failed_history)
            except Exception:
                pass
        return {"ok": False, "message": f"AprilTag 自动标定失败：{e}", "latest_camera_frame_age": None}
    finally:
        calibration_commit_lock.release()


@app.get("/api/calibration/apriltag-check-image")
def api_calibration_apriltag_check_image():
    if APRILTAG_DETECT_CHECK.exists():
        return FileResponse(str(APRILTAG_DETECT_CHECK), media_type="image/jpeg")
    if MANUAL_CALIBRATION_CHECK.exists():
        return FileResponse(str(MANUAL_CALIBRATION_CHECK), media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="还没有 AprilTag 检测检查图")


# ============================================================
# 摄像头预览 / 后台全速采集
# ============================================================
# v32：关键改动。
# 旧 Web 版是在 /camera/stream 这个 HTTP 长连接里读取 FFmpeg stdout，
# 浏览器接收慢、页面刷新、网络缓冲都会反过来影响录制帧率。
# 现在改成一个后台采集线程独立读取 C922 MJPEG：
#   FFmpeg DirectShow -> 后台线程全速解析 JPEG -> latest_jpg + 录制队列
#   /camera/stream 只负责把 latest_jpg 以较低预览帧率推给网页。
# 这样更接近 Tkinter recorder.py 的结构：录制不受 UI 预览速度限制。
camera_process_lock = threading.RLock()
active_camera_proc = None
active_camera_started_at = 0.0

camera_capture_thread = None
camera_capture_stop_event = None
camera_capture_error = ""
camera_capture_last_restart = 0.0

# 保存预览流最新 JPEG，供 Web 标定页拍摄静态标定图，也供录制启动时拿到首帧。
camera_frame_lock = threading.RLock()
camera_latest_jpg = None
camera_latest_at = 0.0
camera_latest_seq = 0
camera_input_fps = 0.0
camera_frame_total = 0
camera_fps_last_count = 0
camera_fps_last_time = time.perf_counter()
apriltag_hq_capture_active = False


def _terminate_proc(proc, reason: str = ""):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            if reason:
                print(f"[WebCamera] 关闭摄像头进程：{reason}", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=1.2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    except Exception:
        pass


def stop_active_camera_process(reason: str = ""):
    """停止后台摄像头采集线程和 FFmpeg 进程。"""
    global active_camera_proc, camera_capture_thread, camera_capture_stop_event, camera_capture_error

    with camera_process_lock:
        proc = active_camera_proc
        active_camera_proc = None
        stop_event = camera_capture_stop_event
        thread = camera_capture_thread
        camera_capture_thread = None
        camera_capture_stop_event = None
        if reason:
            camera_capture_error = f"stopped: {reason}"

    try:
        if stop_event is not None:
            stop_event.set()
    except Exception:
        pass

    _terminate_proc(proc, reason)

    try:
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
    except Exception:
        pass


def _build_camera_ffmpeg_cmd():
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            "没有找到可用的新版 ffmpeg.exe。请先确认已安装 FFmpeg，或把 ffmpeg.exe 放到 " +
            str(PROJECT_ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe")
        )

    camera_name = get_camera_name()
    return [
        ffmpeg,
        "-loglevel", "warning",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-f", "dshow",
        "-rtbufsize", "32M",
        "-vcodec", "mjpeg",
        "-framerate", str(DEFAULT_FPS),
        "-video_size", f"{DEFAULT_WIDTH}x{DEFAULT_HEIGHT}",
        "-i", f"video={camera_name}",
        "-an",
        "-c:v", "copy",
        "-f", "mjpeg",
        "pipe:1",
    ]


def _camera_capture_loop(proc, stop_event):
    global active_camera_proc, camera_latest_jpg, camera_latest_at, camera_latest_seq
    global camera_input_fps, camera_frame_total, camera_fps_last_count, camera_fps_last_time
    global camera_capture_error

    soi = b"\xff\xd8"
    eoi = b"\xff\xd9"
    buf = bytearray()

    try:
        while not stop_event.is_set():
            if not proc.stdout:
                camera_capture_error = "FFmpeg stdout 不可用"
                break

            chunk = proc.stdout.read(65536)
            if not chunk:
                camera_capture_error = "FFmpeg 摄像头流中断"
                break

            buf.extend(chunk)
            parsed_count = 0

            while True:
                start = buf.find(soi)
                if start < 0:
                    if len(buf) > 2_000_000:
                        del buf[:-2]
                    break

                if start > 0:
                    del buf[:start]

                end = buf.find(eoi, 2)
                if end < 0:
                    if len(buf) > 8_000_000:
                        del buf[:-2]
                    break

                jpg = bytes(buf[:end + 2])
                del buf[:end + 2]
                parsed_count += 1

                now_ts = time.time()
                with camera_frame_lock:
                    camera_latest_jpg = jpg
                    camera_latest_at = now_ts
                    camera_latest_seq += 1

                # v32：录制帧在后台采集线程进入队列，不再经过 HTTP 响应链路。
                write_record_frame(jpg)

            if parsed_count > 0:
                try:
                    camera_frame_total += parsed_count
                    now_perf = time.perf_counter()
                    if now_perf - camera_fps_last_time >= 1.0:
                        camera_input_fps = (camera_frame_total - camera_fps_last_count) / max(0.001, now_perf - camera_fps_last_time)
                        camera_fps_last_count = camera_frame_total
                        camera_fps_last_time = now_perf
                except Exception:
                    pass

        # 如果不是主动停止，而 FFmpeg 已退出，记录错误。
        if not stop_event.is_set() and proc.poll() is not None and not camera_capture_error:
            camera_capture_error = f"FFmpeg exited: {proc.poll()}"

    except Exception as e:
        camera_capture_error = str(e)
    finally:
        with camera_process_lock:
            if active_camera_proc is proc:
                active_camera_proc = None
        _terminate_proc(proc, "capture loop end")


def ensure_camera_capture_running(restart: bool = False):
    """确保后台摄像头采集线程运行。"""
    global active_camera_proc, active_camera_started_at, camera_capture_thread, camera_capture_stop_event
    global camera_capture_error, camera_capture_last_restart

    if apriltag_hq_capture_active:
        return False

    with camera_process_lock:
        running = (
            active_camera_proc is not None
            and active_camera_proc.poll() is None
            and camera_capture_thread is not None
            and camera_capture_thread.is_alive()
        )

    if running and not restart:
        return True

    # 避免按钮/页面重复点击导致短时间内疯狂重启摄像头。
    if restart or not running:
        now = time.time()
        if now - camera_capture_last_restart < 0.8 and not restart:
            return False
        camera_capture_last_restart = now

    stop_active_camera_process("restart" if restart else "ensure camera")

    cmd = _build_camera_ffmpeg_cmd()
    print("[WebCamera] 启动后台 FFmpeg 采集：", " ".join([f'\"{x}\"' if " " in str(x) else str(x) for x in cmd]), flush=True)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        bufsize=0,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )

    stop_event = threading.Event()
    thread = threading.Thread(target=_camera_capture_loop, args=(proc, stop_event), daemon=True)

    with camera_process_lock:
        active_camera_proc = proc
        active_camera_started_at = time.time()
        camera_capture_stop_event = stop_event
        camera_capture_thread = thread
        camera_capture_error = ""

    thread.start()
    return True


def mjpeg_stream_generator() -> Generator[bytes, None, None]:
    ensure_camera_capture_running()

    last_seq = -1
    min_interval = 1.0 / max(1, int(PREVIEW_STREAM_MAX_FPS))
    last_send = 0.0

    while True:
        ensure_camera_capture_running()

        with camera_frame_lock:
            jpg = camera_latest_jpg
            seq = camera_latest_seq
            age = time.time() - camera_latest_at if camera_latest_jpg is not None and camera_latest_at else 999

        if jpg is None or age > 5:
            # 没有画面时稍等，避免空转。
            time.sleep(0.08)
            continue

        if seq == last_seq:
            time.sleep(0.01)
            continue

        now = time.time()
        if now - last_send < min_interval:
            time.sleep(min_interval - (now - last_send))

        last_seq = seq
        last_send = time.time()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Cache-Control: no-cache\r\n"
            b"\r\n" + jpg + b"\r\n"
        )


@app.get("/camera/stream")
def camera_stream():
    try:
        return StreamingResponse(
            mjpeg_stream_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/camera/restart")
def api_camera_restart():
    ensure_camera_capture_running(restart=True)
    return {"ok": True, "message": "已重启后台摄像头采集。"}


@app.get("/api/camera/info")
def camera_info():
    with camera_process_lock:
        camera_running = active_camera_proc is not None and active_camera_proc.poll() is None
        camera_started_at = active_camera_started_at
        thread_running = camera_capture_thread is not None and camera_capture_thread.is_alive()
        err = camera_capture_error
    with camera_frame_lock:
        age = time.time() - camera_latest_at if camera_latest_jpg is not None and camera_latest_at else None
        seq = camera_latest_seq
    return {
        "ok": True,
        "camera_name": get_camera_name(),
        "camera_devices": list_dshow_video_devices(),
        "ffmpeg": find_ffmpeg() or "",
        "width": DEFAULT_WIDTH,
        "height": DEFAULT_HEIGHT,
        "requested_fps": DEFAULT_FPS,
        "preview_max_fps": PREVIEW_STREAM_MAX_FPS,
        "stream_running": camera_running,
        "capture_thread_running": thread_running,
        "stream_started_at": camera_started_at,
        "input_fps": round(float(camera_input_fps or 0.0), 2),
        "latest_frame_age": age,
        "latest_seq": seq,
        "last_error": err,
        "mode": WEB_RECORD_MODE,
    }


@app.get("/api/camera/devices")
def camera_devices():
    return {
        "ok": True,
        "selected": get_camera_name(),
        "devices": list_dshow_video_devices(),
    }
