# -*- coding: utf-8 -*-
"""
system_controller_auto_shutdown.py

立定跳远系统总控制器：
1. 启动 analyzer_service.py
2. 启动 recorder.py
3. 启动 result_viewer.py
4. 等待 recorder.py 退出
5. recorder.py 关闭后，自动关闭 analyzer_service.py 和 result_viewer.py
6. 最后自动退出控制器窗口

建议由 start_system_service_v3_auto_shutdown.bat 启动。
"""

import os
import sys
import time
import signal
import subprocess
from pathlib import Path


# ============================================================
# 1. 路径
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
SHUTDOWN_FLAG = PROJECT_ROOT / "shutdown.flag"

ANALYZER_SCRIPT = CODE_DIR / "analyzer_service.py"
RECORDER_SCRIPT = CODE_DIR / "recorder.py"
VIEWER_SCRIPT = CODE_DIR / "result_viewer.py"


def find_python_exe() -> str:
    """
    优先使用：
    1. 项目内 .venv
    2. 当前运行 controller 的 Python
    3. PATH 里的 python
    """
    candidates = [
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        Path(sys.executable),
    ]

    for p in candidates:
        try:
            if p.exists():
                return str(p)
        except Exception:
            pass

    return "python"


PYTHON_EXE = find_python_exe()


# ============================================================
# 2. 启动和关闭工具
# ============================================================
def get_creation_flags():
    if sys.platform == "win32":
        return subprocess.CREATE_NEW_CONSOLE
    return 0


def start_python_script(title: str, script_path: Path, delay: float = 0.0):
    if delay > 0:
        time.sleep(delay)

    if not script_path.exists():
        print(f"[ERROR] Missing script: {script_path}")
        return None

    env = os.environ.copy()
    env["JUMPING_SYSTEM_ROOT"] = str(PROJECT_ROOT)

    print(f"[START] {title}")
    print(f"        {script_path}")

    try:
        proc = subprocess.Popen(
            [PYTHON_EXE, str(script_path)],
            cwd=str(CODE_DIR),
            env=env,
            creationflags=get_creation_flags(),
        )
        print(f"[OK] {title} PID={proc.pid}")
        return proc
    except Exception as e:
        print(f"[ERROR] Failed to start {title}: {e}")
        return None


def is_running(proc):
    return proc is not None and proc.poll() is None


def terminate_process_tree(proc, name: str):
    """
    Windows 下优先 taskkill /T /F，能连同子进程一起关闭。
    其它系统退化为 terminate/kill。
    """
    if proc is None:
        return

    if proc.poll() is not None:
        print(f"[CLOSED] {name} already exited.")
        return

    print(f"[STOP] Closing {name} PID={proc.pid}")

    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            print(f"[OK] {name} closed by taskkill.")
            return
        except Exception as e:
            print(f"[WARN] taskkill failed for {name}: {e}")

    try:
        proc.terminate()
        proc.wait(timeout=3)
        print(f"[OK] {name} terminated.")
        return
    except Exception:
        pass

    try:
        proc.kill()
        print(f"[OK] {name} killed.")
    except Exception:
        pass


def create_shutdown_flag():
    try:
        SHUTDOWN_FLAG.write_text("shutdown\n", encoding="utf-8")
        print(f"[OK] shutdown flag created: {SHUTDOWN_FLAG}")
    except Exception as e:
        print(f"[WARN] Failed to create shutdown flag: {e}")


def remove_shutdown_flag():
    try:
        if SHUTDOWN_FLAG.exists():
            SHUTDOWN_FLAG.unlink()
    except Exception:
        pass


# ============================================================
# 3. 主流程
# ============================================================
def main():
    print("=" * 70)
    print("Long Jump System Controller - Auto Shutdown")
    print("=" * 70)
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"CODE_DIR     = {CODE_DIR}")
    print(f"PYTHON_EXE   = {PYTHON_EXE}")
    print("=" * 70)

    missing = []
    for p in [ANALYZER_SCRIPT, RECORDER_SCRIPT, VIEWER_SCRIPT]:
        if not p.exists():
            missing.append(str(p))

    if missing:
        print("[ERROR] Some required files are missing:")
        for p in missing:
            print("  -", p)
        input("Press Enter to exit...")
        return

    remove_shutdown_flag()

    analyzer_proc = None
    recorder_proc = None
    viewer_proc = None

    try:
        analyzer_proc = start_python_script("Jump Analyzer Service", ANALYZER_SCRIPT)

        # analyzer_service 通常需要先加载模型，给它几秒时间
        recorder_proc = start_python_script("Jump Recorder", RECORDER_SCRIPT, delay=4)

        # 结果窗口稍后启动
        viewer_proc = start_python_script("Jump Result Viewer", VIEWER_SCRIPT, delay=2)

        if recorder_proc is None:
            print("[ERROR] Recorder did not start. Shutting down other processes...")
            return

        print("=" * 70)
        print("[WAIT] Waiting for recorder to exit...")
        print("       Close the recorder window / press Q / ESC to shut down the whole system.")
        print("=" * 70)

        # 核心逻辑：只要 recorder 退出，就关闭其它两个
        recorder_proc.wait()

        print("=" * 70)
        print("[INFO] Recorder exited. Closing the whole system...")
        print("=" * 70)

    except KeyboardInterrupt:
        print("[INFO] Controller interrupted. Closing the whole system...")

    finally:
        create_shutdown_flag()

        # 先关结果窗口，再关分析服务
        terminate_process_tree(viewer_proc, "Jump Result Viewer")
        terminate_process_tree(analyzer_proc, "Jump Analyzer Service")

        # recorder 如果还没退出，也关掉
        terminate_process_tree(recorder_proc, "Jump Recorder")

        time.sleep(0.5)
        print("[DONE] All system windows/processes should be closed.")
        time.sleep(0.8)


if __name__ == "__main__":
    main()
