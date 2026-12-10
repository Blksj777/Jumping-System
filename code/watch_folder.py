# -*- coding: utf-8 -*-
"""
立定跳远系统 - 文件夹自动监控版

作用：
1. 监控 incoming_videos 文件夹；
2. 发现新视频后，等待视频复制完成；
3. 自动把视频送入 input_videos；
4. 自动运行 code/analyzer.py；
5. 分析完成后自动打开用户版报告文件夹。

使用方式：
把手机/微信传来的视频保存到：
    项目根目录\incoming_videos

然后运行：
    start_watch.bat

停止：
    在终端按 Ctrl + C
"""

import os
import sys
import time
import shutil
import subprocess
from pathlib import Path
from datetime import datetime


# =========================
# 路径配置
# =========================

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
CODE_DIR = PROJECT_ROOT / "code"
ANALYZER_PATH = CODE_DIR / "analyzer.py"

WATCH_DIR = PROJECT_ROOT / "incoming_videos"      # 新视频放这里
INPUT_DIR = PROJECT_ROOT / "input_videos"         # analyzer.py 读取这里
OUTPUT_DIR = PROJECT_ROOT / "output"
REPORT_DIR = OUTPUT_DIR / "用户版报告"

PROCESSED_DIR = PROJECT_ROOT / "processed_videos" # 已处理视频
FAILED_DIR = PROJECT_ROOT / "failed_videos"       # 分析失败视频

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv"}


# =========================
# 工具函数
# =========================

def ensure_dirs():
    for d in [WATCH_DIR, INPUT_DIR, OUTPUT_DIR, REPORT_DIR, PROCESSED_DIR, FAILED_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTS


def unique_path(folder: Path, filename: str) -> Path:
    """
    避免重名覆盖。
    """
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / filename
    if not p.exists():
        return p

    stem = p.stem
    suffix = p.suffix
    i = 1
    while True:
        new_p = folder / f"{stem}_{i}{suffix}"
        if not new_p.exists():
            return new_p
        i += 1


def wait_until_file_stable(path: Path, stable_seconds=5, interval=1, timeout=600) -> bool:
    """
    等视频复制完成。
    如果文件大小连续 stable_seconds 秒不变，就认为复制完成。
    """
    print(f"检测到新视频：{path.name}")
    print("正在等待视频复制完成...")

    start = time.time()
    last_size = -1
    stable_for = 0

    while True:
        if time.time() - start > timeout:
            print("等待视频复制超时。")
            return False

        try:
            size = path.stat().st_size
        except FileNotFoundError:
            time.sleep(interval)
            continue

        if size > 0 and size == last_size:
            stable_for += interval
        else:
            stable_for = 0
            last_size = size

        if stable_for >= stable_seconds:
            print("视频复制完成。")
            return True

        time.sleep(interval)


def archive_existing_input_videos():
    """
    analyzer.py 会分析 input_videos 里的所有视频。
    为了每次只分析一个新视频，这里先把 input_videos 里的旧视频移走。
    """
    old_files = [p for p in INPUT_DIR.iterdir() if is_video_file(p)]
    if not old_files:
        return

    archive_dir = PROCESSED_DIR / "_old_input_videos"
    archive_dir.mkdir(parents=True, exist_ok=True)

    for p in old_files:
        target = unique_path(archive_dir, p.name)
        try:
            shutil.move(str(p), str(target))
            print(f"已移走旧输入视频：{p.name}")
        except Exception as e:
            print(f"警告：旧输入视频移动失败：{p}，原因：{e}")


def prepare_video_for_analysis(src_video: Path) -> Path:
    """
    把 incoming_videos 里的视频移动到 input_videos。
    文件名前加时间戳，避免多个视频报告互相覆盖。
    """
    archive_existing_input_videos()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = f"{timestamp}_{src_video.stem}{src_video.suffix}"
    dst_video = INPUT_DIR / safe_name

    shutil.move(str(src_video), str(dst_video))
    print(f"已送入分析文件夹：{dst_video.name}")
    return dst_video


def run_analyzer() -> int:
    """
    调用 analyzer.py。
    """
    if not ANALYZER_PATH.exists():
        print(f"错误：找不到 analyzer.py：{ANALYZER_PATH}")
        return 1

    print("\n" + "=" * 60)
    print("开始自动分析")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, str(ANALYZER_PATH)],
        cwd=str(CODE_DIR),
    )

    print("=" * 60)
    if result.returncode == 0:
        print("分析完成。")
    else:
        print(f"分析失败，退出代码：{result.returncode}")
    print("=" * 60 + "\n")

    return int(result.returncode)


def open_report_folder():
    """
    自动打开报告文件夹。
    """
    try:
        if REPORT_DIR.exists():
            os.startfile(str(REPORT_DIR))
    except Exception as e:
        print(f"打开报告文件夹失败：{e}")


def move_analyzed_video(input_video: Path, success: bool):
    """
    分析完成后，把 input_videos 中的视频移到 processed_videos 或 failed_videos。
    """
    if not input_video.exists():
        return

    target_dir = PROCESSED_DIR if success else FAILED_DIR
    target = unique_path(target_dir, input_video.name)

    try:
        shutil.move(str(input_video), str(target))
        if success:
            print(f"已归档视频：{target}")
        else:
            print(f"已移动到失败视频文件夹：{target}")
    except Exception as e:
        print(f"视频归档失败：{e}")


def scan_new_videos():
    """
    返回当前待处理视频列表。
    """
    if not WATCH_DIR.exists():
        return []
    videos = [p for p in WATCH_DIR.iterdir() if is_video_file(p)]
    return sorted(videos, key=lambda p: p.stat().st_mtime)


# =========================
# 主循环
# =========================

def main():
    ensure_dirs()

    print("=" * 60)
    print("立定跳远系统 - 文件夹自动监控版")
    print("=" * 60)
    print(f"监控文件夹：{WATCH_DIR}")
    print(f"分析脚本：{ANALYZER_PATH}")
    print(f"报告文件夹：{REPORT_DIR}")
    print("")
    print("把新视频保存到 incoming_videos 后，程序会自动分析。")
    print("按 Ctrl + C 停止。")
    print("=" * 60)

    while True:
        try:
            videos = scan_new_videos()

            if not videos:
                time.sleep(2)
                continue

            for video in videos:
                if not wait_until_file_stable(video, stable_seconds=1, interval=0.5):
                    continue

                input_video = None
                success = False

                try:
                    input_video = prepare_video_for_analysis(video)
                    code = run_analyzer()
                    success = (code == 0)

                    if success:
                        open_report_folder()

                except Exception as e:
                    print(f"处理视频时发生错误：{e}")
                    success = False

                finally:
                    if input_video is not None:
                        move_analyzed_video(input_video, success)

            time.sleep(1)

        except KeyboardInterrupt:
            print("\n已停止监控。")
            break


if __name__ == "__main__":
    main()
