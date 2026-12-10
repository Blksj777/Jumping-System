# -*- coding: utf-8 -*-
r"""
result_viewer.py

立定跳远系统：新版结果显示页面 - 超大屏版 - 报告排版 + 窗口焦点 + 未检测状态 + 无效动作识别保护 + 防抢焦点版

放置位置：
    F:\Jumping System\code\result_viewer.py

本版只优化显示层，不改 analyzer.py / distance_meter.py / mat_config.json。

修复重点：
1. 修复报告里出现“3.”单独一行，下一行才显示“起跳”的问题。
2. 修复分阶段建议文字换行后顶到最左侧的问题。
3. 对 1. / 2. / 3. / 4. / 5. 这类编号段落使用悬挂缩进：
   第一行从序号开始，后续自动换行会缩进到正文位置。
4. 保留原来的自动刷新、成绩显示、关键帧显示、打开输出文件夹等功能。

快捷键：
    R：刷新最新结果
    O：打开输出文件夹
    Q / Esc：退出
"""

import os
import re
import sys
import time
import base64
import subprocess

# =========================
# Windows DPI 清晰度设置
# =========================
try:
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

import tkinter as tk
from tkinter import ttk, messagebox

# =========================
# Windows 窗口置顶 / 切回录制器
# =========================
def bring_window_to_front_by_keywords(keywords):
    """
    根据窗口标题关键词，把目标窗口拉到最前面。
    不依赖 pywin32，只用 Windows 自带 API。
    """
    if sys.platform != "win32":
        return False

    try:
        import ctypes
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
            # 录制器和分析结果窗口都保持最大化。
            # 禁止对结果窗口使用 SW_RESTORE，否则会偶发从全屏缩成小窗口。
            if any(("录制器" in str(k) or "Recorder" in str(k) or "分析结果" in str(k) or "立定跳远" in str(k)) for k in keywords):
                user32.ShowWindow(hwnd, SW_SHOWMAXIMIZED)
            else:
                user32.ShowWindow(hwnd, SW_RESTORE)
        except Exception:
            pass

        # 先短暂 topmost，再取消，能提高抢前台成功率
        try:
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
            user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        except Exception:
            pass

        try:
            user32.SetForegroundWindow(hwnd)
        except Exception:
            pass

        return True

    except Exception:
        return False


def force_tk_window_to_front(root, seconds=1.2):
    """
    把当前 Tkinter 窗口最大化并临时置顶。
    V21：结果窗口不再使用 restore，避免先全屏后缩成小窗口。
    """
    try:
        root.deiconify()
        try:
            root.state("zoomed")
        except Exception:
            pass

        if sys.platform == "win32":
            try:
                hwnd = root.winfo_id()
                ctypes.windll.user32.ShowWindow(hwnd, 3)  # SW_SHOWMAXIMIZED
            except Exception:
                pass

        root.lift()
        root.focus_force()
        root.attributes("-topmost", True)
        root.after(int(seconds * 1000), lambda: root.attributes("-topmost", False))
    except Exception:
        pass


def return_to_recorder_window():
    """
    从结果窗口返回录制界面窗口。
    """
    ok = bring_window_to_front_by_keywords(["立定跳远录制器"])
    if not ok:
        ok = bring_window_to_front_by_keywords(["Recorder"])
    return ok

from pathlib import Path
from typing import List, Optional


# =========================
# 路径配置
# =========================
def get_project_root() -> Path:
    env_root = os.environ.get("JUMPING_SYSTEM_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()

    try:
        this_file = Path(__file__).resolve()
        if this_file.parent.name.lower() == "code":
            return this_file.parent.parent
        return this_file.parent
    except Exception:
        return Path.cwd()


PROJECT_ROOT = get_project_root()

OUTPUT_DIR = PROJECT_ROOT / "output"
INCOMING_DIR = PROJECT_ROOT / "incoming_videos"
PROCESSED_DIR = PROJECT_ROOT / "processed_videos"
SHUTDOWN_FLAG = PROJECT_ROOT / "shutdown.flag"

# 如果最新录制视频已经生成，但一定时间内没有对应报告，
# 结果窗口会显示“未检测到完整立定跳远动作”兜底界面。
NO_RESULT_GRACE_SECONDS = 25


# =========================
# UI 配置
# =========================
APP_TITLE = "立定跳远动作分析结果"

BG = "#F4F6F8"
PANEL_BG = "#FFFFFF"
HEADER_BG = "#202124"
HEADER_FG = "#FFFFFF"
TEXT_MAIN = "#1F2937"
TEXT_SUB = "#6B7280"
BORDER = "#D9DEE5"
ACCENT = "#2563EB"
GOOD = "#16A34A"
WARN = "#D97706"
BAD = "#DC2626"

FONT_FAMILY = "Microsoft YaHei UI"
FONT_TITLE = (FONT_FAMILY, 32, "bold")
FONT_SUBTITLE = (FONT_FAMILY, 14)
FONT_SCORE = (FONT_FAMILY, 58, "bold")
FONT_CARD_TITLE = (FONT_FAMILY, 23, "bold")
FONT_BODY = (FONT_FAMILY, 21)
FONT_SMALL = (FONT_FAMILY, 15)
FONT_BUTTON = (FONT_FAMILY, 16)

STAGE_ORDER = [
    ("01", "预摆"),
    ("02", "下蹲"),
    ("03", "起跳"),
    ("04", "腾空"),
    ("05", "落地"),
]


# =========================
# 报告读取与清理
# =========================
def read_text_smart(path: Path) -> str:
    text = ""
    for enc in ("utf-8", "utf-8-sig", "gbk", "ansi"):
        try:
            text = path.read_text(encoding=enc)
            break
        except Exception:
            text = ""

    if not text:
        try:
            text = path.read_text(errors="ignore")
        except Exception:
            text = ""

    # 修复报告里出现字面量 \n 的情况
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def clean_report_for_display(report_text: str) -> str:
    """
    清理报告显示文本。
    重点修复“3.”单独一行、阶段标题跑到下一行的问题。
    """
    text = str(report_text or "")
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 先在整段文本层面合并：
    # 3.\n起跳：xxx  -> 3. 起跳：xxx
    # 3.\n    起跳：xxx -> 3. 起跳：xxx
    for _ in range(3):
        text = re.sub(
            r"(?m)^(\s*\d+\s*[\.\、．])\s*\n+\s*([^\n]+)",
            lambda m: f"{m.group(1).strip().replace('、', '.').replace('．', '.')} {m.group(2).strip()}",
            text
        )

    raw_lines = [line.rstrip() for line in text.split("\n")]

    merged = []
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i].strip()

        m = re.match(r"^(\d+)\s*[\.\、．]\s*$", line)
        if m:
            j = i + 1
            while j < len(raw_lines) and not raw_lines[j].strip():
                j += 1
            if j < len(raw_lines):
                merged.append(f"{m.group(1)}. {raw_lines[j].strip()}")
                i = j + 1
                continue

        # 规范 “3、xxx / 3．xxx”
        line2 = re.sub(r"^(\d+)\s*[、．]\s*", r"\1. ", raw_lines[i].strip())
        line2 = re.sub(r"^(\d+\.)\s*", r"\1 ", line2)
        merged.append(line2)
        i += 1

    # 压缩连续空行
    out = []
    blank_count = 0
    for line in merged:
        if not line.strip():
            blank_count += 1
            if blank_count <= 1:
                out.append("")
            continue
        blank_count = 0
        out.append(line.rstrip())

    return "\n".join(out).strip()




# =========================
# 未检测状态判断
# =========================
NO_DETECTION_KEYWORDS = [
    "未检测到",
    "没有检测到",
    "未识别到",
    "无法检测",
    "未能检测",
    "未能识别",
    "没有识别到",
    "未找到有效",
    "未发现人体",
    "人体关键点不足",
    "关键帧不足",
    "动作检测失败",
    "未完成一次有效",
    "无法计算成绩",
    "暂未测量",
    "暂无成绩",
    "成绩：无",
    "本次成绩：无",
    "不是立定跳远",
    "无效测试",
    "无效动作",
    "no jump",
    "no valid jump",
    "no person",
]


def is_no_detection_report(report_text: str) -> bool:
    text_l = (report_text or "").lower()
    return any(k.lower() in text_l for k in NO_DETECTION_KEYWORDS)



def has_invalid_score(report_text: str) -> bool:
    """
    如果报告里成绩为“暂未测量/无/暂无/无法计算”，
    说明这次不应该继续展示关键帧和分阶段建议。
    """
    m = re.search(r"本次成绩[：:]\s*([^\n]+)", report_text or "")
    if not m:
        return False

    score = m.group(1).strip()
    invalid_values = [
        "暂未测量",
        "无",
        "暂无",
        "暂无成绩",
        "无法计算",
        "无法测量",
        "未测量",
        "-",
        "N/A",
        "n/a",
    ]

    return any(v.lower() in score.lower() for v in invalid_values)


def normalize_invalid_report_if_needed(report_text: str, video_name: str = "") -> str:
    """
    对明显无效的测试结果进行显示层纠正。
    防止“坐着/走动/普通人体动作”被错误展示成五阶段立定跳远报告。
    """
    if is_no_detection_report(report_text) or has_invalid_score(report_text):
        return build_no_detection_report(video_name)
    return report_text


def build_no_detection_report(video_name: str = "") -> str:
    video_line = f"视频：{video_name}\n" if video_name else ""

    return (
        "立定跳远动作分析报告\n\n"
        f"{video_line}"
        "本次成绩：无\n\n"
        "总体评价：\n"
        "本次视频未检测到完整、有效的立定跳远动作。系统暂时无法计算本次跳远成绩，"
        "也无法生成可靠的分阶段动作建议。\n\n"
        "可能原因：\n"
        "1. 画面中没有人员完成立定跳远动作。\n"
        "2. 测试者没有完整进入画面，或准备、起跳、腾空、落地过程不完整。\n"
        "3. 摄像头角度、拍摄距离、现场光线或遮挡影响了人体关键点识别。\n"
        "4. 录制时间过短，未包含一次完整的测试过程。\n\n"
        "处理建议：\n"
        "请确认测试者位于垫子侧面可见区域内，完整录制从准备动作到落地稳定的全过程，"
        "并保持画面中无遮挡后重新测试。"
    )


def build_waiting_report(video_name: str = "") -> str:
    video_line = f"视频：{video_name}\n" if video_name else ""

    return (
        "立定跳远动作分析报告\n\n"
        f"{video_line}"
        "本次成绩：分析中\n\n"
        "系统正在分析刚录制的视频，请稍候。\n\n"
        "如果等待时间较长，可能是模型正在加载，或视频正在后台处理中。"
    )


def find_latest_video_file():
    roots = [INCOMING_DIR, PROCESSED_DIR, OUTPUT_DIR]
    videos = []
    for root in roots:
        try:
            if not root.exists():
                continue
            for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
                videos.extend(root.rglob(ext))
        except Exception:
            pass

    videos = [p for p in videos if p.is_file()]
    if not videos:
        return None

    return max(videos, key=lambda p: p.stat().st_mtime)


def should_show_no_detection_fallback(latest_report):
    """
    如果最新视频比最新报告更新，说明有一次新录制还没有正常产出报告。
    等待 NO_RESULT_GRACE_SECONDS 后，显示“未检测到完整立定跳远动作”兜底界面。
    """
    latest_video = find_latest_video_file()
    if latest_video is None:
        return False, None, False

    video_mtime = latest_video.stat().st_mtime
    report_mtime = latest_report.stat().st_mtime if latest_report and latest_report.exists() else 0

    # 最新视频不比报告新，就不兜底
    if video_mtime <= report_mtime + 1:
        return False, latest_video, False

    age = time.time() - video_mtime

    if age < NO_RESULT_GRACE_SECONDS:
        return True, latest_video, True  # 正在分析
    return True, latest_video, False      # 超时后认为未检测到

# =========================
# 文件查找
# =========================
def find_latest_report() -> Optional[Path]:
    if not OUTPUT_DIR.exists():
        return None

    patterns = [
        "*用户版动作分析报告.txt",
        "*动作分析报告.txt",
        "*报告.txt",
        "*.txt",
    ]

    files = []
    for pat in patterns:
        files.extend(OUTPUT_DIR.rglob(pat))
        if files:
            break

    files = [p for p in files if p.is_file()]
    if not files:
        return None

    return max(files, key=lambda p: p.stat().st_mtime)


def extract_score(report_text: str) -> str:
    if is_no_detection_report(report_text) or has_invalid_score(report_text):
        return "未完成"

    m = re.search(r"本次成绩[：:]\s*([^\n]+)", report_text)
    if m:
        val = m.group(1).strip()
        if not val or val in ("无", "暂无", "暂未测量", "未检测到", "无法计算"):
            return "无"
        return val

    m = re.search(r"约\s*([0-9]+(?:\.[0-9]+)?)\s*米", report_text)
    if m:
        return f"约 {m.group(1)} 米"

    return "暂无成绩"

def extract_overall_summary(report_text: str) -> str:
    """
    提取总体评价，用于结果窗口中间的评价卡片。

    V21：
    无效测试时只显示一小段结论，不再把“可能原因/处理建议”整段塞进总体评价，
    避免上下两个区域重复、排版显得很乱。
    """
    text = clean_report_for_display(report_text)

    if is_no_detection_report(text) or has_invalid_score(text):
        # V21：不要让最后一个中文句号被 Tkinter 自动换到单独一行。
        # 这里改成两行短句，并去掉最后句号。
        return (
            "本次未检测到完整有效的立定跳远动作，暂时无法计算成绩。\n"
            "请重新录制完整的准备、起跳、腾空和落地过程"
        )

    m = re.search(r"总体评价[：:]\s*(.*?)(?=\n\s*分阶段建议[：:]|\Z)", text, flags=re.S)
    if m:
        val = m.group(1).strip()
        if val:
            return val
    return "本次测试已完成，请查看下方分阶段动作建议。"


def extract_stage_advice_text(report_text: str) -> str:
    """
    只提取分阶段建议，避免右侧文本区重复显示标题、视频名、成绩。

    V21：
    无效测试时不再重复显示整份报告，只显示“暂无分阶段建议”和简短重测提示。
    """
    text = clean_report_for_display(report_text)

    if is_no_detection_report(text) or has_invalid_score(text):
        return (
            "本次未生成分阶段建议。\n\n"
            "重新测试时请注意：\n"
            "1. 测试者完整进入画面。\n"
            "2. 从准备动作开始录制，到落地稳定后再结束。\n"
            "3. 保持侧面拍摄，画面中尽量无遮挡。"
        )

    m = re.search(r"分阶段建议[：:]\s*(.*)", text, flags=re.S)
    if m:
        val = m.group(1).strip()
        if val:
            return val

    # 如果不是标准报告格式，尽量去掉前面的标题、视频、成绩、总体评价，避免重复。
    text = re.sub(r"^立定跳远动作分析报告\s*", "", text).strip()
    text = re.sub(r"^视频[：:].*?$", "", text, flags=re.M).strip()
    text = re.sub(r"^本次成绩[：:].*?$", "", text, flags=re.M).strip()
    text = re.sub(r"总体评价[：:].*?(?=\n\s*\d+[\.、．]|\Z)", "", text, flags=re.S).strip()
    return text or "本次暂无分阶段建议。"


def extract_video_name(report_text: str, report_path: Path) -> str:
    m = re.search(r"视频[：:]\s*([^\n]+)", report_text)
    if m:
        return m.group(1).strip()
    return report_path.stem.replace("_用户版动作分析报告", "")


def score_color(score_text: str) -> str:
    if str(score_text).strip() in ("无", "未完成", "分析中"):
        return WARN

    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", score_text)
    if not m:
        return TEXT_MAIN

    val = float(m.group(1))
    if val >= 1.9:
        return GOOD
    if val >= 1.4:
        return ACCENT
    return WARN


def find_keyframes(report_path: Path) -> List[Path]:
    search_roots = [report_path.parent, OUTPUT_DIR]
    found = []

    for code, stage in STAGE_ORDER:
        candidates = []
        for root in search_roots:
            if not root.exists():
                continue

            patterns = [
                f"{code}_*{stage}*.jpg",
                f"{code}_*{stage}*.png",
                f"*{stage}*frame*.jpg",
                f"*{stage}*frame*.png",
            ]

            for pat in patterns:
                candidates.extend(root.rglob(pat))

        candidates = [p for p in candidates if p.is_file()]
        if candidates:
            rp_mtime = report_path.stat().st_mtime
            candidates.sort(key=lambda p: (abs(p.stat().st_mtime - rp_mtime), -p.stat().st_mtime))
            found.append(candidates[0])

    if len(found) < 5:
        fallback = []
        for root in search_roots:
            if root.exists():
                fallback.extend(root.rglob("*.jpg"))
                fallback.extend(root.rglob("*.png"))

        fallback = [p for p in fallback if p.is_file() and re.search(r"0[1-5]_", p.name)]
        fallback.sort(key=lambda p: p.name)

        for p in fallback:
            if p not in found:
                found.append(p)
            if len(found) >= 5:
                break

    return found[:5]


def open_path(path: Path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as e:
        messagebox.showerror("打开失败", str(e))


def image_to_tk(path: Path, max_w: int, max_h: int):
    try:
        from PIL import Image, ImageTk
        img = Image.open(path).convert("RGB")
        img.thumbnail((max_w, max_h), Image.LANCZOS)

        canvas = Image.new("RGB", (max_w, max_h), (255, 255, 255))
        x = (max_w - img.width) // 2
        y = (max_h - img.height) // 2
        canvas.paste(img, (x, y))
        return ImageTk.PhotoImage(canvas)
    except Exception:
        pass

    try:
        import cv2
        import numpy as np

        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None

        h, w = img.shape[:2]
        scale = min(max_w / max(1, w), max_h / max(1, h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        canvas = np.full((max_h, max_w, 3), 255, dtype=np.uint8)
        x = (max_w - nw) // 2
        y = (max_h - nh) // 2
        canvas[y:y + nh, x:x + nw] = img

        header = f"P6 {max_w} {max_h} 255 ".encode("ascii")
        data = base64.b64encode(header + canvas.tobytes())
        return tk.PhotoImage(data=data)
    except Exception:
        return None


# =========================
# 主窗口
# =========================
class ResultViewer:
    def __init__(self):
        self.root = tk.Tk()

        # V21：启动时先隐藏窗口，避免用户看到空白小窗口。
        # 等界面和最新报告内容加载完成后，再一次性最大化显示。
        try:
            self.root.withdraw()
        except Exception:
            pass

        try:
            self.root.tk.call("tk", "scaling", 1.28)
        except Exception:
            pass

        self.root.title(APP_TITLE)
        self.root.geometry("1900x1040")
        self.root.minsize(1500, 860)
        self.root.configure(bg=BG)

        self.current_report: Optional[Path] = None
        self.current_mtime: float = 0.0
        self.image_refs = []
        self.window_visible = False
        self.hidden_start_time = time.time()

        self.setup_style()
        self.build_ui()
        self.bind_keys()

        # V21：启动时先尝试读取报告，但如果报告还没真正生成，
        # 窗口保持隐藏，不显示“暂无成绩/等待结果”的空界面。
        self.refresh(force=True)

        # 未显示窗口时提高刷新频率，报告一生成就显示。
        self.root.after(500, self.auto_refresh)
        self.root.after(1000, self.check_shutdown_flag)

    def _show_ready_window(self):
        """
        只有在已经有真实报告内容或明确的无效测试报告时才显示窗口。
        避免启动时露出空白/暂无成绩的小窗口。
        """
        if self.window_visible:
            return

        self.window_visible = True

        try:
            self.root.deiconify()
        except Exception:
            pass

        try:
            self.root.state("zoomed")
        except Exception:
            pass

        if sys.platform == "win32":
            try:
                hwnd = self.root.winfo_id()
                ctypes.windll.user32.ShowWindow(hwnd, 3)  # SW_SHOWMAXIMIZED
            except Exception:
                pass

        try:
            self.root.lift()
            self.root.focus_force()
            self.root.attributes("-topmost", True)
            self.root.after(500, lambda: self.root.attributes("-topmost", False))
        except Exception:
            pass

    def setup_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL_BG)
        style.configure("Header.TFrame", background=HEADER_BG)
        style.configure("TButton", font=FONT_BUTTON, padding=(14, 8))
        style.configure("Accent.TButton", font=FONT_BUTTON, padding=(14, 8))

    def build_ui(self):
        # Header
        header = tk.Frame(self.root, bg=HEADER_BG, height=126)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        left_header = tk.Frame(header, bg=HEADER_BG)
        left_header.pack(side=tk.LEFT, fill=tk.Y, padx=24)

        tk.Label(
            left_header,
            text=APP_TITLE,
            font=FONT_TITLE,
            bg=HEADER_BG,
            fg=HEADER_FG
        ).pack(anchor="w", pady=(18, 2))

        tk.Label(
            left_header,
            text="Standing Long Jump Motion Analysis",
            font=FONT_SUBTITLE,
            bg=HEADER_BG,
            fg="#CBD5E1"
        ).pack(anchor="w")

        right_header = tk.Frame(header, bg=HEADER_BG)
        right_header.pack(side=tk.RIGHT, fill=tk.Y, padx=20)

        self.latest_label = tk.Label(
            right_header,
            text="等待结果...",
            font=FONT_SMALL,
            bg=HEADER_BG,
            fg="#CBD5E1"
        )
        self.latest_label.pack(anchor="e", pady=(18, 6))

        btns = tk.Frame(right_header, bg=HEADER_BG)
        btns.pack(anchor="e")

        self.refresh_btn = tk.Button(
            btns,
            text="刷新",
            font=FONT_BUTTON,
            bg="#374151",
            fg="white",
            activebackground="#4B5563",
            relief=tk.FLAT,
            bd=0,
            padx=24,
            pady=11,
            cursor="hand2",
            command=lambda: self.refresh(force=True)
        )
        self.refresh_btn.pack(side=tk.LEFT, padx=4)

        self.back_recorder_btn = tk.Button(
            btns,
            text="返回录制界面",
            font=FONT_BUTTON,
            bg="#2563EB",
            fg="white",
            activebackground="#1D4ED8",
            relief=tk.FLAT,
            bd=0,
            padx=24,
            pady=11,
            cursor="hand2",
            command=self.back_to_recorder
        )
        self.back_recorder_btn.pack(side=tk.LEFT, padx=4)

        self.quit_btn = tk.Button(
            btns,
            text="退出",
            font=FONT_BUTTON,
            bg="#DC2626",
            fg="white",
            activebackground="#B91C1C",
            relief=tk.FLAT,
            bd=0,
            padx=24,
            pady=11,
            cursor="hand2",
            command=self.root.destroy
        )
        self.quit_btn.pack(side=tk.LEFT, padx=4)

        # Main
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)

        # Left panel: images
        self.left_panel = tk.Frame(main, bg=PANEL_BG, bd=1, relief=tk.SOLID)
        self.left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
        self.left_panel.configure(width=980)
        self.left_panel.pack_propagate(False)

        tk.Label(
            self.left_panel,
            text="关键帧",
            font=FONT_CARD_TITLE,
            bg=PANEL_BG,
            fg=TEXT_MAIN
        ).pack(anchor="w", padx=18, pady=(16, 8))

        self.image_grid = tk.Frame(self.left_panel, bg=PANEL_BG)
        self.image_grid.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 14))

        # Right panel
        self.right_panel = tk.Frame(main, bg=PANEL_BG, bd=1, relief=tk.SOLID)
        self.right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(18, 0))

        # Score card
        score_card = tk.Frame(self.right_panel, bg="#F8FAFC", bd=1, relief=tk.SOLID)
        score_card.pack(fill=tk.X, padx=18, pady=(12, 8))

        tk.Label(
            score_card,
            text="本次成绩",
            font=FONT_CARD_TITLE,
            bg="#F8FAFC",
            fg=TEXT_SUB
        ).pack(anchor="w", padx=18, pady=(12, 0))

        self.score_label = tk.Label(
            score_card,
            text="暂无成绩",
            font=FONT_SCORE,
            bg="#F8FAFC",
            fg=TEXT_MAIN
        )
        self.score_label.pack(anchor="w", padx=18, pady=(2, 10))

        self.video_label = tk.Label(
            score_card,
            text="视频：-",
            font=FONT_SMALL,
            bg="#F8FAFC",
            fg=TEXT_SUB,
            wraplength=900,
            justify=tk.LEFT
        )
        self.video_label.pack(anchor="w", padx=22, pady=(0, 8))

        # V21：总体评价单独成卡片，用户不用在长报告里找重点。
        summary_card = tk.Frame(self.right_panel, bg="#FFF7ED", bd=1, relief=tk.SOLID)
        summary_card.pack(fill=tk.X, padx=18, pady=(0, 10))

        tk.Label(
            summary_card,
            text="总体评价",
            font=FONT_CARD_TITLE,
            bg="#FFF7ED",
            fg="#9A3412"
        ).pack(anchor="w", padx=18, pady=(12, 2))

        self.summary_label = tk.Label(
            summary_card,
            text="等待分析结果...",
            font=FONT_BODY,
            bg="#FFF7ED",
            fg=TEXT_MAIN,
            justify=tk.LEFT,
            anchor="w",
            wraplength=760
        )
        self.summary_label.pack(anchor="w", fill=tk.X, padx=18, pady=(0, 14))

        tk.Label(
            self.right_panel,
            text="分阶段建议",
            font=FONT_CARD_TITLE,
            bg=PANEL_BG,
            fg=TEXT_MAIN
        ).pack(anchor="w", padx=18, pady=(0, 8))

        text_frame = tk.Frame(self.right_panel, bg=PANEL_BG)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=18, pady=(0, 18))

        self.report_text = tk.Text(
            text_frame,
            wrap=tk.CHAR,
            font=FONT_BODY,
            bg="#FCFCFD",
            fg=TEXT_MAIN,
            bd=1,
            relief=tk.SOLID,
            padx=24,
            pady=20,
            spacing1=8,
            spacing2=4,
            spacing3=12
        )
        self.report_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.report_text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.report_text.configure(yscrollcommand=scroll.set)

        # 关键：普通段落和编号段落分开设置。
        # numbered 的 lmargin2 会让长文字自动换行后继续缩进，不会顶到最左边。
        self.report_text.tag_configure(
            "normal",
            lmargin1=0,
            lmargin2=0,
            spacing1=10,
            spacing2=5,
            spacing3=16,
        )
        self.report_text.tag_configure(
            "numbered",
            lmargin1=0,
            lmargin2=0,
            spacing1=12,
            spacing2=5,
            spacing3=18,
        )
        self.report_text.tag_configure(
            "section_title",
            lmargin1=0,
            lmargin2=0,
            spacing1=14,
            spacing2=5,
            spacing3=18,
        )

        self.report_text.configure(state=tk.DISABLED)

        self.footer = tk.Label(
            self.root,
            text="R：刷新结果    O：打开结果目录    C / Backspace：返回录制界面    Q / Esc：关闭结果窗口",
            font=FONT_SMALL,
            bg=BG,
            fg=TEXT_SUB
        )
        self.footer.pack(side=tk.BOTTOM, fill=tk.X, padx=18, pady=(0, 10))

    def bind_keys(self):
        self.root.bind("<KeyPress-r>", lambda e: self.refresh(force=True))
        self.root.bind("<KeyPress-R>", lambda e: self.refresh(force=True))
        self.root.bind("<KeyPress-o>", lambda e: self.open_output())
        self.root.bind("<KeyPress-O>", lambda e: self.open_output())
        self.root.bind("<KeyPress-c>", lambda e: self.back_to_recorder())
        self.root.bind("<KeyPress-C>", lambda e: self.back_to_recorder())
        self.root.bind("<BackSpace>", lambda e: self.back_to_recorder())
        self.root.bind("<KeyPress-q>", lambda e: self.root.destroy())
        self.root.bind("<KeyPress-Q>", lambda e: self.root.destroy())
        self.root.bind("<Escape>", lambda e: self.root.destroy())

    def back_to_recorder(self):
        self._user_returned_to_recorder = True
        ok = return_to_recorder_window()
        if not ok:
            messagebox.showwarning(
                "未找到录制界面",
                "没有找到“立定跳远录制器”窗口。\n\n"
                "可能是录制界面尚未启动，或者窗口标题被修改。"
            )

    def open_output(self):
        if OUTPUT_DIR.exists():
            open_path(OUTPUT_DIR)
        else:
            messagebox.showwarning("提示", f"输出目录不存在：{OUTPUT_DIR}")

    def set_summary_text(self, text: str):
        """设置总体评价卡片。"""
        try:
            text = str(text or "本次测试已完成").strip()

            # V21：防止某些自动换行情况下，最后一个“。”单独跑到下一行。
            # 对总体评价卡片来说，末尾句号不是必须的。
            if text.endswith("。"):
                text = text[:-1]

            self.summary_label.configure(text=text)
        except Exception:
            pass

    def set_report_text(self, text: str):
        """
        用 Text tag 插入分阶段建议。
        V21：Text 改为 wrap=tk.CHAR，避免中文长句在空格处把“2.”和“下蹲：”拆成两行。
        """
        self.report_text.configure(state=tk.NORMAL)
        self.report_text.delete("1.0", tk.END)

        # 再做一次清洗，防止原始文本或旧报告里已经存在编号拆行。
        text = clean_report_for_display(text)
        lines = text.splitlines()

        last_blank = False
        for line in lines:
            stripped = line.strip()

            if not stripped:
                if not last_blank:
                    self.report_text.insert(tk.END, "\n", "normal")
                last_blank = True
                continue
            last_blank = False

            # 统一编号格式，避免“2.     下蹲”这类显示问题。
            stripped = re.sub(r"^(\d+)\s*[、．]\s*", r"\1. ", stripped)
            stripped = re.sub(r"^(\d+\.)\s*", r"\1 ", stripped)

            # 避免把完整报告标题又显示一遍。
            if stripped in ("立定跳远动作分析报告", "用户版动作分析报告"):
                continue
            if re.match(r"^视频[：:]", stripped) or re.match(r"^本次成绩[：:]", stripped):
                continue

            if re.match(r"^\d+\.\s+", stripped):
                self.report_text.insert(tk.END, stripped + "\n", "numbered")
            elif stripped.endswith("：") or stripped.endswith(":"):
                self.report_text.insert(tk.END, stripped + "\n", "section_title")
            else:
                self.report_text.insert(tk.END, stripped + "\n", "normal")

        self.report_text.configure(state=tk.DISABLED)

    def clear_images(self):
        for child in self.image_grid.winfo_children():
            child.destroy()
        self.image_refs.clear()

    def render_images(self, image_paths: List[Path]):
        self.clear_images()

        if not image_paths:
            empty = tk.Label(
                self.image_grid,
                text="未生成关键帧\n\n本次未检测到完整有效的立定跳远动作，\n因此左侧不显示阶段关键帧。",
                font=FONT_BODY,
                bg=PANEL_BG,
                fg=TEXT_SUB,
                justify="center"
            )
            empty.pack(expand=True)
            return

        thumb_w, thumb_h = 445, 265

        for idx, path in enumerate(image_paths):
            row = idx // 2
            col = idx % 2

            card = tk.Frame(self.image_grid, bg="#FFFFFF", bd=1, relief=tk.SOLID)
            card.grid(row=row, column=col, sticky="nsew", padx=8, pady=8)

            img = image_to_tk(path, thumb_w, thumb_h)
            if img is not None:
                self.image_refs.append(img)
                img_label = tk.Label(card, image=img, bg="#FFFFFF")
                img_label.pack(padx=8, pady=(8, 4))
            else:
                img_label = tk.Label(
                    card,
                    text="图片加载失败",
                    font=FONT_SMALL,
                    bg="#FFFFFF",
                    fg=BAD,
                    width=42,
                    height=10
                )
                img_label.pack(padx=8, pady=(8, 4))

            display_name = path.name
            label = tk.Label(
                card,
                text=display_name,
                font=FONT_SMALL,
                bg="#FFFFFF",
                fg=TEXT_MAIN,
                wraplength=thumb_w
            )
            label.pack(padx=8, pady=(0, 8))

        for c in range(2):
            self.image_grid.grid_columnconfigure(c, weight=1)

    def refresh(self, force=False):
        report = find_latest_report()

        # 如果最新录制视频比最新报告更新，说明可能刚录完还没出报告，
        # 或本次视频没有检测到有效立定跳远动作。这里先做显示层兜底。
        fallback_needed, latest_video, waiting = should_show_no_detection_fallback(report)

        if fallback_needed and latest_video is not None:
            video_name = latest_video.name

            # 录制过程中只发现“有新视频但还没出报告”时，不再刷新界面、不再置顶。
            # 否则用户下一次录制时，旧报告窗口会不断抢到最上层挡住摄像头。
            if waiting:
                return

            # 只有超过等待时间、确实没有结果时，才显示“未检测到有效测试”。
            state_key = ("no_detection", latest_video, latest_video.stat().st_mtime)
            if not force and getattr(self, "_last_fallback_state", None) == state_key:
                return
            self._last_fallback_state = state_key

            self.current_report = None
            self.current_mtime = 0.0

            report_text = build_no_detection_report(video_name)
            score = "无"
            latest_text = f"未检测到有效测试：{video_name}    {time.strftime('%H:%M:%S')}"

            self.latest_label.configure(text=latest_text)
            self.score_label.configure(text=score, fg=score_color(score))
            self.video_label.configure(text=f"视频：{video_name}")
            self.set_summary_text(extract_overall_summary(report_text))
            self.set_report_text(extract_stage_advice_text(report_text))
            self.render_images([])

            # 无效测试结果只显示/置顶一次。
            self._show_ready_window()
            force_tk_window_to_front(self.root, seconds=1.0)
            return

        self._last_fallback_state = None

        if report is None:
            # V21：没有真实报告时，如果窗口还没显示，就继续隐藏等待。
            # 不再显示“暂无成绩/等待结果”的空界面。
            if not self.window_visible:
                return

            self.current_report = None
            self.current_mtime = 0.0
            self.latest_label.configure(text="未找到报告")
            self.score_label.configure(text="无", fg=score_color("无"))
            self.video_label.configure(text="视频：-")
            fallback_text = build_no_detection_report("")
            self.set_summary_text(extract_overall_summary(fallback_text))
            self.set_report_text(extract_stage_advice_text(fallback_text))
            self.render_images([])
            return

        mtime = report.stat().st_mtime
        if not force and self.current_report == report and self.current_mtime == mtime:
            return

        self.current_report = report
        self.current_mtime = mtime

        raw_report_text = read_text_smart(report)
        video_name = extract_video_name(raw_report_text, report)

        # 如果成绩为“暂未测量/无/无法计算”，显示层直接视为无效测试，
        # 不再展示错误的五阶段关键帧和动作建议。
        report_text = normalize_invalid_report_if_needed(raw_report_text, video_name)
        display_text = clean_report_for_display(report_text)
        no_detection = is_no_detection_report(report_text) or has_invalid_score(raw_report_text)

        score = extract_score(report_text)

        self.latest_label.configure(
            text=f"最新结果：{report.name}    {time.strftime('%H:%M:%S')}"
        )
        self.score_label.configure(text=score, fg=score_color(score))
        self.video_label.configure(text=f"视频：{video_name}")
        self.set_summary_text(extract_overall_summary(display_text))
        self.set_report_text(extract_stage_advice_text(display_text))

        if no_detection or score in ("无", "未完成"):
            self.render_images([])
        else:
            images = find_keyframes(report)
            self.render_images(images)

        # 真实报告内容已经加载完成，此时才显示窗口。
        self._show_ready_window()

        # 新报告刷新出来时，把结果窗口拉到最前面。
        # 同一份报告只置顶一次，避免用户返回录制界面后旧报告继续抢焦点。
        report_key = (str(report), float(mtime))
        if getattr(self, "_last_front_report_key", None) != report_key:
            self._last_front_report_key = report_key
            self._user_returned_to_recorder = False
            force_tk_window_to_front(self.root, seconds=1.2)

    def auto_refresh(self):
        try:
            self.refresh(force=False)

            # 如果被误启动，但一直没有真实报告，就自动退出。
            # 这样不会再出现“暂无成绩/等待结果”的空白结果窗口。
            if not self.window_visible and time.time() - self.hidden_start_time > 6:
                try:
                    self.root.destroy()
                except Exception:
                    pass
                return
        finally:
            try:
                delay = 400 if not self.window_visible else 1500
                self.root.after(delay, self.auto_refresh)
            except Exception:
                pass

    def check_shutdown_flag(self):
        try:
            if SHUTDOWN_FLAG.exists():
                self.root.destroy()
                return
        except Exception:
            pass

        try:
            self.root.after(1000, self.check_shutdown_flag)
        except Exception:
            pass

    def run(self):
        self.root.mainloop()


def main():
    app = ResultViewer()
    app.run()


if __name__ == "__main__":
    main()
