# -*- coding: utf-8 -*-
"""
立定跳远系统 - 常驻分析服务 analyzer_service.py

作用：
1. 常驻监控 incoming_videos 文件夹；
2. 发现新视频后移动到 input_videos；
3. 直接调用 analyzer.py 里的函数进行分析；
4. analyzer.py 和 YOLO 模型只加载一次，不再每个视频重新启动一次；
5. 有效视频归档到 processed_videos；无效视频直接删除。

相比旧版 watch_folder.py：
旧版：
    新视频 -> subprocess 运行 analyzer.py -> 每次重新加载 YOLO -> 慢

新版：
    启动服务时 import analyzer.py -> YOLO 加载一次
    后续每个视频直接调用 analyzer.run_normal_processing()
"""

import os
import sys
import time
import shutil
import traceback
import json
import math
import re
import hashlib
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
INCOMING_DIR = PROJECT_ROOT / "incoming_videos"
INPUT_DIR = PROJECT_ROOT / "input_videos"
OUTPUT_DIR = PROJECT_ROOT / "output"
USER_REPORT_DIR = OUTPUT_DIR / "用户版报告"  # 兼容旧目录；v38 起报告优先在 output/视频名/ 内
PROCESSED_DIR = PROJECT_ROOT / "processed_videos"
SHUTDOWN_FLAG = PROJECT_ROOT / "shutdown.flag"
STATUS_DIR = PROJECT_ROOT / "status"
RECORDING_JOBS_DIR = PROJECT_ROOT / "recording_jobs"
CALIBRATION_HISTORY_DIR = PROJECT_ROOT / "calibration" / "history"
STATUS_FILE = STATUS_DIR / "analysis_status.json"
LATEST_RESULT_FILE = STATUS_DIR / "latest_result.json"
OUTPUT_LATEST_RESULT_FILE = OUTPUT_DIR / "latest_result.json"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv"}

# recorder.py 是先写 temp_recording，再 move 到 incoming_videos。
# 所以这里不用再等 5 秒，短等待即可。
STABLE_SECONDS = 0.5
CHECK_INTERVAL = 0.25

# 分析服务启动后，是否自动打开报告文件夹。
# 有 result_viewer.py 后，一般不需要打开文件夹。
OPEN_REPORT_FOLDER_AFTER_ANALYSIS = False


def ensure_dirs():
    # v9：不再创建 output/用户版报告 旧目录。
    # 报告现在保存在 output/时间_立定跳远/用户版动作分析报告.txt
    for d in [INCOMING_DIR, INPUT_DIR, OUTPUT_DIR, PROCESSED_DIR, STATUS_DIR, RECORDING_JOBS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def find_latest_user_report(after_ts: float = 0.0):
    """
    找到最新用户版报告。只有报告文件真实存在，主控面板才允许打开 result_viewer。

    v8：兼容新结构：
        output/视频名/用户版动作分析报告.txt
    也兼容旧结构：
        output/用户版报告/xxx_用户版动作分析报告.txt
    """
    try:
        reports = []
        if OUTPUT_DIR.exists():
            reports.extend(OUTPUT_DIR.rglob("*用户版动作分析报告.txt"))
            reports.extend(OUTPUT_DIR.rglob("*动作分析报告.txt"))

        uniq = []
        seen = set()
        for p in reports:
            try:
                if not p.is_file():
                    continue
                rp = str(p.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                uniq.append(p)
            except Exception:
                pass

        if not uniq:
            return None

        uniq.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in uniq:
            if p.stat().st_mtime >= after_ts - 1.0:
                return p
        return uniq[0]
    except Exception:
        return None


def write_analysis_status(state: str, video_name: str = "", message: str = "", report_path: str = ""):
    """
    写入分析状态，供 recorder.py 实时读取并显示。
    state:
      idle      = 分析服务空闲
      loading   = 正在加载模型
      analyzing = 正在分析
      done      = 分析完成
      failed    = 分析失败
      stopped   = 服务已退出
    """
    try:
        STATUS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "state": state,
            "video_name": video_name or "",
            "message": message or "",
            "report_path": report_path or "",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at_epoch": time.time(),
        }
        tmp = STATUS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(STATUS_FILE)
    except Exception as e:
        print(f"⚠️ 写入分析状态失败：{e}")


def should_shutdown() -> bool:
    return SHUTDOWN_FLAG.exists()


def is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTS


def unique_path(folder: Path, filename: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / filename
    if not p.exists():
        return p

    stem = p.stem
    suffix = p.suffix
    i = 1
    while True:
        candidate = folder / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


def wait_until_file_stable(path: Path, stable_seconds=STABLE_SECONDS, interval=CHECK_INTERVAL, timeout=120) -> bool:
    print(f"检测到新视频：{path.name}")
    print("等待文件写入完成...")

    start_time = time.time()
    last_size = -1
    stable_for = 0.0

    while True:
        if should_shutdown():
            print("收到关闭信号，停止等待文件稳定。")
            return False

        if time.time() - start_time > timeout:
            print("等待文件稳定超时。")
            return False

        if not path.exists():
            time.sleep(interval)
            continue

        try:
            size = path.stat().st_size
        except Exception:
            time.sleep(interval)
            continue

        if size > 0 and size == last_size:
            stable_for += interval
        else:
            stable_for = 0.0
            last_size = size

        if stable_for >= stable_seconds:
            print("文件已稳定，可以分析。")
            return True

        time.sleep(interval)


def archive_existing_input_videos():
    """
    analyzer.py 会处理 input_videos 里的所有视频。
    为了每次只分析一个新视频，这里先把 input_videos 里的旧视频移走。
    """
    if not INPUT_DIR.exists():
        return

    old_files = [p for p in INPUT_DIR.iterdir() if is_video_file(p)]
    if not old_files:
        return

    archive_dir = PROCESSED_DIR / "_old_input_videos"
    archive_dir.mkdir(parents=True, exist_ok=True)

    for p in old_files:
        try:
            target = unique_path(archive_dir, p.name)
            shutil.move(str(p), str(target))
            print(f"已移走旧输入视频：{p.name}")
        except Exception as e:
            print(f"⚠️ 旧输入视频移动失败：{p}，原因：{e}")


def move_to_input(src_video: Path) -> Path:
    archive_existing_input_videos()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = f"{timestamp}_{src_video.stem}{src_video.suffix}"
    dst = unique_path(INPUT_DIR, safe_name)

    shutil.move(str(src_video), str(dst))
    print(f"已送入分析文件夹：{dst.name}")
    return dst


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_recording_job(src_video: Path):
    """Load the immutable calibration binding created by the Web recorder."""
    manifest_path = RECORDING_JOBS_DIR / f"{Path(src_video).stem}.recording.json"
    if not manifest_path.exists():
        return None, None
    try:
        job = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(job.get("video_name") or "") != Path(src_video).name:
            raise RuntimeError("任务中的视频名与待分析视频不一致")
        return job, manifest_path
    except Exception as e:
        raise RuntimeError(f"录制任务 JSON 无法读取或不匹配：{manifest_path}，原因：{e}") from e


def resolve_bound_calibration(recording_job: dict) -> Path:
    """Validate a recording job and return its immutable mat_config path."""
    if str((recording_job or {}).get("schema_version") or "") != "recording_calibration_binding_v1":
        raise RuntimeError("录制任务缺少受支持的标定绑定版本")

    calibration_id = str(recording_job.get("calibration_id") or "").strip()
    raw_path = str(recording_job.get("bound_mat_config") or "").strip()
    expected_sha256 = str(recording_job.get("mat_config_sha256") or "").strip().lower()
    if not calibration_id or not raw_path or not expected_sha256:
        raise RuntimeError("录制任务的 calibration_id、配置路径或 SHA-256 不完整")

    config_path = Path(raw_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config_path = config_path.resolve()
    history_root = CALIBRATION_HISTORY_DIR.resolve()
    try:
        config_path.relative_to(history_root)
    except Exception as e:
        raise RuntimeError("录制任务指向的标定配置不在 calibration/history 中") from e
    if config_path.name != "mat_config.json" or not config_path.exists():
        raise RuntimeError(f"录制绑定的标定配置不存在：{config_path}")

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if str(cfg.get("calibration_id") or "").strip() != calibration_id:
        raise RuntimeError("录制任务与历史标定配置的 calibration_id 不一致")
    actual_sha256 = _sha256_file(config_path).lower()
    if actual_sha256 != expected_sha256:
        raise RuntimeError("录制绑定的历史标定配置已发生变化，SHA-256 校验失败")
    if not (config_path.parent / "empty_mat.jpg").exists():
        raise RuntimeError("录制绑定的历史标定缺少 empty_mat.jpg")
    return config_path


def move_analyzed_video(input_video: Path, success: bool):
    """
    v13：保守删除无效视频，并过滤0米成绩。

    成功：
        移动到 processed_videos。
    失败 / 未检测到完整立定跳远：
        直接删除，不再保存到 processed_videos，也不再保存到 failed_videos。
    """
    if not input_video or not input_video.exists():
        return

    if not success:
        delete_video_file(input_video, "未检测到完整有效立定跳远，或本次分析未生成有效成绩")
        return

    target = unique_path(PROCESSED_DIR, input_video.name)

    try:
        shutil.move(str(input_video), str(target))
        print(f"已归档视频：{target}")
    except Exception as e:
        print(f"⚠️ 视频归档失败：{e}")


def scan_new_videos():
    if not INCOMING_DIR.exists():
        return []
    videos = [p for p in INCOMING_DIR.iterdir() if is_video_file(p)]
    return sorted(videos, key=lambda p: p.stat().st_mtime)


def _text_has_invalid_score(text: str) -> bool:
    """
    判断用户版报告是否属于“未检测到完整立定跳远/无成绩”。

    v14：0.00米或小于 0.10 米也视为无效，避免把误判的 0 米当正式结果展示。
    """
    text = str(text or "")

    invalid_keywords = [
        "本次成绩：无",
        "本次成绩: 无",
        "本次成绩：未完成",
        "本次成绩: 未完成",
        "本次成绩：暂未测量",
        "未检测到完整",
        "未检测到完整有效",
        "未生成分阶段建议",
        "无法计算本次成绩",
    ]

    if any(k in text for k in invalid_keywords):
        return True

    try:
        m = re.search(r"本次成绩[：:]\s*约?\s*([0-9]+(?:\.[0-9]+)?)\s*米", text)
        if m and float(m.group(1)) < 0.10:
            return True
    except Exception:
        pass

    return False


def _value_is_valid_score(value) -> bool:
    """
    判断 keyframe_df 中的成绩字段是否有效。
    约 1.52 米 / 1.52 / 152 都认为有效；
    无、未完成、暂未测量、nan 等认为无效。
    """
    if value is None:
        return False

    s = str(value).strip()
    if not s:
        return False

    bad_words = ["无", "未完成", "暂无", "暂未", "无法", "失败", "nan", "none", "N/A", "n/a"]
    if any(w in s for w in bad_words):
        return False

    try:
        # 允许“约 1.52 米”这种字符串。
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s)
        if not m:
            return False
        num = float(m.group(1))
        return num >= 0.10
    except Exception:
        return False


def is_invalid_jump_dataframe(keyframe_df) -> bool:
    """
    判断本次分析是否没有得到完整有效的立定跳远成绩。

    返回 True 表示：
    - 不保存本次视频；
    - 不保留本次 output/时间_立定跳远 结果文件夹；
    - 不自动打开结果窗口。
    """
    try:
        if keyframe_df is None:
            return True
        if getattr(keyframe_df, "empty", True):
            return True

        # 优先看用户最终成绩字段。
        for col in ["本次成绩_显示", "本次成绩_m", "本次成绩_cm"]:
            if col in keyframe_df.columns:
                vals = []
                try:
                    vals = list(keyframe_df[col].dropna())
                except Exception:
                    vals = list(keyframe_df[col])
                if any(_value_is_valid_score(v) for v in vals):
                    return False

        # 如果没有任何成绩字段，也视为无效。
        return True
    except Exception:
        return True


def _safe_remove_result_dir(path_text: str) -> bool:
    """
    删除本次无效测试产生的结果目录，只允许删除 OUTPUT_DIR 下面的子目录。
    """
    try:
        if not path_text:
            return False

        p = Path(str(path_text)).resolve()
        out_root = OUTPUT_DIR.resolve()

        # 只删除 output 下面的子目录，绝不删除 output 根目录。
        if p == out_root:
            return False
        try:
            p.relative_to(out_root)
        except Exception:
            return False

        if p.exists() and p.is_dir():
            shutil.rmtree(str(p), ignore_errors=True)
            print(f"已删除无效测试结果目录：{p}")
            return True
    except Exception as e:
        print(f"⚠️ 删除无效测试结果目录失败：{e}")
    return False



def read_text_smart(path: Path, max_chars: int = 12000) -> str:
    """读取报告文本，兼容 utf-8/utf-8-sig/gbk。"""
    if not path:
        return ""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return p.read_text(encoding=enc, errors="ignore")[:max_chars]
        except Exception:
            pass
    return ""


def _json_clean_value(value):
    """把 pandas/numpy/NaN 等值转成 JSON 能安全保存的值。"""
    try:
        if value is None:
            return None
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                return None
            return value
        # numpy / pandas 标量
        if hasattr(value, "item"):
            return _json_clean_value(value.item())
        s = str(value)
        if s.lower() in ("nan", "none", "nat"):
            return None
        return s
    except Exception:
        return str(value)


def _first_df_value(df, columns):
    """从 DataFrame 中按列名取第一个非空值；不强依赖 pandas。"""
    try:
        if df is None or getattr(df, "empty", True):
            return None
        for col in columns:
            if col not in df.columns:
                continue
            try:
                values = list(df[col].dropna())
            except Exception:
                values = list(df[col])
            for v in values:
                cleaned = _json_clean_value(v)
                if cleaned not in (None, ""):
                    return cleaned
    except Exception:
        pass
    return None


def _first_result_dir_from_keyframe_df(keyframe_df):
    value = _first_df_value(keyframe_df, ["结果目录"])
    if value:
        return Path(str(value))
    return None


def _first_keydata_csv_from_keyframe_df(keyframe_df):
    value = _first_df_value(keyframe_df, ["成绩与关键数据CSV"])
    return str(value) if value else ""


def _first_score_from_keyframe_df(keyframe_df):
    value = _first_df_value(keyframe_df, ["本次成绩_显示", "本次成绩_m", "本次成绩_cm"])
    if value is None:
        return ""
    s = str(value).strip()
    if not s:
        return ""
    # cm 数值转 m 显示
    try:
        if "本次成绩_cm" in getattr(keyframe_df, "columns", []) and isinstance(value, (int, float)) and float(value) > 10:
            return f"约 {float(value) / 100.0:.2f} 米"
    except Exception:
        pass
    if "米" in s:
        return s
    try:
        num = float(re.search(r"([0-9]+(?:\.[0-9]+)?)", s).group(1))
        if num > 10:
            return f"约 {num / 100.0:.2f} 米"
        return f"约 {num:.2f} 米"
    except Exception:
        return s


def _extract_score_from_report(report_text: str) -> str:
    text = str(report_text or "")
    m = re.search(r"本次成绩[：:]\s*(约?\s*[0-9]+(?:\.[0-9]+)?\s*米)", text)
    if m:
        return m.group(1).strip()
    m = re.search(r"约\s*([0-9]+(?:\.[0-9]+)?)\s*米", text)
    if m:
        return f"约 {m.group(1)} 米"
    return ""


def _collect_result_images(result_dir: Path):
    images = []
    if not result_dir or not result_dir.exists():
        return images
    for img in sorted(list(result_dir.rglob("*.jpg")) + list(result_dir.rglob("*.png"))):
        name = img.name
        if not (
            name.startswith("01_") or name.startswith("02_") or name.startswith("03_")
            or name.startswith("04_") or name.startswith("05_") or "预摆" in name
            or "下蹲" in name or "起跳" in name or "腾空" in name or "落地" in name
        ):
            continue
        try:
            rel = img.resolve().relative_to(OUTPUT_DIR.resolve())
            images.append({"name": name, "relative_path": str(rel).replace("\\", "/"), "path": str(img)})
        except Exception:
            images.append({"name": name, "relative_path": "", "path": str(img)})
    return images[:8]


def _build_keyframe_summary(keyframe_df):
    result = {}
    try:
        if keyframe_df is None or getattr(keyframe_df, "empty", True):
            return result
        row = keyframe_df.iloc[0]
        for col in [
            "预摆帧", "下蹲帧", "起跳帧", "腾空帧", "落地帧",
            "落地触地帧", "落地缓冲帧", "动作分析结束帧",
            "地面y", "离地归零阈值", "距离测量状态", "距离测量说明",
            "起跳线检查结果", "起跳线检查说明",
        ]:
            if col in keyframe_df.columns:
                result[col] = _json_clean_value(row[col])
    except Exception:
        pass
    return result


def _find_recent_analyzer_result_dir(after_ts: float = 0.0, max_age_seconds: float = 180.0) -> Path | None:
    """
    v31：无效测试兜底报告优先写进 analyzer.py 已经创建的本次结果目录。

    旧版在 keyframe_df 没有“结果目录”字段时，会新建：
        output/时间_立定跳远_无效测试
    但 analyzer.py 往往已经先创建了：
        output/时间_立定跳远
    于是同一次测试会在 output 根目录留下两个文件夹。

    这里优先复用最近创建/修改的正常结果目录，避免多出一个“_无效测试”。
    """
    try:
        if not OUTPUT_DIR.exists():
            return None

        now = time.time()
        candidates = []
        for d in OUTPUT_DIR.iterdir():
            if not d.is_dir():
                continue
            name = d.name
            if "立定跳远" not in name:
                continue
            if name.endswith("_无效测试") or "无效测试" in name:
                continue
            try:
                mt = d.stat().st_mtime
            except Exception:
                continue
            if after_ts and mt < after_ts - 3:
                continue
            if max_age_seconds and now - mt > max_age_seconds:
                continue
            candidates.append((mt, d))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    except Exception:
        return None


def ensure_fallback_report(input_video_name: str, keyframe_df=None, message: str = "", after_ts: float = 0.0) -> Path | None:
    """
    即使本次测试无效，也保留一个用户能看到的报告。
    v31：优先写入本次已有的“时间_立定跳远”目录，不再额外制造“_无效测试”兄弟目录。
    """
    result_dir = _first_result_dir_from_keyframe_df(keyframe_df)
    if result_dir is None:
        result_dir = _find_recent_analyzer_result_dir(after_ts=after_ts)
    if result_dir is None:
        # 只有在 analyzer.py 完全没有创建任何结果目录时，才创建兜底目录。
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_dir = OUTPUT_DIR / f"{timestamp}_立定跳远"
    try:
        result_dir.mkdir(parents=True, exist_ok=True)
        report_path = result_dir / "用户版动作分析报告.txt"
        if report_path.exists():
            return report_path

        key_summary = _build_keyframe_summary(keyframe_df)
        lines = [
            "立定跳远动作分析报告",
            f"视频：{input_video_name}",
            "本次成绩：暂未测量",
            "",
            "总体评价：",
            "本次没有得到有效成绩。系统已经完成视频检测，但脚部落地或距离测量信息不足，建议重新测试。",
            "",
            "可能原因：",
            "1. 人物脚部或落地垫没有完整进入画面。",
            "2. 录制时间过短，没有完整拍到准备、起跳、腾空和落地。",
            "3. 画面角度、光线或遮挡导致 YOLO 没有稳定识别脚踝/脚部关键点。",
            "",
            "分阶段建议：",
            "1. 预摆：本次识别不够稳定，建议重新测试。",
            "2. 下蹲：本次识别不够稳定，建议重新测试。",
            "3. 起跳：本次识别不够稳定，建议重新测试。",
            "4. 腾空：本次识别不够稳定，建议重新测试。",
            "5. 落地：本次落地或测距信息不足，建议重新测试。",
        ]
        if message:
            lines.extend(["", "系统说明：", str(message)])
        if key_summary:
            lines.extend(["", "调试摘要："])
            for k, v in key_summary.items():
                lines.append(f"{k}：{v}")
        report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        return report_path
    except Exception as e:
        print(f"⚠️ 写入兜底报告失败：{e}")
        return None


def build_latest_result_payload(
    state: str,
    input_video_name: str = "",
    message: str = "",
    report_path: Path | None = None,
    keyframe_df=None,
    elapsed: float | None = None,
):
    """生成 Web 稳定读取的 latest_result.json 内容。"""
    result_dir = _first_result_dir_from_keyframe_df(keyframe_df)

    if report_path is not None:
        try:
            report_path = Path(report_path)
            if result_dir is None and report_path.exists():
                result_dir = report_path.parent
        except Exception:
            report_path = None

    report_text = read_text_smart(report_path) if report_path else ""
    score = _extract_score_from_report(report_text) or _first_score_from_keyframe_df(keyframe_df)

    valid_score = bool(score) and not _text_has_invalid_score(report_text) and _value_is_valid_score(score)

    keydata_csv = _first_keydata_csv_from_keyframe_df(keyframe_df)
    images = _collect_result_images(result_dir) if result_dir is not None else []

    modified_time = ""
    try:
        if result_dir is not None and result_dir.exists():
            modified_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(result_dir.stat().st_mtime))
    except Exception:
        pass

    payload = {
        "ok": True,
        "state": state,
        "valid_score": valid_score,
        "video_name": input_video_name or "",
        "message": message or "",
        "elapsed_seconds": round(float(elapsed), 2) if elapsed is not None else None,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "updated_at_epoch": time.time(),
        "name": result_dir.name if result_dir is not None else "",
        "path": str(result_dir) if result_dir is not None else "",
        "modified_time": modified_time,
        "score": score if valid_score else "",
        "score_raw": score,
        "report_path": str(report_path) if report_path is not None else "",
        "report_text": report_text,
        "images": images,
        "key_data_csv": keydata_csv,
        "keyframes": _build_keyframe_summary(keyframe_df),
    }
    return payload


def write_latest_result_json(payload: dict):
    """同时写 status/latest_result.json 和 output/latest_result.json，方便 Web 和人工排查。"""
    for path in [LATEST_RESULT_FILE, OUTPUT_LATEST_RESULT_FILE]:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)
        except Exception as e:
            print(f"⚠️ 写入 latest_result.json 失败：{path}，原因：{e}")


def mark_invalid_but_keep_report(input_video: Path, keyframe_df=None, latest_report=None, message: str = "", elapsed: float | None = None):
    """
    v15：无效测试不再删除 output 结果目录。
    旧逻辑会生成报告后马上删除，Web 端就只能显示“没有报告”。
    新逻辑保留报告，并写入 latest_result.json，让页面明确显示“本次无有效成绩/建议重测”。
    """
    report = Path(latest_report) if latest_report is not None else None
    if report is None or not report.exists():
        _fallback_after_ts = 0.0
        try:
            if elapsed is not None:
                _fallback_after_ts = time.time() - float(elapsed) - 3
        except Exception:
            _fallback_after_ts = 0.0
        report = ensure_fallback_report(
            input_video.name if input_video else "",
            keyframe_df=keyframe_df,
            message=message,
            after_ts=_fallback_after_ts,
        )

    payload = build_latest_result_payload(
        state="invalid",
        input_video_name=input_video.name if input_video else "",
        message=message or "分析完成，但本次没有得到有效成绩，建议重新测试。",
        report_path=report,
        keyframe_df=keyframe_df,
        elapsed=elapsed,
    )
    write_latest_result_json(payload)

    write_analysis_status(
        "done",
        input_video.name if input_video else "",
        message or "分析完成，但本次没有得到有效成绩，已保留报告供查看。",
        report_path=str(report) if report else "",
    )
    print("⚠️ 本次为无效测试，但已保留报告和结果目录，方便 Web 显示与排查。")
    return False


def cleanup_invalid_result_outputs(keyframe_df=None, latest_report=None):
    """
    删除未检测到完整立定跳远时产生的 output 结果文件夹。
    """
    removed = 0

    try:
        if keyframe_df is not None and not getattr(keyframe_df, "empty", True):
            for col in ["结果目录"]:
                if col in keyframe_df.columns:
                    for v in keyframe_df[col].dropna().tolist():
                        if _safe_remove_result_dir(str(v)):
                            removed += 1
    except Exception:
        pass

    try:
        if latest_report is not None:
            rp = Path(latest_report)
            if rp.exists():
                # 新结构报告位于 output/时间_立定跳远/用户版动作分析报告.txt，
                # 删除父目录即可。
                if _safe_remove_result_dir(str(rp.parent)):
                    removed += 1
                elif rp.exists():
                    try:
                        rp.unlink()
                        removed += 1
                    except Exception:
                        pass
    except Exception:
        pass

    return removed


def delete_video_file(path: Path, reason: str = ""):
    """
    删除无效测试视频，不再进入 processed_videos。
    """
    try:
        if path and Path(path).exists():
            Path(path).unlink()
            if reason:
                print(f"已删除视频：{path}，原因：{reason}")
            else:
                print(f"已删除视频：{path}")
            return True
    except Exception as e:
        print(f"⚠️ 删除视频失败：{path}，原因：{e}")
    return False


def open_report_folder():
    if not OPEN_REPORT_FOLDER_AFTER_ANALYSIS:
        return

    report_dir = OUTPUT_DIR / "用户版报告"
    try:
        if report_dir.exists():
            os.startfile(str(report_dir))
    except Exception as e:
        print(f"打开报告文件夹失败：{e}")


def load_analyzer_once():
    """
    导入 analyzer.py。
    这一步会加载 YOLO 模型，所以会慢一点；
    但只在服务启动时做一次。
    """
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))

    write_analysis_status("loading", "", "正在加载分析模型")
    print("=" * 60)
    print("正在加载 analyzer.py 和 YOLO 模型，请稍候...")
    print("=" * 60)

    import analyzer  # noqa

    print("=" * 60)
    print("✅ analyzer.py 已加载，YOLO 模型已常驻内存")
    print("后续视频不再重复启动 analyzer.py")
    print("=" * 60)

    write_analysis_status("idle", "", "分析服务已就绪")
    return analyzer


def analyze_one_video(analyzer_module, input_video: Path, recording_job=None, recording_job_path=None) -> bool:
    """
    直接调用 analyzer.py 中的函数。

    v15 Web 修复重点：
    - 不再把“无效测试”的结果目录和报告删掉；
    - 每次分析结束都写 latest_result.json；
    - Web 页面只要看到 latest_result.json 或报告，就能给用户明确反馈。
    """
    print("\n" + "=" * 60)
    print(f"开始分析视频：{input_video.name}")
    print("=" * 60)
    write_analysis_status("analyzing", input_video.name, "视频分析中")

    start_ts = time.time()
    previous_mat_config_path = getattr(analyzer_module, "MAT_CONFIG_PATH", None)
    previous_recording_job = getattr(analyzer_module, "ACTIVE_RECORDING_JOB", None)

    try:
        if recording_job is not None:
            bound_config_path = resolve_bound_calibration(recording_job)
            analyzer_module.MAT_CONFIG_PATH = str(bound_config_path)
            analyzer_module.ACTIVE_RECORDING_JOB = {
                **recording_job,
                "manifest_path": str(recording_job_path or ""),
            }
            print(
                f"使用录制时绑定的自动标定：{recording_job.get('calibration_id', '')} "
                f"({bound_config_path})"
            )
        else:
            analyzer_module.ACTIVE_RECORDING_JOB = None
            print("⚠️ 该视频没有录制任务 JSON；按旧视频兼容流程使用当前标定。")

        # analyzer.py remains imported between videos. Invalidate its calibration
        # cache so a newly saved AprilTag calibration is used by the next run.
        if hasattr(analyzer_module, "invalidate_mat_config_cache"):
            analyzer_module.invalidate_mat_config_cache()
        normal_stage_df, keyframe_df = analyzer_module.run_normal_processing()

        if normal_stage_df is None:
            elapsed = time.time() - start_ts
            return mark_invalid_but_keep_report(
                input_video,
                keyframe_df=keyframe_df,
                latest_report=None,
                message="未检测到完整有效的立定跳远动作，本次没有生成有效成绩。",
                elapsed=elapsed,
            )

        analyzer_module.run_auto_compare_after_normal(
            normal_stage_df=normal_stage_df,
            keyframe_df=keyframe_df,
        )

        open_report_folder()

        elapsed = time.time() - start_ts

        latest_report = find_latest_user_report(after_ts=start_ts)
        report_path_text = str(latest_report) if latest_report is not None else ""

        if latest_report is not None:
            try:
                report_text = latest_report.read_text(encoding="utf-8-sig", errors="ignore")
            except Exception:
                try:
                    report_text = latest_report.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    report_text = ""

            if _text_has_invalid_score(report_text):
                return mark_invalid_but_keep_report(
                    input_video,
                    keyframe_df=keyframe_df,
                    latest_report=latest_report,
                    message="分析完成，但本次成绩无效或暂未测量，建议重新测试。",
                    elapsed=elapsed,
                )

            payload = build_latest_result_payload(
                state="done",
                input_video_name=input_video.name,
                message=f"分析完成，用时 {elapsed:.1f} 秒",
                report_path=latest_report,
                keyframe_df=keyframe_df,
                elapsed=elapsed,
            )
            write_latest_result_json(payload)

            write_analysis_status(
                "done",
                input_video.name,
                f"分析完成，用时 {elapsed:.1f} 秒",
                report_path=report_path_text
            )
        else:
            # 没有报告文件也保留兜底报告，不让 Web 空白。
            return mark_invalid_but_keep_report(
                input_video,
                keyframe_df=keyframe_df,
                latest_report=None,
                message=f"分析流程结束，但未找到用户版动作分析报告，用时 {elapsed:.1f} 秒。",
                elapsed=elapsed,
            )

        print("=" * 60)
        print(f"✅ 分析流程完成：{input_video.name}，用时 {elapsed:.1f} 秒")
        if latest_report is not None:
            print(f"用户版报告：{latest_report}")
        else:
            print("⚠️ 未找到用户版报告，但已写入兜底结果")
        print("=" * 60 + "\n")
        return True

    except Exception:
        elapsed = time.time() - start_ts
        err = traceback.format_exc()
        message = f"分析失败，用时 {elapsed:.1f} 秒"
        report = ensure_fallback_report(input_video.name if input_video else "", keyframe_df=None, message=message)
        payload = build_latest_result_payload(
            state="failed",
            input_video_name=input_video.name if input_video else "",
            message=message,
            report_path=report,
            keyframe_df=None,
            elapsed=elapsed,
        )
        payload["error"] = err
        write_latest_result_json(payload)
        write_analysis_status("failed", input_video.name, message, report_path=str(report) if report else "")
        print("=" * 60)
        print(f"❌ 分析失败：{input_video.name}，用时 {elapsed:.1f} 秒")
        print(err)
        print("=" * 60 + "\n")
        return False
    finally:
        analyzer_module.MAT_CONFIG_PATH = previous_mat_config_path
        analyzer_module.ACTIVE_RECORDING_JOB = previous_recording_job
        if hasattr(analyzer_module, "invalidate_mat_config_cache"):
            analyzer_module.invalidate_mat_config_cache()


def main():
    ensure_dirs()

    analyzer_module = load_analyzer_once()

    print("=" * 60)
    print("立定跳远系统 - 常驻分析服务")
    print("=" * 60)
    print(f"监控文件夹：{INCOMING_DIR}")
    print(f"输入文件夹：{INPUT_DIR}")
    print(f"输出文件夹：{OUTPUT_DIR}")
    print("")
    print("把视频放入 incoming_videos 后会自动分析。")
    print("按 Ctrl + C 停止。")
    print("=" * 60)

    while True:
        try:
            if should_shutdown():
                write_analysis_status("stopped", "", "分析服务已退出")
                print("检测到 shutdown.flag，常驻分析服务退出。")
                break

            videos = scan_new_videos()

            if not videos:
                time.sleep(0.5)
                continue

            for video in videos:
                if should_shutdown():
                    print("检测到关闭信号，停止处理新视频。")
                    break

                if not wait_until_file_stable(video):
                    continue

                input_video = None
                success = False

                try:
                    recording_job, recording_job_path = load_recording_job(video)
                    input_video = move_to_input(video)
                    success = analyze_one_video(
                        analyzer_module,
                        input_video,
                        recording_job=recording_job,
                        recording_job_path=recording_job_path,
                    )
                except Exception:
                    print("处理视频时发生异常：")
                    print(traceback.format_exc())
                    success = False
                finally:
                    if input_video is not None:
                        move_analyzed_video(input_video, success)

            time.sleep(0.2)

        except KeyboardInterrupt:
            print("\n已停止常驻分析服务。")
            break


if __name__ == "__main__":
    main()
