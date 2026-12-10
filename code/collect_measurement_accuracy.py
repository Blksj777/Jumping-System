# -*- coding: utf-8 -*-
"""
Collect standing long jump distance accuracy results.

This script is for camera-position validation. It reads analyzer output folders
that contain "成绩与关键数据.csv", extracts the measured distance, parses the
true distance from the video filename, and writes:

- per-video error details
- per-batch/camera summary
- an updated copy of standard_csv/机位误差测试记录模板.csv

It does not run the pose analyzer. Run analyzer.py first if the videos have not
been processed yet.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


PASS_LIMIT_CM = 3.0
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
SCORE_CSV_NAME = "成绩与关键数据.csv"
RECORD_TEMPLATE_NAME = "机位误差测试记录模板.csv"


@dataclass
class AccuracyRow:
    batch: str
    camera_id: str
    result_dir: Path
    video_name: str
    true_cm: float
    measured_cm: float
    error_cm: float
    abs_error_cm: float
    score_visible: str
    violation_type: str
    measure_status: str
    note: str


def get_project_root() -> Path:
    env_root = os.environ.get("JUMPING_SYSTEM_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    if here.parent.name.lower() == "code":
        return here.parent.parent
    return here.parent


def read_csv_smart(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def parse_score_csv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            item = str(row.get("项目", "")).strip()
            if not item:
                continue
            out[item] = str(row.get("数值", "")).strip()
    return out


def safe_float(value: object) -> float:
    text = str(value).strip()
    if not text:
        return float("nan")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return float("nan")
    return float(match.group(0))


def parse_true_distance_cm(text: str) -> float:
    """
    Parse true distance from a filename such as:
    - 1.56m.mp4
    - v68full_09_20260629_170400_1.56m.mp4
    - 156cm.mp4
    """
    s = Path(text).name
    m = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*m(?:\b|[_\-.])", s, flags=re.IGNORECASE)
    if m:
        return float(m.group(1)) * 100.0
    m = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*cm(?:\b|[_\-.])", s, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return float("nan")


def find_true_video_name(result_dir: Path, score_data: dict[str, str]) -> tuple[str, float]:
    candidates: list[str] = []
    original_video = score_data.get("原始视频", "")
    original_path = score_data.get("原始视频路径", "")
    if original_video:
        candidates.append(original_video)
    if original_path:
        candidates.append(Path(original_path).name)
    for p in sorted(result_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            candidates.append(p.name)

    for name in candidates:
        true_cm = parse_true_distance_cm(name)
        if pd.notna(true_cm):
            return name, true_cm
    return candidates[0] if candidates else "", float("nan")


def infer_batch_camera(result_dir: Path, batch: str, camera_id: str) -> tuple[str, str]:
    if batch or camera_id:
        return batch, camera_id

    parts = [p for p in result_dir.parts if p]
    for part in reversed(parts):
        m = re.match(r"(.+?)[-_](A[^-_\\/]*)$", part, flags=re.IGNORECASE)
        if m:
            return m.group(1), m.group(2)

    return "未分批", "未指定机位"


def iter_score_csvs(result_root: Path) -> Iterable[Path]:
    if result_root.is_file() and result_root.name == SCORE_CSV_NAME:
        yield result_root
        return
    yield from result_root.rglob(SCORE_CSV_NAME)


def collect_rows(result_root: Path, batch: str = "", camera_id: str = "") -> list[AccuracyRow]:
    rows: list[AccuracyRow] = []
    for score_csv in sorted(iter_score_csvs(result_root)):
        result_dir = score_csv.parent
        score_data = parse_score_csv(score_csv)
        video_name, true_cm = find_true_video_name(result_dir, score_data)
        measured_cm = safe_float(score_data.get("本次成绩_cm", ""))
        if pd.isna(measured_cm):
            score_m = safe_float(score_data.get("本次成绩_m", ""))
            measured_cm = score_m * 100.0 if pd.notna(score_m) else float("nan")

        b, cam = infer_batch_camera(result_dir, batch, camera_id)
        error_cm = measured_cm - true_cm if pd.notna(measured_cm) and pd.notna(true_cm) else float("nan")
        note = ""
        if pd.isna(true_cm):
            note = "未从视频文件名解析到真实距离"
        elif pd.isna(measured_cm):
            note = "未从成绩CSV解析到测量距离"

        rows.append(
            AccuracyRow(
                batch=b,
                camera_id=cam,
                result_dir=result_dir,
                video_name=video_name,
                true_cm=true_cm,
                measured_cm=measured_cm,
                error_cm=error_cm,
                abs_error_cm=abs(error_cm) if pd.notna(error_cm) else float("nan"),
                score_visible=score_data.get("是否显示成绩", ""),
                violation_type=score_data.get("违规类型", ""),
                measure_status=score_data.get("距离测量状态", ""),
                note=note,
            )
        )
    return rows


def rows_to_df(rows: list[AccuracyRow]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "批次": r.batch,
                "机位编号": r.camera_id,
                "结果目录": str(r.result_dir),
                "视频名": r.video_name,
                "真实距离cm": r.true_cm,
                "测量距离cm": r.measured_cm,
                "误差cm": r.error_cm,
                "绝对误差cm": r.abs_error_cm,
                "是否显示成绩": r.score_visible,
                "违规类型": r.violation_type,
                "距离测量状态": r.measure_status,
                "备注": r.note,
            }
            for r in rows
        ]
    )


def build_summary(detail_df: pd.DataFrame) -> pd.DataFrame:
    if detail_df.empty:
        return pd.DataFrame()
    valid = detail_df.dropna(subset=["绝对误差cm"]).copy()
    if valid.empty:
        return pd.DataFrame()
    grouped = valid.groupby(["批次", "机位编号"], dropna=False)
    summary = grouped.agg(
        视频数量=("视频名", "count"),
        最大误差cm=("绝对误差cm", "max"),
        平均误差cm=("绝对误差cm", "mean"),
        超3cm数量=("绝对误差cm", lambda s: int((s > PASS_LIMIT_CM).sum())),
    ).reset_index()
    summary["是否通过"] = summary["超3cm数量"].apply(lambda n: "通过" if int(n) == 0 else "未通过")

    problem_map = (
        valid[valid["绝对误差cm"] > PASS_LIMIT_CM]
        .groupby(["批次", "机位编号"], dropna=False)["视频名"]
        .apply(lambda s: "；".join(map(str, s.tolist())))
        .to_dict()
    )
    summary["问题视频"] = [
        problem_map.get((row["批次"], row["机位编号"]), "") for _, row in summary.iterrows()
    ]
    return summary


def update_record_template(template_path: Path, summary_df: pd.DataFrame) -> pd.DataFrame:
    if not template_path.exists():
        raise FileNotFoundError(f"找不到机位误差测试记录模板: {template_path}")
    record = read_csv_smart(template_path).copy()
    if record.empty or summary_df.empty:
        return record

    key_cols = ["批次", "机位编号"]
    for col in key_cols:
        if col not in record.columns:
            raise ValueError(f"机位误差测试记录缺少列: {col}")

    update_cols = ["视频数量", "最大误差cm", "平均误差cm", "超3cm数量", "是否通过", "问题视频"]
    summary = summary_df.set_index(key_cols)
    for idx, row in record.iterrows():
        key = (row.get("批次", ""), row.get("机位编号", ""))
        if key not in summary.index:
            continue
        s = summary.loc[key]
        for col in update_cols:
            if col in record.columns and col in s.index:
                record.at[idx, col] = s[col]
    return record


def main() -> int:
    project_root = get_project_root()
    parser = argparse.ArgumentParser(description="汇总垫子自动测距准确性，并回填机位误差测试记录。")
    parser.add_argument("--results", default=str(project_root / "output"), help="分析结果根目录，默认 output")
    parser.add_argument("--batch", default="", help="本次视频所属批次；未提供时使用 未分批")
    parser.add_argument("--camera-id", default="", help="本次视频所属机位；未提供时使用 未指定机位")
    parser.add_argument(
        "--record",
        default=str(project_root / "standard_csv" / RECORD_TEMPLATE_NAME),
        help="机位误差测试记录 CSV",
    )
    parser.add_argument(
        "--out-dir",
        default=str(project_root / "standard_csv" / "measurement_accuracy_reports"),
        help="输出目录",
    )
    args = parser.parse_args()

    result_root = Path(args.results).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(result_root, batch=args.batch.strip(), camera_id=args.camera_id.strip())
    detail_df = rows_to_df(rows)
    summary_df = build_summary(detail_df)

    detail_path = out_dir / "测距误差明细.csv"
    summary_path = out_dir / "测距误差汇总.csv"
    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig", float_format="%.2f")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig", float_format="%.2f")

    record_path = Path(args.record).resolve()
    updated = update_record_template(record_path, summary_df)
    updated_path = out_dir / "机位误差测试记录_已回填.csv"
    updated.to_csv(updated_path, index=False, encoding="utf-8-sig", float_format="%.2f")

    print(f"读取结果目录: {result_root}")
    print(f"有效结果数量: {len(detail_df.dropna(subset=['绝对误差cm']))}/{len(detail_df)}")
    if not summary_df.empty:
        max_error = float(summary_df["最大误差cm"].max())
        over_count = int(summary_df["超3cm数量"].sum())
        print(f"最大绝对误差: {max_error:.2f} cm")
        print(f"超 3 cm 视频数: {over_count}")
    print(f"明细: {detail_path}")
    print(f"汇总: {summary_path}")
    print(f"回填表: {updated_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
