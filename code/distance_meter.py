# -*- coding: utf-8 -*-
"""
立定跳远距离测量模块。

当前 v62 流程：
1. analyzer 只负责锁定第一次触地附近的短窗口。
2. 本模块在脚踝附近 ROI 中识别鞋底/脚部实际接触区域。
3. 根据 mat_config.json 的 0cm 线和已知距离线换算垫子轴向厘米值。
4. debug 输出默认关闭，由 analyzer 在 distance_debug_v62 中按候选窗口单独打开。
"""

import json
import os
from typing import Dict, Any, Optional, Tuple, List

import cv2
import numpy as np
import pandas as pd


DISTANCE_METER_VERSION = "v68_apriltag_long_stable_high_p0_guard_wider"


# =========================
# 可调参数
# =========================

# 落地附近测量窗口。
# 以 analyzer.py 给出的“第一次触地索引”为中心，尽量不要吃到后面走步。
LANDING_WINDOW_BEFORE = 1
LANDING_WINDOW_AFTER = 7

# 手动总补偿，默认 0。
# 如果后面多组测试都稳定偏小，比如都少 8cm，就改成 8.0。
# 如果稳定偏大，就改成负数，比如 -5.0。
MANUAL_DISTANCE_CORRECTION_CM = 0.0

# 当 analyzer 只给到 1~2 帧落地候选，且距离从前一帧到后一帧快速增大时，
# 说明前一帧多半是“刚接近落地/脚点未稳定”，后一帧也可能还没完全稳定。
# 这种情况下使用后一个较大距离，并追加一个保守补偿，避免出现 1.12m 这种明显少算。
SHORT_WINDOW_RISING_DIFF_CM = 25.0
SHORT_WINDOW_EXTRA_CORRECTION_CM = 18.0

# 早期 lead-in 剔除阈值：
# 若第一帧距离明显小于后面稳定段，认为这是“刚接近落地/脚点未稳定”，剔除。
LEADIN_DROP_DIFF_CM = 16.0
LEADIN_MAX_DROP_COUNT = 4

# 稳定段候选筛选：
# 以较靠后的高位分位数为参考，剔除明显偏低的早期点。
STABLE_REFERENCE_PERCENTILE = 65
STABLE_KEEP_BELOW_REF_CM = 22.0
STABLE_KEEP_ABOVE_REF_CM = 35.0

# 最终取稳定段的哪个分位数。
# 50 = 中位数；45 略保守；60 略偏大。
FINAL_STABLE_PERCENTILE = 50

# v9：早期稳定段参数。
# v8 会把整个稳定段后半部分也纳入，落地后身体继续前冲时容易偏大。
# v9 改成：剔除明显早期不稳定帧后，只取最早的几帧稳定落地段。
EARLY_STABLE_FRAME_COUNT = 4

# v10：自适应分位数。
# 中短距离跳跃时，落地后脚点容易继续向前滑/前冲，取高分位会偏大；
# 远距离跳跃时，早期脚点容易偏保守，取低分位会偏小。
# 因此按早期稳定段中位数自动选择分位数。
EARLY_STABLE_PERCENTILE_SHORT = 25
EARLY_STABLE_PERCENTILE_LONG = 60
EARLY_STABLE_LONG_DISTANCE_CM = 210.0

# v11：很短距离跳跃专用规则。
# 当早期稳定段整体低于 135cm 时，落地后脚点继续前移会让低分位也偏大。
# 这种情况下直接取早期稳定段最小值，并做一个小幅扣减。
VERY_SHORT_DISTANCE_CM = 135.0
VERY_SHORT_USE_MIN = True
VERY_SHORT_CORRECTION_CM = 0.0

# v13：前后脚落地时，YOLO 的 ankle 往往比真正脚跟更靠前，直接用 ankle 会偏大。
# 如果同一帧左右脚 axis 差距明显，说明是前后脚落地；此时取后脚 ankle 再向 0cm 方向回退估计脚跟。
STAGGERED_LANDING_MIN_FOOT_GAP_CM = 15.0
# v18：前后脚脚跟修正改为保守修正。
# v16/v17 的 20cm+ 大幅扣减会把 1.6m、2.0m 的正常跳严重压低。
# 这里改成小幅修正：只抵消 ankle 与脚跟的少量偏差，不再按左右脚差大幅回退。
HEEL_CORRECTION_BASE_CM = 4.0
HEEL_CORRECTION_GAP_RATIO = 0.20
HEEL_CORRECTION_MIN_CM = 4.0
HEEL_CORRECTION_MAX_CM = 9.0
HEEL_MIN_EFFECT_CM = 9999.0

# v18：前后脚脚跟修正防误伤。
# 2m 左右的正常跳跃中，左右 ankle 也可能相差 15~25cm。
# 当早期稳定段整体已经接近/超过 2m 时，不启用脚跟修正。
HEEL_APPLY_MAX_EARLY_MEDIAN_CM = 190.0
HEEL_APPLY_MAX_RAW_CM = 190.0
HEEL_APPLY_MAX_REAR_CM = 190.0

# v14/v15：双脚同步初触地保护。
# 有些视频中第一帧是真正双脚/双脚跟刚触地，axis 会比后续 ankle 稳定点低 15~35cm。
# v13 会把它当 lead-in 删除，导致成绩偏大。
# 如果第一帧左右脚差距很小，并且后续快速上涨，则认为它是“初触地帧”，保留并加一个小补偿。
SYNC_TOUCH_FOOT_GAP_MAX_CM = 8.0
SYNC_TOUCH_RISE_MIN_CM = 15.0
SYNC_TOUCH_RISE_MAX_CM = 38.0
SYNC_TOUCH_CORRECTION_CM = 8.0
SYNC_TOUCH_MIN_RESULT_CM = 80.0
SYNC_TOUCH_MAX_RESULT_CM = 210.0

# 单应性坐标只做调试
VIRTUAL_MAT_WIDTH = 100.0

# =========================
# v42 测距调试输出
# =========================
# 本版不做固定补偿，主要用于把“到底选中了哪个鞋底/阴影候选点”输出出来。
DISTANCE_DEBUG_ENABLE = False
DISTANCE_DEBUG_DIR_NAME = "distance_debug_v58_disabled_inner"
DISTANCE_DEBUG_DIR_OVERRIDE = ""
DISTANCE_DEBUG_MAX_STRIP_FRAMES = 10

# ankle 下移，仅用于调试/辅助。axis 正式成绩使用下移后的点。
ANKLE_TO_GROUND_SHIFT_MIN_PX = 10.0
ANKLE_TO_GROUND_SHIFT_MAX_PX = 35.0
ANKLE_TO_GROUND_SHIFT_PERSON_RATIO = 0.055

# axis 合理范围
AXIS_MIN_ALLOW_CM = -60.0
AXIS_MAX_AFTER_END_CM = 80.0

# homography 调试范围
HOMO_MIN_ALLOW_CM = -80.0
HOMO_MAX_AFTER_END_CM = 180.0
HOMO_CROSS_MIN_ALLOW = -400.0
HOMO_CROSS_MAX_ALLOW = VIRTUAL_MAT_WIDTH + 400.0

# =========================
# v19 图像鞋底/接触点测距参数
# =========================
# 目标：不再用 ankle - 固定厘米修正，而是直接在第一次触地附近图像中找鞋底/脚部接触点。
FOOT_CONTACT_IMAGE_ENABLE = True

# 只看第一次触地附近短窗口，避免落地后走步、蹦跳、二次落地污染。
CONTACT_IMAGE_BEFORE = 0
CONTACT_IMAGE_AFTER = 4

# 脚部 ROI，按 person_height 自适应。
CONTACT_ROI_W_PERSON_RATIO = 0.34
CONTACT_ROI_H_UP_PERSON_RATIO = 0.18
CONTACT_ROI_H_DOWN_PERSON_RATIO = 0.16
CONTACT_ROI_MIN_W = 70
CONTACT_ROI_MIN_H_UP = 38
CONTACT_ROI_MIN_H_DOWN = 45

# 背景差分阈值。优先用 empty_mat.jpg，如果没有则退化为当前帧颜色/边缘方式。
CONTACT_DIFF_GRAY_THRESH = 24
CONTACT_DIFF_MIN_AREA = 18
CONTACT_DIFF_MAX_AREA = 12000

# v20：去掉小噪点接触点。
# v19 会把 50px 左右的小差分噪点当成鞋底点，导致 1.63m 被算成 1.51m。
# v20 在同一个落地窗口内先看最大鞋/脚组件面积，再过滤掉面积过小的候选。
CONTACT_RELIABLE_MIN_AREA = 160
CONTACT_MIN_AREA_RATIO_OF_MAX = 0.08

# 成绩点选择：图像接触点成功时，优先取“最早可靠接触帧”，而不是后续缓冲/走步帧。
CONTACT_USE_FIRST_RELIABLE_FRAME = False

# v21：早期“看似有鞋子区域，但接触点 y 明显偏高”的帧，通常还没有真正压到垫子上。
# 例如 f175/f176 的 y=541，而真正接触后的 f177~f179 在 y=577 左右。
# 这类早期帧会把成绩算小，应从“可靠接触帧”里剔除。
CONTACT_EARLY_HIGH_Y_DROP_PX = 24.0
CONTACT_EARLY_Y_LOOKAHEAD = 5
CONTACT_EARLY_DROP_MAX_FRAMES = 3

# v25：除了 y 坐标，还要看 contact_cm 是否处于“快速增长前的假接触”。
# 如果最早几帧 contact_cm 明显小于后面几帧，通常说明脚还没真正压到垫子，
# 或者图像差分把衣服/阴影/鞋边缘当成了接触点。
CONTACT_EARLY_LOW_CM_DROP = 5.0
CONTACT_EARLY_CM_LOOKAHEAD = 5
CONTACT_EARLY_CM_DROP_MAX_FRAMES = 3

# v26：早期连续稳定接触保护。
# 例如 159.4,159.4,163.8,165.3,167.6：
# 前两帧已经是稳定落地点，后面增大通常是落地后脚/身体继续前冲。
# 旧版会把 159.4 当成“偏低假接触”删掉，最终变成 1.65m。
CONTACT_EARLY_STABLE_PAIR_DIFF_CM = 2.0
CONTACT_EARLY_STABLE_PAIR_Y_DIFF_PX = 10.0

# v29：短距离落地接触点补偿。
# 低成绩段里，图像差分找到的“鞋底接触点”经常偏向鞋底靠后/阴影边缘，
# 会把 1.35m 这类样例算成 1.24m。
# 但 1.6m 以上样例已经很准，所以只对 1.45m 以下的 first_stable_pair 做补偿。
FIRST_STABLE_PAIR_CORRECTION_LOW_CM = 10.0    # raw < 130cm
FIRST_STABLE_PAIR_CORRECTION_MID_CM = 7.0     # 130 <= raw < 140cm
FIRST_STABLE_PAIR_CORRECTION_HIGH_CM = 3.0    # 140 <= raw < 145cm

# v36：落地“压实平台”保护。
# 原 v29 只保护 raw<145cm 的短距离样例；
# 现在 2.05m 样例里，早期假接触约 183cm，后面稳定压实平台约 205cm。
# 如果前两帧低值稳定，但随后出现连续稳定的更大平台，
# 且提升幅度在合理范围内，则优先采用该平台，并减去少量安全修正。
SHORT_FORWARD_PLATEAU_ENABLE = True
SHORT_FORWARD_PLATEAU_BASE_MAX_CM = 210.0
SHORT_FORWARD_PLATEAU_MIN_GAIN_CM = 10.0
SHORT_FORWARD_PLATEAU_MAX_GAIN_CM = 35.0
SHORT_FORWARD_PLATEAU_PAIR_DIFF_CM = 3.5
SHORT_FORWARD_PLATEAU_Y_DIFF_PX = 16.0
SHORT_FORWARD_PLATEAU_SAFE_MINUS_CM = 1.0

# 只取组件靠下部分作为鞋底/接触区域，减少裤腿、手、上身干扰。
CONTACT_BOTTOM_BAND_RATIO = 0.45

# v45/v46：鞋后跟稳健分位点。
# 旧逻辑在鞋底底部区域里取最小cm，容易取到鞋子左侧边缘、鞋带/阴影/运动模糊，
# 短距离样例会把真实约102cm算成95cm。
# 新逻辑改为在“靠下鞋底点”中取靠近0cm方向的稳健分位点，
# 仍然是从图像实际鞋底区域取点，不是固定补偿。
FOOT_CONTACT_REAR_PERCENTILE_ENABLE = True
FOOT_CONTACT_REAR_PERCENTILE = 60.0
# v46：短距离跳远时，60分位会把鞋底点推到鞋子中前部，导致 1.02m 被算成 1.20m。
# 对组件内部最小cm明显低于 1.40m 的短距离候选，改用更靠后跟但避开极端阴影的低分位。
FOOT_CONTACT_REAR_PERCENTILE_SHORT = 22.0
FOOT_CONTACT_REAR_SHORT_SWITCH_CM = 140.0
FOOT_CONTACT_REAR_MIN_POINTS = 30


# 接触点必须在垫子内或近垫子附近。
CONTACT_POLY_MIN_DIST = -38.0

# 合理成绩范围。
CONTACT_AXIS_MIN_CM = -10.0
CONTACT_AXIS_MAX_AFTER_END_CM = 40.0

# 同一帧里如果左右脚都可识别，按规则取离 0cm 最近的接触点。
# 多帧里取最早几个有效接触点的低分位，避免后续滑步/走步偏大。
CONTACT_FINAL_PERCENTILE = 70
CONTACT_EARLY_VALID_COUNT = 5

# v39/v42：鞋后跟/鞋底最低接触点优先。
# 之前 2.05m 样例里，图像差分把裤脚/腿影/运动模糊当成 1.83m 的“早期接触点”；
# 真正鞋底压实点在更靠下的位置，日志里 y 更大、cm 接近 2.05m。
# 规则：如果早期候选中存在“明显更靠近垫面”的接触点，并且它的距离比低值候选大一截，
# 优先采用这个最低接触点，避免把腿影当鞋后跟。
BOTTOM_CONTACT_PRIORITY_ENABLE = True
BOTTOM_CONTACT_MIN_Y_ADVANTAGE_PX = 14.0
BOTTOM_CONTACT_MIN_CM_ADVANTAGE = 8.0
BOTTOM_CONTACT_BOTTOM_BAND_PX = 18.0
BOTTOM_CONTACT_MAX_CM = 280.0

# v25 自适应选择参数
ADAPT_STABLE_SPREAD_CM = 6.0
ADAPT_RAPID_GROWTH_CM = 24.0
ADAPT_RAPID_STEP_CM = 12.0
ADAPT_SHORT_DISTANCE_CM = 140.0
ADAPT_SHORT_CORRECTION_CM = 4.0
ADAPT_MID_UNDER_CORRECTION_CM = 2.0
ADAPT_STABLE_PERCENTILE = 35
ADAPT_NORMAL_PERCENTILE = 60
ADAPT_GROWING_PERCENTILE = 70


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_float(v):
    try:
        v = float(v)
        if np.isnan(v):
            return float("nan")
        return v
    except Exception:
        return float("nan")


def _point(p) -> np.ndarray:
    return np.array([float(p["x"]), float(p["y"])], dtype=np.float32)


def _get_line_center(line: Dict[str, Any]) -> np.ndarray:
    return (_point(line["left"]) + _point(line["right"])) / 2.0


def _get_mat_polygon(cfg: Dict[str, Any]) -> Optional[np.ndarray]:
    poly = cfg.get("mat_polygon", [])
    if len(poly) < 3:
        return None
    pts = []
    for p in poly:
        pts.append([float(p["x"]), float(p["y"])])
    return np.array(pts, dtype=np.float32)


def _point_polygon_distance(x: float, y: float, poly: Optional[np.ndarray]) -> float:
    if poly is None:
        return 9999.0
    if np.isnan(x) or np.isnan(y):
        return -9999.0
    try:
        return float(cv2.pointPolygonTest(poly, (float(x), float(y)), True))
    except Exception:
        return -9999.0


def _project_distance_cm_axis(point_xy: np.ndarray, zero_center: np.ndarray, known_center: np.ndarray, known_cm: float) -> float:
    axis = known_center - zero_center
    denom = float(np.dot(axis, axis))
    if denom <= 1e-6:
        return float("nan")
    t = float(np.dot(point_xy - zero_center, axis) / denom)
    return float(t * known_cm)


def _perpendicular_distance_to_axis_px(point_xy: np.ndarray, zero_center: np.ndarray, known_center: np.ndarray) -> float:
    axis = known_center - zero_center
    denom = float(np.linalg.norm(axis))
    if denom <= 1e-6:
        return float("nan")
    v = point_xy - zero_center
    cross = abs(float(axis[0] * v[1] - axis[1] * v[0]))
    return float(cross / denom)


def _perspective_transform_point(H: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    src = np.array([[[float(x), float(y)]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(src, H)[0, 0]
    return float(dst[0]), float(dst[1])


def _score_homography(H: np.ndarray, cfg: Dict[str, Any], known_cm: float) -> float:
    poly = _get_mat_polygon(cfg)
    if poly is None or len(poly) < 4:
        return 0.0

    xs, ys = [], []
    for p in poly:
        tx, ty = _perspective_transform_point(H, float(p[0]), float(p[1]))
        if np.isnan(tx) or np.isnan(ty) or abs(tx) > 1e6 or abs(ty) > 1e6:
            return 1e18
        xs.append(tx)
        ys.append(ty)

    xs = np.array(xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)

    x_low_penalty = max(0.0, -float(np.min(xs)))
    x_high_penalty = max(0.0, float(np.max(xs)) - known_cm)
    y_low_penalty = max(0.0, -float(np.min(ys)))
    y_high_penalty = max(0.0, float(np.max(ys)) - VIRTUAL_MAT_WIDTH)

    x_span = float(np.max(xs) - np.min(xs))
    y_span = float(np.max(ys) - np.min(ys))
    span_penalty = abs(x_span - known_cm) * 0.15 + abs(y_span - VIRTUAL_MAT_WIDTH) * 0.15

    return x_low_penalty + x_high_penalty + y_low_penalty + y_high_penalty + span_penalty


def _build_homography_from_lines(cfg: Dict[str, Any], known_cm: float) -> Tuple[Optional[np.ndarray], str]:
    zero_line = cfg.get("zero_line", {})
    known_line = cfg.get("known_line", {})
    if not zero_line or not known_line:
        return None, "missing_lines"

    try:
        z_left = _point(zero_line["left"])
        z_right = _point(zero_line["right"])
        k_left = _point(known_line["left"])
        k_right = _point(known_line["right"])
    except Exception:
        return None, "bad_points"

    dst = np.array([
        [0.0, 0.0],
        [0.0, VIRTUAL_MAT_WIDTH],
        [float(known_cm), 0.0],
        [float(known_cm), VIRTUAL_MAT_WIDTH],
    ], dtype=np.float32)

    source_options = [
        ("normal", np.array([z_left, z_right, k_left, k_right], dtype=np.float32)),
        ("swap_known_lr", np.array([z_left, z_right, k_right, k_left], dtype=np.float32)),
        ("swap_zero_lr", np.array([z_right, z_left, k_left, k_right], dtype=np.float32)),
        ("swap_both_lr", np.array([z_right, z_left, k_right, k_left], dtype=np.float32)),
    ]

    best_H = None
    best_name = ""
    best_score = 1e30

    for name, src in source_options:
        try:
            H = cv2.getPerspectiveTransform(src, dst)
            score = _score_homography(H, cfg, known_cm)
        except Exception:
            continue

        if score < best_score:
            best_score = score
            best_H = H
            best_name = name

    if best_H is None:
        return None, "failed"

    return best_H, best_name


def _get_candidate_indices(metric_df: pd.DataFrame, landing_info: Dict[str, Any]) -> List[int]:
    n = len(metric_df)
    if n == 0:
        return []

    touchdown_idx = landing_info.get("落地触地索引", None)
    landing_idx = landing_info.get("落地缓冲索引", None)

    try:
        touchdown_idx = int(touchdown_idx)
    except Exception:
        touchdown_idx = None

    try:
        landing_idx = int(landing_idx)
    except Exception:
        landing_idx = None

    if touchdown_idx is None and landing_idx is None:
        return []

    # v7：优先围绕第一次触地帧，而不是围绕缓冲最深帧。
    center = touchdown_idx if touchdown_idx is not None else landing_idx

    start = max(0, center - LANDING_WINDOW_BEFORE)
    end = min(n - 1, center + LANDING_WINDOW_AFTER)

    # 如果缓冲帧和触地帧很接近，可以纳入一点；
    # 如果差很多，不纳入，避免走步。
    if touchdown_idx is not None and landing_idx is not None and abs(landing_idx - touchdown_idx) <= 6:
        end = min(n - 1, max(end, landing_idx + 1))

    return list(range(start, end + 1))


def _estimate_measure_y(row, ankle_y: float) -> Tuple[float, float]:
    person_height = _safe_float(row.get("person_height", np.nan))
    if np.isnan(person_height) or person_height <= 0:
        shift = 20.0
    else:
        shift = person_height * ANKLE_TO_GROUND_SHIFT_PERSON_RATIO
        shift = max(ANKLE_TO_GROUND_SHIFT_MIN_PX, min(shift, ANKLE_TO_GROUND_SHIFT_MAX_PX))

    measure_y = float(ankle_y + shift)

    ground_y = _safe_float(row.get("ground_y", np.nan))
    if not np.isnan(ground_y):
        gap = float(ground_y - ankle_y)
        if 0.0 <= gap <= 80.0:
            measure_y = max(measure_y, float(ground_y - 2.0))

    return measure_y, shift


def _summarize_candidates(candidates: List[Dict[str, Any]], max_items: int = 14) -> str:
    if not candidates:
        return ""
    parts = []
    for c in candidates[:max_items]:
        parts.append(
            f"f={c['frame']},{c['foot']},axis={c['axis_cm']:.1f},h={c['homography_cm']:.1f},"
            f"x={c['x']:.1f},y={c['y']:.1f},cross={c['cross']:.1f},poly={c['poly_dist']:.1f}"
        )
    if len(candidates) > max_items:
        parts.append(f"...共{len(candidates)}个")
    return " | ".join(parts)


def _summarize_frame_series(frame_rows: List[Dict[str, Any]]) -> str:
    if not frame_rows:
        return ""
    return " | ".join([
        f"idx={r['idx']},frame={r['frame']},cm={r['frame_cm']:.1f},foot={r['foot']}"
        for r in frame_rows
    ])




def _find_sync_touchdown_guard_candidate(all_candidates: List[Dict[str, Any]], frame_rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    v14：双脚同步初触地保护。

    典型日志：
    frame135 左/右脚都在 136~137cm；
    frame136 以后快速涨到 156~170cm；
    真实成绩约 145cm。
    这种第一帧不是错误点，而是双脚/脚跟刚触地；后续上涨来自 ankle 点和落地缓冲变化。
    """
    if not all_candidates or len(frame_rows) < 3:
        return None

    first = frame_rows[0]
    first_idx = int(first["idx"])
    first_cm = float(first["frame_cm"])

    # 成绩太小/太大时不启用，避免误伤开头站立或远跳。
    if first_cm < SYNC_TOUCH_MIN_RESULT_CM or first_cm > SYNC_TOUCH_MAX_RESULT_CM:
        return None

    by_idx: Dict[int, List[Dict[str, Any]]] = {}
    for c in all_candidates:
        idx = int(c.get("idx", -1))
        by_idx.setdefault(idx, []).append(c)

    items = by_idx.get(first_idx, [])
    left = [c for c in items if c.get("foot") == "左脚"]
    right = [c for c in items if c.get("foot") == "右脚"]
    if not left or not right:
        return None

    lcm = float(left[0].get("axis_cm", np.nan))
    rcm = float(right[0].get("axis_cm", np.nan))
    if np.isnan(lcm) or np.isnan(rcm):
        return None

    foot_gap = abs(lcm - rcm)
    if foot_gap > SYNC_TOUCH_FOOT_GAP_MAX_CM:
        return None

    later_vals = [float(r["frame_cm"]) for r in frame_rows[1:min(len(frame_rows), 6)]]
    later_vals = [v for v in later_vals if not np.isnan(v)]
    if len(later_vals) < 2:
        return None

    later_med = float(np.nanmedian(later_vals))
    rise = later_med - first_cm

    if rise < SYNC_TOUCH_RISE_MIN_CM or rise > SYNC_TOUCH_RISE_MAX_CM:
        return None

    # 第一帧同帧内离 0cm 最近的脚，作为成绩脚。
    rear = left[0] if lcm <= rcm else right[0]
    raw_cm = first_cm + float(SYNC_TOUCH_CORRECTION_CM)

    return {
        "idx": int(first_idx),
        "frame": int(rear.get("frame", first_idx)),
        "foot": rear.get("foot", first.get("foot", "")),
        "first_cm": float(first_cm),
        "later_med_cm": float(later_med),
        "rise_cm": float(rise),
        "foot_gap_cm": float(foot_gap),
        "sync_touch_correction_cm": float(SYNC_TOUCH_CORRECTION_CM),
        "raw_cm": float(raw_cm),
        "candidate": rear,
    }



def _find_staggered_heel_candidate(all_candidates: List[Dict[str, Any]], early_rows: List[Dict[str, Any]], raw_cm: float) -> Optional[Dict[str, Any]]:
    """
    v13：前后脚落地脚跟估计。

    立定跳远成绩应取离 0cm 最近的落地点。YOLOPose 没有脚跟点，只有 ankle。
    当前场景从 0cm 往 270cm 方向测距，axis_cm 越小越靠近 0cm。
    当前帧左右脚 axis 差距明显时：
    - axis 较小的一只脚 = 后脚；
    - 后脚真实脚跟通常比 ankle 更靠近 0cm；
    - 用动态修正估计脚跟位置。
    """
    if not all_candidates or not early_rows:
        return None

    idx_allow = {int(r["idx"]) for r in early_rows}
    by_idx: Dict[int, List[Dict[str, Any]]] = {}
    for c in all_candidates:
        idx = int(c.get("idx", -1))
        if idx not in idx_allow:
            continue
        if np.isnan(c.get("axis_cm", np.nan)):
            continue
        by_idx.setdefault(idx, []).append(c)

    best = None

    for idx in sorted(by_idx.keys()):
        items = by_idx[idx]
        if len(items) < 2:
            continue

        left = [c for c in items if c.get("foot") == "左脚"]
        right = [c for c in items if c.get("foot") == "右脚"]
        if not left or not right:
            continue

        l = left[0]
        r = right[0]
        lcm = float(l["axis_cm"])
        rcm = float(r["axis_cm"])
        gap = abs(lcm - rcm)

        if gap < STAGGERED_LANDING_MIN_FOOT_GAP_CM:
            continue

        rear = l if lcm <= rcm else r
        rear_cm = float(rear["axis_cm"])

        # v18 防误伤：
        # 如果当前后脚 ankle 已经接近 2m，通常不再进行脚跟回退。
        if rear_cm >= HEEL_APPLY_MAX_REAR_CM or float(raw_cm) >= HEEL_APPLY_MAX_RAW_CM:
            continue

        correction = HEEL_CORRECTION_BASE_CM + gap * HEEL_CORRECTION_GAP_RATIO
        correction = max(HEEL_CORRECTION_MIN_CM, min(float(correction), HEEL_CORRECTION_MAX_CM))

        heel_cm = rear_cm - correction

        # 只有当脚跟修正相对当前 raw_cm 有明显效果时才启用，避免普通双脚落地被误伤。
        effect = float(raw_cm) - float(heel_cm)
        if effect < HEEL_MIN_EFFECT_CM:
            continue

        cand = {
            "idx": int(idx),
            "frame": int(rear.get("frame", idx)),
            "foot": rear.get("foot", ""),
            "rear_cm": float(rear_cm),
            "front_cm": float(max(lcm, rcm)),
            "foot_gap_cm": float(gap),
            "heel_correction_cm": float(correction),
            "heel_cm": float(heel_cm),
            "candidate": rear,
            "effect_cm": float(effect),
        }

        # 优先选择最早且修正效果明显的前后脚落地帧。
        if best is None:
            best = cand
        else:
            if cand["idx"] < best["idx"]:
                best = cand

    return best




def _infer_empty_mat_path(cfg: Dict[str, Any], mat_config_path: str) -> Optional[str]:
    """
    优先读取 mat_config.json 里的 source_image；否则使用项目默认 calibration/empty_mat.jpg。
    支持 source_image 写相对路径，例如：calibration/empty_mat.jpg。
    """
    candidates = []
    src = str(cfg.get("source_image", "") or "").strip()

    try:
        cfg_path = os.path.abspath(mat_config_path)
        config_dir = os.path.dirname(cfg_path)
        project_root = os.path.dirname(config_dir)
    except Exception:
        config_dir = ""
        project_root = ""

    if src:
        if os.path.isabs(src):
            candidates.append(src)
        else:
            # A recording-bound history snapshot is self-contained, so prefer
            # its own empty_mat.jpg over the mutable project-wide calibration.
            if config_dir:
                candidates.append(os.path.join(config_dir, src))
            if project_root:
                candidates.append(os.path.join(project_root, src))
            candidates.append(src)

    if project_root:
        candidates.append(os.path.join(project_root, "calibration", "empty_mat.jpg"))

    for p in candidates:
        try:
            if p and os.path.exists(p):
                return p
        except Exception:
            pass
    return None


def _read_video_frame(video_path: str, frame_no: int) -> Optional[np.ndarray]:
    """
    OpenCV 帧号通常从 0 开始，而系统日志中的 frame 多数是 1 开始。
    这里优先读取 frame_no-1，失败再试 frame_no。
    """
    if not video_path or not os.path.exists(video_path):
        return None

    for pos in [max(0, int(frame_no) - 1), max(0, int(frame_no))]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            return frame
    return None



def _debug_project_root(mat_config_path: Optional[str], video_path: Optional[str]) -> str:
    """尽量从 mat_config/video 路径推断项目根目录。"""
    try:
        env_root = os.environ.get("JUMPING_SYSTEM_ROOT", "").strip()
        if env_root:
            return os.path.abspath(env_root)
        module_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if os.path.isdir(os.path.join(module_root, "code")):
            return module_root
    except Exception:
        pass
    try:
        if mat_config_path:
            p = os.path.abspath(mat_config_path)
            # F:\Jumping System\config\mat_config.json -> F:\Jumping System
            return os.path.dirname(os.path.dirname(p))
    except Exception:
        pass
    try:
        if video_path:
            p = os.path.abspath(video_path)
            # 通常在 input_videos 或 output 子目录里
            cur = os.path.dirname(p)
            for _ in range(4):
                if os.path.basename(cur).lower() in {"input_videos", "incoming_videos", "output"}:
                    return os.path.dirname(cur)
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent
    except Exception:
        pass
    return os.getcwd()


def _safe_debug_value(v):
    try:
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, np.ndarray):
            return json.dumps(v.tolist(), ensure_ascii=False)
        if isinstance(v, (list, tuple, dict)):
            return json.dumps(v, ensure_ascii=False)
        return v
    except Exception:
        return str(v)


def _write_distance_debug_outputs(
    video_path: Optional[str],
    mat_config_path: Optional[str],
    cfg: Dict[str, Any],
    zero_line: Dict[str, Any],
    known_line: Dict[str, Any],
    poly: Optional[np.ndarray],
    contact_info: Dict[str, Any],
    result: Dict[str, Any],
):
    """
    输出调试文件：
    - candidates_all.csv：所有图像接触点候选；
    - frame_contacts.csv：每帧最终候选；
    - selected_frame.jpg：最终选择点所在帧；
    - contact_strip.jpg：多个候选帧的脚部裁剪拼图。
    """
    if not DISTANCE_DEBUG_ENABLE:
        return
    if not video_path or not os.path.exists(video_path):
        return

    try:
        video_stem = os.path.splitext(os.path.basename(video_path))[0]
        override_dir = str(DISTANCE_DEBUG_DIR_OVERRIDE or "").strip()
        if override_dir:
            debug_dir = override_dir
        else:
            project_root = _debug_project_root(mat_config_path, video_path)
            debug_dir = os.path.join(project_root, "output", DISTANCE_DEBUG_DIR_NAME, video_stem)
        os.makedirs(debug_dir, exist_ok=True)

        candidates = list(contact_info.get("debug_all_candidates", []) or [])
        frame_contacts = list(contact_info.get("debug_frame_contacts", []) or [])
        filtered = list(contact_info.get("debug_filtered_frame_contacts", []) or [])
        early = list(contact_info.get("debug_early", []) or [])
        raw_early = list(contact_info.get("debug_raw_early", []) or [])
        best = dict(contact_info.get("best", {}) or {})

        def write_csv(name, rows):
            if not rows:
                return
            clean_rows = []
            for r in rows:
                rr = {k: _safe_debug_value(v) for k, v in dict(r).items()}
                clean_rows.append(rr)
            pd.DataFrame(clean_rows).to_csv(os.path.join(debug_dir, name), index=False, encoding="utf-8-sig")

        write_csv("01_all_contact_candidates.csv", candidates)
        write_csv("02_frame_contacts.csv", frame_contacts)
        write_csv("03_filtered_frame_contacts.csv", filtered)
        write_csv("04_raw_early.csv", raw_early)
        write_csv("05_early_used.csv", early)

        summary = {
            "video_path": video_path,
            "mat_config_path": mat_config_path,
            "score_display": result.get("本次成绩_显示", ""),
            "score_cm": result.get("本次成绩_cm", ""),
            "selected_frame": result.get("距离测量帧", ""),
            "selected_foot": result.get("距离测量脚", ""),
            "selected_x": result.get("距离测量x", ""),
            "selected_y": result.get("距离测量y", ""),
            "raw_cm": result.get("距离测量原始cm", ""),
            "selection_mode": contact_info.get("selection_mode", ""),
            "raw_early_values_cm": contact_info.get("raw_early_values_text", ""),
            "early_values_cm": contact_info.get("early_values_text", ""),
            "candidate_summary": contact_info.get("summary", ""),
            "debug_dir": debug_dir,
        }
        with open(os.path.join(debug_dir, "00_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        def line_point(d, side):
            p = d.get(side, {}) if isinstance(d, dict) else {}
            return (int(round(float(p.get("x", 0)))), int(round(float(p.get("y", 0)))))

        zero_p1, zero_p2 = line_point(zero_line, "left"), line_point(zero_line, "right")
        known_p1, known_p2 = line_point(known_line, "left"), line_point(known_line, "right")

        def draw_calibration(img):
            try:
                if poly is not None and len(poly) >= 3:
                    pts = np.round(poly).astype(np.int32)
                    cv2.polylines(img, [pts], True, (255, 255, 0), 2)
                cv2.line(img, zero_p1, zero_p2, (0, 0, 255), 3)
                cv2.putText(img, "0cm", zero_p1, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.line(img, known_p1, known_p2, (0, 255, 0), 3)
                cv2.putText(img, "270cm", known_p1, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 180, 0), 2)
            except Exception:
                pass

        def draw_contact(img, c, color, radius=7, prefix=""):
            try:
                x = int(round(float(c.get("contact_x"))))
                y = int(round(float(c.get("contact_y"))))
                cm = float(c.get("contact_cm", np.nan))
                cv2.circle(img, (x, y), radius, color, 2)
                label = f"{prefix}{cm:.1f}cm" if not np.isnan(cm) else prefix.rstrip()
                if label:
                    cv2.putText(img, label, (x + 7, max(20, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            except Exception:
                pass

        def contact_key(c):
            try:
                return (
                    int(c.get("frame", -999999)),
                    int(c.get("idx", -999999)),
                    str(c.get("foot", "")),
                    round(float(c.get("contact_x", np.nan)), 1),
                    round(float(c.get("contact_y", np.nan)), 1),
                )
            except Exception:
                return None

        early_keys = {contact_key(c) for c in early}
        best_key = contact_key(best)

        selected_frame = int(best.get("frame", result.get("距离测量帧", -1)))
        frame = _read_video_frame(video_path, selected_frame)
        if frame is not None:
            img = frame.copy()
            draw_calibration(img)

            # 当前帧所有候选：黄色；最终选中：红色大圈
            for c in candidates:
                try:
                    if int(c.get("frame", -999)) != selected_frame:
                        continue
                    color = (0, 255, 255)
                    if contact_key(c) in early_keys:
                        color = (255, 0, 255)
                    draw_contact(img, c, color, radius=6)
                except Exception:
                    pass
            try:
                bx = int(round(float(best.get("contact_x", result.get("距离测量x")))))
                by = int(round(float(best.get("contact_y", result.get("距离测量y")))))
                bcm = float(best.get("contact_cm", result.get("本次成绩_cm")))
                cv2.circle(img, (bx, by), 14, (0, 0, 255), 3)
                cv2.putText(img, f"SELECT {bcm:.1f}cm", (max(5, bx - 20), max(30, by - 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                cv2.putText(img, "yellow=all, magenta=used early, red=selected", (12, img.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            except Exception:
                pass
            cv2.imwrite(os.path.join(debug_dir, "06_selected_frame.jpg"), img)

        overview_tiles = []
        for c in frame_contacts[:DISTANCE_DEBUG_MAX_STRIP_FRAMES]:
            try:
                fno = int(c.get("frame"))
                fr = _read_video_frame(video_path, fno)
                if fr is None:
                    continue
                tile = fr.copy()
                draw_calibration(tile)
                for cc in candidates:
                    try:
                        if int(cc.get("frame", -999)) != fno:
                            continue
                        color = (0, 255, 255)
                        radius = 6
                        prefix = ""
                        if contact_key(cc) in early_keys:
                            color = (255, 0, 255)
                            radius = 8
                        if contact_key(cc) == best_key:
                            color = (0, 0, 255)
                            radius = 12
                            prefix = "SEL "
                        draw_contact(tile, cc, color, radius=radius, prefix=prefix)
                    except Exception:
                        pass
                cv2.putText(tile, f"frame {fno}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                tile = cv2.resize(tile, (360, 203), interpolation=cv2.INTER_AREA)
                overview_tiles.append(tile)
            except Exception:
                pass
        if overview_tiles:
            rows = []
            for i in range(0, len(overview_tiles), 3):
                row_tiles = overview_tiles[i:i + 3]
                while len(row_tiles) < 3:
                    row_tiles.append(np.zeros_like(overview_tiles[0]))
                rows.append(np.hstack(row_tiles))
            cv2.imwrite(os.path.join(debug_dir, "08_candidate_frames_overview.jpg"), np.vstack(rows))

        # 脚部裁剪拼图：每一帧一个小图，便于看 183/209 到底对应鞋子的哪个位置
        crops = []
        for c in frame_contacts[:DISTANCE_DEBUG_MAX_STRIP_FRAMES]:
            try:
                fno = int(c.get("frame"))
                fr = _read_video_frame(video_path, fno)
                if fr is None:
                    continue
                roi = c.get("roi") or []
                if isinstance(roi, str):
                    roi = json.loads(roi)
                if len(roi) == 4:
                    x1, y1, x2, y2 = [int(v) for v in roi]
                    pad = 28
                    h, w = fr.shape[:2]
                    x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
                    x2 = min(w - 1, x2 + pad); y2 = min(h - 1, y2 + pad)
                    crop = fr[y1:y2 + 1, x1:x2 + 1].copy()
                    px = int(round(float(c.get("contact_x")))) - x1
                    py = int(round(float(c.get("contact_y")))) - y1
                    cv2.circle(crop, (px, py), 8, (0, 0, 255), 2)
                    cv2.putText(crop, f"f{fno} {float(c.get('contact_cm')):.1f}cm", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 255), 2)
                    crop = cv2.resize(crop, (220, 160), interpolation=cv2.INTER_AREA)
                    crops.append(crop)
            except Exception:
                pass
        if crops:
            strip = np.hstack(crops)
            cv2.imwrite(os.path.join(debug_dir, "07_contact_strip.jpg"), strip)

        print(f"[距离测量-v42-debug] 调试文件已输出：{debug_dir}")
    except Exception as e:
        try:
            print(f"[距离测量-v42-debug] 调试输出失败：{e}")
        except Exception:
            pass


def _make_poly_mask(shape_hw: Tuple[int, int], poly: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if poly is None or len(poly) < 3:
        return None
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(poly).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    # 略微外扩，允许鞋底在垫子边缘/近垫处。
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def _roi_from_ankle(row, ankle_x: float, ankle_y: float, image_shape) -> Tuple[int, int, int, int]:
    h, w = image_shape[:2]
    person_height = _safe_float(row.get("person_height", np.nan))
    if np.isnan(person_height) or person_height <= 1:
        person_height = 320.0

    half_w = max(CONTACT_ROI_MIN_W / 2.0, person_height * CONTACT_ROI_W_PERSON_RATIO / 2.0)
    up_h = max(CONTACT_ROI_MIN_H_UP, person_height * CONTACT_ROI_H_UP_PERSON_RATIO)
    down_h = max(CONTACT_ROI_MIN_H_DOWN, person_height * CONTACT_ROI_H_DOWN_PERSON_RATIO)

    x1 = int(max(0, round(ankle_x - half_w)))
    x2 = int(min(w - 1, round(ankle_x + half_w)))
    y1 = int(max(0, round(ankle_y - up_h)))
    y2 = int(min(h - 1, round(ankle_y + down_h)))

    if x2 <= x1 or y2 <= y1:
        return 0, 0, 0, 0
    return x1, y1, x2, y2


def _contact_candidates_from_frame(
    frame: np.ndarray,
    bg: Optional[np.ndarray],
    row,
    idx: int,
    frame_no: int,
    foot_name: str,
    ankle_x: float,
    ankle_y: float,
    zero_center: np.ndarray,
    known_center: np.ndarray,
    known_cm: float,
    homography: Optional[np.ndarray],
    poly: Optional[np.ndarray],
    mat_mask: Optional[np.ndarray],
) -> List[Dict[str, Any]]:
    """
    从单帧单脚 ROI 中找鞋底/接触点候选。
    核心思路：
    - 只在 ankle 附近的小 ROI 内找，不全图找；
    - 如果有 empty_mat.jpg，用背景差分找“脚/鞋子遮挡垫子产生的变化”；
    - 只取变化区域的靠下部分作为鞋底接触区域；
    - 在这些点中找 axis_cm 最小的点，即离 0cm 最近的接触点。
    """
    out = []
    if frame is None:
        return out

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _roi_from_ankle(row, ankle_x, ankle_y, frame.shape)
    if x2 <= x1 or y2 <= y1:
        return out

    roi = frame[y1:y2 + 1, x1:x2 + 1]
    if roi.size == 0:
        return out

    if bg is not None and bg.shape[:2] == frame.shape[:2]:
        bg_roi = bg[y1:y2 + 1, x1:x2 + 1]
        diff = cv2.absdiff(roi, bg_roi)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, CONTACT_DIFF_GRAY_THRESH, 255, cv2.THRESH_BINARY)
    else:
        # 没有空垫子图时的兜底：用局部暗/边缘变化找鞋子，准确性较低。
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_roi, 50, 130)
        mask = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    # 限制到垫子或近垫子区域
    if mat_mask is not None:
        local_mat = mat_mask[y1:y2 + 1, x1:x2 + 1]
        mask = cv2.bitwise_and(mask, local_mat)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    num_labels, labels, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < CONTACT_DIFF_MIN_AREA or area > CONTACT_DIFF_MAX_AREA:
            continue

        lx = int(stats[label, cv2.CC_STAT_LEFT])
        ly = int(stats[label, cv2.CC_STAT_TOP])
        lw = int(stats[label, cv2.CC_STAT_WIDTH])
        lh = int(stats[label, cv2.CC_STAT_HEIGHT])
        if lw <= 2 or lh <= 2:
            continue

        comp_mask = labels == label
        ys, xs = np.where(comp_mask)
        if len(xs) == 0:
            continue

        # 只取组件靠下部分，尽量对应鞋底/接触区域。
        y_cut = np.percentile(ys, 100.0 * (1.0 - CONTACT_BOTTOM_BAND_RATIO))
        keep = ys >= y_cut
        xs2 = xs[keep]
        ys2 = ys[keep]
        if len(xs2) == 0:
            continue

        point_items = []
        debug_points = []

        for px_local, py_local in zip(xs2, ys2):
            px = float(x1 + px_local)
            py = float(y1 + py_local)

            poly_dist = _point_polygon_distance(px, py, poly)
            if poly_dist < CONTACT_POLY_MIN_DIST:
                continue

            cm = _project_distance_cm_axis(np.array([px, py], dtype=np.float32), zero_center, known_center, known_cm)
            if np.isnan(cm):
                continue
            if cm < CONTACT_AXIS_MIN_CM or cm > known_cm + CONTACT_AXIS_MAX_AFTER_END_CM:
                continue

            point_items.append((float(cm), float(px), float(py), float(poly_dist)))
            debug_points.append({
                "cm": float(cm),
                "x": float(px),
                "y": float(py)
            })

        if not point_items:
            continue

        # v47：记录同一个鞋底连通域内部的多个分位点，用于 14 个视频一起诊断。
        # 这些字段不会直接作为人工补偿，只用于判断“真实鞋后跟”更接近 p0/p5/p10/... 哪一段。
        cms_for_diag = np.array([it[0] for it in point_items], dtype=np.float32)
        def _diag_pct(q):
            try:
                return float(np.nanpercentile(cms_for_diag, q))
            except Exception:
                return float("nan")
        diag_percentiles = {
            "component_min_cm": _diag_pct(0),
            "component_p05_cm": _diag_pct(5),
            "component_p10_cm": _diag_pct(10),
            "component_p15_cm": _diag_pct(15),
            "component_p20_cm": _diag_pct(20),
            "component_p25_cm": _diag_pct(25),
            "component_p30_cm": _diag_pct(30),
            "component_p40_cm": _diag_pct(40),
            "component_p50_cm": _diag_pct(50),
            "component_p60_cm": _diag_pct(60),
            "component_max_cm": _diag_pct(100),
            "component_point_count": int(len(point_items)),
        }

        # v45/v46：不要取鞋底区域里的绝对最小cm。
        # 绝对最小值常常来自鞋帮边缘、阴影或运动模糊，不是鞋后跟真正触地点.
        # 在靠下鞋底区域里取靠近0cm方向的稳健分位点，能保留“取鞋后跟”的规则，
        # 同时避免 0.95m 这种被极端边缘点少算的情况。
        chosen_percentile = -1.0
        if FOOT_CONTACT_REAR_PERCENTILE_ENABLE and len(point_items) >= FOOT_CONTACT_REAR_MIN_POINTS:
            cms = np.array([it[0] for it in point_items], dtype=np.float32)
            min_component_cm = float(np.nanmin(cms))
            # v46：短距离自适应。短距离下不能使用 60 分位，否则会从鞋后跟跳到鞋中部/前部。
            # 这里不是固定加减厘米，而是在同一个鞋底连通域内部选更接近后跟的稳健分位点。
            if min_component_cm < FOOT_CONTACT_REAR_SHORT_SWITCH_CM:
                use_percentile = FOOT_CONTACT_REAR_PERCENTILE_SHORT
            else:
                use_percentile = FOOT_CONTACT_REAR_PERCENTILE
            chosen_percentile = float(use_percentile)
            target_cm = float(np.nanpercentile(cms, use_percentile))
            cm0, px, py, poly_dist = min(
                point_items,
                key=lambda it: (abs(float(it[0]) - target_cm), -float(it[2]))
            )
            best_cm = float(cm0)
        else:
            cm0, px, py, poly_dist = min(point_items, key=lambda it: float(it[0]))
            best_cm = float(cm0)

        if homography is not None:
            try:
                shadow_homography_cm, shadow_lateral_cm = _perspective_transform_point(homography, px, py)
            except Exception:
                shadow_homography_cm, shadow_lateral_cm = float("nan"), float("nan")
        else:
            shadow_homography_cm, shadow_lateral_cm = float("nan"), float("nan")

        out.append({
            "idx": int(idx),
            "frame": int(frame_no),
            "foot": foot_name,
            "contact_x": float(px),
            "contact_y": float(py),
            "contact_cm": float(best_cm),
            "axis_contact_cm": float(best_cm),
            "homography_contact_cm": float(shadow_homography_cm),
            "homography_lateral_cm": float(shadow_lateral_cm),
            "axis_homography_diff_cm": (
                float(best_cm - shadow_homography_cm)
                if np.isfinite(shadow_homography_cm) else float("nan")
            ),
            "component_area": int(area),
            "roi": [int(x1), int(y1), int(x2), int(y2)],
            "poly_dist": float(poly_dist),
            "ankle_x": float(ankle_x),
            "ankle_y": float(ankle_y),
            "chosen_percentile": float(chosen_percentile),
            **diag_percentiles,
            "debug_points": debug_points,
        })

    return out


def _measure_by_foot_contact_image(
    metric_df: pd.DataFrame,
    landing_info: Dict[str, Any],
    cfg: Dict[str, Any],
    mat_config_path: str,
    video_path: Optional[str],
    zero_center: np.ndarray,
    known_center: np.ndarray,
    known_cm: float,
    homography: Optional[np.ndarray],
    poly: Optional[np.ndarray],
) -> Dict[str, Any]:
    """
    v19 主方法：图像鞋底/接触点测距。
    成功时返回 {"ok": True, ...}；失败返回 {"ok": False, "reason": "..."}。
    """
    if not FOOT_CONTACT_IMAGE_ENABLE:
        return {"ok": False, "reason": "FOOT_CONTACT_IMAGE_ENABLE=False"}

    if not video_path or not os.path.exists(str(video_path)):
        return {"ok": False, "reason": "未传入 video_path 或视频不存在，无法做图像接触点测距"}

    if metric_df is None or len(metric_df) == 0:
        return {"ok": False, "reason": "metric_df 为空"}

    touchdown_idx = landing_info.get("落地触地索引", None) if landing_info is not None else None
    try:
        touchdown_idx = int(touchdown_idx)
    except Exception:
        return {"ok": False, "reason": "landing_info 缺少落地触地索引"}

    n = len(metric_df)
    start = max(0, touchdown_idx - CONTACT_IMAGE_BEFORE)
    end = min(n - 1, touchdown_idx + CONTACT_IMAGE_AFTER)
    idx_list = list(range(start, end + 1))
    if not idx_list:
        return {"ok": False, "reason": "没有图像接触点候选窗口"}

    bg_path = _infer_empty_mat_path(cfg, mat_config_path)
    bg = None
    if bg_path:
        bg = cv2.imread(bg_path)
    bg_state = "已使用空垫子背景图" if bg is not None else "未找到空垫子背景图，使用图像兜底方式"

    first_frame_no = int(metric_df.iloc[idx_list[0]].get("frame", idx_list[0]))
    first_frame = _read_video_frame(str(video_path), first_frame_no)
    if first_frame is None:
        return {"ok": False, "reason": f"无法从视频读取帧：{first_frame_no}"}

    if bg is not None and bg.shape[:2] != first_frame.shape[:2]:
        # 尺寸不一致时缩放背景，避免 DroidCam 分辨率轻微变化导致无法差分。
        try:
            bg = cv2.resize(bg, (first_frame.shape[1], first_frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            bg_state += "；背景图已缩放匹配视频尺寸"
        except Exception:
            bg = None
            bg_state = "背景图尺寸不匹配且缩放失败，使用图像兜底方式"

    mat_mask = _make_poly_mask(first_frame.shape[:2], poly)

    required_cols = ["left_ankle_x", "left_ankle_y", "right_ankle_x", "right_ankle_y"]
    for c in required_cols:
        if c not in metric_df.columns:
            return {"ok": False, "reason": f"缺少列：{c}"}

    contact_candidates: List[Dict[str, Any]] = []

    for idx in idx_list:
        if idx < 0 or idx >= n:
            continue
        row = metric_df.iloc[idx]
        frame_no = int(row.get("frame", idx))
        frame = _read_video_frame(str(video_path), frame_no)
        if frame is None:
            continue

        if bg is not None and bg.shape[:2] != frame.shape[:2]:
            try:
                bg_use = cv2.resize(bg, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            except Exception:
                bg_use = None
        else:
            bg_use = bg

        if mat_mask is not None and mat_mask.shape[:2] != frame.shape[:2]:
            mat_mask_use = _make_poly_mask(frame.shape[:2], poly)
        else:
            mat_mask_use = mat_mask

        for foot_name, x_col, y_col in [
            ("左脚", "left_ankle_x", "left_ankle_y"),
            ("右脚", "right_ankle_x", "right_ankle_y"),
        ]:
            ax = _safe_float(row.get(x_col, np.nan))
            ay = _safe_float(row.get(y_col, np.nan))
            if np.isnan(ax) or np.isnan(ay):
                continue

            cs = _contact_candidates_from_frame(
                frame=frame,
                bg=bg_use,
                row=row,
                idx=idx,
                frame_no=frame_no,
                foot_name=foot_name,
                ankle_x=ax,
                ankle_y=ay,
                zero_center=zero_center,
                known_center=known_center,
                known_cm=known_cm,
                homography=homography,
                poly=poly,
                mat_mask=mat_mask_use,
            )
            contact_candidates.extend(cs)

    if not contact_candidates:
        return {
            "ok": False,
            "reason": "没有识别到可靠鞋底/接触点",
            "bg_state": bg_state,
            "idx_list": idx_list,
        }

    # v20：面积过滤，避免把 tiny diff 噪点当作鞋底接触点。
    raw_candidate_count = int(len(contact_candidates))
    try:
        max_area = max(int(c.get("component_area", 0)) for c in contact_candidates)
    except Exception:
        max_area = 0

    area_threshold = max(
        int(CONTACT_RELIABLE_MIN_AREA),
        int(round(float(max_area) * float(CONTACT_MIN_AREA_RATIO_OF_MAX))),
        int(CONTACT_DIFF_MIN_AREA),
    )

    reliable_candidates = [
        c for c in contact_candidates
        if int(c.get("component_area", 0)) >= area_threshold
    ]

    # 如果全部被过滤，保守回退到原候选，避免直接失败。
    if reliable_candidates:
        contact_candidates = reliable_candidates
        area_filter_state = f"已过滤小面积噪点：raw={raw_candidate_count}, kept={len(contact_candidates)}, area_threshold={area_threshold}, max_area={max_area}"
    else:
        area_filter_state = f"面积过滤未保留候选，回退使用原候选：raw={raw_candidate_count}, area_threshold={area_threshold}, max_area={max_area}"

    # 按帧合并：同一帧取离 0cm 最近的接触点。
    by_idx: Dict[int, List[Dict[str, Any]]] = {}
    for c in contact_candidates:
        by_idx.setdefault(int(c["idx"]), []).append(c)

    frame_contacts = []
    for idx in sorted(by_idx.keys()):
        items = by_idx[idx]
        best = min(items, key=lambda d: float(d["contact_cm"]))
        frame_contacts.append(best)

    # v21：剔除“早期 y 明显偏高”的候选帧。
    # 这类帧通常是脚还在空中/刚进入 ROI，背景差分已有大面积鞋子区域，
    # 但真正鞋底接触点还没有落到垫面，因此会把成绩算小。
    y_filter_notes = []
    filtered_frame_contacts = list(frame_contacts)

    drop_count = 0
    while len(filtered_frame_contacts) >= 3 and drop_count < CONTACT_EARLY_DROP_MAX_FRAMES:
        first_y = float(filtered_frame_contacts[0].get("contact_y", np.nan))
        look = filtered_frame_contacts[1:1 + CONTACT_EARLY_Y_LOOKAHEAD]
        later_ys = [float(c.get("contact_y", np.nan)) for c in look if not np.isnan(float(c.get("contact_y", np.nan)))]
        if np.isnan(first_y) or len(later_ys) < 2:
            break

        later_med_y = float(np.nanmedian(later_ys))
        if first_y < later_med_y - CONTACT_EARLY_HIGH_Y_DROP_PX:
            removed = filtered_frame_contacts.pop(0)
            drop_count += 1
            y_filter_notes.append(
                f"drop idx={removed['idx']},f={removed['frame']},y={first_y:.1f}<later_med_y {later_med_y:.1f}-{CONTACT_EARLY_HIGH_Y_DROP_PX:.1f}"
            )
        else:
            break

    if len(filtered_frame_contacts) == 0:
        filtered_frame_contacts = frame_contacts
        y_filter_state = "y过滤后无候选，回退使用原接触帧"
    elif y_filter_notes:
        y_filter_state = "；".join(y_filter_notes)
    else:
        y_filter_state = "未触发y方向早期离地过滤"

    # v25：再用 contact_cm 的快速上涨过滤早期假接触。
    cm_filter_notes = []
    drop_cm_count = 0
    while len(filtered_frame_contacts) >= 3 and drop_cm_count < CONTACT_EARLY_CM_DROP_MAX_FRAMES:
        first_cm = float(filtered_frame_contacts[0].get("contact_cm", np.nan))
        look = filtered_frame_contacts[1:1 + CONTACT_EARLY_CM_LOOKAHEAD]
        later_cms = [float(c.get("contact_cm", np.nan)) for c in look if not np.isnan(float(c.get("contact_cm", np.nan)))]
        if np.isnan(first_cm) or len(later_cms) < 2:
            break

        later_med_cm = float(np.nanmedian(later_cms))

        # v26：如果最早两帧 contact_cm 和 y 都非常接近，说明这不是单帧噪声，
        # 而是已经稳定接触。不要因为后面身体/脚继续前冲而删掉最早真实落地点。
        try:
            second_cm = float(filtered_frame_contacts[1].get("contact_cm", np.nan))
            first_y0 = float(filtered_frame_contacts[0].get("contact_y", np.nan))
            second_y0 = float(filtered_frame_contacts[1].get("contact_y", np.nan))
            early_pair_stable = (
                not np.isnan(second_cm)
                and abs(second_cm - first_cm) <= CONTACT_EARLY_STABLE_PAIR_DIFF_CM
                and not np.isnan(first_y0)
                and not np.isnan(second_y0)
                and abs(second_y0 - first_y0) <= CONTACT_EARLY_STABLE_PAIR_Y_DIFF_PX
            )
        except Exception:
            early_pair_stable = False

        if early_pair_stable:
            cm_filter_notes.append(
                f"keep early stable pair f={filtered_frame_contacts[0]['frame']}/{filtered_frame_contacts[1]['frame']},"
                f"cm={first_cm:.1f}/{second_cm:.1f}，后续上涨视为落地后前冲"
            )
            break

        if first_cm < later_med_cm - CONTACT_EARLY_LOW_CM_DROP:
            removed = filtered_frame_contacts.pop(0)
            drop_cm_count += 1
            cm_filter_notes.append(
                f"drop idx={removed['idx']},f={removed['frame']},cm={first_cm:.1f}<later_med_cm {later_med_cm:.1f}-{CONTACT_EARLY_LOW_CM_DROP:.1f}"
            )
        else:
            break

    if len(filtered_frame_contacts) == 0:
        filtered_frame_contacts = frame_contacts
        cm_filter_state = "cm过滤后无候选，回退使用原接触帧"
    elif cm_filter_notes:
        cm_filter_state = "；".join(cm_filter_notes)
    else:
        cm_filter_state = "未触发cm方向早期假接触过滤"

    early = filtered_frame_contacts[:CONTACT_EARLY_VALID_COUNT]

    # v25 自适应选择：
    # - 如果候选值很稳定，不再取高分位，也不加补偿，避免正常视频被推大。
    # - 如果候选值连续快速增长，通常是落地后继续前移/二次蹦跳，改取早期值。
    # - 短距离样例常有鞋底/模糊少算，保留小幅补偿。
    raw_early = frame_contacts[:CONTACT_EARLY_VALID_COUNT]
    vals = np.array([float(c["contact_cm"]) for c in early], dtype=np.float32)
    raw_vals = np.array([float(c["contact_cm"]) for c in raw_early], dtype=np.float32)

    adaptive_correction_cm = 0.0
    selection_mode = ""

    def _choose_from_contacts(contact_list, percentile, mode_name):
        vv = np.array([float(c["contact_cm"]) for c in contact_list], dtype=np.float32)
        if len(vv) == 0 or np.all(np.isnan(vv)):
            bb = filtered_frame_contacts[0]
            return float(bb["contact_cm"]), bb, mode_name + "_fallback"
        if len(vv) == 1:
            return float(vv[0]), contact_list[0], mode_name + "_single"
        sc = float(np.nanpercentile(vv, percentile))
        bb = min(contact_list, key=lambda c: abs(float(c["contact_cm"]) - sc))
        return sc, bb, f"{mode_name}_p{percentile}"

    raw_growth = 0.0
    raw_max_step = 0.0
    if len(raw_vals) >= 2 and not np.all(np.isnan(raw_vals)):
        raw_growth = float(raw_vals[-1] - raw_vals[0])
        raw_steps = np.diff(raw_vals)
        if len(raw_steps) > 0:
            raw_max_step = float(np.nanmax(raw_steps))

    # v26：优先处理“前两帧稳定，后面逐渐变大”的情况。
    # 这通常代表第一次真实落地已经出现，后面增大是落地后脚/身体前冲。
    # 示例：159.4,159.4,163.8,165.3,167.6，成绩应接近 159~160cm，而不是 165cm。
    first_pair_stable = False
    if len(raw_early) >= 2 and len(raw_vals) >= 2 and not np.all(np.isnan(raw_vals[:2])):
        try:
            c0 = raw_early[0]
            c1 = raw_early[1]
            y0 = float(c0.get("contact_y", np.nan))
            y1 = float(c1.get("contact_y", np.nan))
            first_pair_stable = (
                abs(float(raw_vals[1]) - float(raw_vals[0])) <= CONTACT_EARLY_STABLE_PAIR_DIFF_CM
                and not np.isnan(y0)
                and not np.isnan(y1)
                and abs(y1 - y0) <= CONTACT_EARLY_STABLE_PAIR_Y_DIFF_PX
                and len(raw_vals) >= 3
                and float(np.nanmax(raw_vals[:min(len(raw_vals), CONTACT_EARLY_VALID_COUNT)])) - float(raw_vals[0]) >= 3.0
            )
        except Exception:
            first_pair_stable = False

    # v39/v42：最低接触点优先。
    # 只在出现明显“高处低值候选 + 更靠下的鞋底候选”时触发。
    # 对 20260616_164508 样例，候选大致为：
    # 178.4(y=468), 191.2(y=502), 175.8(y=470), 188.9(y=509), 208.5(y=524)
    # 其中 y=524 的候选才更像鞋底压实点。
    bottom_contact = None
    if BOTTOM_CONTACT_PRIORITY_ENABLE and len(raw_early) >= 3 and len(raw_vals) >= 3:
        try:
            ys_all = np.array([float(c.get("contact_y", np.nan)) for c in raw_early], dtype=np.float32)
            cms_all = np.array([float(c.get("contact_cm", np.nan)) for c in raw_early], dtype=np.float32)
            valid_yc = [
                c for c in raw_early
                if not np.isnan(float(c.get("contact_y", np.nan)))
                and not np.isnan(float(c.get("contact_cm", np.nan)))
                and 0.0 <= float(c.get("contact_cm", np.nan)) <= BOTTOM_CONTACT_MAX_CM
            ]

            if len(valid_yc) >= 3:
                max_y = max(float(c.get("contact_y")) for c in valid_yc)
                med_y = float(np.nanmedian(ys_all))
                med_cm = float(np.nanmedian(cms_all))
                min_cm = float(np.nanmin(cms_all))

                bottom_band = [
                    c for c in valid_yc
                    if float(c.get("contact_y")) >= max_y - BOTTOM_CONTACT_BOTTOM_BAND_PX
                ]

                # 在最靠近垫面的候选里，优先取 y 最大的；y 接近时取 cm 更大的，
                # 因为低 cm 往往来自腿影/裤脚，不是鞋底后跟。
                if bottom_band:
                    cand = max(
                        bottom_band,
                        key=lambda c: (
                            float(c.get("contact_y", -9999.0)),
                            float(c.get("contact_cm", -9999.0)),
                            float(c.get("component_area", 0.0)),
                        )
                    )
                    cand_cm = float(cand.get("contact_cm", np.nan))
                    cand_y = float(cand.get("contact_y", np.nan))

                    if (
                        cand_y >= med_y + BOTTOM_CONTACT_MIN_Y_ADVANTAGE_PX
                        and cand_cm >= min_cm + BOTTOM_CONTACT_MIN_CM_ADVANTAGE
                        and cand_cm >= med_cm + max(0.0, BOTTOM_CONTACT_MIN_CM_ADVANTAGE * 0.35)
                    ):
                        bottom_contact = {
                            "best": cand,
                            "score_cm": cand_cm,
                            "max_y": max_y,
                            "med_y": med_y,
                            "med_cm": med_cm,
                            "min_cm": min_cm,
                        }
        except Exception:
            bottom_contact = None

    # v36：检测落地后的“压实平台”。
    # 逻辑：前面低值稳定，但后面很快出现连续两帧更大的稳定值。
    # 这通常表示刚落地早期鞋/阴影/脚边缘少算，后面才是脚底压实位置。
    short_forward_plateau = None
    if SHORT_FORWARD_PLATEAU_ENABLE and len(raw_early) >= 4 and len(raw_vals) >= 4:
        try:
            base_cm = float(np.nanmedian(raw_vals[:2]))
            if base_cm < SHORT_FORWARD_PLATEAU_BASE_MAX_CM:
                for pi in range(2, len(raw_early) - 1):
                    c_a = raw_early[pi]
                    c_b = raw_early[pi + 1]
                    cm_a = float(c_a.get("contact_cm", np.nan))
                    cm_b = float(c_b.get("contact_cm", np.nan))
                    y_a = float(c_a.get("contact_y", np.nan))
                    y_b = float(c_b.get("contact_y", np.nan))

                    if np.isnan(cm_a) or np.isnan(cm_b) or np.isnan(y_a) or np.isnan(y_b):
                        continue

                    pair_med = float(np.nanmedian([cm_a, cm_b]))
                    gain = pair_med - base_cm

                    if (
                        abs(cm_b - cm_a) <= SHORT_FORWARD_PLATEAU_PAIR_DIFF_CM
                        and abs(y_b - y_a) <= SHORT_FORWARD_PLATEAU_Y_DIFF_PX
                        and SHORT_FORWARD_PLATEAU_MIN_GAIN_CM <= gain <= SHORT_FORWARD_PLATEAU_MAX_GAIN_CM
                    ):
                        short_forward_plateau = {
                            "idx": pi,
                            "base_cm": base_cm,
                            "pair_med": pair_med,
                            "gain": gain,
                            "best": c_a,
                        }
                        break
        except Exception:
            short_forward_plateau = None

    # v48：多案例稳定选择。
    # 这一版不再让 bottom_contact_v39 / landing_pressure_plateau_v36 直接前推成绩，
    # 也不再使用 short_plus / mid_plus / high_plus 这类固定补偿。
    # 核心做法：同一个鞋底连通域里保留 p0/p5/p10/... 多个候选，
    # 根据落地形态选择“离起跳线最近的鞋后跟边界”。
    def _v48_num(c, key, default=np.nan):
        try:
            v = float(c.get(key, default))
            return v if not np.isnan(v) else float(default)
        except Exception:
            return float(default)

    def _v48_field_value(c, field):
        if field == "p0":
            return _v48_num(c, "component_min_cm")
        if field == "p5":
            return _v48_num(c, "component_p05_cm")
        if field == "p10":
            return _v48_num(c, "component_p10_cm")
        if field == "p15":
            return _v48_num(c, "component_p15_cm")
        if field == "p20":
            return _v48_num(c, "component_p20_cm")
        if field == "p25":
            return _v48_num(c, "component_p25_cm")
        if field == "p30":
            return _v48_num(c, "component_p30_cm")
        if field == "p40":
            return _v48_num(c, "component_p40_cm")
        if field == "p50":
            return _v48_num(c, "component_p50_cm")
        if field == "p60":
            return _v48_num(c, "component_p60_cm")
        return _v48_num(c, "contact_cm")

    def _v48_arr(contact_list, field):
        vals2 = []
        for cc in contact_list:
            vv = _v48_field_value(cc, field)
            if not np.isnan(vv):
                vals2.append(vv)
        return np.array(vals2, dtype=np.float32)

    def _v48_best(contact_list, field, target_cm):
        valid2 = [cc for cc in contact_list if not np.isnan(_v48_field_value(cc, field))]
        if not valid2:
            valid2 = contact_list if contact_list else frame_contacts
        if not valid2:
            return {}
        bb = min(valid2, key=lambda cc: abs(_v48_field_value(cc, field) - float(target_cm)))
        out_bb = dict(bb)
        # 注意：这里 contact_cm 写成 v48 最终估计值，x/y 仍保留最接近该候选的图像点。
        out_bb["v48_original_contact_cm"] = float(bb.get("contact_cm", np.nan))
        out_bb["contact_cm"] = float(target_cm)
        return out_bb

    def _v48_min(contact_list, field):
        aa = _v48_arr(contact_list, field)
        return float(np.nanmin(aa)) if len(aa) else float("nan")

    def _v48_med(contact_list, field):
        aa = _v48_arr(contact_list, field)
        return float(np.nanmedian(aa)) if len(aa) else float("nan")

    def _v48_range(contact_list, field):
        aa = _v48_arr(contact_list, field)
        return float(np.nanmax(aa) - np.nanmin(aa)) if len(aa) else 0.0

    v48_contacts = raw_early[:CONTACT_EARLY_VALID_COUNT] if raw_early else frame_contacts[:CONTACT_EARLY_VALID_COUNT]
    if not v48_contacts:
        v48_contacts = filtered_frame_contacts[:CONTACT_EARLY_VALID_COUNT]

    v48_choice = None
    if v48_contacts:
        try:
            n48 = len(v48_contacts)
            min_p0 = _v48_min(v48_contacts, "p0")
            min_p5 = _v48_min(v48_contacts, "p5")
            min_p10 = _v48_min(v48_contacts, "p10")
            min_p15 = _v48_min(v48_contacts, "p15")
            min_p20 = _v48_min(v48_contacts, "p20")
            min_p25 = _v48_min(v48_contacts, "p25")
            min_p30 = _v48_min(v48_contacts, "p30")
            min_p40 = _v48_min(v48_contacts, "p40")
            med_p0 = _v48_med(v48_contacts, "p0")
            med_p10 = _v48_med(v48_contacts, "p10")
            med_p15 = _v48_med(v48_contacts, "p15")
            med_p20 = _v48_med(v48_contacts, "p20")
            med_p25 = _v48_med(v48_contacts, "p25")
            med_p30 = _v48_med(v48_contacts, "p30")
            med_p40 = _v48_med(v48_contacts, "p40")
            med_cm = _v48_med(v48_contacts, "cm")
            med_p60 = _v48_med(v48_contacts, "p60")
            p0_range = _v48_range(v48_contacts, "p0")
            cm_range = _v48_range(v48_contacts, "cm")
            areas48 = [int(cc.get("component_area", 0)) for cc in v48_contacts]
            min_area48 = int(min(areas48)) if areas48 else 0
            max_area48 = int(max(areas48)) if areas48 else 0
            width20 = float(min_p20 - min_p0)
            platform_contacts = filtered_frame_contacts[:CONTACT_EARLY_VALID_COUNT] or v48_contacts
            drop_cm_count48 = int(drop_cm_count)
            dropped_contacts_v65 = v48_contacts[:max(1, min(drop_cm_count48, len(v48_contacts)))]
            min_platform_p10 = _v48_min(platform_contacts, "p10")
            min_dropped_p50 = _v48_min(dropped_contacts_v65, "p50")

            target_cm = min_p0
            target_field = "p0"
            mode = "v59_default_min_p0"

            is_apriltag_line_layout = str(cfg.get("apriltag_layout", "")) == "line_side_bounds_v1"

            # v66：AprilTag 固定标定后，垫子坐标更稳定，主要误差来自鞋底连通域取点。
            # 旧规则默认取 min_p0/后跟外推，在 AprilTag 批次中会系统性偏小；
            # 因此 AprilTag 模式单独使用连通域分位点，不再套用手动标定时期的经验链。
            if is_apriltag_line_layout:
                if min_p0 >= 175.0:
                    if min_p0 >= 205.0 and p0_range <= 3.0 and cm_range <= 6.0:
                        target_cm = med_p0
                        target_field = "p0"
                        mode = f"v68_tag_long_high_p0_stable_med_p0_p0range{p0_range:.1f}"
                    elif p0_range >= 15.0:
                        target_cm = med_p30
                        target_field = "p30"
                        mode = f"v66_tag_long_wide_med_p30_p0range{p0_range:.1f}"
                    elif cm_range <= 7.0:
                        target_cm = med_p40
                        target_field = "p40"
                        mode = f"v66_tag_long_stable_med_p40_cmrange{cm_range:.1f}"
                    else:
                        target_cm = med_p25
                        target_field = "p25"
                        mode = f"v66_tag_long_med_p25_cmrange{cm_range:.1f}"

                elif min_p0 >= 150.0:
                    target_cm = med_p15
                    target_field = "p15"
                    mode = f"v66_tag_high_med_p15_cmrange{cm_range:.1f}"

                elif min_p0 >= 145.0:
                    if cm_range >= 18.0 and p0_range >= 10.0:
                        target_cm = med_p40
                        target_field = "p40"
                        mode = f"v66_tag_mid_high_wide_med_p40_p0range{p0_range:.1f}"
                    elif cm_range >= 18.0:
                        target_cm = med_p25
                        target_field = "p25"
                        mode = f"v66_tag_mid_high_moving_med_p25_cmrange{cm_range:.1f}"
                    elif min_p0 >= 149.0 and med_cm >= 165.0:
                        target_cm = min_p0 - 4.0
                        target_field = "p0"
                        mode = f"v66_tag_mid_high_late_min_p0_minus4_medcm{med_cm:.1f}"
                    else:
                        target_cm = med_p15
                        target_field = "p15"
                        mode = f"v66_tag_mid_high_med_p15_cmrange{cm_range:.1f}"

                elif min_p0 >= 130.0:
                    if cm_range > 20.0 or cm_range <= 10.0:
                        target_cm = med_p0
                        target_field = "p0"
                        mode = f"v66_tag_mid_med_p0_cmrange{cm_range:.1f}"
                    else:
                        target_cm = med_p15
                        target_field = "p15"
                        mode = f"v66_tag_mid_moving_med_p15_cmrange{cm_range:.1f}"

                elif min_p0 >= 100.0:
                    target_cm = med_p10
                    target_field = "p10"
                    mode = f"v66_tag_low_med_p10_minp0{min_p0:.1f}"

                elif cm_range > 20.0:
                    target_cm = med_p10
                    target_field = "p10"
                    mode = f"v66_tag_very_short_wide_med_p10_cmrange{cm_range:.1f}"

                else:
                    target_cm = med_p20
                    target_field = "p20"
                    mode = f"v66_tag_very_short_med_p20_cmrange{cm_range:.1f}"

            # v59：多批次稳定选择。
            # 说明：v49 在上一批 14 个视频上很准，但在新手动标定的 19 个视频中，
            #      rear_edge_extrap 类规则触发过多，导致 9/13/14/19 等视频明显少算。
            #      v59 不使用固定厘米补偿，而是根据同一鞋底连通域的 p0/p5/p10/p15/p20、
            #      稳定性、面积变化和落地后前移幅度，判断“是否应该外推后跟边界”。

            # v65: keep the existing v59 chain, but fix cases where the early-cm
            # filter has already proved that raw early contacts contain false low
            # or unstable edge hits. These guards are intentionally narrow.
            elif drop_cm_count48 >= 2 and min_p0 < 100.0 and len(platform_contacts) >= 2 and not np.isnan(min_platform_p10):
                target_cm = min_platform_p10
                target_field = "p10"
                mode = f"v65_very_short_filtered_platform_min_p10_drop{drop_cm_count48}"

            elif drop_cm_count48 >= 2 and 150.0 <= min_p0 < 170.0 and cm_range >= 14.0 and p0_range >= 12.0 and med_p60 < 190.0 and not np.isnan(min_dropped_p50):
                target_cm = min_dropped_p50
                target_field = "p50"
                mode = f"v65_mid_high_multi_drop_first_p50_drop{drop_cm_count48}"

            elif drop_cm_count48 == 1 and 145.0 <= min_p0 < 150.0 and 5.0 <= p0_range <= 8.0 and cm_range <= 10.0 and min_area48 >= 3000:
                target_cm = min_p10
                target_field = "p10"
                mode = f"v65_single_drop_mid_use_min_p10_p0range{p0_range:.1f}"

            elif drop_cm_count48 == 0 and 135.0 <= min_p0 < 140.0 and 4.0 <= p0_range <= 6.0 and 8.0 <= cm_range <= 14.0 and width20 >= 10.0 and min_area48 >= 4000:
                target_cm = min_p10
                target_field = "p10"
                mode = f"v65_nodrop_mid_edge_use_min_p10_cmrange{cm_range:.1f}"

            # 远距离样例：p0 中会混入腿影/鞋边假低值，不能直接取最小 p0。
            elif n48 >= 3 and med_p60 >= 190.0 and 20.0 < p0_range <= 30.0:
                target_cm = _v48_min(v48_contacts, "p40")
                target_field = "p40"
                mode = f"v62_long_moderate_p0range_use_min_p40_p0range{p0_range:.1f}"

            elif n48 >= 3 and med_p60 >= 190.0 and p0_range > 20.0:
                target_cm = med_p60
                target_field = "p60"
                mode = f"v59_long_false_low_med_p60_p0range{p0_range:.1f}"

            # 落地后继续前移/调整步：cm 序列涨幅很大，取中低分位的中位数锁住第一次落地区域。
            elif n48 >= 3 and cm_range > 25.0 and p0_range > 15.0 and med_p60 >= 150.0:
                target_cm = med_p10
                target_field = "p10"
                mode = f"v59_late_growth_med_p10_cmrange{cm_range:.1f}"

            # 单帧有效接触：p0 往往是边缘噪声，p15 更接近鞋后跟内侧边界。
            elif n48 <= 1:
                target_cm = min_p15
                target_field = "p15"
                mode = "v59_single_contact_p15"

            # 极短距离：沿用 v48 的稳定规则。
            elif min_p0 < 100.0:
                if p0_range <= 4.5:
                    target_cm = min_p15
                    target_field = "p15"
                    mode = f"v59_very_short_tight_min_p15_p0range{p0_range:.1f}"
                else:
                    target_cm = min_p5
                    target_field = "p5"
                    mode = f"v59_very_short_wide_min_p5_p0range{p0_range:.1f}"

            # p0 明显是阴影/边缘假低值，且整体序列很稳定：改用 p5。
            elif 104.0 <= min_p0 <= 112.0 and p0_range > 8.0 and cm_range <= 4.0 and max_area48 >= 4500:
                target_cm = min_p5
                target_field = "p5"
                mode = f"v59_shadow_edge_use_min_p5_p0range{p0_range:.1f}"

            # 低距离稳定落地：低于 120cm 时保留后跟外推；超过 120cm 时，v49 容易外推过头，改用 p5。
            elif 107.0 <= min_p0 < 125.0 and p0_range <= 5.0 and (min_p20 - min_p0) >= 5.0:
                if min_p0 >= 120.0:
                    target_cm = min_p5
                    target_field = "p5"
                    mode = f"v59_low_high_use_min_p5_w{(min_p20-min_p0):.1f}"
                else:
                    edge_back = min(7.0, 0.55 * (min_p20 - min_p0))
                    target_cm = min_p0 - edge_back
                    target_field = "p0"
                    mode = f"v59_low_rear_edge_extrap_w{(min_p20-min_p0):.1f}"

            # 低距离但 p0 波动大、面积偏小：p0 常是阴影/鞋边早期假低，改取 p15。
            elif 110.0 <= min_p0 < 120.0 and p0_range > 8.0 and min_area48 < 3000:
                target_cm = min_p15
                target_field = "p15"
                mode = f"v59_noisy_low_use_min_p15_p0range{p0_range:.1f}"

            # 低距离中 p0 已偏前，但 p0~p20 宽度较大且组件稳定：按组件宽度小幅反推后跟。
            elif 112.0 <= min_p0 < 120.0 and 4.5 <= p0_range <= 7.0 and (min_p20 - min_p0) >= 7.0 and min_area48 >= 3500:
                edge_back = min(5.5, 0.55 * (min_p20 - min_p0))
                target_cm = min_p0 - edge_back
                target_field = "p0"
                mode = f"v59_moderate_low_rear_edge_extrap_w{(min_p20-min_p0):.1f}"

            # 中距离前几帧快速前移：用 p20 的低位最小值，而不是取后续更靠前的稳定点。
            elif 118.0 <= min_p0 < 126.0 and p0_range > 8.0 and cm_range > 5.0:
                target_cm = min_p20
                target_field = "p20"
                mode = f"v59_growing_mid_use_min_p20_p0range{p0_range:.1f}"

            # 1.25~1.32m 左右，p0 波动大但 p5 更稳定：采用 p5 中位数。
            elif 125.0 <= min_p0 < 130.0 and p0_range <= 5.0 and cm_range <= 8.0 and min_area48 >= 3000 and 5.0 <= width20 <= 8.5:
                edge_back = min(5.5, 0.85 * width20)
                target_cm = min_p0 - edge_back
                target_field = "p0"
                mode = f"v63_short_stable_rear_edge_extrap_w{width20:.1f}"

            # 1.25~1.32m 左右，p0 波动大但 p5 更稳定：采用 p5 中位数。
            elif 125.0 <= min_p0 < 132.0 and p0_range > 8.0 and cm_range <= 6.0 and min_area48 >= 5000:
                target_cm = float(np.nanmedian(_v48_arr(v48_contacts, "p5")))
                target_field = "p5"
                mode = f"v59_mid_noisy_use_med_p5_p0range{p0_range:.1f}"

            # 中高距离稳定组件：p0 连续稳定但仍在鞋底内侧，按 p20-p0 做有限后沿外推。
            elif 160.0 <= min_p0 < 166.0 and p0_range <= 2.0 and cm_range <= 2.5 and min_area48 >= 3200 and 5.0 <= width20 <= 6.5:
                edge_back = min(8.5, 1.65 * width20)
                target_cm = min_p0 - edge_back
                target_field = "p0"
                mode = f"v63_compact_high_rear_edge_extrap_w{width20:.1f}_p0range{p0_range:.1f}"

            elif 145.0 <= min_p0 < 165.0 and p0_range <= 4.0 and cm_range <= 4.5 and min_area48 >= 2500 and 5.0 <= width20 <= 9.5:
                edge_back = min(5.0, max(3.5, 0.75 * width20))
                target_cm = min_p0 - edge_back
                target_field = "p0"
                mode = f"v63_mid_high_stable_rear_edge_extrap_w{width20:.1f}_p0range{p0_range:.1f}"

            # 高距离紧凑稳定组件：p0 反而可能落到鞋内侧偏前，按 p20-p0 反推。
            elif min_p0 >= 150.0 and p0_range <= 3.2 and cm_range <= 3.0 and (max_area48 - min_area48) <= 900 and (min_p20 - min_p0) >= 5.0:
                edge_back = min(8.0, 0.80 * (min_p20 - min_p0))
                target_cm = min_p0 - edge_back
                target_field = "p0"
                mode = f"v59_high_compact_rear_edge_extrap_w{(min_p20-min_p0):.1f}"

            # 高距离 p0 有轻微波动：取 p0 中位数，避免取到个别偏后的/偏前的点。
            elif min_p0 >= 150.0 and 4.0 <= p0_range <= 8.5 and cm_range <= 8.5:
                if 150.0 <= min_p0 <= 166.0 and min_area48 >= 2500 and 5.0 <= width20 <= 9.5:
                    edge_back = min(3.5, max(2.0, 0.45 * width20))
                    target_cm = min_p0 - edge_back
                    target_field = "p0"
                    mode = f"v63_high_use_min_p0_rear_edge_extrap_w{width20:.1f}_p0range{p0_range:.1f}"
                elif 166.0 < min_p0 <= 190.0 and min_area48 >= 4000 and 7.0 <= width20 <= 10.0:
                    edge_back = min(4.5, 0.55 * width20)
                    target_cm = min_p0 - edge_back
                    target_field = "p0"
                    mode = f"v63_long_stable_rear_edge_extrap_w{width20:.1f}_p0range{p0_range:.1f}"
                else:
                    target_cm = float(np.nanmedian(_v48_arr(v48_contacts, "p0")))
                    target_field = "p0"
                    mode = f"v59_high_use_med_p0_p0range{p0_range:.1f}"

            # 1.30~1.45m 区间是 v49 误差最集中的区间：
            # v59 根据组件是否稳定、p0 是否异常、cm 是否快速增长，决定是否外推。
            elif 130.0 <= min_p0 < 145.0:
                # 落地接触区域跨度很大：说明 p0/p20 中有一部分来自不同脚或落地后运动，不能盲目外推。
                if 130.0 <= min_p0 <= 133.2 and p0_range <= 5.0 and cm_range <= 8.0 and min_area48 >= 3000 and 5.0 <= width20 <= 8.5:
                    edge_back = min(6.0, 0.85 * width20)
                    target_cm = min_p0 - edge_back
                    target_field = "p0"
                    mode = f"v63_mid_low_stable_rear_edge_extrap_w{width20:.1f}"
                elif 135.0 <= min_p0 < 145.0 and p0_range <= 5.0 and cm_range <= 8.0 and min_area48 >= 2500 and 5.0 <= width20 <= 9.5:
                    edge_back = min(5.5, 0.70 * width20)
                    target_cm = min_p0 - edge_back
                    target_field = "p0"
                    mode = f"v63_mid_stable_rear_edge_extrap_w{width20:.1f}_p0range{p0_range:.1f}"
                elif cm_range > 15.0:
                    if p0_range <= 4.0 and (min_p20 - min_p0) >= 10.0:
                        target_cm = med_p10
                        target_field = "p10"
                        mode = f"v59_mid_large_cm_use_med_p10_cmrange{cm_range:.1f}"
                    elif p0_range > 12.0 and (min_p20 - min_p0) >= 12.0:
                        target_cm = min_p15
                        target_field = "p15"
                        mode = f"v59_mid_large_cm_use_min_p15_p0range{p0_range:.1f}"
                    else:
                        target_cm = min_p0
                        target_field = "p0"
                        mode = f"v59_mid_large_cm_keep_min_p0_cmrange{cm_range:.1f}"
                # 130~135 且没有明显大跨度时，p0 通常已经接近有效后跟点，保守保留 p0。
                elif min_p0 < 135.0:
                    target_cm = min_p0
                    target_field = "p0"
                    mode = "v59_mid_low_keep_min_p0"
                # p0 很稳定、面积也稳定：允许小幅后跟外推。
                elif p0_range <= 4.0 and cm_range <= 4.0:
                    if (max_area48 - min_area48) <= 700 and (min_p20 - min_p0) >= 5.0:
                        edge_back = min(7.0, 0.55 * (min_p20 - min_p0))
                        target_cm = min_p0 - edge_back
                        target_field = "p0"
                        mode = f"v59_mid_stable_rear_edge_extrap_w{(min_p20-min_p0):.1f}"
                    elif (max_area48 - min_area48) > 1000 and (min_p20 - min_p0) >= 7.0:
                        target_cm = min_p10
                        target_field = "p10"
                        mode = f"v59_mid_unstable_use_min_p10_w{(min_p20-min_p0):.1f}"
                    else:
                        target_cm = min_p0
                        target_field = "p0"
                        mode = "v59_mid_stable_keep_min_p0"
                # v49 的 compact_mid 外推在新标定中容易少算，改为 p5。
                elif 140.0 <= min_p0 < 145.5 and p0_range <= 8.0 and cm_range <= 8.0 and 4300 <= min_area48 <= 7000 and (max_area48 - min_area48) <= 1100:
                    target_cm = min_p5
                    target_field = "p5"
                    mode = f"v59_compact_mid_use_min_p5_p0range{p0_range:.1f}"
                # 只有在面积稳定或 p0 波动明显、且不像新标定那种大跨度错误时，才保留外推。
                elif 133.0 <= min_p0 < 145.0 and (((max_area48 - min_area48) <= 1000 and p0_range >= 5.0) or (p0_range >= 8.5 and min_area48 >= 4000)):
                    edge_back = min(7.0, 0.55 * (min_p20 - min_p0))
                    target_cm = min_p0 - edge_back
                    target_field = "p0"
                    mode = f"v59_mid_guarded_rear_edge_extrap_w{(min_p20-min_p0):.1f}"
                else:
                    target_cm = min_p0
                    target_field = "p0"
                    mode = "v59_mid_keep_min_p0"
            best = _v48_best(v48_contacts, target_field, target_cm)
            score_cm = float(max(0.0, target_cm))
            selection_mode = mode
            adaptive_correction_cm = 0.0
            v48_choice = True
        except Exception:
            v48_choice = None

    if v48_choice is not None:
        pass

    elif bottom_contact is not None:
        score_cm = float(bottom_contact["score_cm"])
        best = bottom_contact["best"]
        selection_mode = (
            "bottom_contact_v39"
            f"_y{float(bottom_contact['max_y']):.1f}"
            f"_medy{float(bottom_contact['med_y']):.1f}"
            f"_min{float(bottom_contact['min_cm']):.1f}"
            f"_med{float(bottom_contact['med_cm']):.1f}"
        )
        adaptive_correction_cm = 0.0

    elif short_forward_plateau is not None:
        score_cm = float(short_forward_plateau["pair_med"])
        best = short_forward_plateau["best"]
        selection_mode = (
            f"landing_pressure_plateau_v36_minus{SHORT_FORWARD_PLATEAU_SAFE_MINUS_CM:g}"
            f"_base{short_forward_plateau['base_cm']:.1f}_gain{short_forward_plateau['gain']:.1f}"
        )
        adaptive_correction_cm = -float(SHORT_FORWARD_PLATEAU_SAFE_MINUS_CM)

    elif first_pair_stable:
        score_cm = float(np.nanmedian(raw_vals[:2]))
        best = raw_early[0]
        selection_mode = "first_stable_pair_v29_no_plus_v48_fallback"
        adaptive_correction_cm = 0.0

    elif len(raw_vals) >= 3 and raw_growth >= ADAPT_RAPID_GROWTH_CM and raw_max_step >= ADAPT_RAPID_STEP_CM:
        early_raw_keep = raw_early[:min(2, len(raw_early))]
        score_cm, best, selection_mode = _choose_from_contacts(
            early_raw_keep,
            35,
            "rapid_growth_keep_first_touch_v48_fallback"
        )
        adaptive_correction_cm = 0.0
    elif len(vals) == 0 or np.all(np.isnan(vals)):
        best = filtered_frame_contacts[0]
        score_cm = float(best["contact_cm"])
        selection_mode = "fallback_first_contact_v48"
        adaptive_correction_cm = 0.0
    elif len(vals) == 1:
        best = early[0]
        score_cm = float(vals[0])
        selection_mode = "single_contact_v48_fallback_no_plus"
        adaptive_correction_cm = 0.0
    else:
        spread = float(np.nanmax(vals) - np.nanmin(vals))
        growth = float(vals[-1] - vals[0])
        median_v = float(np.nanmedian(vals))

        if spread <= ADAPT_STABLE_SPREAD_CM:
            score_cm, best, selection_mode = _choose_from_contacts(
                early,
                10,
                "stable_contact_v48_low_percentile_fallback"
            )
            adaptive_correction_cm = 0.0
        elif growth > 8.0:
            score_cm, best, selection_mode = _choose_from_contacts(
                early,
                10,
                "growing_contact_v48_low_percentile_fallback"
            )
            adaptive_correction_cm = 0.0
        else:
            score_cm, best, selection_mode = _choose_from_contacts(
                early,
                15,
                "normal_contact_v48_low_percentile_fallback"
            )
            adaptive_correction_cm = 0.0
    early_values_text = ",".join(f"{float(c['contact_cm']):.1f}" for c in early)
    raw_early_values_text = ",".join(f"{float(c['contact_cm']):.1f}" for c in raw_early)

    summary = " | ".join([
        f"idx={c['idx']},f={c['frame']},{c['foot']},cm={c['contact_cm']:.1f},"
        f"p0={float(c.get('component_min_cm', float('nan'))):.1f},"
        f"p5={float(c.get('component_p05_cm', float('nan'))):.1f},"
        f"p10={float(c.get('component_p10_cm', float('nan'))):.1f},"
        f"p15={float(c.get('component_p15_cm', float('nan'))):.1f},"
        f"p20={float(c.get('component_p20_cm', float('nan'))):.1f},"
        f"p25={float(c.get('component_p25_cm', float('nan'))):.1f},"
        f"p30={float(c.get('component_p30_cm', float('nan'))):.1f},"
        f"p40={float(c.get('component_p40_cm', float('nan'))):.1f},"
        f"p50={float(c.get('component_p50_cm', float('nan'))):.1f},"
        f"p60={float(c.get('component_p60_cm', float('nan'))):.1f},"
        f"h={float(c.get('homography_contact_cm', float('nan'))):.1f},"
        f"diff={float(c.get('axis_homography_diff_cm', float('nan'))):.1f},"
        f"x={c['contact_x']:.1f},y={c['contact_y']:.1f},area={c['component_area']}"
        for c in frame_contacts[:10]
    ])
    if len(frame_contacts) > 10:
        summary += f" | ...共{len(frame_contacts)}帧"

    return {
        "ok": True,
        "score_cm": max(0.0, float(score_cm)),
        "best": best,
        "candidate_count": int(len(contact_candidates)),
        "frame_contact_count": int(len(frame_contacts)),
        "summary": summary,
        "bg_state": bg_state + "；" + area_filter_state + "；" + y_filter_state + "；" + cm_filter_state,
        "y_filter_state": y_filter_state,
        "cm_filter_state": cm_filter_state,
        "raw_candidate_count": int(raw_candidate_count),
        "area_threshold": int(area_threshold),
        "max_area": int(max_area),
        "window_start_idx": int(start),
        "window_end_idx": int(end),
        "window_frames": [int(metric_df.iloc[i].get("frame", i)) for i in idx_list],
        "early_values_text": early_values_text,
        "raw_early_values_text": raw_early_values_text,
        "selection_mode": selection_mode,
        "adaptive_correction_cm": float(adaptive_correction_cm),
        "final_percentile": float(CONTACT_FINAL_PERCENTILE),
        "debug_all_candidates": contact_candidates,
        "debug_frame_contacts": frame_contacts,
        "debug_filtered_frame_contacts": filtered_frame_contacts,
        "debug_raw_early": raw_early,
        "debug_early": early,
    }



def _build_frame_rows(all_candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    把左右脚候选按帧合并。
    每一帧仍按立定跳远规则取“离 0cm 最近的那只脚”，
    但后面不会直接取全窗口最小值，而是先做稳定段筛选。
    """
    by_idx = {}
    for c in all_candidates:
        idx = c["idx"]
        by_idx.setdefault(idx, []).append(c)

    frame_rows = []
    for idx in sorted(by_idx.keys()):
        items = by_idx[idx]
        # 同一帧内取 axis_cm 最小的脚，代表离起跳线最近的落点脚。
        valid = [c for c in items if not np.isnan(c.get("axis_cm", np.nan))]
        if not valid:
            continue
        best = min(valid, key=lambda d: float(d["axis_cm"]))

        frame_rows.append({
            "idx": int(idx),
            "frame": int(best["frame"]),
            "frame_cm": float(best["axis_cm"]),
            "foot": best["foot"],
            "candidate": best,
        })

    return frame_rows


def _drop_leadin_frames(frame_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    剔除落地早期明显偏低的帧。
    典型错误序列：
        192 -> 212 -> 224 -> 230 -> 236
    192/212 很可能不是稳定落地点，而是刚接近落地的脚踝误差。
    """
    rows = list(frame_rows)
    dropped = []

    reason_parts = []
    count = 0

    while len(rows) >= 4 and count < LEADIN_MAX_DROP_COUNT:
        first_cm = float(rows[0]["frame_cm"])
        rest_vals = np.array([float(r["frame_cm"]) for r in rows[1:]], dtype=np.float32)
        rest_med = float(np.nanmedian(rest_vals))

        # 第一帧明显低于后续中位数，剔除。
        if rest_med - first_cm >= LEADIN_DROP_DIFF_CM:
            dropped.append(rows.pop(0))
            reason_parts.append(f"drop_first {first_cm:.1f}<rest_med {rest_med:.1f}")
            count += 1
        else:
            break

    return rows, dropped, "; ".join(reason_parts)


def _select_stable_segment(frame_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    从时间序列中选择稳定测距段。
    """
    if not frame_rows:
        return [], [], "no_frame_rows"

    rows_after_drop, dropped, drop_reason = _drop_leadin_frames(frame_rows)

    if len(rows_after_drop) <= 2:
        return rows_after_drop, dropped, drop_reason or "too_short_after_drop"

    vals = np.array([float(r["frame_cm"]) for r in rows_after_drop], dtype=np.float32)
    ref = float(np.nanpercentile(vals, STABLE_REFERENCE_PERCENTILE))

    low = ref - STABLE_KEEP_BELOW_REF_CM
    high = ref + STABLE_KEEP_ABOVE_REF_CM

    stable = [r for r in rows_after_drop if low <= float(r["frame_cm"]) <= high]
    removed = [r for r in rows_after_drop if r not in stable]

    # 如果筛得太狠，就退回剔除 lead-in 后的序列。
    if len(stable) < 3 and len(rows_after_drop) >= 3:
        stable = rows_after_drop
        removed = []

    reason = (
        f"{drop_reason}; " if drop_reason else ""
    ) + f"ref_p{STABLE_REFERENCE_PERCENTILE}={ref:.1f}, keep=[{low:.1f},{high:.1f}]"

    return stable, dropped + removed, reason


def measure_jump_distance(metric_df: pd.DataFrame, landing_info: Dict[str, Any], mat_config_path: str, video_path: Optional[str] = None) -> Dict[str, Any]:
    result = {
        "距离测量状态": "未测量",
        "距离测量说明": "",
        "距离测量方法": "mat_config_foot_contact_image_v66_apriltag_contact_percentile",
        "本次成绩_cm": np.nan,
        "本次成绩_m": np.nan,
        "本次成绩_显示": "暂未测量",
        "距离测量帧": np.nan,
        "距离测量使用脚": "",
        "距离测量起点cm": 0.0,
        "距离测量终点cm": np.nan,
        "距离测量候选点数": 0,
        "距离测量垫内候选点数": 0,
        "距离测量窗口帧数": 0,
        "距离测量点x": np.nan,
        "距离测量点y": np.nan,
        "距离测量点到垫子边界px": np.nan,
        "距离测量点到中心轴px": np.nan,
        "距离测量透视横向值": np.nan,
        "距离测量候选摘要": "",
        "距离测量帧序列摘要": "",
        "距离测量稳定段摘要": "",
        "距离测量剔除帧摘要": "",
        "距离测量稳定段说明": "",
        "距离测量透视矩阵模式": "",
        "距离测量脚踝下移px": np.nan,
        "距离测量cm来源": "axis_fallback_no_fixed_correction_v19",
        "距离测量原始成绩_cm": np.nan,
        "距离测量脚部补偿_cm": MANUAL_DISTANCE_CORRECTION_CM,
        "距离测量短窗口补偿_cm": 0.0,
        "距离测量短窗口模式": "",
        "距离测量早期稳定段摘要": "",
        "距离测量早期稳定段模式": "",
        "距离测量自适应分位数": np.nan,
        "距离测量距离档位": "",
        "距离测量很短跳修正_cm": 0.0,
        "距离测量lead_in阈值_cm": LEADIN_DROP_DIFF_CM,
        "距离测量very_short阈值_cm": VERY_SHORT_DISTANCE_CM,
        "距离测量前后脚模式": "",
        "距离测量脚跟修正_cm": 0.0,
        "距离测量左右脚差_cm": 0.0,
        "距离测量初触地保护模式": "",
        "距离测量初触地补偿_cm": 0.0,
        "距离测量初触地上涨_cm": 0.0,
        "距离测量脚跟修正上限_cm": HEEL_APPLY_MAX_EARLY_MEDIAN_CM,
        "距离测量脚跟最大扣减_cm": HEEL_CORRECTION_MAX_CM,
        "距离测量图像接触点模式": "",
        "距离测量图像接触点状态": "",
        "距离测量图像接触点候选数": 0,
        "距离测量图像接触点原始候选数": 0,
        "距离测量图像接触点面积阈值": 0,
        "距离测量图像接触点最大面积": 0,
        "距离测量图像接触点y过滤": "",
        "距离测量图像接触点cm过滤": "",
        "距离测量图像接触点帧数": 0,
        "距离测量图像接触点摘要": "",
        "距离测量图像接触点说明": "",
        "距离测量轴投影影子值_cm": np.nan,
        "距离测量透视影子值_cm": np.nan,
        "距离测量轴减透视差值_cm": np.nan,
    }

    if metric_df is None or len(metric_df) == 0:
        result["距离测量说明"] = "没有有效运动数据"
        return result

    cfg = _load_json(mat_config_path)
    if cfg is None:
        result["距离测量说明"] = f"未找到垫子标定文件：{mat_config_path}"
        return result

    zero_line = cfg.get("zero_line", {})
    known_line = cfg.get("known_line", {})
    known_cm = _safe_float(known_line.get("distance_cm", np.nan))
    result["距离测量终点cm"] = float(known_cm) if not np.isnan(known_cm) else np.nan

    if not zero_line or not known_line or np.isnan(known_cm) or known_cm <= 0:
        result["距离测量说明"] = "mat_config.json 缺少 0cm 线或已知距离线，或 known_cm 无效"
        return result

    zero_center = _get_line_center(zero_line)
    known_center = _get_line_center(known_line)
    poly = _get_mat_polygon(cfg)

    H, H_mode = _build_homography_from_lines(cfg, known_cm)
    result["距离测量透视矩阵模式"] = H_mode

    required_cols = ["left_ankle_x", "left_ankle_y", "right_ankle_x", "right_ankle_y"]
    missing_cols = [c for c in required_cols if c not in metric_df.columns]
    if missing_cols:
        result["距离测量说明"] = "缺少脚踝坐标列：" + "、".join(missing_cols)
        return result

    candidate_indices = _get_candidate_indices(metric_df, landing_info or {})
    result["距离测量窗口帧数"] = int(len(candidate_indices))

    if not candidate_indices:
        result["距离测量说明"] = "没有可用的落地候选帧；可能落地触地索引/缓冲索引没有写入 landing_info"
        return result

    all_candidates = []
    inside_count = 0
    rejected = []

    for idx in candidate_indices:
        if idx < 0 or idx >= len(metric_df):
            continue

        row = metric_df.iloc[idx]
        frame_no = row.get("frame", idx)

        for foot_name, x_col, y_col in [
            ("左脚", "left_ankle_x", "left_ankle_y"),
            ("右脚", "right_ankle_x", "right_ankle_y"),
        ]:
            raw_x = _safe_float(row.get(x_col, np.nan))
            raw_y = _safe_float(row.get(y_col, np.nan))

            if np.isnan(raw_x) or np.isnan(raw_y):
                continue

            measure_x = float(raw_x)
            measure_y, shift_px = _estimate_measure_y(row, raw_y)

            point_xy = np.array([measure_x, measure_y], dtype=np.float32)

            axis_cm = _project_distance_cm_axis(point_xy, zero_center, known_center, known_cm)
            axis_dist = _perpendicular_distance_to_axis_px(point_xy, zero_center, known_center)
            poly_dist = _point_polygon_distance(measure_x, measure_y, poly)

            if H is not None:
                homography_cm, cross = _perspective_transform_point(H, measure_x, measure_y)
            else:
                homography_cm, cross = float("nan"), float("nan")

            axis_valid = (
                not np.isnan(axis_cm)
                and AXIS_MIN_ALLOW_CM <= axis_cm <= known_cm + AXIS_MAX_AFTER_END_CM
            )

            homo_valid = (
                not np.isnan(homography_cm)
                and HOMO_MIN_ALLOW_CM <= homography_cm <= known_cm + HOMO_MAX_AFTER_END_CM
                and (np.isnan(cross) or HOMO_CROSS_MIN_ALLOW <= cross <= HOMO_CROSS_MAX_ALLOW)
            )

            if not axis_valid:
                rejected.append({
                    "idx": int(idx),
                    "frame": int(frame_no) if not pd.isna(frame_no) else int(idx),
                    "foot": foot_name,
                    "axis_cm": float(axis_cm) if not np.isnan(axis_cm) else np.nan,
                    "homography_cm": float(homography_cm) if not np.isnan(homography_cm) else np.nan,
                    "cross": float(cross) if not np.isnan(cross) else np.nan,
                    "reason": "axis_out_of_range",
                })
                continue

            if poly_dist >= -45.0:
                inside_count += 1

            all_candidates.append({
                "idx": int(idx),
                "frame": int(frame_no) if not pd.isna(frame_no) else int(idx),
                "foot": foot_name,
                "x": float(measure_x),
                "y": float(measure_y),
                "raw_ankle_x": float(raw_x),
                "raw_ankle_y": float(raw_y),
                "axis_cm": float(axis_cm),
                "homography_cm": float(homography_cm) if not np.isnan(homography_cm) else np.nan,
                "homography_valid": bool(homo_valid),
                "cross": float(cross) if not np.isnan(cross) else np.nan,
                "poly_dist": float(poly_dist),
                "axis_dist": float(axis_dist) if not np.isnan(axis_dist) else np.nan,
                "shift_px": float(shift_px),
            })

    result["距离测量候选点数"] = int(len(all_candidates))
    result["距离测量垫内候选点数"] = int(inside_count)
    result["距离测量候选摘要"] = _summarize_candidates(all_candidates)

    if not all_candidates:
        result["距离测量说明"] = (
            f"落地附近没有找到有效脚踝候选点；窗口帧数={len(candidate_indices)}，"
            f"被过滤候选={len(rejected)}。"
        )
        try:
            print("=" * 60)
            print("[距离测量-v48] 未测量：没有有效 axis 候选点")
            print(f"[距离测量-v48] 窗口帧数：{len(candidate_indices)}，被过滤：{len(rejected)}")
            print("=" * 60)
        except Exception:
            pass
        return result

    # v19：优先使用图像鞋底/接触点测距。
    # 成功后直接返回，不再使用 ankle - 固定厘米补偿。
    contact_info = _measure_by_foot_contact_image(
        metric_df=metric_df,
        landing_info=landing_info or {},
        cfg=cfg,
        mat_config_path=mat_config_path,
        video_path=video_path,
        zero_center=zero_center,
        known_center=known_center,
        known_cm=known_cm,
        poly=poly,
        homography=H,
    )

    result["距离测量图像接触点状态"] = "成功" if contact_info.get("ok") else "失败"
    result["距离测量图像接触点说明"] = contact_info.get("bg_state", "") or contact_info.get("reason", "")

    if contact_info.get("ok"):
        raw_score_cm = float(contact_info["score_cm"])
        adaptive_correction_cm = float(contact_info.get("adaptive_correction_cm", MANUAL_DISTANCE_CORRECTION_CM))
        score_cm = raw_score_cm + adaptive_correction_cm
        score_m = score_cm / 100.0
        best_contact = contact_info["best"]
        shadow_homography_cm = _safe_float(best_contact.get("homography_contact_cm", np.nan))
        shadow_axis_cm = _safe_float(best_contact.get("axis_contact_cm", best_contact.get("contact_cm", np.nan)))
        shadow_diff_cm = (
            float(shadow_axis_cm - shadow_homography_cm)
            if np.isfinite(shadow_axis_cm) and np.isfinite(shadow_homography_cm)
            else np.nan
        )

        result.update({
            "距离测量状态": "成功",
            "距离测量方法": "mat_config_foot_contact_image_v66_apriltag_contact_percentile",
            "距离测量cm来源": "foot_contact_image",
            "距离测量图像接触点模式": "foot_contact_image_primary",
            "距离测量图像接触点候选数": int(contact_info.get("candidate_count", 0)),
            "距离测量图像接触点原始候选数": int(contact_info.get("raw_candidate_count", 0)),
            "距离测量图像接触点面积阈值": int(contact_info.get("area_threshold", 0)),
            "距离测量图像接触点最大面积": int(contact_info.get("max_area", 0)),
            "距离测量图像接触点y过滤": contact_info.get("y_filter_state", ""),
            "距离测量图像接触点cm过滤": contact_info.get("cm_filter_state", ""),
            "距离测量图像接触点帧数": int(contact_info.get("frame_contact_count", 0)),
            "距离测量图像接触点摘要": contact_info.get("summary", ""),
            "距离测量图像接触点窗口帧": ",".join(map(str, contact_info.get("window_frames", []))),
            "距离测量图像接触点早期稳定值_cm": contact_info.get("early_values_text", ""),
            "距离测量图像接触点原始早期值_cm": contact_info.get("raw_early_values_text", ""),
            "距离测量图像接触点选择模式": contact_info.get("selection_mode", ""),
            "距离测量图像接触点最终分位数": float(contact_info.get("final_percentile", CONTACT_FINAL_PERCENTILE)),
            "距离测量帧": int(best_contact.get("frame", -1)),
            "距离测量索引": int(best_contact.get("idx", -1)),
            "距离测量脚": best_contact.get("foot", ""),
            "距离测量x": float(best_contact.get("contact_x", np.nan)),
            "距离测量y": float(best_contact.get("contact_y", np.nan)),
            "距离测量原始cm": float(raw_score_cm),
            "距离测量轴投影影子值_cm": float(shadow_axis_cm) if np.isfinite(shadow_axis_cm) else np.nan,
            "距离测量透视影子值_cm": float(shadow_homography_cm) if np.isfinite(shadow_homography_cm) else np.nan,
            "距离测量轴减透视差值_cm": float(shadow_diff_cm) if np.isfinite(shadow_diff_cm) else np.nan,
            "距离测量手动补偿_cm": float(adaptive_correction_cm),
            "距离测量短窗口补偿_cm": 0.0,
            "距离测量很短跳修正_cm": 0.0,
            "距离测量脚跟修正_cm": 0.0,
            "距离测量初触地补偿_cm": 0.0,
            "本次成绩_cm": round(score_cm, 1),
            "本次成绩_m": round(score_m, 2),
            "本次成绩_显示": f"约 {score_m:.2f} 米",
            "距离测量说明": (
                "图像鞋底接触点识别版 v48 多案例稳定：先由 YOLOPose/阶段逻辑锁定第一次触地附近，"
                "再在落地帧脚部 ROI 内结合空垫子背景图寻找鞋底/脚部实际接触点，"
                "先过滤小面积噪点，再过滤早期y明显偏高或cm明显偏低的假接触帧，最后根据接触点稳定性自适应选择早期值、稳定值或短距离补偿，避免后续前移/二次蹦跳污染；不再使用 ankle 固定厘米扣减。"
            ),
        })

        _write_distance_debug_outputs(
            video_path=video_path,
            mat_config_path=mat_config_path,
            cfg=cfg,
            zero_line=zero_line,
            known_line=known_line,
            poly=poly,
            contact_info=contact_info,
            result=result,
        )

        try:
            print("=" * 60)
            print("[距离测量-v48] 图像鞋底接触点测距")
            print(f"[距离测量-v48] H模式：{H_mode}，known_cm={known_cm:.1f}")
            print(f"[距离测量-v48] 图像状态：{result['距离测量图像接触点说明']}")
            print(f"[距离测量-v48] 接触点候选：{result['距离测量图像接触点候选数']}，原始候选：{result['距离测量图像接触点原始候选数']}，有效帧：{result['距离测量图像接触点帧数']}")
            print(f"[距离测量-v48] 面积过滤：threshold={result['距离测量图像接触点面积阈值']}，max_area={result['距离测量图像接触点最大面积']}")
            print(f"[距离测量-v48] y过滤：{result['距离测量图像接触点y过滤']}")
            print(f"[距离测量-v48] cm过滤：{result['距离测量图像接触点cm过滤']}")
            print(f"[距离测量-v48] 接触点摘要：{result['距离测量图像接触点摘要']}")
            print(f"[距离测量-v48] 原始早期值：{result.get('距离测量图像接触点原始早期值_cm', '')}")
            print(f"[距离测量-v48] 早期稳定值：{result.get('距离测量图像接触点早期稳定值_cm', '')}，选择模式：{result.get('距离测量图像接触点选择模式', '')}")
            print(
                f"[距离测量-v48] 最终：frame={result['距离测量帧']}，foot={result['距离测量脚']}，"
                f"contact_cm={score_cm:.1f}，m={score_m:.2f}，来源=foot_contact_image"
            )
            print("=" * 60)
        except Exception:
            pass

        return result

    if str(cfg.get("apriltag_layout", "")) == "line_side_bounds_v1":
        result.update({
            "距离测量状态": "未测量",
            "距离测量方法": "mat_config_foot_contact_image_v66_apriltag_contact_percentile",
            "距离测量cm来源": "foot_contact_image_required_failed",
            "距离测量说明": (
                "AprilTag 标定模式下未识别到可靠的图像鞋底接触点，已停止输出成绩；"
                "请检查落地帧脚部是否清晰、是否遮挡严重，或重新录制。"
            ),
            "本次成绩_cm": np.nan,
            "本次成绩_m": np.nan,
            "本次成绩_显示": "暂未测量",
        })
        try:
            print("=" * 60)
            print("[距离测量-v66] AprilTag 模式要求图像鞋底接触点成功，当前失败，停止 fallback 成绩输出")
            print(f"[距离测量-v66] 失败原因：{result['距离测量图像接触点说明']}")
            print("=" * 60)
        except Exception:
            pass
        return result

    frame_rows = _build_frame_rows(all_candidates)
    result["距离测量帧序列摘要"] = _summarize_frame_series(frame_rows)

    stable_rows, removed_rows, stable_reason = _select_stable_segment(frame_rows)
    result["距离测量稳定段说明"] = stable_reason
    result["距离测量稳定段摘要"] = _summarize_frame_series(stable_rows)
    result["距离测量剔除帧摘要"] = _summarize_frame_series(removed_rows)

    if not stable_rows:
        result["距离测量说明"] = "有脚踝候选点，但无法形成稳定测距段"
        return result

    stable_vals = np.array([float(r["frame_cm"]) for r in stable_rows], dtype=np.float32)

    short_window_extra_cm = 0.0
    short_window_mode = ""
    early_stable_mode = ""

    # v9：早期稳定段。
    # 目的：避免落地后身体继续前冲/手接近垫子时，后几帧把距离越推越大。
    # 做法：剔除明显不稳定 lead-in 后，只取最早的 3~4 帧稳定段。
    early_rows = list(stable_rows)
    if len(stable_rows) > EARLY_STABLE_FRAME_COUNT:
        early_rows = stable_rows[:EARLY_STABLE_FRAME_COUNT]
        early_stable_mode = f"first_{EARLY_STABLE_FRAME_COUNT}_stable_rows"
    else:
        early_stable_mode = f"all_{len(stable_rows)}_stable_rows"

    early_vals = np.array([float(r["frame_cm"]) for r in early_rows], dtype=np.float32)

    # v11：三档自适应。
    # <135cm：很短跳，取早期稳定段最小值并小幅扣减；
    # 150~210cm：中短距离，取低分位，避免前冲偏大；
    # >=210cm：远距离，取高分位，避免早期脚点偏保守。
    early_median_cm = float(np.nanmedian(early_vals)) if len(early_vals) > 0 else float("nan")
    very_short_extra_cm = 0.0

    if not np.isnan(early_median_cm) and early_median_cm < VERY_SHORT_DISTANCE_CM:
        distance_level = "very_short"
        adaptive_percentile = 0.0
    elif not np.isnan(early_median_cm) and early_median_cm >= EARLY_STABLE_LONG_DISTANCE_CM:
        distance_level = "long"
        adaptive_percentile = float(EARLY_STABLE_PERCENTILE_LONG)
    else:
        distance_level = "middle_short"
        adaptive_percentile = float(EARLY_STABLE_PERCENTILE_SHORT)

    # 短窗口上升兜底：如果真的只有 1~2 帧可用，且距离快速上升，取较大值并加小补偿。
    if len(early_rows) <= 2 and len(early_vals) >= 2:
        min_v = float(np.nanmin(early_vals))
        max_v = float(np.nanmax(early_vals))
        if max_v - min_v >= SHORT_WINDOW_RISING_DIFF_CM:
            raw_cm = max_v
            short_window_extra_cm = float(SHORT_WINDOW_EXTRA_CORRECTION_CM)
            short_window_mode = "short_window_rising_use_max_plus_extra"
        else:
            if distance_level == "very_short" and VERY_SHORT_USE_MIN:
                raw_cm = min_v
                very_short_extra_cm = float(VERY_SHORT_CORRECTION_CM)
                short_window_mode = "very_short_min"
            else:
                raw_cm = float(np.nanpercentile(early_vals, adaptive_percentile))
                short_window_mode = "short_window_normal_adaptive_percentile"
    elif len(early_rows) == 1:
        raw_cm = float(early_vals[0])
        if distance_level == "very_short":
            very_short_extra_cm = float(VERY_SHORT_CORRECTION_CM)
        short_window_mode = "single_frame"
    else:
        if distance_level == "very_short" and VERY_SHORT_USE_MIN:
            raw_cm = float(np.nanmin(early_vals))
            very_short_extra_cm = float(VERY_SHORT_CORRECTION_CM)
            short_window_mode = "very_short_min"
        else:
            raw_cm = float(np.nanpercentile(early_vals, adaptive_percentile))
            short_window_mode = "early_stable_adaptive_percentile"

    # v14：先保护“双脚同步初触地帧”。
    sync_touch_mode = ""
    sync_touch_correction_cm = 0.0
    sync_touch_rise_cm = 0.0
    sync_candidate = None

    if distance_level != "very_short":
        # v15 修复：必须用未剔除 lead-in 前的 frame_rows 检查初触地。
        # v14 用 stable_rows 时，真正的第一触地帧已经被 drop_first 删除，导致保护不会触发。
        sync_candidate = _find_sync_touchdown_guard_candidate(all_candidates, frame_rows)

    # v13：前后脚落地脚跟修正。
    staggered_mode = ""
    heel_correction_cm = 0.0
    staggered_gap_cm = 0.0
    heel_candidate = None

    if sync_candidate is not None:
        raw_cm = float(sync_candidate["raw_cm"])
        sync_touch_mode = "sync_two_feet_initial_touchdown_guard"
        sync_touch_correction_cm = float(sync_candidate["sync_touch_correction_cm"])
        sync_touch_rise_cm = float(sync_candidate["rise_cm"])
        staggered_gap_cm = float(sync_candidate["foot_gap_cm"])
        best = sync_candidate["candidate"]
        short_window_mode = (short_window_mode + "+sync_touch") if short_window_mode else "sync_touch"
    else:
        if distance_level != "very_short":
            # v16 修复：前后脚落地的第一次后脚触地帧，可能已经被 lead-in 删除。
            # v18 防误伤：若早期稳定段中位数已经接近 2m，则不启用脚跟回退。
            try:
                heel_gate_median = float(np.nanmedian([float(r["frame_cm"]) for r in early_rows]))
            except Exception:
                heel_gate_median = float("nan")

            if np.isnan(heel_gate_median) or heel_gate_median < HEEL_APPLY_MAX_EARLY_MEDIAN_CM:
                heel_candidate = _find_staggered_heel_candidate(all_candidates, frame_rows, raw_cm)
            else:
                heel_candidate = None

        if heel_candidate is not None:
            raw_cm = float(heel_candidate["heel_cm"])
            heel_correction_cm = -float(heel_candidate["heel_correction_cm"])
            staggered_gap_cm = float(heel_candidate["foot_gap_cm"])
            staggered_mode = "staggered_landing_rear_heel_estimation"
            best = heel_candidate["candidate"]
            short_window_mode = (short_window_mode + "+heel") if short_window_mode else "heel"
        else:
            # 选择最接近最终 raw_cm 的候选，作为显示点。
            best_row = min(early_rows, key=lambda r: abs(float(r["frame_cm"]) - raw_cm))
            best = best_row["candidate"]

    corrected_cm = raw_cm + float(MANUAL_DISTANCE_CORRECTION_CM) + float(short_window_extra_cm) + float(very_short_extra_cm)
    score_cm = max(0.0, min(corrected_cm, float(known_cm)))
    score_m = score_cm / 100.0

    result.update({
        "距离测量状态": "成功",
        "距离测量说明": (
            "稳定段测距版：不再取落地窗口内最小脚点；"
            "先剔除落地早期不稳定帧，再取最早的稳定落地段作为成绩；很短距离取最小稳定值并小幅扣减，中短距离用低分位避免前冲偏大，远距离用高分位避免偏小；如果落地窗口过短且距离快速上升，则启用短窗口兜底。"
            "图像接触点识别失败，已退回 axis/old 参考测距；该参考值不再使用固定厘米扣减，homography 仅作为调试字段。"
        ),
        "本次成绩_cm": float(score_cm),
        "本次成绩_m": float(score_m),
        "本次成绩_显示": f"约 {score_m:.2f} 米",
        "距离测量帧": int(best["frame"]),
        "距离测量使用脚": best["foot"],
        "距离测量起点cm": 0.0,
        "距离测量终点cm": float(known_cm),
        "距离测量点x": float(best["x"]),
        "距离测量点y": float(best["y"]),
        "距离测量点到垫子边界px": float(best["poly_dist"]),
        "距离测量点到中心轴px": float(best["axis_dist"]),
        "距离测量透视横向值": float(best["cross"]) if not np.isnan(best["cross"]) else np.nan,
        "距离测量脚踝下移px": float(best.get("shift_px", np.nan)),
        "距离测量cm来源": "axis_fallback_no_fixed_correction_v19",
        "距离测量原始成绩_cm": float(max(0.0, min(raw_cm, float(known_cm)))),
        "距离测量脚部补偿_cm": float(MANUAL_DISTANCE_CORRECTION_CM),
        "距离测量短窗口补偿_cm": float(short_window_extra_cm),
        "距离测量短窗口模式": short_window_mode,
        "距离测量早期稳定段摘要": _summarize_frame_series(early_rows),
        "距离测量早期稳定段模式": early_stable_mode,
        "距离测量自适应分位数": float(adaptive_percentile),
        "距离测量距离档位": distance_level,
        "距离测量很短跳修正_cm": float(very_short_extra_cm),
        "距离测量lead_in阈值_cm": float(LEADIN_DROP_DIFF_CM),
        "距离测量very_short阈值_cm": float(VERY_SHORT_DISTANCE_CM),
        "距离测量前后脚模式": staggered_mode,
        "距离测量脚跟修正_cm": float(heel_correction_cm),
        "距离测量左右脚差_cm": float(staggered_gap_cm),
        "距离测量初触地保护模式": sync_touch_mode,
        "距离测量初触地补偿_cm": float(sync_touch_correction_cm),
        "距离测量初触地上涨_cm": float(sync_touch_rise_cm),
        "距离测量脚跟修正上限_cm": float(HEEL_APPLY_MAX_EARLY_MEDIAN_CM),
        "距离测量脚跟最大扣减_cm": float(HEEL_CORRECTION_MAX_CM),
    })

    try:
        print("=" * 60)
        print("[距离测量-v48] 稳定段测距")
        print(f"[距离测量-v48] H模式：{H_mode}，known_cm={known_cm:.1f}")
        print(f"[距离测量-v48] 窗口帧数：{len(candidate_indices)}")
        print(f"[距离测量-v48] 候选点数：{len(all_candidates)}，垫内/近垫候选：{inside_count}，被过滤：{len(rejected)}")
        print(f"[距离测量-v48] 候选摘要：{result['距离测量候选摘要']}")
        print(f"[距离测量-v48] 帧序列：{result['距离测量帧序列摘要']}")
        print(f"[距离测量-v48] 稳定段：{result['距离测量稳定段摘要']}")
        print(f"[距离测量-v48] 早期稳定段：{_summarize_frame_series(early_rows)}")
        print(f"[距离测量-v48] 剔除帧：{result['距离测量剔除帧摘要']}")
        print(f"[距离测量-v48] 稳定段说明：{stable_reason}")
        print(
            f"[距离测量-v48] 最终：frame={best['frame']}，foot={best['foot']}，"
            f"原始cm={raw_cm:.1f}，手动补偿={MANUAL_DISTANCE_CORRECTION_CM:.1f}，"
            f"短窗口补偿={short_window_extra_cm:.1f}，很短跳修正={very_short_extra_cm:.1f}，"
            f"脚跟修正={heel_correction_cm:.1f}，初触地补偿={sync_touch_correction_cm:.1f}，"
            f"初触地上涨={sync_touch_rise_cm:.1f}，左右脚差={staggered_gap_cm:.1f}，"
            f"最终cm={score_cm:.1f}，m={score_m:.2f}，来源=axis_fallback_no_fixed_correction_v19，"
            f"距离档位={distance_level}，初触地保护={sync_touch_mode}，前后脚模式={staggered_mode}，lead_in阈值={LEADIN_DROP_DIFF_CM:.1f}，very_short阈值={VERY_SHORT_DISTANCE_CM:.1f}，早期稳定段模式={early_stable_mode}，"
            f"自适应分位数={adaptive_percentile:.0f}，短窗口模式={short_window_mode}"
        )
        print("=" * 60)
    except Exception:
        pass

    return result
