from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd
import os
import glob
import shutil
import json
import re
import sys
import time
import hashlib
from datetime import datetime
from pathlib import Path

try:
    from distance_meter import measure_jump_distance
except Exception:
    measure_jump_distance = None


ANALYZER_VERSION = "main_jump_window_first_jump_lock_v62_camera_pose_debug"

# =========================
# 配置区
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

MODEL_PATH = str(PROJECT_ROOT / "models" / "yolo26x-pose.pt")

INPUT_DIR = str(PROJECT_ROOT / "input_videos")
OUTPUT_DIR = str(PROJECT_ROOT / "output")

OUTPUT_CSV = os.path.join(OUTPUT_DIR, "普通动作阶段均值.csv")
OUTPUT_KEYFRAME_CSV = os.path.join(OUTPUT_DIR, "普通动作关键帧索引.csv")
KEYFRAME_IMAGE_DIR = os.path.join(OUTPUT_DIR, "普通动作关键帧图片")

# 用户版输出目录：给最终使用者看的报告放这里
USER_REPORT_DIR = os.path.join(OUTPUT_DIR, "用户版报告")

# 用户版关键帧图片是否绘制 YOLO 骨架。
# False = 保存原始画面，不画绿色点/蓝色骨架，更适合给使用者观看。
# True  = 保留骨架，方便开发者调试。
KEYFRAME_DRAW_SKELETON = False

# 用户版只保留：
# 1. 每次测试一个独立结果文件夹；
# 2. 原始视频、无骨架关键帧图片、成绩与关键数据 CSV；
# 3. 每个视频单独的用户版 TXT 报告。
# 不再保留开发者汇总 CSV、逐帧角度 CSV、对比调试目录。
USER_ONLY_OUTPUT = True

# =========================
# 立定跳远垫子标定配置
# =========================
# 由 calibrate_mat.py 生成。
# 如果文件存在，落地候选帧会额外要求脚部进入垫子有效区域，
# 避免“还没落到黑色垫子上就提前判定落地”。
MAT_CONFIG_PATH = os.path.join(os.path.dirname(OUTPUT_DIR), "config", "mat_config.json")
ACTIVE_RECORDING_JOB = None
USE_MAT_REGION_FOR_LANDING = True

# 垫子区域允许的边缘误差，单位像素。
# 适当给一点容差，避免 YOLO 脚踝点略微偏离垫子边缘导致漏判。
MAT_LANDING_MARGIN_PX = 60

# =========================
# 起跳线零点校验
# =========================
# 检查“预摆帧”和“起跳帧”的脚部位置是否在 0cm 起跳线附近。
# 正常：≤12cm；轻微偏离：12~20cm；严重偏离：>20cm，报告中提示建议重新测试。
ZERO_LINE_CHECK_ENABLE = True
ZERO_LINE_OK_TOLERANCE_CM = 12.0
ZERO_LINE_WARN_TOLERANCE_CM = 20.0
ZERO_LINE_CHECK_WINDOW_FRAMES = 2

# =========================
# v53/v54/v55 违规检查
# =========================
# v53：
# 1. 起跳时脚部已经越过 0cm 起跳线：违规，不显示成绩。
# 2. 最终落地点/测距点超出标定垫子范围：违规，不显示成绩。
#
# v54 新增：
# 3. 起跳前明显助跑/跨步：违规，不显示成绩。
# 4. 单脚起跳：违规，不显示成绩。
# 5. 起跳前双脚不在垫子/起跳区域附近：违规，不显示成绩。
# 6. 摄像头或垫子疑似移动，导致标定失效：违规，不显示成绩。
#
# v55 调整：
# 去掉第 5 项“起跳前双脚不在垫子/起跳区域附近”违规检查，避免正常起跳被误判。
#
# v56 调整：
# 增加同一原始视频防重复处理锁，避免两个常驻分析进程或重复监听导致一次测试生成两个 output 文件夹。
#
# v57 调整：
# 关闭“起跳线外/起跳越线 -> 不显示成绩”的强制违规项。
# 该项受脚踝点抖动、鞋底边缘、0cm线透视误差影响较大，现阶段只保留其他更稳定的违规检查。
#
# 注意：保留少量容差，避免 YOLO 脚点抖动、鞋底边缘模糊导致误判。
VIOLATION_GUARD_ENABLE = True
TAKEOFF_LINE_CROSS_CHECK_ENABLE = False
TAKEOFF_LINE_CROSS_TOLERANCE_CM = 5.0
LANDING_OUT_MAT_MARGIN_PX = 15.0
LANDING_FEET_CHECK_WINDOW_FRAMES = 3
LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO = 0.50
LANDING_FOOT_PROXY_LENGTH_PERSON_RATIO = 0.14
LANDING_FOOT_PROXY_WIDTH_PERSON_RATIO = 0.045
LANDING_FOOT_PROXY_MIN_LENGTH_PX = 22.0
LANDING_FOOT_PROXY_MAX_LENGTH_PX = 62.0
LANDING_FOOT_PROXY_MIN_WIDTH_PX = 8.0
LANDING_FOOT_PROXY_MAX_WIDTH_PX = 24.0

# v54：起跳前助跑/跨步检查。
RUNUP_STRIDE_CHECK_ENABLE = True
RUNUP_CHECK_WINDOW_SECONDS = 0.90
RUNUP_END_BEFORE_TAKEOFF_SECONDS = 0.08
RUNUP_FOOT_FORWARD_THRESHOLD_CM = 25.0
RUNUP_BODY_FORWARD_THRESHOLD_CM = 38.0
RUNUP_MIN_VALID_SAMPLES = 6

# v54：单脚起跳检查。
SINGLE_FOOT_TAKEOFF_CHECK_ENABLE = True
SINGLE_FOOT_MAX_ASYNC_SECONDS = 0.12
SINGLE_FOOT_MIN_LIFT_PX = 10.0
SINGLE_FOOT_LIFT_RUN_FRAMES = 2

# v55：起跳区域检查已关闭。
TAKEOFF_START_REGION_CHECK_ENABLE = False
TAKEOFF_START_REGION_MAX_ABS_CM = 28.0
TAKEOFF_START_REGION_MAT_MARGIN_PX = 80.0

# v54：摄像头/垫子移动导致标定失效检查。
# 这个检查通过 mat_config.json 里的 source_image 与当前视频开头帧做边缘相似度比较，
# 只在强烈不一致时判为“疑似标定失效”，避免光线变化造成误判。
CALIBRATION_STABILITY_CHECK_ENABLE = True
CALIBRATION_EDGE_CORR_MIN = 0.035
CALIBRATION_EDGE_DIFF_MAX = 70.0
CALIBRATION_STABILITY_SAMPLE_FRAMES = 3

# 每个视频逐帧角度 CSV，用来检查角度曲线是否平滑、关键点是否稳定
FRAME_ANGLE_CSV_DIR = os.path.join(OUTPUT_DIR, "普通动作逐帧角度CSV")

# 关键帧中文角度/可靠性标注单独保存为 CSV，不再画在关键帧图片上
KEYFRAME_ANNOTATION_DIR = os.path.join(OUTPUT_DIR, "普通动作关键帧标注CSV")

IS_STANDARD = False
AGG_METHOD = "median"  # 标准动作多个视频聚合方式：median 更稳，mean 更直观

CONF_THRES = 0.5

# =========================
# 主运动员跟踪参数
# =========================
# 之前多人时直接选“平均置信度最高的人”，现实场景里容易选到背景小人。
# 这里改成：第一帧优先选画面中面积最大的前景人；后续帧根据上一帧位置持续跟踪同一个人。
TARGET_MIN_VALID_KPTS = 5
TARGET_SMALL_AREA_RATIO = 0.002        # 过小的人体框会被降权，不是硬过滤
TARGET_INIT_AREA_WEIGHT = 5.0
TARGET_TRACK_DIST_WEIGHT = 6.0
TARGET_AREA_WEIGHT = 2.0
TARGET_VALID_WEIGHT = 1.0
TARGET_LOWER_BODY_WEIGHT = 1.0
TARGET_MAX_DIST_RATIO = 0.38           # 相邻有效帧中心点允许移动的最大比例，按画面对角线归一化
TARGET_MAX_MISSED_FRAMES = 12
TARGET_EDGE_MARGIN_RATIO = 0.015       # 判断人物是否靠近画面边界

# =========================
# 背景行人抗干扰跟踪参数
# =========================
# 目的：背后有人经过时，不让背景人因为置信度高、面积大或短暂靠近而抢走主运动员。
# 核心策略：一旦锁定主运动员，后续优先按“预测中心 + bbox 重叠 + 关键点相似度 + 面积连续性”跟踪。
TARGET_HARD_LOCK_MISSED_FRAMES = 36      # 锁定后允许目标短暂被遮挡/漏检的最大帧数，30fps 下约 1.2 秒
TARGET_LOCK_MAX_DIST_RATIO = 0.26        # 锁定状态下候选人与预测中心的最大合理距离，按画面对角线归一化
TARGET_LOCK_MIN_SCORE = 2.4              # 锁定状态下候选人的最低接受分，低于此值宁愿认为目标暂时被遮挡
TARGET_MIN_BBOX_IOU = 0.02               # 与上一帧 bbox 有少量重叠即可加分，背景人通常重叠很低
TARGET_MAX_KPT_DIST_RATIO = 0.20         # 同名关键点平均移动距离的合理上限，按画面对角线归一化
TARGET_SIZE_CHANGE_MAX_LOG = 1.25        # 人体框面积突变过大时降权，避免切到背景人或近处路人
TARGET_BACKGROUND_SWITCH_PENALTY = 4.0   # 疑似切换到背景人的强惩罚
TARGET_EDGE_ENTRY_PENALTY = 1.2          # 锁定后从画面边缘突然进入的人降权
TARGET_PREDICT_VELOCITY_DECAY = 0.80     # 目标短暂丢失时，用衰减速度预测位置


# 按你要求的图片/阶段顺序
STAGES = ["预摆", "下蹲", "起跳", "腾空", "落地"]

# OpenCV 的 cv2.putText 不支持中文，所以图片上显示英文，文件名和 CSV 仍然保留中文
STAGE_TEXT = {
    "预摆": "PreSwing",
    "下蹲": "Crouch",
    "起跳": "Takeoff",
    "腾空": "Flight",
    "落地": "LandingBuffer",
}

OUTPUT_METRICS = [
    # 下肢核心指标
    "右膝角度", "左膝角度", "可见侧膝角度",
    "右髋角度", "左髋角度", "可见侧髋角度",
    "右踝角度", "左踝角度",

    # 上肢辅助指标：肩角是真肩角，肘角是原来误写成“肩角”的摆臂弯曲角
    "右肩角度", "左肩角度",
    "右肘角度", "左肘角度",

    # 躯干指标：身体前倾现在表示躯干线相对竖直方向的夹角，越大表示身体越前倾/后倾
    "肩中心躯干前倾", "可见侧躯干前倾", "身体前倾",

    # 离地指标
    "右脚离地", "左脚离地", "双脚最低离地"
]

# 地面估计参数
GROUND_PERCENTILE = 95
GROUND_ZERO_MIN_PX = 8
GROUND_ZERO_RATIO = 0.025

# =========================
# 新落地判定参数
# =========================
# 核心变化：
# 1. 不再找“髋部稳定帧”。
# 2. 先找完整腾空段，再找腾空结束后的触地帧。
# 3. 五阶段中的“落地”取触地后短窗口内的“落地缓冲最深帧”。
# 4. 如果落地后手腕接近地面，标记疑似失衡，并尽量不选择手撑地之后的帧。

# 判定真正腾空：双脚最低离地高度必须超过 max(zero_threshold, 最大离地高度 * 这个比例)
AIR_THRESHOLD_MAXH_RATIO = 0.25

# 判定重新接地：脚离地高度低于 max(zero_threshold, 最大离地高度 * 这个比例)
CONTACT_THRESHOLD_MAXH_RATIO = 0.12

# 至少连续腾空多少秒，才认为有有效腾空段
MIN_AIR_DURATION = 0.06

# =========================
# 腾空关键帧修正参数
# =========================
# 原逻辑主要选“双脚最低离地最大”的帧，容易被脚踝点抖动、收腿动作影响。
# 新逻辑：先找完整腾空段，再在腾空段里综合判断：
# 身体最高 + 脚离地较高 + 不太靠近腾空段边缘。
FLIGHT_FOOT_CANDIDATE_RATIO = 0.65
FLIGHT_HIP_WEIGHT = 0.55
FLIGHT_FOOT_WEIGHT = 0.35
FLIGHT_MIDDLE_WEIGHT = 0.10

# 至少连续接地多少秒，才认为触地成立
MIN_CONTACT_DURATION = 0.04

# =========================
# 自适应腾空/落地判定参数
# =========================
# 不使用“起跳后固定等待 0.30 秒”这种硬限制。
# 先判断本次动作是否真的有明显腾空：
# - 如果有明显腾空：落地从腾空最高点之后、腾空段结束之后再开始找；
# - 如果没有明显腾空：进入低腾空/弱起跳模式，不强制等待较长时间。
CLEAR_AIR_MIN_HEIGHT_PERSON_RATIO = 0.030
CLEAR_AIR_MIN_ZERO_MULTIPLIER = 2.00

# 正常腾空时，落地不允许紧贴腾空最高帧之后立刻出现。
# 这里只要求离腾空最高点至少隔 1~2 帧，不是固定 0.30 秒。
CLEAR_AIR_AFTER_PEAK_GAP_SECONDS = 0.06

# 正常腾空时，接地确认略严格一点，避免空中经过垫子上方的一两帧被当作落地。
CLEAR_AIR_CONTACT_CONFIRM_SECONDS = 0.08

# 从触地帧之后多长时间范围内找“落地缓冲最深帧”
# 如果你发现落地帧太早，增大 LANDING_BUFFER_START，例如 0.05 或 0.08
# 如果你发现落地帧截到了手撑地/坐下，减小 LANDING_BUFFER_END，例如 0.15
LANDING_BUFFER_START = 0.00
LANDING_BUFFER_END = 0.2

# 如果手腕距离地面小于这个比例的人体高度，就认为疑似手撑地/落地失衡
HAND_SUPPORT_GROUND_RATIO = 0.10

# =========================
# 动作结束截断参数
# =========================
# 现实使用中，测试者跳完后通常会自然走出画面。
# 这部分属于“离场动作”，不应该继续参与立定跳远分析。
#
# 第一次触地后 ACTION_END_AFTER_TOUCHDOWN_SECONDS 秒之后：
# - 不再参与阶段均值计算；
# - 不再因为人物走出画面影响落地阶段；
# - 逐帧 CSV 中会标记为“动作结束后”。
#
# 第一次触地后 LANDING_STABILITY_WATCH_END_SECONDS 秒内：
# - 仍可观察是否刚落地就跳步/前冲；
# - 超过该时间的自然离场不再算问题。
ACTION_END_AFTER_TOUCHDOWN_SECONDS = 0.55

# v27：距离测量专用扩展帧。
# 动作报告可以在落地后截断，但距离测量需要看到第一次触地后的少量后续帧，
# 否则 distance_meter 可能只拿到 1~2 帧，导致成绩明显少算。
DISTANCE_EXTRA_AFTER_LANDING_SECONDS = 0.35

# v36：晚落地恢复。
# 如果系统选到的落地帧距离腾空最高帧太远，并且测距结果异常接近/超过垫子末端，
# 通常说明第一次落地后又蹦跳/调整步，被后续动作污染。
# 这时在腾空最高帧之后、当前落地帧之前重新扫描早期接触点。
LATE_LANDING_RECOVERY_ENABLE = True
LATE_LANDING_GAP_SECONDS = 0.62
LATE_LANDING_SCORE_HIGH_M = 2.45
LATE_LANDING_SCORE_VERY_HIGH_M = 2.60
LATE_LANDING_MIN_IMPROVE_M = 0.25
LATE_LANDING_SEARCH_AFTER_FLIGHT_SECONDS = 0.06
LATE_LANDING_SEARCH_END_BEFORE_TOUCHDOWN_SECONDS = 0.08
LATE_LANDING_SEARCH_MAX_SECONDS = 0.95
LATE_LANDING_SEARCH_STEP_FRAMES = 2
LANDING_STABILITY_WATCH_START_SECONDS = 0.18
LANDING_STABILITY_WATCH_END_SECONDS = 0.60

# =========================
# 自动动作窗口参数
# =========================
# 用于处理“跳完后自然走出画面”的视频。
# 先根据人体中心的第一次明显水平运动，截取本次立定跳远的主要动作窗口；
# 再在窗口内重新估计地面、重新检测五个关键帧。
ACTION_WINDOW_BEFORE_MOTION_SECONDS = 1.20
ACTION_WINDOW_AFTER_MOTION_SECONDS = 2.80
ACTION_MOTION_LOOKAHEAD_SECONDS = 0.35
ACTION_MOTION_RUN_SECONDS = 0.08

# =========================
# 有效跳远事件校验参数 v25
# =========================
# 目的：避免把起跳前原地踮脚、小幅上弹、摆臂试动作误判成“腾空/落地”。
# 核心规则：一次真正的立定跳远，起跳后人体中心必须沿 0cm -> 终点线方向产生明显前移。
VALID_JUMP_MIN_FORWARD_PX = 35.0
VALID_JUMP_MIN_FORWARD_PERSON_RATIO = 0.10
VALID_JUMP_PRE_WINDOW_SECONDS = 0.12
VALID_JUMP_POST_START_SECONDS = 0.10
VALID_JUMP_LOOKAHEAD_SECONDS = 0.95
VALID_JUMP_RELAX_RATIO = 0.60

# 落地搜索不要无限扫到视频结尾。DroidCam 丢帧时允许用第一次触地兜底，
# 但绝不允许把跳完后的走步/离场当成正式落地。
LANDING_SEARCH_MAX_AFTER_AIR_START_SECONDS = 1.25
LANDING_SEARCH_MAX_AFTER_FLIGHT_SECONDS = 0.95
LANDING_SEARCH_MAX_AFTER_AIR_END_SECONDS = 0.75

# 如果视频开头人物还在走位、手机传输首帧抖动，target_center_x 可能立刻产生“明显运动”。
# 这种早期误运动会导致动作窗口从第 1 帧开始，进而把预摆/下蹲/起跳错误压到前几帧。
# 默认忽略开头 0.50 秒内的“第一次水平运动”，优先选择后面真正的起跳运动。
ACTION_IGNORE_INITIAL_MOTION_SECONDS = 0.50

# =========================
# v28 主跳跃片段选择参数
# =========================
# 之前动作窗口使用“第一次明显水平运动”，容易把站立微动、起跳前前倾、小幅假动作当成主跳。
# v28 改为：在多个候选运动段里选择“水平位移大 + 腾空更明显”的主跳跃段。
ACTION_WINDOW_SELECT_MODE = "best_main_jump"
ACTION_MAIN_JUMP_FUTURE_SECONDS = 1.45
ACTION_MAIN_JUMP_MIN_AIR_PERSON_RATIO = 0.025
ACTION_MAIN_JUMP_MIN_AIR_PX = 10.0
ACTION_MAIN_JUMP_FOOT_WEIGHT = 0.28
ACTION_MAIN_JUMP_DURATION_WEIGHT = 0.50

# =========================
# v46 首次起跳锁定 / 落地后二次蹦跳保护
# =========================
# 问题：测试者第一次落地后又向前小跳/调整步，旧版可能把后面那一下当成“主跳跃”，
# 导致起跳、腾空、落地和成绩全部后移。
# 新逻辑：
# 1. 动作窗口优先选择“从 0cm 起跳线附近开始的第一段跳跃”；
# 2. 腾空段优先选择“起跳前脚在 0cm 附近的第一段腾空”；
# 3. 检测到落地后仍有动作时，不再自动从后面重试，否则会把落地后的二次蹦跳当起跳。
FIRST_JUMP_LOCK_ENABLE = True
FIRST_JUMP_START_ZERO_TOLERANCE_CM = 30.0
FIRST_JUMP_AIR_ZERO_TOLERANCE_CM = 30.0
FIRST_JUMP_WINDOW_AFTER_MOTION_SECONDS = 2.10
POST_LANDING_REBOUND_IS_NOT_NEW_TAKEOFF = True

# =========================
# v47 落地帧/测距帧同步保护
# =========================
# 旧版 05_落地 可能停在刚触地的一瞬间，鞋底还没完全压实/前伸；
# distance_meter 找到的测距帧往往更接近“真实落地点”。
# 因此在测距成功后，如果测距帧比当前落地展示帧稍晚，就同步用户版落地图片。
LANDING_DISPLAY_SYNC_TO_DISTANCE_FRAME_ENABLE = True
LANDING_DISPLAY_SYNC_MAX_LATE_FRAMES = 10
LANDING_DISPLAY_SYNC_MIN_LATE_FRAMES = 2

# =========================
# v48 测距平台优先
# =========================
# 当 distance_meter 已经识别出 short_forward_plateau 时，说明后面出现了“连续稳定的脚底压实位置”。
# 旧版多窗口稳定保护会被大量 1.28 附近候选拉回，导致忽略 1.36~1.37 的正确平台。
# v48：若平台候选比整体中位数明显更大，并且不是离谱大值，则优先采用平台候选。
DISTANCE_PLATEAU_PRIORITY_ENABLE = True
DISTANCE_PLATEAU_PRIORITY_MIN_ABOVE_MEDIAN_M = 0.06
DISTANCE_PLATEAU_PRIORITY_MAX_SCORE_M = 2.20
DISTANCE_PLATEAU_PRIORITY_MIN_GAIN_CM = 15.0

# v28 明显错误关键帧兜底。起跳到落地太短、窗口开头误触发，都应强制重试。
KEYFRAME_MIN_TAKEOFF_LANDING_SECONDS = 0.20
KEYFRAME_MIN_FORWARD_PERSON_RATIO = 0.07
KEYFRAME_MIN_FORWARD_PX = 24.0

# v29：落地关键帧展示改为“第一次触地附近”，不是触地后缓冲最深/站稳帧。
# 这样用户看到的 05_落地 更像真正落地瞬间，也减少落地后调整步污染。
LANDING_DISPLAY_AFTER_TOUCHDOWN_SECONDS = 0.00

# v30：前后脚/单脚先触地锁定。
# 旧逻辑优先找“双脚连续接地”，容易把真正的第一触地丢掉，
# 然后吃到后面的调整步、蹦跳或走步。
# 新逻辑：同时找“一只脚先触地”和“双脚触地”，若一只脚明显更早，则锁定第一触地。
STAGGERED_FIRST_TOUCH_EARLY_FRAMES = 2

# v34：第一次触地保护。
# 有些视频第一次落地后又蹦跳/调整步，第一下触地可能不够连续，
# 旧逻辑会为了找“连续接地”跳到后面，导致成绩异常偏大。
# 这里在腾空结束后短窗口内先找最早的单脚触地，优先作为成绩锁定点。
EARLY_FIRST_TOUCH_SEARCH_SECONDS = 0.38
EARLY_FIRST_TOUCH_MAX_BEFORE_CONTINUOUS_FRAMES = 8

# v35：垫子约束兜底。
# 由于 YOLO 的 ankle 点不是鞋底，实际第一次落地时鞋踩在垫子上，
# 但 ankle 可能在垫子多边形上边缘之外，导致 mat_region 过滤把真正落地漏掉。
# 如果“无垫子约束的原始接地”明显早于“垫子约束接地”，优先锁定早期原始接地。
RAW_TOUCH_FALLBACK_MIN_EARLY_FRAMES = 5
RAW_TOUCH_FALLBACK_MIN_EARLY_SECONDS = 0.18
RAW_TOUCH_FALLBACK_CONTINUOUS_FRAMES = 2

# 平滑窗口
SMOOTH_FOOT_SECONDS = 0.05
SMOOTH_HIP_SECONDS = 0.08

# =========================
# 起跳帧修正参数
# =========================
# 旧逻辑直接用“高离地阈值的腾空段开始前一帧”，容易把已经明显离地的帧当起跳。
# 上一版只找“最后接近地面帧”，容易选到起跳下蹲/压缩帧。
# 当前逻辑：在明显腾空前的窗口里，找“仍接近地面，但膝/髋已经开始伸展”的最后一帧。
TAKEOFF_REWIND_SECONDS = 0.32
TAKEOFF_CONTACT_MAXH_RATIO = 0.08
TAKEOFF_NEAR_GROUND_MAXH_RATIO = 0.22
TAKEOFF_LIFT_MAXH_RATIO = 0.12
TAKEOFF_MIN_BEFORE_FLIGHT = 1
TAKEOFF_EXTENSION_MIN_KNEE = 12.0
TAKEOFF_EXTENSION_MIN_HIP = 6.0
TAKEOFF_LATE_WINDOW_SECONDS = 0.18

# =========================
# 预摆帧修正参数
# =========================
# 旧逻辑会在起跳前所有帧里找“身体最高”的一帧，容易把走入画面、站立等待等很早的帧当成预摆。
# 新逻辑只在起跳前的短时间窗口里找“最后准备动作”，更符合立定跳远的关键动作顺序。
PRE_SWING_REWIND_SECONDS = 1.20
PRE_SWING_END_BEFORE_TAKEOFF_SECONDS = 0.12
PRE_SWING_NEAR_GROUND_MAXH_RATIO = 0.15
PRE_SWING_MIN_VALID_GAP_SECONDS = 0.20
PRE_SWING_ARM_BACK_WEIGHT = 0.55
PRE_SWING_CROUCH_WEIGHT = 0.30
PRE_SWING_EARLY_WEIGHT = 0.15
PRE_SWING_ARM_BACK_MIN_SCORE = 0.02


# =========================
# 模型与关键点定义
# =========================

model = YOLO(MODEL_PATH)

jump_angles = {
    # calculate_angle(p1, p2, p3) 永远以第二个点 p2 为顶点
    # 膝角：髋 - 膝 - 踝
    "右膝角度": [12, 14, 16],
    "左膝角度": [11, 13, 15],

    # 踝角：这个仍然不是严格解剖学踝角，只作为辅助指标保留
    "右踝角度": [14, 16, 15],
    "左踝角度": [13, 15, 16],

    # 真正的肩角：髋 - 肩 - 肘，顶点在肩
    "右肩角度": [12, 6, 8],
    "左肩角度": [11, 5, 7],

    # 肘角：肩 - 肘 - 腕，顶点在肘。原来代码里“右肩角度/左肩角度”实际算的是这个
    "右肘角度": [6, 8, 10],
    "左肘角度": [5, 7, 9],
}
# =========================
# 关键点有效性与鲁棒角度函数
# =========================
# 下肢关键点继续用较严格阈值；上肢点容易被侧面遮挡，适当放宽，只用于辅助指标和躯干兜底。
UPPER_CONF_THRES = 0.30
UPPER_BODY_IDXS = {5, 6, 7, 8, 9, 10}
LOWER_BODY_IDXS = {11, 12, 13, 14, 15, 16}


def get_conf_threshold(idx):
    if idx in UPPER_BODY_IDXS:
        return UPPER_CONF_THRES
    return CONF_THRES


def is_kp_valid(kp, idx):
    if kp is None or idx < 0 or idx >= len(kp):
        return False
    conf = kp[idx][2]
    if np.isnan(conf):
        return False
    return float(conf) >= get_conf_threshold(idx)


def get_point(kp, idx):
    if is_kp_valid(kp, idx):
        return kp[idx]
    return None


def get_point_xy(kp, idx):
    p = get_point(kp, idx)
    if p is None:
        return None
    return np.array([float(p[0]), float(p[1])], dtype=np.float32)


def average_valid_keypoints(kp, idxs):
    pts = []
    confs = []
    for idx in idxs:
        if is_kp_valid(kp, idx):
            pts.append([float(kp[idx][0]), float(kp[idx][1])])
            confs.append(float(kp[idx][2]))
    if len(pts) == 0:
        return None
    xy = np.nanmean(np.array(pts, dtype=np.float32), axis=0)
    conf = float(np.nanmean(confs)) if len(confs) > 0 else 0.0
    return np.array([xy[0], xy[1], conf], dtype=np.float32)


def calculate_angle_by_idxs(kp, idxs):
    points = []
    for idx in idxs:
        p = get_point(kp, idx)
        if p is None:
            return np.nan
        points.append(p)
    return calculate_angle(points[0], points[1], points[2])


def side_confidence(kp, side):
    if side == "右":
        idxs = [6, 12, 14, 16]
    else:
        idxs = [5, 11, 13, 15]

    score = 0.0
    valid_count = 0
    for idx in idxs:
        if idx < len(kp):
            conf = float(kp[idx][2])
            if not np.isnan(conf):
                score += conf
                if conf >= get_conf_threshold(idx):
                    valid_count += 1
    # 有效点数量更重要，置信度作为次要参考
    return valid_count * 2.0 + score


def choose_visible_side(kp):
    right_score = side_confidence(kp, "右")
    left_score = side_confidence(kp, "左")
    if right_score == 0 and left_score == 0:
        return "未知"
    return "右" if right_score >= left_score else "左"


def get_torso_point_for_hip(kp, side):
    """
    髋角需要一个躯干方向点。优先使用同侧肩；如果同侧肩缺失，用肩中心；再不行用对侧肩。
    这样右肩缺失时，右髋角不会立刻变成 NaN。
    """
    if side == "右":
        same_shoulder = 6
        other_shoulder = 5
    else:
        same_shoulder = 5
        other_shoulder = 6

    p = get_point(kp, same_shoulder)
    if p is not None:
        return p, "同侧肩"

    center = average_valid_keypoints(kp, [5, 6])
    if center is not None:
        return center, "肩中心"

    p = get_point(kp, other_shoulder)
    if p is not None:
        return p, "对侧肩"

    return None, "缺失"


def calculate_hip_angle_flexible(kp, side):
    if side == "右":
        hip_idx, knee_idx = 12, 14
    else:
        hip_idx, knee_idx = 11, 13

    hip = get_point(kp, hip_idx)
    knee = get_point(kp, knee_idx)
    torso_point, source = get_torso_point_for_hip(kp, side)

    if hip is None or knee is None or torso_point is None:
        return np.nan, source

    return calculate_angle(torso_point, hip, knee), source


def calculate_torso_lean_from_points(shoulder_point, hip_point):
    """
    返回躯干线相对竖直方向的夹角，范围大致 0~90 度。
    图像坐标中 y 向下，因此用 abs(dx) 与 abs(dy) 计算倾斜幅度。
    0° 接近直立，数值越大表示躯干越倾斜。
    """
    if shoulder_point is None or hip_point is None:
        return np.nan

    dx = float(shoulder_point[0] - hip_point[0])
    dy = float(hip_point[1] - shoulder_point[1])

    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return np.nan

    return float(np.degrees(np.arctan2(abs(dx), abs(dy))))


def calculate_center_torso_lean(kp):
    shoulder_center = average_valid_keypoints(kp, [5, 6])
    hip_center = average_valid_keypoints(kp, [11, 12])
    return calculate_torso_lean_from_points(shoulder_center, hip_center)


def calculate_side_torso_lean(kp, side):
    if side == "右":
        shoulder_idx, hip_idx = 6, 12
    else:
        shoulder_idx, hip_idx = 5, 11
    shoulder = get_point(kp, shoulder_idx)
    hip = get_point(kp, hip_idx)
    return calculate_torso_lean_from_points(shoulder, hip)


skeleton_pairs = [
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]


# =========================
# 基础函数
# =========================

def calculate_angle(p1, p2, p3):
    a = np.array(p1[:2], dtype=np.float32)
    b = np.array(p2[:2], dtype=np.float32)
    c = np.array(p3[:2], dtype=np.float32)

    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return np.nan

    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))

    return float(np.degrees(angle))


def detect_all_keypoints(frame):
    """
    返回当前帧检测到的所有人体关键点，shape = (num_people, 17, 3)。
    不在这里直接决定选谁，选人交给 PersonTracker。
    """
    results = model(frame, verbose=False)

    if results[0].keypoints is None:
        return None

    data = results[0].keypoints.data

    if data is None or data.shape[0] == 0:
        return None

    return data.cpu().numpy()


def _safe_float(x, default=np.nan):
    try:
        if x is None or np.isnan(x):
            return default
        return float(x)
    except Exception:
        return default


def get_keypoint_stats(kp, frame_shape):
    """
    计算一个人的 bbox、中心、面积、有效关键点数量等信息。
    这些信息用于在多人画面里锁定真正的前景运动员。
    """
    h, w = frame_shape[:2]
    valid = kp[:, 2] > CONF_THRES
    valid_count = int(np.sum(valid))

    if valid_count == 0:
        return {
            "valid": False,
            "valid_count": 0,
            "bbox": (np.nan, np.nan, np.nan, np.nan),
            "center": (np.nan, np.nan),
            "area": 0.0,
            "area_ratio": 0.0,
            "body_height": 0.0,
            "center_y_ratio": 0.0,
            "foot_y_ratio": 0.0,
            "lower_body_valid": 0,
            "edge_touch": True,
        }

    xs = kp[valid, 0]
    ys = kp[valid, 1]

    x1 = float(np.nanmin(xs))
    y1 = float(np.nanmin(ys))
    x2 = float(np.nanmax(xs))
    y2 = float(np.nanmax(ys))

    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    area = box_w * box_h
    area_ratio = area / max(float(w * h), 1.0)

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    lower_ids = [11, 12, 13, 14, 15, 16]
    lower_body_valid = int(np.sum(kp[lower_ids, 2] > CONF_THRES))

    foot_candidates = []
    for idx in [15, 16]:
        if kp[idx][2] > CONF_THRES:
            foot_candidates.append(kp[idx][1])
    if len(foot_candidates) > 0:
        foot_y_ratio = float(np.nanmax(foot_candidates)) / max(float(h), 1.0)
    else:
        foot_y_ratio = cy / max(float(h), 1.0)

    margin_x = w * TARGET_EDGE_MARGIN_RATIO
    margin_y = h * TARGET_EDGE_MARGIN_RATIO
    edge_touch = (x1 <= margin_x) or (x2 >= w - margin_x) or (y1 <= margin_y) or (y2 >= h - margin_y)

    return {
        "valid": valid_count >= TARGET_MIN_VALID_KPTS,
        "valid_count": valid_count,
        "bbox": (x1, y1, x2, y2),
        "center": (cx, cy),
        "area": float(area),
        "area_ratio": float(area_ratio),
        "body_height": float(box_h),
        "center_y_ratio": float(cy / max(float(h), 1.0)),
        "foot_y_ratio": float(foot_y_ratio),
        "lower_body_valid": lower_body_valid,
        "edge_touch": bool(edge_touch),
    }


def init_person_score(stats):
    """
    第一帧/重新捕获时的评分：
    优先选择画面中的大人、下肢关键点完整的人，而不是远处背景小人。
    """
    if stats["valid_count"] < TARGET_MIN_VALID_KPTS:
        return -1e9

    area_score = np.sqrt(max(stats["area_ratio"], 0.0))
    valid_score = stats["valid_count"] / 17.0
    lower_score = stats["lower_body_valid"] / 6.0
    foreground_score = max(stats["center_y_ratio"], stats["foot_y_ratio"])

    score = (
        TARGET_INIT_AREA_WEIGHT * area_score
        + TARGET_VALID_WEIGHT * valid_score
        + TARGET_LOWER_BODY_WEIGHT * lower_score
        + 0.8 * foreground_score
    )

    # 背景人通常面积非常小，即使置信度高也不能优先。
    if stats["area_ratio"] < TARGET_SMALL_AREA_RATIO:
        score -= 2.0

    return float(score)


def distance_ratio(c1, c2, frame_shape):
    h, w = frame_shape[:2]
    diag = max(float(np.hypot(w, h)), 1.0)

    if c1 is None or c2 is None:
        return 1e9

    if np.any(np.isnan(c1)) or np.any(np.isnan(c2)):
        return 1e9

    return float(np.hypot(c1[0] - c2[0], c1[1] - c2[1]) / diag)


def bbox_iou(b1, b2):
    """计算两个 bbox 的 IoU。bbox = (x1, y1, x2, y2)。"""
    try:
        if b1 is None or b2 is None:
            return 0.0
        if np.any(np.isnan(b1)) or np.any(np.isnan(b2)):
            return 0.0
        x1 = max(float(b1[0]), float(b2[0]))
        y1 = max(float(b1[1]), float(b2[1]))
        x2 = min(float(b1[2]), float(b2[2]))
        y2 = min(float(b1[3]), float(b2[3]))
        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        inter = inter_w * inter_h
        area1 = max(0.0, float(b1[2]) - float(b1[0])) * max(0.0, float(b1[3]) - float(b1[1]))
        area2 = max(0.0, float(b2[2]) - float(b2[0])) * max(0.0, float(b2[3]) - float(b2[1]))
        union = area1 + area2 - inter
        if union <= 1e-6:
            return 0.0
        return float(inter / union)
    except Exception:
        return 0.0


def keypoint_distance_ratio(kp, prev_kp, frame_shape):
    """
    同名关键点的平均移动距离。用于防止背景人抢目标。
    下肢关键点权重大一些，因为立定跳远主要靠腿部，且背景人路过时上肢更容易混淆。
    """
    if kp is None or prev_kp is None:
        return 1e9

    h, w = frame_shape[:2]
    diag = max(float(np.hypot(w, h)), 1.0)

    dists = []
    weights = []
    for idx in range(min(len(kp), len(prev_kp))):
        if is_kp_valid(kp, idx) and is_kp_valid(prev_kp, idx):
            d = float(np.hypot(float(kp[idx][0]) - float(prev_kp[idx][0]), float(kp[idx][1]) - float(prev_kp[idx][1])) / diag)
            weight = 1.8 if idx in LOWER_BODY_IDXS else 1.0
            dists.append(d * weight)
            weights.append(weight)

    if len(dists) < 4 or np.sum(weights) <= 1e-6:
        return 1e9

    return float(np.sum(dists) / np.sum(weights))


class PersonTracker:
    """
    加强版主运动员跟踪器。

    重点解决：背后有人经过、远处背景人置信度更高、短暂遮挡时，程序不应突然切到别人。

    策略：
    1. 初次锁定仍优先选前景大人、下肢完整的人。
    2. 锁定后不再单纯看置信度/面积，而是强制比较：
       - 与预测中心的距离；
       - 与上一帧 bbox 的重叠；
       - 同名关键点移动是否连续；
       - 人体框面积是否突变。
    3. 如果背景人突然出现但不像上一帧目标，宁愿当前帧记为短暂遮挡，也不切换目标。
    4. 只有目标连续丢失超过 TARGET_HARD_LOCK_MISSED_FRAMES 后，才允许重新捕获。
    """
    def __init__(self, frame_shape):
        self.frame_shape = frame_shape
        self.prev_center = None
        self.prev_area = None
        self.prev_bbox = None
        self.prev_keypoints = None
        self.prev_velocity = np.array([0.0, 0.0], dtype=np.float32)
        self.missed = 0
        self.locked = False

    def _predicted_center(self):
        if self.prev_center is None:
            return None
        c = np.array(self.prev_center, dtype=np.float32)
        v = np.array(self.prev_velocity, dtype=np.float32)
        # 漏检越久，速度预测越不可靠，所以指数衰减。
        if self.missed > 0:
            v = v * (TARGET_PREDICT_VELOCITY_DECAY ** self.missed)
        return (float(c[0] + v[0]), float(c[1] + v[1]))

    def _locked_candidate_score(self, kp, stats):
        pred_center = self._predicted_center()
        dist_pred = distance_ratio(stats["center"], pred_center, self.frame_shape)
        dist_prev = distance_ratio(stats["center"], self.prev_center, self.frame_shape)
        iou = bbox_iou(stats["bbox"], self.prev_bbox)
        kpt_dist = keypoint_distance_ratio(kp, self.prev_keypoints, self.frame_shape)

        if self.prev_area is not None and self.prev_area > 1e-9 and stats["area_ratio"] > 1e-9:
            area_change = abs(float(np.log(stats["area_ratio"] / self.prev_area)))
        else:
            area_change = 0.0

        # 这些归一化分数越大越像原来的主运动员。
        dist_score = max(0.0, 1.0 - dist_pred / max(TARGET_LOCK_MAX_DIST_RATIO, 1e-6))
        prev_dist_score = max(0.0, 1.0 - dist_prev / max(TARGET_LOCK_MAX_DIST_RATIO, 1e-6))
        iou_score = min(1.0, iou / max(TARGET_MIN_BBOX_IOU * 6.0, 1e-6))
        kpt_score = max(0.0, 1.0 - kpt_dist / max(TARGET_MAX_KPT_DIST_RATIO, 1e-6))
        area_score = max(0.0, 1.0 - area_change / max(TARGET_SIZE_CHANGE_MAX_LOG, 1e-6))
        valid_score = stats["valid_count"] / 17.0
        lower_score = stats["lower_body_valid"] / 6.0

        score = (
            5.5 * dist_score
            + 2.0 * prev_dist_score
            + 4.0 * iou_score
            + 4.5 * kpt_score
            + 2.0 * area_score
            + 1.0 * valid_score
            + 1.2 * lower_score
        )

        # 疑似背景人：离预测位置远、bbox 不重叠、关键点也不像上一帧。
        background_like = (
            dist_pred > TARGET_LOCK_MAX_DIST_RATIO
            and iou < TARGET_MIN_BBOX_IOU
            and (kpt_dist > TARGET_MAX_KPT_DIST_RATIO or np.isinf(kpt_dist) or kpt_dist >= 1e8)
        )
        if background_like:
            score -= TARGET_BACKGROUND_SWITCH_PENALTY

        # 面积突变非常大，也很像切到了另一个人。
        if area_change > TARGET_SIZE_CHANGE_MAX_LOG:
            score -= min(3.0, area_change)

        # 锁定后突然从画面边缘进来的人，通常是路人，降权。
        if stats.get("edge_touch", False) and iou < TARGET_MIN_BBOX_IOU and dist_pred > TARGET_LOCK_MAX_DIST_RATIO * 0.55:
            score -= TARGET_EDGE_ENTRY_PENALTY

        detail = {
            "target_pred_dist_ratio": _safe_float(dist_pred),
            "target_prev_dist_ratio": _safe_float(dist_prev),
            "target_bbox_iou": _safe_float(iou),
            "target_keypoint_dist_ratio": _safe_float(kpt_dist),
            "target_area_change_log": _safe_float(area_change),
            "target_background_like": bool(background_like),
        }
        return float(score), detail

    def select(self, keypoints_all, frame_idx):
        if keypoints_all is None or len(keypoints_all) == 0:
            self.missed += 1
            return None, {
                "target_state": "no_detection",
                "target_score": np.nan,
                "target_valid_kpts": 0,
                "target_area_ratio": np.nan,
                "target_edge": True,
                "target_missed_frames": int(self.missed),
            }

        candidates = []

        for person_idx, kp in enumerate(keypoints_all):
            stats = get_keypoint_stats(kp, self.frame_shape)
            if stats["valid_count"] < TARGET_MIN_VALID_KPTS:
                continue

            detail = {}

            # 未锁定或长期丢失后，才走重新捕获逻辑。
            if not self.locked or self.prev_center is None or self.missed > TARGET_HARD_LOCK_MISSED_FRAMES:
                score = init_person_score(stats)
                dist = np.nan
                state = "init" if not self.locked else "reacquire"
                detail = {
                    "target_pred_dist_ratio": np.nan,
                    "target_prev_dist_ratio": np.nan,
                    "target_bbox_iou": np.nan,
                    "target_keypoint_dist_ratio": np.nan,
                    "target_area_change_log": np.nan,
                    "target_background_like": False,
                }
            else:
                score, detail = self._locked_candidate_score(kp, stats)
                dist = detail.get("target_pred_dist_ratio", np.nan)
                state = "tracked_locked"

            candidates.append((score, person_idx, kp, stats, dist, state, detail))

        if len(candidates) == 0:
            self.missed += 1
            return None, {
                "target_state": "lost_no_valid_candidate",
                "target_score": np.nan,
                "target_valid_kpts": 0,
                "target_area_ratio": np.nan,
                "target_edge": True,
                "target_missed_frames": int(self.missed),
            }

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_score, best_person_idx, best_kp, best_stats, best_dist, best_state, best_detail = candidates[0]

        # 锁定状态下，如果最好的候选也不像原目标，不切人，认为这帧被遮挡或背景干扰。
        if (
            self.locked
            and self.prev_center is not None
            and self.missed <= TARGET_HARD_LOCK_MISSED_FRAMES
            and best_score < TARGET_LOCK_MIN_SCORE
        ):
            self.missed += 1
            info = {
                "target_state": "locked_target_temporarily_occluded_or_background",
                "target_score": float(best_score),
                "target_person_idx": int(best_person_idx),
                "target_valid_kpts": int(best_stats["valid_count"]),
                "target_area_ratio": float(best_stats["area_ratio"]),
                "target_edge": bool(best_stats["edge_touch"]),
                "target_missed_frames": int(self.missed),
                "target_candidate_count": int(len(candidates)),
            }
            info.update(best_detail)
            return None, info

        if best_score <= -1e8:
            self.missed += 1
            return None, {
                "target_state": "lost_reject_background",
                "target_score": float(best_score),
                "target_valid_kpts": int(best_stats["valid_count"]),
                "target_area_ratio": float(best_stats["area_ratio"]),
                "target_edge": bool(best_stats["edge_touch"]),
                "target_missed_frames": int(self.missed),
            }

        old_center = None if self.prev_center is None else np.array(self.prev_center, dtype=np.float32)
        new_center = np.array(best_stats["center"], dtype=np.float32)
        if old_center is not None and not np.any(np.isnan(old_center)) and not np.any(np.isnan(new_center)):
            new_velocity = new_center - old_center
            self.prev_velocity = 0.70 * self.prev_velocity + 0.30 * new_velocity
        else:
            self.prev_velocity = np.array([0.0, 0.0], dtype=np.float32)

        self.prev_center = best_stats["center"]
        self.prev_area = best_stats["area_ratio"]
        self.prev_bbox = best_stats["bbox"]
        self.prev_keypoints = best_kp.copy()
        self.locked = True
        self.missed = 0

        x1, y1, x2, y2 = best_stats["bbox"]

        info = {
            "target_state": best_state,
            "target_score": float(best_score),
            "target_person_idx": int(best_person_idx),
            "target_valid_kpts": int(best_stats["valid_count"]),
            "target_area_ratio": float(best_stats["area_ratio"]),
            "target_center_x": _safe_float(best_stats["center"][0]),
            "target_center_y": _safe_float(best_stats["center"][1]),
            "target_bbox_x1": _safe_float(x1),
            "target_bbox_y1": _safe_float(y1),
            "target_bbox_x2": _safe_float(x2),
            "target_bbox_y2": _safe_float(y2),
            "target_edge": bool(best_stats["edge_touch"]),
            "target_track_dist_ratio": _safe_float(best_dist),
            "target_missed_frames": int(self.missed),
            "target_candidate_count": int(len(candidates)),
        }
        info.update(best_detail)

        return best_kp, info


def extract_keypoints(frame, tracker=None, frame_idx=0, return_info=False):
    """
    兼容旧调用：
    - return_info=False 时只返回 keypoints。
    - return_info=True 时返回 keypoints, target_info。
    """
    keypoints_all = detect_all_keypoints(frame)

    if keypoints_all is None or len(keypoints_all) == 0:
        if return_info:
            return None, {
                "target_state": "no_detection",
                "target_score": np.nan,
                "target_valid_kpts": 0,
                "target_area_ratio": np.nan,
                "target_edge": True,
            }
        return None

    if tracker is None:
        # 没有 tracker 时，用前景大人评分兜底，而不是平均置信度最高。
        scored = []
        for idx, kp in enumerate(keypoints_all):
            stats = get_keypoint_stats(kp, frame.shape)
            scored.append((init_person_score(stats), idx, kp, stats))
        scored.sort(key=lambda x: x[0], reverse=True)
        score, idx, kp, stats = scored[0]

        x1, y1, x2, y2 = stats["bbox"]
        info = {
            "target_state": "no_tracker_largest_foreground",
            "target_score": float(score),
            "target_person_idx": int(idx),
            "target_valid_kpts": int(stats["valid_count"]),
            "target_area_ratio": float(stats["area_ratio"]),
            "target_center_x": _safe_float(stats["center"][0]),
            "target_center_y": _safe_float(stats["center"][1]),
            "target_bbox_x1": _safe_float(x1),
            "target_bbox_y1": _safe_float(y1),
            "target_bbox_x2": _safe_float(x2),
            "target_bbox_y2": _safe_float(y2),
            "target_edge": bool(stats["edge_touch"]),
            "target_track_dist_ratio": np.nan,
        }

        if return_info:
            return kp, info
        return kp

    kp, info = tracker.select(keypoints_all, frame_idx)

    if return_info:
        return kp, info

    return kp


def get_y(kp, idx):
    if is_kp_valid(kp, idx):
        return float(kp[idx][1])
    return np.nan


def get_x(kp, idx):
    if is_kp_valid(kp, idx):
        return float(kp[idx][0])
    return np.nan


def nanmean_safe(values):
    values = np.array(values, dtype=np.float32)

    if np.all(np.isnan(values)):
        return np.nan

    return float(np.nanmean(values))


def make_odd_window(value, min_value=3):
    window = max(min_value, int(value))
    if window % 2 == 0:
        window += 1
    return window


def smooth_series(series, window):
    window = make_odd_window(window)
    return (
        pd.Series(series)
        .interpolate(limit_direction="both")
        .rolling(window=window, center=True, min_periods=1)
        .median()
    )


def clamp_idx(idx, n):
    return int(min(max(0, int(idx)), max(0, n - 1)))


def find_first_run(mask, start, end, run_len=3, value=True):
    start = max(0, int(start))
    end = min(len(mask) - 1, int(end))
    run_len = max(1, int(run_len))

    if end < start:
        return None

    for i in range(start, end - run_len + 2):
        window = mask[i:i + run_len]
        if len(window) < run_len:
            continue
        if value:
            if np.all(window):
                return i
        else:
            if np.all(~window):
                return i

    return None


def find_true_runs(mask, min_len=1):
    runs = []
    n = len(mask)
    i = 0
    min_len = max(1, int(min_len))

    while i < n:
        if not mask[i]:
            i += 1
            continue

        start = i
        while i < n and mask[i]:
            i += 1
        end = i - 1

        if end - start + 1 >= min_len:
            runs.append((start, end))

    return runs


def safe_nanargmax(values, default=0):
    values = np.asarray(values, dtype=np.float32)
    if len(values) == 0 or np.all(np.isnan(values)):
        return int(default)
    return int(np.nanargmax(values))


def safe_nanargmin(values, default=0):
    values = np.asarray(values, dtype=np.float32)
    if len(values) == 0 or np.all(np.isnan(values)):
        return int(default)
    return int(np.nanargmin(values))


def normalize_array_score(values, higher_better=True):
    """把一段数值归一化到 0~1，供连续帧窗口评分使用。"""
    values = np.asarray(values, dtype=np.float32)
    if len(values) == 0:
        return np.zeros(0, dtype=np.float32)
    if np.all(np.isnan(values)):
        return np.zeros(len(values), dtype=np.float32)

    v_min = float(np.nanmin(values))
    v_max = float(np.nanmax(values))
    if abs(v_max - v_min) < 1e-6:
        return np.ones(len(values), dtype=np.float32) * 0.5

    if higher_better:
        score = (values - v_min) / (v_max - v_min)
    else:
        score = (v_max - values) / (v_max - v_min)
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


def smooth_metric_column(metric_df, col_name, fps, seconds=0.06):
    """安全读取并平滑某个指标列；不存在时返回 NaN 数组。"""
    n = len(metric_df)
    if col_name not in metric_df.columns:
        return np.full(n, np.nan, dtype=np.float32)
    return smooth_series(pd.to_numeric(metric_df[col_name], errors="coerce"), max(3, int(fps * seconds))).values


def continuous_run_len(fps, seconds=0.05, min_frames=2):
    """把“连续几帧”的时间要求换算为帧数。30fps 下 0.05 秒约为 2 帧。"""
    return max(int(min_frames), int(round(float(fps) * float(seconds))))


def choose_best_from_runs(runs, indices, scores, prefer="best"):
    """
    在若干个连续 True run 中选代表帧。
    runs 的起止是 mask 内部位置；indices 是对应的真实帧索引。
    """
    if not runs:
        return None

    scores = np.asarray(scores, dtype=np.float32)
    best_run = None
    best_run_score = -1e18
    for start, end in runs:
        seg = scores[start:end + 1]
        if len(seg) == 0 or np.all(np.isnan(seg)):
            run_score = -1e18
        else:
            run_score = float(np.nanmean(seg)) + 0.15 * float(np.nanmax(seg))
        if run_score > best_run_score:
            best_run_score = run_score
            best_run = (start, end)

    start, end = best_run
    if prefer == "last":
        return int(indices[end])
    if prefer == "first":
        return int(indices[start])

    seg_scores = scores[start:end + 1]
    if len(seg_scores) == 0 or np.all(np.isnan(seg_scores)):
        pos = (start + end) // 2
    else:
        pos = start + int(np.nanargmax(seg_scores))
    return int(indices[pos])


def get_jump_direction(metric_df):
    """
    推断跳跃方向。
    返回 +1 表示从左往右跳；返回 -1 表示从右往左跳。

    重要修正：
    旧版只用 target_center_x 的首尾差来判断方向，容易被准备阶段摆臂、身体前倾、
    bbox 变化或背景人干扰带偏。新版优先读取 detect_keyframes() 里根据
    “起跳帧 -> 落地帧”计算出的 jump_direction_fixed。
    """
    if metric_df is None or len(metric_df) == 0:
        return 1.0

    # detect_keyframes 中会根据“起跳位置 -> 落地位置”写入这个固定方向。
    if "jump_direction_fixed" in metric_df.columns:
        fixed = pd.to_numeric(metric_df["jump_direction_fixed"], errors="coerce").dropna().values
        if len(fixed) > 0:
            v = float(np.nanmedian(fixed))
            if abs(v) > 1e-6:
                return 1.0 if v >= 0 else -1.0

    if "target_center_x" not in metric_df.columns:
        return 1.0

    center_x = pd.to_numeric(metric_df["target_center_x"], errors="coerce").values
    valid_idx = np.where(~np.isnan(center_x))[0]
    if len(valid_idx) < 2:
        return 1.0

    # 用前 15% 和后 15% 的中位数，比单纯首尾帧更稳。
    k = max(1, int(round(len(valid_idx) * 0.15)))
    first_med = float(np.nanmedian(center_x[valid_idx[:k]]))
    last_med = float(np.nanmedian(center_x[valid_idx[-k:]]))
    delta = last_med - first_med

    if abs(delta) < 1e-6:
        return 1.0
    return 1.0 if delta >= 0 else -1.0


def infer_jump_direction_from_takeoff_landing(metric_df, takeoff_idx, landing_idx, fps=None):
    """
    用“起跳附近的人体中心 x -> 落地附近的人体中心 x”判断真实跳跃方向。
    这个方向专门用于判断“手在身后”：
    - 向右跳：手在身体左侧才是身后；
    - 向左跳：手在身体右侧才是身后。

    返回: (direction, info_dict)
    """
    info = {
        "跳跃方向判定方法": "unknown",
        "跳跃方向说明": "",
        "跳跃方向": "向右",
        "跳跃方向位移px": np.nan,
        "跳跃方向起跳中心x": np.nan,
        "跳跃方向落地中心x": np.nan,
    }

    if metric_df is None or len(metric_df) == 0 or "target_center_x" not in metric_df.columns:
        info["跳跃方向判定方法"] = "fallback_no_center_x"
        info["跳跃方向说明"] = "缺少 target_center_x，默认按向右跳处理"
        return 1.0, info

    n = len(metric_df)
    takeoff_idx = clamp_idx(takeoff_idx, n)
    landing_idx = clamp_idx(landing_idx, n)

    xs = pd.to_numeric(metric_df["target_center_x"], errors="coerce").values
    if np.all(np.isnan(xs)):
        info["跳跃方向判定方法"] = "fallback_all_center_nan"
        info["跳跃方向说明"] = "target_center_x 全为空，默认按向右跳处理"
        return 1.0, info

    if fps is None:
        fps = 30.0
    try:
        fps = max(float(fps), 1.0)
    except Exception:
        fps = 30.0

    win = max(2, int(round(fps * 0.08)))

    def median_window(center_idx):
        s = max(0, int(center_idx) - win)
        e = min(n - 1, int(center_idx) + win)
        vals = xs[s:e + 1]
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            return np.nan
        return float(np.nanmedian(vals))

    start_x = median_window(takeoff_idx)
    end_x = median_window(landing_idx)

    if np.isnan(end_x):
        valid_idx = np.where(~np.isnan(xs))[0]
        k = max(1, int(round(len(valid_idx) * 0.15)))
        end_x = float(np.nanmedian(xs[valid_idx[-k:]]))

    if np.isnan(start_x):
        valid_idx = np.where(~np.isnan(xs))[0]
        k = max(1, int(round(len(valid_idx) * 0.15)))
        start_x = float(np.nanmedian(xs[valid_idx[:k]]))

    delta = end_x - start_x

    min_delta_px = 8.0
    if abs(delta) < min_delta_px:
        valid_idx = np.where(~np.isnan(xs))[0]
        k = max(1, int(round(len(valid_idx) * 0.15)))
        first_med = float(np.nanmedian(xs[valid_idx[:k]]))
        last_med = float(np.nanmedian(xs[valid_idx[-k:]]))
        delta2 = last_med - first_med
        if abs(delta2) > abs(delta):
            start_x = first_med
            end_x = last_med
            delta = delta2
            method = "fallback_robust_first_last_center_x"
        else:
            method = "takeoff_to_landing_center_x_small_delta"
    else:
        method = "takeoff_to_landing_center_x"

    direction = 1.0 if delta >= 0 else -1.0
    info["跳跃方向判定方法"] = method
    info["跳跃方向"] = "向右" if direction > 0 else "向左"
    info["跳跃方向位移px"] = float(delta)
    info["跳跃方向起跳中心x"] = float(start_x) if not np.isnan(start_x) else np.nan
    info["跳跃方向落地中心x"] = float(end_x) if not np.isnan(end_x) else np.nan
    info["跳跃方向说明"] = "根据起跳附近到落地附近的人体中心水平位移判断，用于预摆手臂身后方向判定"
    return direction, info


def calculate_arm_back_raw_scores(metric_df, indices, direction):
    """
    计算手臂后摆原始分。
    向右跳时，手腕/肘在肩的左侧更像后摆；向左跳时相反。
    返回值按人体高度归一化，越大越像“手臂在身体后方”。
    """
    n = len(metric_df)
    if n == 0 or len(indices) == 0:
        return np.zeros(0, dtype=np.float32)

    if "person_height" in metric_df.columns:
        height_values = pd.to_numeric(metric_df["person_height"], errors="coerce").values
        default_h = float(np.nanmedian(height_values)) if np.any(~np.isnan(height_values)) else 300.0
    else:
        default_h = 300.0

    scores = []
    for idx in indices:
        row = metric_df.iloc[int(idx)]
        ph = row.get("person_height", np.nan)
        try:
            ph = float(ph)
        except Exception:
            ph = np.nan
        if np.isnan(ph) or ph <= 1e-6:
            ph = default_h

        pair_scores = []
        pairs = [
            (row.get("left_shoulder_x", np.nan), row.get("left_wrist_x", np.nan), row.get("left_elbow_x", np.nan)),
            (row.get("right_shoulder_x", np.nan), row.get("right_wrist_x", np.nan), row.get("right_elbow_x", np.nan)),
        ]
        for shoulder_x, wrist_x, elbow_x in pairs:
            val = np.nan
            if not pd.isna(shoulder_x) and not pd.isna(wrist_x):
                val = float(direction) * (float(shoulder_x) - float(wrist_x))
            elif not pd.isna(shoulder_x) and not pd.isna(elbow_x):
                val = float(direction) * (float(shoulder_x) - float(elbow_x))
            if not pd.isna(val):
                pair_scores.append(max(0.0, float(val) / max(float(ph), 1.0)))

        if len(pair_scores) == 0:
            scores.append(np.nan)
        else:
            scores.append(float(np.nanmean(pair_scores)))

    return np.asarray(scores, dtype=np.float32)


def calculate_arm_front_raw_scores(metric_df, indices, direction):
    """
    计算手臂前伸原始分。
    分数越大，越说明手腕/肘在跳跃方向前方，不适合作为“预摆后摆”帧。
    """
    n = len(metric_df)
    if n == 0 or len(indices) == 0:
        return np.zeros(0, dtype=np.float32)

    if "person_height" in metric_df.columns:
        height_values = pd.to_numeric(metric_df["person_height"], errors="coerce").values
        default_h = float(np.nanmedian(height_values)) if np.any(~np.isnan(height_values)) else 300.0
    else:
        default_h = 300.0

    scores = []
    for idx in indices:
        row = metric_df.iloc[int(idx)]
        ph = row.get("person_height", np.nan)
        try:
            ph = float(ph)
        except Exception:
            ph = np.nan
        if np.isnan(ph) or ph <= 1e-6:
            ph = default_h

        pair_scores = []
        pairs = [
            (row.get("left_shoulder_x", np.nan), row.get("left_wrist_x", np.nan), row.get("left_elbow_x", np.nan)),
            (row.get("right_shoulder_x", np.nan), row.get("right_wrist_x", np.nan), row.get("right_elbow_x", np.nan)),
        ]
        for shoulder_x, wrist_x, elbow_x in pairs:
            val = np.nan
            if not pd.isna(shoulder_x) and not pd.isna(wrist_x):
                val = float(direction) * (float(wrist_x) - float(shoulder_x))
            elif not pd.isna(shoulder_x) and not pd.isna(elbow_x):
                val = float(direction) * (float(elbow_x) - float(shoulder_x))
            if not pd.isna(val):
                pair_scores.append(max(0.0, float(val) / max(float(ph), 1.0)))

        if len(pair_scores) == 0:
            scores.append(np.nan)
        else:
            scores.append(float(np.nanmean(pair_scores)))

    return np.asarray(scores, dtype=np.float32)



# =========================
# 视频关键点提取
# =========================

def collect_video_keypoints(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return [], 30, 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    records = []
    missing = 0
    frame_idx = 0
    tracker = None
    tracker_lost = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_idx += 1

        if tracker is None:
            tracker = PersonTracker(frame.shape)

        keypoints, target_info = extract_keypoints(
            frame,
            tracker=tracker,
            frame_idx=frame_idx,
            return_info=True
        )

        if keypoints is None:
            missing += 1
            tracker_lost += 1
        else:
            records.append({
                "frame": frame_idx,
                "timestamp": frame_idx / fps,
                "keypoints": keypoints,
                "target_info": target_info,
            })

        if frame_idx % 30 == 0 or frame_idx == total_frames:
            progress = frame_idx / max(total_frames, 1) * 100
            print(f"   进度: {frame_idx}/{total_frames} ({progress:.1f}%)", end="\r")

    cap.release()
    print()

    if tracker_lost > 0:
        print(f"   主运动员跟踪丢失帧数: {tracker_lost}")

    return records, fps, total_frames, missing


# =========================
# 原始运动数据
# =========================

def build_raw_df(records):
    rows = []

    for r in records:
        kp = r["keypoints"]
        target_info = r.get("target_info", {})

        right_ankle_y = get_y(kp, 16)
        left_ankle_y = get_y(kp, 15)
        right_hip_y = get_y(kp, 12)
        left_hip_y = get_y(kp, 11)
        right_wrist_y = get_y(kp, 10)
        left_wrist_y = get_y(kp, 9)

        left_shoulder_x = get_x(kp, 5)
        right_shoulder_x = get_x(kp, 6)
        left_elbow_x = get_x(kp, 7)
        right_elbow_x = get_x(kp, 8)
        left_wrist_x = get_x(kp, 9)
        right_wrist_x = get_x(kp, 10)

        # 下肢横向坐标：用于判断落地前是否主动前伸腿。
        left_hip_x = get_x(kp, 11)
        right_hip_x = get_x(kp, 12)
        left_knee_x = get_x(kp, 13)
        right_knee_x = get_x(kp, 14)
        left_ankle_x = get_x(kp, 15)
        right_ankle_x = get_x(kp, 16)

        valid_y = []
        for i in range(kp.shape[0]):
            if kp[i][2] > CONF_THRES:
                valid_y.append(kp[i][1])

        if len(valid_y) >= 3:
            person_height = float(np.nanmax(valid_y) - np.nanmin(valid_y))
        else:
            person_height = np.nan

        foot_y = nanmean_safe([right_ankle_y, left_ankle_y])
        hip_y = nanmean_safe([right_hip_y, left_hip_y])
        wrist_y = nanmean_safe([right_wrist_y, left_wrist_y])

        row = {
            "frame": r["frame"],
            "timestamp": r["timestamp"],
            "right_ankle_y": right_ankle_y,
            "left_ankle_y": left_ankle_y,
            "right_hip_y": right_hip_y,
            "left_hip_y": left_hip_y,
            "right_wrist_y": right_wrist_y,
            "left_wrist_y": left_wrist_y,
            "wrist_y": wrist_y,
            "foot_y": foot_y,
            "hip_y": hip_y,
            "person_height": person_height,
            "left_shoulder_x": left_shoulder_x,
            "right_shoulder_x": right_shoulder_x,
            "left_elbow_x": left_elbow_x,
            "right_elbow_x": right_elbow_x,
            "left_wrist_x": left_wrist_x,
            "right_wrist_x": right_wrist_x,

            "left_hip_x": left_hip_x,
            "right_hip_x": right_hip_x,
            "left_knee_x": left_knee_x,
            "right_knee_x": right_knee_x,
            "left_ankle_x": left_ankle_x,
            "right_ankle_x": right_ankle_x,
        }

        # 写入主运动员跟踪信息，便于后面判断是否选错人/是否出画。
        for k in [
            "target_state",
            "target_score",
            "target_person_idx",
            "target_valid_kpts",
            "target_area_ratio",
            "target_center_x",
            "target_center_y",
            "target_bbox_x1",
            "target_bbox_y1",
            "target_bbox_x2",
            "target_bbox_y2",
            "target_edge",
            "target_track_dist_ratio",
            "target_pred_dist_ratio",
            "target_prev_dist_ratio",
            "target_bbox_iou",
            "target_keypoint_dist_ratio",
            "target_area_change_log",
            "target_background_like",
            "target_missed_frames",
            "target_candidate_count",
        ]:
            row[k] = target_info.get(k, np.nan)

        rows.append(row)

    return pd.DataFrame(rows)


def estimate_ground(raw_df):
    """
    估计地面高度和接地阈值。

    重要修正：
    跳完之后测试者自然走出画面时，脚踝/身体可能贴边或部分出画。
    如果这些帧参与地面估计，ground_y 会被拉偏，导致前面站立帧也被误判成“离地”，
    最后出现预摆/下蹲/起跳被压到第 1、2 帧的严重问题。

    所以地面估计优先使用：
    - 主运动员没有贴边/出画的帧；
    - 有效关键点数量足够的帧；
    - 人体高度有效的帧。
    """
    work_df = raw_df.copy()

    valid_mask = np.ones(len(work_df), dtype=bool)

    if "target_edge" in work_df.columns:
        edge = pd.Series(work_df["target_edge"]).fillna(False).astype(bool).values
        valid_mask &= ~edge

    if "target_valid_kpts" in work_df.columns:
        kpts = pd.to_numeric(work_df["target_valid_kpts"], errors="coerce").fillna(0).values
        valid_mask &= kpts >= 9

    if "person_height" in work_df.columns:
        ph = pd.to_numeric(work_df["person_height"], errors="coerce").values
        valid_mask &= ~np.isnan(ph)
        valid_mask &= ph > 20

    usable_df = work_df.loc[valid_mask].copy()

    # 如果过滤后帧太少，说明视频本身比较极端，再退回原始帧，避免完全无结果。
    if len(usable_df) < max(8, int(len(work_df) * 0.08)):
        usable_df = work_df

    foot_y = pd.to_numeric(usable_df["foot_y"], errors="coerce").dropna()

    if len(foot_y) == 0:
        ground_y = np.nan
    else:
        ground_y = float(np.nanpercentile(foot_y, GROUND_PERCENTILE))

    person_height = pd.to_numeric(usable_df["person_height"], errors="coerce").dropna()

    if len(person_height) == 0:
        zero_threshold = GROUND_ZERO_MIN_PX
    else:
        median_height = float(np.nanmedian(person_height))
        zero_threshold = max(GROUND_ZERO_MIN_PX, median_height * GROUND_ZERO_RATIO)

    return ground_y, zero_threshold


# =========================
# 每帧角度和离地高度
# =========================

def compute_metrics(kp, ground_y, zero_threshold):
    data = {}

    visible_side = choose_visible_side(kp)
    data["可见侧"] = visible_side

    # 基础三点角度：膝、踝、真肩角、肘角
    for name, idxs in jump_angles.items():
        data[name] = calculate_angle_by_idxs(kp, idxs)

    # 髋角：不再死绑右肩/左肩。优先同侧肩，缺失时用肩中心或对侧肩兜底。
    right_hip_angle, right_hip_source = calculate_hip_angle_flexible(kp, "右")
    left_hip_angle, left_hip_source = calculate_hip_angle_flexible(kp, "左")
    data["右髋角度"] = right_hip_angle
    data["左髋角度"] = left_hip_angle
    data["右髋角度来源"] = right_hip_source
    data["左髋角度来源"] = left_hip_source

    if visible_side == "右":
        data["可见侧膝角度"] = data.get("右膝角度", np.nan)
        data["可见侧髋角度"] = data.get("右髋角度", np.nan)
    elif visible_side == "左":
        data["可见侧膝角度"] = data.get("左膝角度", np.nan)
        data["可见侧髋角度"] = data.get("左髋角度", np.nan)
    else:
        data["可见侧膝角度"] = np.nan
        data["可见侧髋角度"] = np.nan

    # 身体前倾：改成真正的躯干线相对竖直方向夹角，不再等同于右髋角度。
    center_lean = calculate_center_torso_lean(kp)
    right_lean = calculate_side_torso_lean(kp, "右")
    left_lean = calculate_side_torso_lean(kp, "左")

    if visible_side == "右":
        visible_lean = right_lean
    elif visible_side == "左":
        visible_lean = left_lean
    else:
        visible_lean = np.nan

    data["肩中心躯干前倾"] = center_lean
    data["可见侧躯干前倾"] = visible_lean

    if not np.isnan(center_lean):
        data["身体前倾"] = center_lean
        data["身体前倾来源"] = "肩中心-髋中心"
    elif not np.isnan(visible_lean):
        data["身体前倾"] = visible_lean
        data["身体前倾来源"] = "可见侧肩-髋"
    else:
        data["身体前倾"] = np.nan
        data["身体前倾来源"] = "缺失"

    right_ankle_y = get_y(kp, 16)
    left_ankle_y = get_y(kp, 15)

    if np.isnan(ground_y):
        right_h = np.nan
        left_h = np.nan
    else:
        right_h = ground_y - right_ankle_y if not np.isnan(right_ankle_y) else np.nan
        left_h = ground_y - left_ankle_y if not np.isnan(left_ankle_y) else np.nan

        if not np.isnan(right_h):
            right_h = max(right_h, 0.0)
            if right_h < zero_threshold:
                right_h = 0.0

        if not np.isnan(left_h):
            left_h = max(left_h, 0.0)
            if left_h < zero_threshold:
                left_h = 0.0

    data["右脚离地"] = right_h
    data["左脚离地"] = left_h

    if np.isnan(right_h) and np.isnan(left_h):
        data["双脚最低离地"] = np.nan
    elif np.isnan(right_h):
        data["双脚最低离地"] = left_h
    elif np.isnan(left_h):
        data["双脚最低离地"] = right_h
    else:
        data["双脚最低离地"] = min(right_h, left_h)

    return data


def build_metric_df(records, raw_df, ground_y, zero_threshold):
    rows = []

    for i, r in enumerate(records):
        kp = r["keypoints"]

        row = compute_metrics(kp, ground_y, zero_threshold)
        row["frame"] = r["frame"]
        row["timestamp"] = r["timestamp"]
        row["hip_y"] = raw_df.loc[i, "hip_y"]
        row["foot_y"] = raw_df.loc[i, "foot_y"]
        row["right_ankle_y"] = raw_df.loc[i, "right_ankle_y"] if "right_ankle_y" in raw_df.columns else np.nan
        row["left_ankle_y"] = raw_df.loc[i, "left_ankle_y"] if "left_ankle_y" in raw_df.columns else np.nan
        row["right_wrist_y"] = raw_df.loc[i, "right_wrist_y"]
        row["left_wrist_y"] = raw_df.loc[i, "left_wrist_y"]
        row["wrist_y"] = raw_df.loc[i, "wrist_y"]
        row["person_height"] = raw_df.loc[i, "person_height"]
        row["left_shoulder_x"] = raw_df.loc[i, "left_shoulder_x"]
        row["right_shoulder_x"] = raw_df.loc[i, "right_shoulder_x"]
        row["left_elbow_x"] = raw_df.loc[i, "left_elbow_x"]
        row["right_elbow_x"] = raw_df.loc[i, "right_elbow_x"]
        row["left_wrist_x"] = raw_df.loc[i, "left_wrist_x"]
        row["right_wrist_x"] = raw_df.loc[i, "right_wrist_x"]

        for x_col in [
            "left_hip_x", "right_hip_x",
            "left_knee_x", "right_knee_x",
            "left_ankle_x", "right_ankle_x",
        ]:
            row[x_col] = raw_df.loc[i, x_col] if x_col in raw_df.columns else np.nan
        row["ground_y"] = ground_y
        row["zero_threshold"] = zero_threshold

        # 主运动员跟踪状态
        for k in [
            "target_state",
            "target_score",
            "target_person_idx",
            "target_valid_kpts",
            "target_area_ratio",
            "target_center_x",
            "target_center_y",
            "target_bbox_x1",
            "target_bbox_y1",
            "target_bbox_x2",
            "target_bbox_y2",
            "target_edge",
            "target_track_dist_ratio",
        ]:
            if k in raw_df.columns:
                row[k] = raw_df.loc[i, k]
            else:
                row[k] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


# =========================
# 腾空段、触地、落地缓冲检测
# =========================

def get_person_height(metric_df):
    s = metric_df["person_height"].dropna()
    if len(s) == 0:
        return 300.0
    return float(np.nanmedian(s))


def _get_jump_axis_from_mat_config_for_event():
    """
    读取 mat_config.json 中 0cm -> known_line 的方向，作为正式跳远前进方向。
    返回 axis_unit；如果没有标定，返回 None。
    """
    try:
        cfg = load_mat_config()
        if cfg is None:
            return None
        zero = cfg.get("zero_line", {})
        known = cfg.get("known_line", {})
        if not zero or not known:
            return None
        zc = (np.array([float(zero["left"]["x"]), float(zero["left"]["y"])], dtype=np.float32)
              + np.array([float(zero["right"]["x"]), float(zero["right"]["y"])], dtype=np.float32)) / 2.0
        kc = (np.array([float(known["left"]["x"]), float(known["left"]["y"])], dtype=np.float32)
              + np.array([float(known["right"]["x"]), float(known["right"]["y"])], dtype=np.float32)) / 2.0
        axis = kc - zc
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-6:
            return None
        return axis / norm
    except Exception:
        return None


def _get_body_center_xy(metric_df):
    """优先用主运动员跟踪中心；缺失时用髋/肩/脚踝中心兜底。"""
    n = len(metric_df)
    x = np.full(n, np.nan, dtype=np.float32)
    y = np.full(n, np.nan, dtype=np.float32)

    if "target_center_x" in metric_df.columns:
        x = pd.to_numeric(metric_df["target_center_x"], errors="coerce").values.astype(np.float32)
    if "target_center_y" in metric_df.columns:
        y = pd.to_numeric(metric_df["target_center_y"], errors="coerce").values.astype(np.float32)

    # 缺失时用髋中心兜底。
    if np.all(np.isnan(x)) or np.all(np.isnan(y)):
        candidates_x, candidates_y = [], []
        for a, b in [("left_hip_x", "right_hip_x"), ("left_ankle_x", "right_ankle_x"), ("left_shoulder_x", "right_shoulder_x")]:
            if a in metric_df.columns and b in metric_df.columns:
                candidates_x.append(np.nanmean(np.vstack([
                    pd.to_numeric(metric_df[a], errors="coerce").values,
                    pd.to_numeric(metric_df[b], errors="coerce").values,
                ]), axis=0))
        for a, b in [("left_hip_y", "right_hip_y"), ("left_ankle_y", "right_ankle_y"), ("left_shoulder_y", "right_shoulder_y")]:
            if a in metric_df.columns and b in metric_df.columns:
                candidates_y.append(np.nanmean(np.vstack([
                    pd.to_numeric(metric_df[a], errors="coerce").values,
                    pd.to_numeric(metric_df[b], errors="coerce").values,
                ]), axis=0))
        if candidates_x:
            x2 = np.nanmedian(np.vstack(candidates_x), axis=0).astype(np.float32)
            x[np.isnan(x)] = x2[np.isnan(x)]
        if candidates_y:
            y2 = np.nanmedian(np.vstack(candidates_y), axis=0).astype(np.float32)
            y[np.isnan(y)] = y2[np.isnan(y)]

    # 少量缺失插值。
    try:
        x = pd.Series(x).interpolate(limit_direction="both").values.astype(np.float32)
        y = pd.Series(y).interpolate(limit_direction="both").values.astype(np.float32)
    except Exception:
        pass
    return x, y


def _detect_large_motion_after_detected_landing(metric_df, keyframes, fps):
    """
    v43：检测“落地帧选早了”的情况。

    典型现象：
    - 系统把起跳前的下蹲/摆臂误判成起跳和落地；
    - 但在这个“落地帧”之后，人物又出现一次明显腾空并向前移动；
    - 这种情况下会导致距离测量落在起跳线附近，成绩变成 0.00 米。

    返回：
        (is_wrong, reason)
    """
    try:
        if metric_df is None or len(metric_df) < 12 or not keyframes:
            return False, ""

        fps = max(float(fps), 1.0)
        land_i = clamp_idx(keyframes.get("落地", len(metric_df) - 1), len(metric_df))
        land_frame = int(metric_df.loc[land_i, "frame"]) if "frame" in metric_df.columns else land_i

        # 落地后最多看 1.45 秒，寻找是否还有真正的大幅前进 + 腾空。
        future_start = min(len(metric_df) - 1, land_i + max(2, int(round(fps * 0.08))))
        future_end = min(len(metric_df) - 1, land_i + max(8, int(round(fps * 1.45))))
        if future_end <= future_start + 3:
            return False, ""

        person_height = get_person_height(metric_df)
        if pd.isna(person_height) or person_height <= 1:
            person_height = 300.0

        cx, cy = _get_body_center_xy(metric_df)
        axis = _get_jump_axis_from_mat_config_for_event()
        if axis is not None and not np.all(np.isnan(cy)):
            proj = cx * float(axis[0]) + cy * float(axis[1])
        else:
            proj = cx.copy()

        try:
            proj = smooth_series(proj, max(3, int(round(float(fps) * 0.08)))).values
        except Exception:
            pass

        if np.all(np.isnan(proj)):
            return False, ""

        base = float(proj[land_i])
        future_proj = proj[future_start:future_end + 1]
        future_proj = future_proj[~np.isnan(future_proj)]
        if len(future_proj) < 3 or np.isnan(base):
            return False, ""

        # 未来相对当前“落地帧”的最大水平位移。
        future_motion = float(np.nanmax(np.abs(future_proj - base)))

        min_motion_px = max(65.0, float(person_height) * 0.22)

        # 检测未来是否仍有明显腾空。
        future_df = metric_df.iloc[future_start:future_end + 1].copy()
        if "双脚最低离地" in future_df.columns:
            foot_air = pd.to_numeric(future_df["双脚最低离地"], errors="coerce").values
            max_future_air = float(np.nanmax(foot_air)) if np.any(~np.isnan(foot_air)) else 0.0
        else:
            max_future_air = 0.0

        if "zero_threshold" in metric_df.columns:
            zt_vals = pd.to_numeric(metric_df["zero_threshold"], errors="coerce").dropna()
            zt = float(zt_vals.median()) if len(zt_vals) else 8.0
        else:
            zt = 8.0

        min_air_px = max(8.0, float(zt) * 1.15)

        if future_motion >= min_motion_px and max_future_air >= min_air_px:
            return True, (
                f"v43检测到落地后仍有明显前进和腾空："
                f"落地帧{land_frame}后位移{future_motion:.1f}px，腾空{max_future_air:.1f}px，"
                f"疑似把起跳前摆动误判为落地"
            )

    except Exception as e:
        return False, f"v43落地后运动检查失败: {e}"

    return False, ""


def _evaluate_air_run_forward_motion(metric_df, start_i, end_i, fps, person_height):
    """
    评估某个腾空候选段是否真的产生了“向前跳”的水平位移。
    返回 info：forward_px 越大越像真实跳远。
    """
    n = len(metric_df)
    axis = _get_jump_axis_from_mat_config_for_event()
    cx, cy = _get_body_center_xy(metric_df)

    if axis is not None and not np.all(np.isnan(cy)):
        proj = cx * float(axis[0]) + cy * float(axis[1])
        method = "mat_axis_projection"
    else:
        # 没有标定时只能用屏幕 x 方向的绝对位移。
        proj = cx.copy()
        method = "screen_x_abs"

    if np.all(np.isnan(proj)):
        return {
            "method": "no_center",
            "forward_px": 0.0,
            "abs_forward_px": 0.0,
            "pre_pos": np.nan,
            "post_pos": np.nan,
            "min_required_px": np.nan,
            "is_valid": False,
            "is_relaxed_valid": False,
        }

    proj = smooth_series(proj, max(3, int(round(float(fps) * 0.08)))).values

    pre_w = max(2, int(round(float(fps) * VALID_JUMP_PRE_WINDOW_SECONDS)))
    post_delay = max(1, int(round(float(fps) * VALID_JUMP_POST_START_SECONDS)))
    look = max(post_delay + 2, int(round(float(fps) * VALID_JUMP_LOOKAHEAD_SECONDS)))

    pre_s = max(0, int(start_i) - pre_w)
    pre_e = max(pre_s, int(start_i) - 1)
    post_s = min(n - 1, int(end_i) + post_delay)
    post_e = min(n - 1, int(start_i) + look)
    if post_e < post_s:
        post_s = min(n - 1, int(end_i))
        post_e = min(n - 1, int(end_i) + max(2, int(round(float(fps) * 0.20))))

    pre_vals = proj[pre_s:pre_e + 1]
    post_vals = proj[post_s:post_e + 1]
    pre_vals = pre_vals[~np.isnan(pre_vals)]
    post_vals = post_vals[~np.isnan(post_vals)]

    if len(pre_vals) == 0 or len(post_vals) == 0:
        return {
            "method": method + "_insufficient_window",
            "forward_px": 0.0,
            "abs_forward_px": 0.0,
            "pre_pos": np.nan,
            "post_pos": np.nan,
            "min_required_px": np.nan,
            "is_valid": False,
            "is_relaxed_valid": False,
        }

    pre_pos = float(np.nanmedian(pre_vals))

    if axis is not None:
        # 已知 0cm -> 终点线方向，必须沿垫子前进方向变大。
        # 用后窗口的较大分位数，而不是最后一帧，避免少量丢帧/抖动。
        post_pos = float(np.nanpercentile(post_vals, 75))
        forward = post_pos - pre_pos
        abs_forward = abs(forward)
    else:
        # 没有标定时不知道左右方向，只能看绝对位移。
        p25 = float(np.nanpercentile(post_vals, 25))
        p75 = float(np.nanpercentile(post_vals, 75))
        if abs(p75 - pre_pos) >= abs(p25 - pre_pos):
            post_pos = p75
        else:
            post_pos = p25
        forward = abs(post_pos - pre_pos)
        abs_forward = forward

    min_required = max(float(VALID_JUMP_MIN_FORWARD_PX), float(person_height) * float(VALID_JUMP_MIN_FORWARD_PERSON_RATIO))
    relaxed_required = min_required * float(VALID_JUMP_RELAX_RATIO)

    return {
        "method": method,
        "forward_px": float(forward),
        "abs_forward_px": float(abs_forward),
        "pre_pos": float(pre_pos),
        "post_pos": float(post_pos),
        "min_required_px": float(min_required),
        "is_valid": bool(forward >= min_required if axis is not None else abs_forward >= min_required),
        "is_relaxed_valid": bool(forward >= relaxed_required if axis is not None else abs_forward >= relaxed_required),
    }


def detect_air_phase(metric_df, fps, zero_threshold):
    """
    连续帧版腾空段检测 + v25 有效水平位移校验。

    新增核心逻辑：
    1. 先找所有脚离地候选段；
    2. 每个候选段都检查起跳后人体中心是否沿 0cm -> 终点线方向明显前移；
    3. 优先选择第一个“有明显前移”的腾空段；
    4. 如果没有明显前移，选择前移最大的候选段并降低可靠性，避免把原地踮脚当完整跳远。
    """
    n = len(metric_df)

    default_info = {
        "有效跳远校验": "未执行",
        "有效跳远校验方法": "none",
        "有效跳远位移px": np.nan,
        "有效跳远最低要求px": np.nan,
        "有效跳远说明": "",
    }

    if n == 0 or "双脚最低离地" not in metric_df.columns:
        return 0, 0, 0, 0.0, float(zero_threshold), False, default_info

    foot_h_s = smooth_series(metric_df["双脚最低离地"], fps * SMOOTH_FOOT_SECONDS).values

    if np.all(np.isnan(foot_h_s)):
        return 0, 0, 0, 0.0, float(zero_threshold), False, default_info

    valid_for_air = np.ones(n, dtype=bool)

    if "target_valid_kpts" in metric_df.columns:
        kpts = pd.to_numeric(metric_df["target_valid_kpts"], errors="coerce").fillna(0).values
        valid_for_air &= kpts >= 8

    valid_foot = foot_h_s[valid_for_air & ~np.isnan(foot_h_s)]
    if len(valid_foot) >= 3:
        max_h = float(np.nanmax(valid_foot))
        valid_indices = np.where(valid_for_air & ~np.isnan(foot_h_s))[0]
        rough_flight_idx = int(valid_indices[int(np.nanargmax(foot_h_s[valid_indices]))])
    else:
        max_h = float(np.nanmax(foot_h_s))
        rough_flight_idx = int(np.nanargmax(foot_h_s))

    air_threshold = max(float(zero_threshold), max_h * AIR_THRESHOLD_MAXH_RATIO)
    air_mask = (foot_h_s > air_threshold) & valid_for_air

    min_air_frames = max(2, int(round(fps * MIN_AIR_DURATION)))
    runs = find_true_runs(air_mask, min_air_frames)

    person_height = get_person_height(metric_df)
    contact_threshold = max(float(zero_threshold), max_h * CONTACT_THRESHOLD_MAXH_RATIO)
    pre_contact_frames = max(2, int(round(float(fps) * 0.18)))

    if len(runs) == 0:
        air_start = max(0, rough_flight_idx - 1)
        air_end = min(n - 1, rough_flight_idx + 1)
        motion_info = _evaluate_air_run_forward_motion(metric_df, air_start, air_end, fps, person_height)
        info = {
            "有效跳远校验": "无完整腾空段",
            "有效跳远校验方法": motion_info.get("method", "no_runs"),
            "有效跳远位移px": float(motion_info.get("forward_px", 0.0)),
            "有效跳远最低要求px": float(motion_info.get("min_required_px", np.nan)),
            "有效跳远说明": "未找到连续腾空段，使用最高脚离地帧兜底；该结果可靠性较低",
        }
        return int(air_start), int(air_end), int(rough_flight_idx), max_h, float(air_threshold), False, info

    candidates = []
    for start_i, end_i in runs:
        seg = foot_h_s[start_i:end_i + 1]
        if len(seg) == 0 or np.all(np.isnan(seg)):
            continue

        local_max = float(np.nanmax(seg))
        if local_max < max(float(zero_threshold) * 1.25, air_threshold * 0.85):
            continue

        pre_start = max(0, start_i - pre_contact_frames)
        pre = foot_h_s[pre_start:start_i]
        if len(pre) == 0 or np.all(np.isnan(pre)):
            pre_contact_ratio = 1.0
        else:
            pre_contact_ratio = float(np.nanmean(pre <= contact_threshold))

        pre_contact_ok = bool(pre_contact_ratio >= 0.30 or start_i <= pre_contact_frames)
        motion_info = _evaluate_air_run_forward_motion(metric_df, start_i, end_i, fps, person_height)

        candidates.append({
            "run": (int(start_i), int(end_i)),
            "local_max": float(local_max),
            "pre_contact_ratio": float(pre_contact_ratio),
            "pre_contact_ok": pre_contact_ok,
            "motion": motion_info,
            "score": float(motion_info.get("forward_px", 0.0)) + 0.08 * float(local_max) + (12.0 if pre_contact_ok else 0.0),
        })

    if not candidates:
        start_i, end_i = runs[0]
        chosen = {"run": (int(start_i), int(end_i)), "motion": _evaluate_air_run_forward_motion(metric_df, start_i, end_i, fps, person_height), "pre_contact_ok": False}
        reliable_air = False
        valid_note = "所有腾空候选质量都较低，使用第一个候选兜底"
    else:
        # v46：优先选择“起跳前脚还在 0cm 起跳线附近”的第一段腾空。
        # 落地后二次蹦跳通常发生在远离 0cm 的位置，因此会被排除。
        zero_air_candidates = []
        zero_air_debug = []
        if FIRST_JUMP_LOCK_ENABLE:
            for c in candidates:
                s0 = int(c["run"][0])
                check_idx = max(0, s0 - max(1, int(round(float(fps) * 0.06))))
                ok_zero, abs_cm, zmsg = _v46_is_near_zero_start(
                    metric_df, check_idx, fps, FIRST_JUMP_AIR_ZERO_TOLERANCE_CM
                )
                c["zero_start_abs_cm"] = abs_cm
                zero_air_debug.append(f"{s0}:{abs_cm:.1f}" if not np.isnan(_zero_check_safe_float(abs_cm)) else f"{s0}:nan")
                if ok_zero:
                    zero_air_candidates.append(c)

        strict = [c for c in candidates if c["pre_contact_ok"] and c["motion"].get("is_valid", False)]
        relaxed = [c for c in candidates if c["pre_contact_ok"] and c["motion"].get("is_relaxed_valid", False)]

        zero_strict = [c for c in zero_air_candidates if c["pre_contact_ok"] and c["motion"].get("is_valid", False)]
        zero_relaxed = [c for c in zero_air_candidates if c["pre_contact_ok"] and c["motion"].get("is_relaxed_valid", False)]

        if zero_strict:
            chosen = sorted(zero_strict, key=lambda c: int(c["run"][0]))[0]
            reliable_air = True
            valid_note = (
                "v46已锁定起跳线附近的第一段有效腾空，忽略落地后二次蹦跳/调整步；"
                f"候选zero_abs={','.join(zero_air_debug[:8])}"
            )
        elif zero_relaxed:
            chosen = sorted(zero_relaxed, key=lambda c: int(c["run"][0]))[0]
            reliable_air = True
            valid_note = (
                "v46已锁定起跳线附近的第一段放宽有效腾空，忽略落地后二次蹦跳/调整步；"
                f"候选zero_abs={','.join(zero_air_debug[:8])}"
            )
        elif zero_air_candidates:
            # v64：如果 0cm 附近有多个腾空候选，但都没通过有效位移校验，
            # 不再固定采用第一段。第一段常是起跳前踮脚/摆臂小动作，真正跳跃在后面；
            # 此时仍限制在 0cm 起跳线附近候选内，但选后续前移得分最大的那段。
            chosen = sorted(zero_air_candidates, key=lambda c: c.get("score", 0.0), reverse=True)[0]
            reliable_air = bool(chosen.get("motion", {}).get("is_valid", False) or chosen.get("motion", {}).get("is_relaxed_valid", False))
            valid_note = (
                "v64未找到严格有效的0cm腾空段，已在起跳线附近候选中采用前移得分最大的腾空段，避免起跳前小动作抢占；"
                f"候选zero_abs={','.join(zero_air_debug[:8])}"
            )
        elif strict:
            chosen = sorted(strict, key=lambda c: c["score"], reverse=True)[0]
            reliable_air = True
            valid_note = (
                "v46未找到0cm腾空段，沿用通过有效水平位移校验的最高得分腾空段；"
                f"候选zero_abs={','.join(zero_air_debug[:8])}"
            )
        elif relaxed:
            chosen = sorted(relaxed, key=lambda c: c["score"], reverse=True)[0]
            reliable_air = True
            valid_note = (
                "v46未找到0cm腾空段，沿用放宽通过的最高得分腾空段；"
                f"候选zero_abs={','.join(zero_air_debug[:8])}"
            )
        else:
            # 不要固定选第一段，改为选“后续前移最大”的段，避免起跳前原地踮脚抢占腾空。
            chosen = sorted(candidates, key=lambda c: c["score"], reverse=True)[0]
            reliable_air = False
            valid_note = "没有候选段达到有效水平位移要求，选择前移最大的候选段并降低可靠性；可能是原地试跳或起跳前小动作"

    air_start, air_end = chosen["run"]
    chosen_motion = chosen.get("motion", {})

    indices = np.arange(air_start, air_end + 1)
    foot_seg = foot_h_s[indices]
    hip_y_s = smooth_metric_column(metric_df, "hip_y", fps, SMOOTH_HIP_SECONDS)
    hip_seg = hip_y_s[indices]

    local_max_foot = float(np.nanmax(foot_seg)) if not np.all(np.isnan(foot_seg)) else max_h
    foot_candidate_threshold = max(float(zero_threshold), local_max_foot * FLIGHT_FOOT_CANDIDATE_RATIO)
    candidate_mask = foot_seg >= foot_candidate_threshold

    candidate_runs = find_true_runs(candidate_mask, continuous_run_len(fps, 0.04, 2))
    if len(candidate_runs) == 0:
        candidate_mask = np.ones(len(indices), dtype=bool)

    candidate_indices = indices[candidate_mask]
    candidate_foot = foot_h_s[candidate_indices]
    candidate_hip = hip_y_s[candidate_indices]

    foot_score = normalize_array_score(candidate_foot, higher_better=True)
    hip_score = normalize_array_score(candidate_hip, higher_better=False)

    if air_end > air_start:
        mid = (air_start + air_end) / 2.0
        half = max((air_end - air_start) / 2.0, 1.0)
        middle_score = 1.0 - np.abs(candidate_indices - mid) / half
        middle_score = np.clip(middle_score, 0.0, 1.0)
    else:
        middle_score = np.ones(len(candidate_indices), dtype=np.float32)

    final_score = (
        FLIGHT_HIP_WEIGHT * hip_score
        + FLIGHT_FOOT_WEIGHT * foot_score
        + FLIGHT_MIDDLE_WEIGHT * middle_score
    )

    if len(candidate_indices) == 0 or np.all(np.isnan(final_score)):
        flight_idx = int((air_start + air_end) / 2)
    else:
        flight_idx = int(candidate_indices[int(np.nanargmax(final_score))])

    # 如果因为没有通过有效位移校验而可靠性降低，仍保留 max_h，便于报告/日志判断。
    air_info = {
        "有效跳远校验": "通过" if chosen_motion.get("is_valid", False) else ("放宽通过" if chosen_motion.get("is_relaxed_valid", False) else "未通过"),
        "有效跳远校验方法": chosen_motion.get("method", "unknown"),
        "有效跳远位移px": float(chosen_motion.get("forward_px", np.nan)),
        "有效跳远最低要求px": float(chosen_motion.get("min_required_px", np.nan)),
        "有效跳远起跳前位置": float(chosen_motion.get("pre_pos", np.nan)),
        "有效跳远起跳后位置": float(chosen_motion.get("post_pos", np.nan)),
        "有效跳远候选段数": int(len(runs)),
        "有效跳远采用候选起始索引": int(air_start),
        "有效跳远采用候选结束索引": int(air_end),
        "有效跳远说明": valid_note,
    }

    return int(air_start), int(air_end), int(flight_idx), max_h, float(air_threshold), bool(reliable_air), air_info

def detect_preswing_frame(metric_df, fps, zero_threshold, takeoff_idx, max_h):
    """
    连续帧版预摆：
    先在起跳前短窗口里找“脚接近地面 + 手臂连续后摆/下蹲蓄力”的连续片段，
    再从该片段中选手臂后摆和下蹲蓄力综合分最高的一帧作为代表预摆帧。
    """
    n = len(metric_df)
    if n == 0:
        return 0, {
            "预摆判定方法": "empty_metric_df",
            "预摆说明": "没有有效运动数据"
        }

    takeoff_idx = clamp_idx(takeoff_idx, n)
    hip_y_s = smooth_metric_column(metric_df, "hip_y", fps, 0.08)
    foot_h_s = smooth_metric_column(metric_df, "双脚最低离地", fps, SMOOTH_FOOT_SECONDS)
    knee_s = smooth_metric_column(metric_df, "可见侧膝角度", fps, 0.08)

    if np.all(np.isnan(knee_s)):
        right_knee = smooth_metric_column(metric_df, "右膝角度", fps, 0.08)
        left_knee = smooth_metric_column(metric_df, "左膝角度", fps, 0.08)
        knee_s = np.nanmean(np.vstack([right_knee, left_knee]), axis=0)

    gap_frames = max(1, int(round(fps * PRE_SWING_END_BEFORE_TAKEOFF_SECONDS)))
    search_end = clamp_idx(takeoff_idx - gap_frames, n)
    search_start = clamp_idx(takeoff_idx - int(round(fps * PRE_SWING_REWIND_SECONDS)), n)

    if search_end < search_start:
        search_start = 0
        search_end = max(0, takeoff_idx - 1)

    min_gap_frames = max(1, int(round(fps * PRE_SWING_MIN_VALID_GAP_SECONDS)))
    reliability = "高"
    if takeoff_idx - search_start < min_gap_frames:
        reliability = "低"

    indices = np.arange(search_start, search_end + 1)
    if len(indices) == 0:
        fallback = max(0, takeoff_idx - 1)
        return clamp_idx(fallback, n), {
            "预摆判定方法": "fallback_no_preswing_window",
            "预摆说明": "起跳太靠前，找不到足够的起跳前准备动作；建议检查视频是否从准备阶段开始拍摄",
            "预摆可靠性": "低",
            "预摆搜索起始索引": int(search_start),
            "预摆搜索结束索引": int(search_end),
        }

    near_ground_threshold = max(float(zero_threshold) * 1.50, float(max_h) * PRE_SWING_NEAR_GROUND_MAXH_RATIO)
    foot_seg = foot_h_s[indices]
    hip_seg = hip_y_s[indices]
    knee_seg = knee_s[indices]

    near_ground = foot_seg <= near_ground_threshold
    if np.all(np.isnan(foot_seg)) or not np.any(near_ground):
        near_ground = np.ones(len(indices), dtype=bool)
        method_suffix = "all_window"
    else:
        near_ground = np.nan_to_num(near_ground, nan=False).astype(bool)
        method_suffix = "near_ground"

    direction = get_jump_direction(metric_df)
    arm_back_raw = calculate_arm_back_raw_scores(metric_df, indices, direction)
    arm_available = np.any(~np.isnan(arm_back_raw))
    arm_back_score = normalize_array_score(arm_back_raw, higher_better=True)

    # 下蹲蓄力：髋部更低、膝角更小，更像准备阶段。
    crouch_hip_score = normalize_array_score(hip_seg, higher_better=True)      # 图像 y 越大，髋越低
    crouch_knee_score = normalize_array_score(knee_seg, higher_better=False)   # 膝角越小，蹲得越深
    crouch_score = 0.55 * crouch_hip_score + 0.45 * crouch_knee_score

    if len(indices) > 1:
        # 预摆一般应早于起跳上摆，因此给窗口前半段一点加分，避免选到手臂已经上摆的帧。
        early_score = 1.0 - np.arange(len(indices), dtype=np.float32) / max(len(indices) - 1, 1)
    else:
        early_score = np.ones(len(indices), dtype=np.float32)

    if arm_available and float(np.nanmax(arm_back_raw)) >= PRE_SWING_ARM_BACK_MIN_SCORE:
        final_score = (
            PRE_SWING_ARM_BACK_WEIGHT * arm_back_score
            + PRE_SWING_CROUCH_WEIGHT * crouch_score
            + PRE_SWING_EARLY_WEIGHT * early_score
        )
        arm_good = (arm_back_raw >= PRE_SWING_ARM_BACK_MIN_SCORE) | (arm_back_score >= 0.45)
        crouch_good = crouch_score >= 0.20
        valid_mask = near_ground & arm_good & crouch_good
        method_base = "continuous_arm_back_crouch_preswing"
        note = "在起跳前短窗口内，选择手臂连续后摆、身体下蹲蓄力最明显的预摆帧"
    else:
        final_score = 0.75 * crouch_score + 0.25 * early_score
        valid_mask = near_ground & (crouch_score >= 0.35)
        method_base = "continuous_crouch_preswing"
        note = "手臂后摆信号不足，改用连续下蹲蓄力最明显的准备帧作为预摆"

    run_len = continuous_run_len(fps, 0.06, 2)
    runs = find_true_runs(valid_mask, run_len)

    if len(runs) == 0:
        # 放宽阈值再找一次，仍然要求接近地面。
        relaxed_mask = near_ground & (final_score >= np.nanpercentile(final_score, 45) if len(final_score) > 0 else near_ground)
        runs = find_true_runs(np.asarray(relaxed_mask, dtype=bool), 1)
        method_base += "_relaxed"
        reliability = "中" if reliability == "高" else reliability

    if len(runs) > 0:
        pre_idx = choose_best_from_runs(runs, indices, final_score, prefer="best")
        method = f"{method_base}_{method_suffix}"
    else:
        if len(final_score) > 0 and not np.all(np.isnan(final_score)):
            pre_idx = int(indices[int(np.nanargmax(final_score))])
        else:
            pre_idx = int(indices[-1])
        method = f"single_best_fallback_{method_suffix}"
        note += "；未形成稳定连续片段，已退回到窗口内综合分最高帧"
        reliability = "低"

    pre_idx = clamp_idx(pre_idx, n)

    if pre_idx >= takeoff_idx:
        pre_idx = max(0, takeoff_idx - 1)
        method = "force_before_takeoff"
        note = "预摆帧异常晚，已强制放到起跳前"
        reliability = "低"

    pre_height = foot_h_s[pre_idx] if 0 <= pre_idx < len(foot_h_s) else np.nan

    if takeoff_idx - pre_idx <= max(2, int(round(fps * 0.08))):
        reliability = "低"
        note += "；预摆和起跳间隔过短，视频可能缺少完整准备阶段"

    return int(pre_idx), {
        "预摆判定方法": method,
        "预摆说明": note,
        "预摆可靠性": reliability,
        "预摆搜索起始索引": int(search_start),
        "预摆搜索结束索引": int(search_end),
        "预摆接近地面阈值": float(near_ground_threshold),
        "预摆连续帧最小长度": int(run_len),
        "预摆帧双脚最低离地": float(pre_height) if not np.isnan(pre_height) else np.nan,
        "预摆与起跳间隔帧数": int(takeoff_idx - pre_idx),
    }


def detect_takeoff_frame(metric_df, fps, zero_threshold, air_start, flight_idx, max_h, reliable_air):
    """
    连续帧版起跳：
    在明显腾空前的短窗口内，先找“连续接近地面 + 膝髋已经伸展”的片段，
    再取该片段最后一帧，表示最后蹬地/即将离地。
    """
    n = len(metric_df)
    if n == 0:
        return 0, {
            "起跳判定方法": "empty_metric_df",
            "起跳说明": "没有有效运动数据"
        }

    foot_h_s = smooth_metric_column(metric_df, "双脚最低离地", fps, SMOOTH_FOOT_SECONDS)

    if np.all(np.isnan(foot_h_s)):
        fallback = max(0, int(flight_idx) - int(fps * 0.20))
        return clamp_idx(fallback, n), {
            "起跳判定方法": "fallback_no_foot_height",
            "起跳说明": "脚部高度为空，使用腾空最高点前约0.20秒作为起跳帧"
        }

    knee_s = smooth_metric_column(metric_df, "可见侧膝角度", fps, 0.05)
    hip_s = smooth_metric_column(metric_df, "可见侧髋角度", fps, 0.05)

    if np.all(np.isnan(knee_s)):
        right_knee = smooth_metric_column(metric_df, "右膝角度", fps, 0.05)
        left_knee = smooth_metric_column(metric_df, "左膝角度", fps, 0.05)
        knee_s = np.nanmean(np.vstack([right_knee, left_knee]), axis=0)

    if np.all(np.isnan(hip_s)):
        right_hip = smooth_metric_column(metric_df, "右髋角度", fps, 0.05)
        left_hip = smooth_metric_column(metric_df, "左髋角度", fps, 0.05)
        hip_s = np.nanmean(np.vstack([right_hip, left_hip]), axis=0)

    if reliable_air:
        ref_idx = clamp_idx(air_start, n)
    else:
        ref_idx = clamp_idx(int(flight_idx) - int(fps * 0.12), n)

    max_takeoff_idx = clamp_idx(int(flight_idx) - max(TAKEOFF_MIN_BEFORE_FLIGHT, int(fps * 0.03)), n)
    ref_idx = min(ref_idx, max_takeoff_idx)

    search_end = clamp_idx(ref_idx - 1, n)
    search_start = clamp_idx(ref_idx - int(round(fps * TAKEOFF_REWIND_SECONDS)), n)
    if search_end < search_start:
        search_start = max(0, search_end)

    contact_threshold = max(float(zero_threshold), float(max_h) * TAKEOFF_CONTACT_MAXH_RATIO)
    near_ground_threshold = max(float(zero_threshold) * 1.35, float(max_h) * TAKEOFF_NEAR_GROUND_MAXH_RATIO)
    lift_threshold = max(float(zero_threshold) * 1.15, float(max_h) * TAKEOFF_LIFT_MAXH_RATIO)

    window_indices = np.arange(search_start, search_end + 1)
    window_foot = foot_h_s[window_indices]
    window_knee = knee_s[window_indices]
    window_hip = hip_s[window_indices]

    method = ""
    note = ""
    compression_knee = np.nan
    compression_hip = np.nan
    takeoff_extension_knee = np.nan
    takeoff_extension_hip = np.nan
    run_len = continuous_run_len(fps, 0.05, 2)

    if len(window_indices) == 0 or np.all(np.isnan(window_foot)):
        takeoff_idx = search_end
        method = "fallback_empty_takeoff_window"
        note = "起跳搜索窗口为空，使用参考点前一帧"
    else:
        compression_knee = float(np.nanmin(window_knee)) if not np.all(np.isnan(window_knee)) else np.nan
        compression_hip = float(np.nanmin(window_hip)) if not np.all(np.isnan(window_hip)) else np.nan

        near_ground = np.nan_to_num(window_foot <= near_ground_threshold, nan=False).astype(bool)
        strict_contact = np.nan_to_num(window_foot <= contact_threshold, nan=False).astype(bool)

        knee_extended = np.ones(len(window_indices), dtype=bool)
        hip_extended = np.ones(len(window_indices), dtype=bool)
        if not np.isnan(compression_knee):
            knee_extended = np.nan_to_num(window_knee >= compression_knee + TAKEOFF_EXTENSION_MIN_KNEE, nan=False).astype(bool)
        if not np.isnan(compression_hip):
            hip_extended = np.nan_to_num(window_hip >= compression_hip + TAKEOFF_EXTENSION_MIN_HIP, nan=False).astype(bool)

        late_start_idx = max(search_start, ref_idx - int(round(fps * TAKEOFF_LATE_WINDOW_SECONDS)))
        late_mask = window_indices >= late_start_idx

        # 越靠后、脚越贴地、伸展越明显，越像最后蹬地。
        knee_ext_score = normalize_array_score(window_knee - compression_knee if not np.isnan(compression_knee) else window_knee, True)
        hip_ext_score = normalize_array_score(window_hip - compression_hip if not np.isnan(compression_hip) else window_hip, True)
        ground_score = normalize_array_score(window_foot, higher_better=False)
        late_score = normalize_array_score(window_indices, higher_better=True)
        final_score = 0.35 * knee_ext_score + 0.25 * hip_ext_score + 0.25 * ground_score + 0.15 * late_score

        good_mask = near_ground & knee_extended & hip_extended & late_mask
        runs = find_true_runs(good_mask, run_len)
        if len(runs) > 0:
            takeoff_idx = choose_best_from_runs(runs, window_indices, final_score, prefer="last")
            method = "continuous_near_ground_with_knee_hip_extension"
            note = "在明显腾空前，找到连续接近地面且膝/髋已伸展的片段，并取最后一帧作为起跳"
        else:
            near_runs = find_true_runs(near_ground & late_mask, run_len)
            if len(near_runs) > 0:
                takeoff_idx = choose_best_from_runs(near_runs, window_indices, final_score, prefer="last")
                method = "continuous_near_ground_before_clear_air"
                note = "未形成稳定伸展片段，退回到明显腾空前连续接近地面的最后一帧"
            else:
                contact_runs = find_true_runs(strict_contact & late_mask, max(1, run_len - 1))
                if len(contact_runs) > 0:
                    takeoff_idx = choose_best_from_runs(contact_runs, window_indices, final_score, prefer="last")
                    method = "continuous_strict_contact_before_clear_air"
                    note = "未找到连续接近地面候选，使用明显腾空前连续严格接地的最后一帧"
                else:
                    late_candidates = np.where(late_mask)[0]
                    if len(late_candidates) > 0:
                        late_scores = final_score[late_candidates]
                        takeoff_idx = int(window_indices[late_candidates[safe_nanargmax(late_scores, default=len(late_scores) - 1)]])
                        method = "single_best_late_takeoff_fallback"
                        note = "未形成连续接地片段，使用起跳后半窗口综合分最高帧"
                    else:
                        takeoff_idx = int(window_indices[safe_nanargmax(final_score, default=len(final_score) - 1)])
                        method = "single_best_takeoff_fallback"
                        note = "无可靠候选，使用整个起跳搜索窗口综合分最高帧"

    takeoff_idx = clamp_idx(takeoff_idx, n)

    if takeoff_idx >= flight_idx:
        takeoff_idx = max(0, int(flight_idx) - max(1, int(round(fps * 0.10))))
        method = "force_before_flight_peak"
        note = "起跳帧异常晚，强制放到腾空最高点前"

    takeoff_height = foot_h_s[takeoff_idx] if 0 <= takeoff_idx < len(foot_h_s) else np.nan
    takeoff_knee = knee_s[takeoff_idx] if 0 <= takeoff_idx < len(knee_s) else np.nan
    takeoff_hip = hip_s[takeoff_idx] if 0 <= takeoff_idx < len(hip_s) else np.nan

    if not np.isnan(compression_knee) and not np.isnan(takeoff_knee):
        takeoff_extension_knee = float(takeoff_knee - compression_knee)
    if not np.isnan(compression_hip) and not np.isnan(takeoff_hip):
        takeoff_extension_hip = float(takeoff_hip - compression_hip)

    return int(takeoff_idx), {
        "起跳判定方法": method,
        "起跳说明": note,
        "起跳参考腾空起始索引": int(air_start),
        "起跳参考腾空最高索引": int(flight_idx),
        "起跳搜索起始索引": int(search_start),
        "起跳搜索结束索引": int(search_end),
        "起跳连续帧最小长度": int(run_len),
        "起跳接地阈值": float(contact_threshold),
        "起跳接近地面阈值": float(near_ground_threshold),
        "起跳明显离地阈值": float(lift_threshold),
        "起跳帧双脚最低离地": float(takeoff_height) if not np.isnan(takeoff_height) else np.nan,
        "起跳帧可见侧膝角": float(takeoff_knee) if not np.isnan(takeoff_knee) else np.nan,
        "起跳帧可见侧髋角": float(takeoff_hip) if not np.isnan(takeoff_hip) else np.nan,
        "起跳窗口最小膝角": float(compression_knee) if not np.isnan(compression_knee) else np.nan,
        "起跳窗口最小髋角": float(compression_hip) if not np.isnan(compression_hip) else np.nan,
        "起跳膝角伸展量": float(takeoff_extension_knee) if not np.isnan(takeoff_extension_knee) else np.nan,
        "起跳髋角伸展量": float(takeoff_extension_hip) if not np.isnan(takeoff_extension_hip) else np.nan,
    }


def build_hand_support_mask(metric_df, person_height):
    n = len(metric_df)

    if n == 0 or "ground_y" not in metric_df.columns:
        return np.zeros(n, dtype=bool)

    ground_values = metric_df["ground_y"].dropna()
    if len(ground_values) == 0:
        return np.zeros(n, dtype=bool)

    ground_y = float(np.nanmedian(ground_values))
    hand_threshold = max(15.0, person_height * HAND_SUPPORT_GROUND_RATIO)

    right_wrist = metric_df["right_wrist_y"].interpolate(limit_direction="both").values
    left_wrist = metric_df["left_wrist_y"].interpolate(limit_direction="both").values

    # y 越大越靠近画面下方。手腕到地面的距离越小，越可能手撑地。
    right_dist = ground_y - right_wrist
    left_dist = ground_y - left_wrist

    hand_support = ((right_dist >= 0) & (right_dist <= hand_threshold)) | ((left_dist >= 0) & (left_dist <= hand_threshold))
    hand_support = np.nan_to_num(hand_support, nan=False).astype(bool)

    return hand_support


def select_landing_buffer_frame(metric_df, touchdown_idx, fps, person_height):
    """
    连续帧版落地缓冲：
    在触地后的短窗口里，先截掉疑似手撑地之后的部分，
    再用平滑后的膝角/髋部高度从连续缓冲窗口中选择“缓冲最深”的代表帧。
    """
    n = len(metric_df)
    touchdown_idx = clamp_idx(touchdown_idx, n)

    win_start = clamp_idx(touchdown_idx + int(round(fps * LANDING_BUFFER_START)), n)
    win_end = clamp_idx(touchdown_idx + int(round(fps * LANDING_BUFFER_END)), n)
    if win_end < win_start:
        win_end = win_start

    hand_support = build_hand_support_mask(metric_df, person_height)
    hand_support_in_window = np.where(hand_support[win_start:win_end + 1])[0]

    hand_flag = "否"
    if len(hand_support_in_window) > 0:
        first_hand_idx = win_start + int(hand_support_in_window[0])
        hand_flag = "是"
        if first_hand_idx - 1 >= win_start + 1:
            win_end = first_hand_idx - 1

    candidates = np.arange(win_start, win_end + 1)
    if len(candidates) == 0:
        candidates = np.array([touchdown_idx], dtype=int)

    right_knee_s = smooth_metric_column(metric_df, "右膝角度", fps, 0.06)
    left_knee_s = smooth_metric_column(metric_df, "左膝角度", fps, 0.06)
    visible_knee_s = smooth_metric_column(metric_df, "可见侧膝角度", fps, 0.06)

    knee_avg = np.nanmean(np.vstack([right_knee_s[candidates], left_knee_s[candidates], visible_knee_s[candidates]]), axis=0)
    hip_y_s = smooth_metric_column(metric_df, "hip_y", fps, SMOOTH_HIP_SECONDS)
    hip_seg = hip_y_s[candidates]

    knee_deep_score = normalize_array_score(knee_avg, higher_better=False)   # 膝角越小，缓冲越深
    hip_low_score = normalize_array_score(hip_seg, higher_better=True)        # 图像 y 越大，髋越低
    late_score = normalize_array_score(candidates, higher_better=True)

    if not np.all(np.isnan(knee_avg)):
        final_score = 0.70 * knee_deep_score + 0.20 * hip_low_score + 0.10 * late_score
        choose_method = "continuous_knee_min_after_touchdown"
    else:
        final_score = 0.85 * hip_low_score + 0.15 * late_score
        choose_method = "continuous_hip_lowest_after_touchdown"

    # 连续缓冲候选：综合分至少达到中位水平，避免单帧抖动。
    if len(final_score) > 0 and not np.all(np.isnan(final_score)):
        cutoff = float(np.nanpercentile(final_score, 50))
        buffer_mask = final_score >= cutoff
    else:
        buffer_mask = np.ones(len(candidates), dtype=bool)

    runs = find_true_runs(np.asarray(buffer_mask, dtype=bool), continuous_run_len(fps, 0.04, 1))
    if len(runs) > 0:
        landing_idx = choose_best_from_runs(runs, candidates, final_score, prefer="best")
    else:
        landing_idx = int(candidates[safe_nanargmax(final_score, default=0)])
        choose_method += "_single_fallback"

    return clamp_idx(landing_idx, n), {
        "落地缓冲选择方法": choose_method,
        "落地缓冲搜索起始索引": int(win_start),
        "落地缓冲搜索结束索引": int(win_end),
        "落地缓冲候选帧数": int(len(candidates)),
        "疑似手撑地": hand_flag,
    }




# =========================
# 垫子区域约束：用于避免提前误判落地
# =========================

_MAT_CONFIG_CACHE = None
_MAT_CONFIG_LOADED = False
_MAT_CONFIG_SIGNATURE = None


def invalidate_mat_config_cache():
    """Force the long-running analyzer service to load the latest calibration."""
    global _MAT_CONFIG_CACHE, _MAT_CONFIG_LOADED, _MAT_CONFIG_SIGNATURE
    _MAT_CONFIG_CACHE = None
    _MAT_CONFIG_LOADED = False
    _MAT_CONFIG_SIGNATURE = None


def _mat_config_signature():
    try:
        st = os.stat(MAT_CONFIG_PATH)
        return int(st.st_mtime_ns), int(st.st_size)
    except Exception:
        return None


def load_mat_config():
    """
    读取 calibrate_mat.py 生成的 mat_config.json。
    文件不存在时返回 None，不影响原有分析流程。
    """
    global _MAT_CONFIG_CACHE, _MAT_CONFIG_LOADED, _MAT_CONFIG_SIGNATURE

    current_signature = _mat_config_signature()
    if _MAT_CONFIG_LOADED and current_signature == _MAT_CONFIG_SIGNATURE:
        return _MAT_CONFIG_CACHE

    _MAT_CONFIG_LOADED = True
    _MAT_CONFIG_CACHE = None
    _MAT_CONFIG_SIGNATURE = current_signature

    if not USE_MAT_REGION_FOR_LANDING:
        return None

    if not MAT_CONFIG_PATH or not os.path.exists(MAT_CONFIG_PATH):
        return None

    try:
        with open(MAT_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        poly = cfg.get("mat_polygon", [])
        if len(poly) < 3:
            print(f"⚠️ mat_config.json 中 mat_polygon 点数不足，已忽略垫子区域约束：{MAT_CONFIG_PATH}")
            return None

        _MAT_CONFIG_CACHE = cfg
        return _MAT_CONFIG_CACHE

    except Exception as e:
        print(f"⚠️ 读取垫子标定文件失败，已忽略垫子区域约束：{MAT_CONFIG_PATH}，原因：{e}")
        return None


def get_mat_polygon_np():
    cfg = load_mat_config()
    if cfg is None:
        return None

    poly = cfg.get("mat_polygon", [])
    pts = []
    for p in poly:
        try:
            pts.append([float(p["x"]), float(p["y"])])
        except Exception:
            pass

    if len(pts) < 3:
        return None

    return np.array(pts, dtype=np.float32)


def point_in_or_near_polygon(x, y, poly, margin_px=0):
    """
    判断点是否在多边形内，或距离多边形边缘不超过 margin_px。
    """
    if poly is None or np.isnan(x) or np.isnan(y):
        return False

    try:
        dist = cv2.pointPolygonTest(poly, (float(x), float(y)), True)
        return dist >= -float(margin_px)
    except Exception:
        return False


def compute_foot_in_mat_mask(metric_df):
    """
    返回每一帧脚部是否进入垫子有效区域。

    使用左右脚踝点判断。只要有一只脚踝点进入/接近垫子区域，就认为该帧满足垫子区域条件。
    """
    n = len(metric_df)
    poly = get_mat_polygon_np()

    if poly is None or n == 0:
        return None, {
            "垫子区域约束": "未启用",
            "垫子标定文件": MAT_CONFIG_PATH,
            "垫子区域说明": "未找到可用 mat_config.json，沿用原落地判定"
        }

    required_cols = ["right_ankle_x", "right_ankle_y", "left_ankle_x", "left_ankle_y"]
    for c in required_cols:
        if c not in metric_df.columns:
            return None, {
                "垫子区域约束": "未启用",
                "垫子标定文件": MAT_CONFIG_PATH,
                "垫子区域说明": f"缺少 {c}，沿用原落地判定"
            }

    mask = np.zeros(n, dtype=bool)

    for i in range(n):
        rx = pd.to_numeric(pd.Series([metric_df.iloc[i].get("right_ankle_x", np.nan)]), errors="coerce").iloc[0]
        ry = pd.to_numeric(pd.Series([metric_df.iloc[i].get("right_ankle_y", np.nan)]), errors="coerce").iloc[0]
        lx = pd.to_numeric(pd.Series([metric_df.iloc[i].get("left_ankle_x", np.nan)]), errors="coerce").iloc[0]
        ly = pd.to_numeric(pd.Series([metric_df.iloc[i].get("left_ankle_y", np.nan)]), errors="coerce").iloc[0]

        right_inside = point_in_or_near_polygon(rx, ry, poly, MAT_LANDING_MARGIN_PX)
        left_inside = point_in_or_near_polygon(lx, ly, poly, MAT_LANDING_MARGIN_PX)

        mask[i] = bool(right_inside or left_inside)

    info = {
        "垫子区域约束": "已启用",
        "垫子标定文件": MAT_CONFIG_PATH,
        "垫子区域有效帧数": int(mask.sum()),
        "垫子区域总帧数": int(n),
        "垫子区域容差px": int(MAT_LANDING_MARGIN_PX),
        "垫子区域说明": "落地候选帧必须满足脚部进入标定垫子区域"
    }

    return mask, info



def detect_touchdown_and_landing(metric_df, air_start, air_end, flight_idx, max_h, fps, zero_threshold, reliable_air):
    """
    返回：touchdown_idx, landing_idx, landing_info

    touchdown_idx：腾空后第一次重新接地的触地帧。
    landing_idx：触地后短窗口内，膝角最小/髋部最低的落地缓冲最深帧。

    自适应修正：
    不使用“起跳后固定等待 0.30 秒”这种硬限制。
    先判断是否存在明显腾空：
    1. 明显腾空模式：
       - 落地从腾空最高点之后、腾空段结束之后开始找；
       - 接地需要更稳定，避免空中经过垫子上方被误判。
    2. 低腾空/弱起跳模式：
       - 不强制长时间等待；
       - 仍允许很差的跳跃较早落地；
       - 但继续要求脚部接近地面，且如果有 mat_config，就必须在垫子区域内。
    """
    n = len(metric_df)

    if n == 0:
        return 0, 0, {
            "落地判定方法": "empty_metric_df",
            "落地可靠性": "低",
            "落地说明": "没有有效运动数据"
        }

    fps = max(float(fps), 1.0)
    person_height = get_person_height(metric_df)

    right_h_s = smooth_series(metric_df["右脚离地"], fps * SMOOTH_FOOT_SECONDS).values
    left_h_s = smooth_series(metric_df["左脚离地"], fps * SMOOTH_FOOT_SECONDS).values
    min_foot_h_s = smooth_series(metric_df["双脚最低离地"], fps * SMOOTH_FOOT_SECONDS).values

    if np.all(np.isnan(min_foot_h_s)):
        landing_idx = n - 1
        return landing_idx, landing_idx, {
            "落地判定方法": "no_foot_height",
            "落地可靠性": "低",
            "落地说明": "脚部离地高度全为空，使用最后一帧"
        }

    contact_threshold = max(float(zero_threshold), float(max_h) * CONTACT_THRESHOLD_MAXH_RATIO)

    # 优先双脚都接近地面；备用至少一只脚接近地面
    both_contact_raw = (right_h_s <= contact_threshold) & (left_h_s <= contact_threshold)
    one_foot_contact_raw = min_foot_h_s <= contact_threshold

    # 如果已经做了垫子人工标定，落地候选帧必须发生在垫子有效区域内。
    foot_in_mat_mask, mat_region_info = compute_foot_in_mat_mask(metric_df)

    if foot_in_mat_mask is not None:
        both_contact = both_contact_raw & foot_in_mat_mask
        one_foot_contact = one_foot_contact_raw & foot_in_mat_mask
    else:
        both_contact = both_contact_raw
        one_foot_contact = one_foot_contact_raw

    base_contact_run = max(2, int(round(fps * MIN_CONTACT_DURATION)))

    air_start = clamp_idx(air_start, n)
    air_end = clamp_idx(air_end, n)
    flight_idx = clamp_idx(flight_idx, n)

    air_duration_frames = max(0, int(air_end - air_start + 1)) if reliable_air else 0
    clear_air_height_threshold = max(
        float(zero_threshold) * CLEAR_AIR_MIN_ZERO_MULTIPLIER,
        float(person_height) * CLEAR_AIR_MIN_HEIGHT_PERSON_RATIO,
        10.0
    )

    # 这里不是按时间硬等，而是判断“这次动作是否真的形成了明显腾空”。
    has_clear_air = bool(
        reliable_air
        and air_duration_frames >= max(2, int(round(fps * MIN_AIR_DURATION)))
        and float(max_h) >= float(clear_air_height_threshold)
    )

    if has_clear_air:
        # 正常腾空：落地必须在腾空最高点之后，并且不允许紧贴最高点后一帧就算落地。
        # 这能过滤“人在空中经过垫子上方，脚的投影进入垫子区域”的误判。
        after_peak_gap = max(1, int(round(fps * CLEAR_AIR_AFTER_PEAK_GAP_SECONDS)))
        search_start = max(air_end + 1, flight_idx + after_peak_gap)
        search_start = clamp_idx(search_start, n)

        contact_run = max(
            base_contact_run,
            max(2, int(round(fps * CLEAR_AIR_CONTACT_CONFIRM_SECONDS)))
        )

        landing_mode = "明显腾空模式"
        mode_suffix = "clear_air_adaptive_v25_limited"
        reliability = "高"
        note_prefix = "检测到明显腾空，落地从腾空最高点之后和腾空段结束之后开始搜索，并限制搜索窗口防止扫到走步"
    else:
        # 低腾空/弱起跳：不强制等待较长时间，避免跳得很差的人被漏掉落地。
        if reliable_air:
            search_start = clamp_idx(air_end + 1, n)
        else:
            search_start = clamp_idx(flight_idx + max(1, int(round(fps * 0.04))), n)

        contact_run = base_contact_run
        landing_mode = "低腾空/弱起跳模式"
        mode_suffix = "low_air_adaptive_v25_limited"
        reliability = "中" if reliable_air else "低"
        note_prefix = "未检测到明显腾空，按低腾空/弱起跳模式搜索落地，并限制搜索窗口防止扫到走步"

    # v25：落地搜索不能一直扫到视频结尾，否则跳完后走几步会被当成落地。
    # 低帧率/丢帧时，宁可使用第一次触地附近的粗略帧，也不允许扫到后续走步。
    search_end = min(
        n - 1,
        max(
            search_start,
            int(round(air_start + fps * LANDING_SEARCH_MAX_AFTER_AIR_START_SECONDS)),
            int(round(flight_idx + fps * LANDING_SEARCH_MAX_AFTER_FLIGHT_SECONDS)),
            int(round(air_end + fps * LANDING_SEARCH_MAX_AFTER_AIR_END_SECONDS)),
        )
    )

    # v30：同时找双脚接地和至少一只脚接地。
    # 前后脚落地/单脚先落地时，真正成绩应参考第一次触地附近，
    # 不能为了等双脚都接地而跳到后面的调整步或二次弹跳。
    both_touchdown_idx = find_first_run(
        both_contact,
        start=search_start,
        end=search_end,
        run_len=contact_run,
        value=True
    )

    one_touchdown_idx = find_first_run(
        one_foot_contact,
        start=search_start,
        end=search_end,
        run_len=contact_run,
        value=True
    )

    # v34：额外找“最早单帧触地”。
    # 目的：第一次落地后如果马上弹起/蹦两下，连续接地 run 可能出现在后面，
    # 这会导致落地帧和成绩被后续动作污染。
    early_search_end = min(
        int(search_end),
        int(search_start) + max(1, int(round(float(fps) * EARLY_FIRST_TOUCH_SEARCH_SECONDS)))
    )

    early_touch_mask = np.asarray(one_foot_contact, dtype=bool).copy()
    if foot_in_mat_mask is not None:
        early_touch_mask = early_touch_mask & np.asarray(foot_in_mat_mask, dtype=bool)

    early_first_touch_idx = find_first_run(
        early_touch_mask,
        start=search_start,
        end=early_search_end,
        run_len=1,
        value=True
    )

    # v35：无垫子约束的早期原始接地兜底。
    # 注意：这不是取消垫子约束，而是只在“垫子约束接地明显过晚”时启用。
    raw_touch_mask = np.asarray(one_foot_contact_raw, dtype=bool).copy()
    raw_touch_run = max(1, min(int(contact_run), int(RAW_TOUCH_FALLBACK_CONTINUOUS_FRAMES)))

    early_raw_touch_idx = find_first_run(
        raw_touch_mask,
        start=search_start,
        end=early_search_end,
        run_len=raw_touch_run,
        value=True
    )

    if early_raw_touch_idx is None:
        early_raw_touch_idx = find_first_run(
            raw_touch_mask,
            start=search_start,
            end=early_search_end,
            run_len=1,
            value=True
        )

    touchdown_mode_extra = ""

    # v35 优先级最高：如果无垫子约束的早期原始接地明显早于垫子约束接地，
    # 说明 ankle 多边形约束漏掉了真正落地，应优先锁定早期原始接地。
    mat_ref = None
    for _idx in [early_first_touch_idx, one_touchdown_idx, both_touchdown_idx]:
        if _idx is not None:
            mat_ref = int(_idx) if mat_ref is None else min(mat_ref, int(_idx))

    raw_touch_early_enough = False
    if early_raw_touch_idx is not None:
        if mat_ref is None:
            raw_touch_early_enough = True
        else:
            min_gap = max(
                int(RAW_TOUCH_FALLBACK_MIN_EARLY_FRAMES),
                int(round(float(fps) * RAW_TOUCH_FALLBACK_MIN_EARLY_SECONDS))
            )
            raw_touch_early_enough = int(mat_ref) - int(early_raw_touch_idx) >= min_gap

    # v34：如果早期单帧触地明显早于连续触地，也先锁定它。
    use_early_first_touch = False
    if early_first_touch_idx is not None:
        continuous_ref = None
        if one_touchdown_idx is not None:
            continuous_ref = int(one_touchdown_idx)
        if both_touchdown_idx is not None:
            continuous_ref = int(both_touchdown_idx) if continuous_ref is None else min(continuous_ref, int(both_touchdown_idx))

        if continuous_ref is None:
            use_early_first_touch = True
        else:
            use_early_first_touch = int(early_first_touch_idx) <= int(continuous_ref) - 1

        # 如果连续接地比早期触地晚很多，更应该认为后面是缓冲/二次动作，不是第一次落地。
        if continuous_ref is not None and int(continuous_ref) - int(early_first_touch_idx) >= EARLY_FIRST_TOUCH_MAX_BEFORE_CONTINUOUS_FRAMES:
            use_early_first_touch = True

    if raw_touch_early_enough:
        touchdown_idx = int(early_raw_touch_idx)
        reliability = "中" if has_clear_air else "低"
        method = "air_end_to_raw_early_touch_fallback_v35"
        note = note_prefix + "；无垫子约束的早期接地明显早于垫子约束接地，已优先锁定第一次落地，避免后续蹦跳/走步污染成绩"
        touchdown_mode_extra = "v35原始早期触地兜底"
    elif use_early_first_touch:
        touchdown_idx = int(early_first_touch_idx)
        reliability = "中" if has_clear_air else "低"
        method = "air_end_to_early_first_single_touch_v35"
        note = note_prefix + "；已锁定腾空结束后的最早单脚触地，避免落地后蹦跳/调整步污染成绩"
        touchdown_mode_extra = "早期单帧触地"
    elif one_touchdown_idx is not None and (
        both_touchdown_idx is None or int(one_touchdown_idx) <= int(both_touchdown_idx) - STAGGERED_FIRST_TOUCH_EARLY_FRAMES
    ):
        touchdown_idx = int(one_touchdown_idx)
        reliability = "中" if has_clear_air else "低"
        method = "air_end_to_first_one_foot_touchdown_v30"
        note = note_prefix + "；检测到单脚/前后脚先触地，已锁定第一次触地，避免后续调整步污染"
        touchdown_mode_extra = "单脚或前后脚先触地"
    elif both_touchdown_idx is not None:
        touchdown_idx = int(both_touchdown_idx)
        method = "air_end_to_both_feet_touchdown_v30"
        note = note_prefix + "；找到双脚连续接地"
        touchdown_mode_extra = "双脚接近同时触地"
    else:
        touchdown_idx = None
        method = "air_end_to_no_continuous_touchdown_v30"
        note = note_prefix + "；没有找到连续接地，将使用脚部最低位置兜底"
        touchdown_mode_extra = "连续触地不足"

    if touchdown_idx is None:
        # 兜底时也优先在垫子区域内找“脚最低”的帧。
        if foot_in_mat_mask is not None:
            candidate_indices = np.where(foot_in_mat_mask & (np.arange(n) >= search_start) & (np.arange(n) <= search_end))[0]
            if len(candidate_indices) > 0:
                vals = min_foot_h_s[candidate_indices]
                if len(vals) > 0 and not np.all(np.isnan(vals)):
                    touchdown_idx = int(candidate_indices[safe_nanargmin(vals, default=0)])

        if touchdown_idx is None:
            after = min_foot_h_s[search_start:search_end + 1]
            if len(after) > 0 and not np.all(np.isnan(after)):
                touchdown_idx = search_start + safe_nanargmin(after, default=0)
            else:
                touchdown_idx = n - 1

        reliability = "低"
        method = "lowest_foot_height_after_air"
        if foot_in_mat_mask is not None:
            note = note_prefix + "；没有检测到可靠连续触地，已优先在垫子区域内选择腾空后脚部最低位置"
        else:
            note = note_prefix + "；没有检测到可靠触地，使用腾空后脚部最低离地位置"

    touchdown_idx = clamp_idx(touchdown_idx, n)
    landing_idx, buffer_info = select_landing_buffer_frame(metric_df, touchdown_idx, fps, person_height)

    if buffer_info.get("疑似手撑地") == "是":
        if reliability == "高":
            reliability = "中"
        note += "；触地后窗口内检测到手腕接近地面，疑似落地失衡，已尽量避免选择手撑地之后的帧"

    method = method + "_" + mode_suffix

    if foot_in_mat_mask is not None:
        method = method + "_mat_region"
        note += "；已启用垫子区域约束"

    landing_info = {
        "落地判定方法": method,
        "落地可靠性": reliability,
        "落地说明": note,
        "落地模式": landing_mode,
        "腾空起始索引": int(air_start),
        "腾空结束索引": int(air_end),
        "腾空最高索引": int(flight_idx),
        "落地搜索起始索引": int(search_start),
        "落地搜索结束索引": int(search_end),
        "落地接触确认连续帧": int(contact_run),
        "落地触地索引": int(touchdown_idx),
        "落地缓冲索引": int(landing_idx),
        "v30双脚触地候选索引": None if both_touchdown_idx is None else int(both_touchdown_idx),
        "v30单脚触地候选索引": None if one_touchdown_idx is None else int(one_touchdown_idx),
        "v30触地类型": touchdown_mode_extra,
        "脚接地阈值": float(contact_threshold),
        "最大离地高度": float(max_h),
        "明显腾空高度阈值": float(clear_air_height_threshold),
        "是否检测到完整腾空段": "是" if reliable_air else "否",
        "是否进入明显腾空模式": "是" if has_clear_air else "否",
    }
    landing_info.update(buffer_info)
    landing_info.update(mat_region_info)

    return touchdown_idx, landing_idx, landing_info


def detect_crouch_frame(metric_df, fps, zero_threshold, pre_idx, takeoff_idx, max_h):
    """
    连续帧版下蹲：
    在预摆之后、起跳之前，寻找“脚接近地面 + 膝髋压缩 + 髋部最低”的连续片段，
    选身体压缩最明显的一帧作为“下蹲蓄力最低点”。

    这样五个关键节点变为：预摆 -> 下蹲 -> 起跳 -> 腾空 -> 落地，
    不再强行截取普通人很难稳定定义的“下降帧”。
    """
    n = len(metric_df)
    if n == 0:
        return 0, {"下蹲判定方法": "empty_metric_df", "下蹲说明": "没有有效运动数据", "下蹲可靠性": "低"}

    pre_idx = clamp_idx(pre_idx, n)
    takeoff_idx = clamp_idx(takeoff_idx, n)

    foot_h_s = smooth_metric_column(metric_df, "双脚最低离地", fps, SMOOTH_FOOT_SECONDS)
    hip_y_s = smooth_metric_column(metric_df, "hip_y", fps, SMOOTH_HIP_SECONDS)
    knee_s = smooth_metric_column(metric_df, "可见侧膝角度", fps, 0.08)
    hip_angle_s = smooth_metric_column(metric_df, "可见侧髋角度", fps, 0.08)

    if np.all(np.isnan(knee_s)):
        right_knee = smooth_metric_column(metric_df, "右膝角度", fps, 0.08)
        left_knee = smooth_metric_column(metric_df, "左膝角度", fps, 0.08)
        knee_s = np.nanmean(np.vstack([right_knee, left_knee]), axis=0)

    if np.all(np.isnan(hip_angle_s)):
        right_hip = smooth_metric_column(metric_df, "右髋角度", fps, 0.08)
        left_hip = smooth_metric_column(metric_df, "左髋角度", fps, 0.08)
        hip_angle_s = np.nanmean(np.vstack([right_hip, left_hip]), axis=0)

    # 正常情况下，下蹲应在预摆之后、起跳之前；窗口太短时，回退到起跳前约 0.60 秒。
    search_start = max(pre_idx + 1, takeoff_idx - int(round(fps * 0.60)))
    search_end = takeoff_idx - max(1, int(round(fps * 0.03)))

    if search_end <= search_start:
        search_start = max(0, takeoff_idx - int(round(fps * 0.55)))
        search_end = max(0, takeoff_idx - 1)

    search_start = clamp_idx(search_start, n)
    search_end = clamp_idx(search_end, n)

    if search_end < search_start:
        fallback = max(0, takeoff_idx - max(1, int(round(fps * 0.12))))
        return clamp_idx(fallback, n), {
            "下蹲判定方法": "fallback_no_crouch_window",
            "下蹲说明": "预摆到起跳之间窗口过短，使用起跳前短间隔帧作为下蹲帧",
            "下蹲可靠性": "低",
        }

    indices = np.arange(search_start, search_end + 1)
    foot_seg = foot_h_s[indices]
    hip_y_seg = hip_y_s[indices]
    knee_seg = knee_s[indices]
    hip_angle_seg = hip_angle_s[indices]

    near_ground_threshold = max(float(zero_threshold) * 1.50, float(max_h) * PRE_SWING_NEAR_GROUND_MAXH_RATIO)
    if np.all(np.isnan(foot_seg)):
        near_ground = np.ones(len(indices), dtype=bool)
        method_suffix = "no_foot_height"
    else:
        near_ground = np.nan_to_num(foot_seg <= near_ground_threshold, nan=False).astype(bool)
        if not np.any(near_ground):
            near_ground = np.ones(len(indices), dtype=bool)
            method_suffix = "relaxed_ground"
        else:
            method_suffix = "near_ground"

    # 下蹲最低点：髋部 y 越大越低，膝角/髋角越小越压缩。
    hip_low_score = normalize_array_score(hip_y_seg, higher_better=True)
    knee_bend_score = normalize_array_score(knee_seg, higher_better=False)
    hip_bend_score = normalize_array_score(hip_angle_seg, higher_better=False)

    # 下蹲一般位于预摆之后、起跳之前的中后段，给靠近起跳但仍未起跳的帧一点加分。
    late_score = normalize_array_score(indices, higher_better=True)

    final_score = (
        0.35 * hip_low_score
        + 0.35 * knee_bend_score
        + 0.20 * hip_bend_score
        + 0.10 * late_score
    )

    if len(final_score) == 0 or np.all(np.isnan(final_score)):
        fallback = int((search_start + search_end) / 2)
        return clamp_idx(fallback, n), {
            "下蹲判定方法": "fallback_empty_score",
            "下蹲说明": "下蹲评分为空，使用搜索窗口中间帧",
            "下蹲可靠性": "低",
            "下蹲搜索起始索引": int(search_start),
            "下蹲搜索结束索引": int(search_end),
        }

    score_threshold = float(np.nanpercentile(final_score, 60)) if len(final_score) > 0 else 0.0
    valid_mask = near_ground & np.nan_to_num(final_score >= score_threshold, nan=False).astype(bool)

    run_len = continuous_run_len(fps, 0.06, 2)
    runs = find_true_runs(valid_mask, run_len)

    reliability = "高"
    if len(runs) > 0:
        crouch_idx = choose_best_from_runs(runs, indices, final_score, prefer="best")
        method = f"continuous_deep_crouch_{method_suffix}"
        note = "在预摆后、起跳前，选择连续接近地面且身体压缩最明显的下蹲蓄力帧"
    else:
        relaxed_mask = near_ground
        runs = find_true_runs(relaxed_mask, 1)
        if len(runs) > 0:
            crouch_idx = choose_best_from_runs(runs, indices, final_score, prefer="best")
            method = f"single_best_crouch_relaxed_{method_suffix}"
            note = "未形成稳定下蹲连续片段，退回到接近地面窗口内压缩最明显的一帧"
            reliability = "中"
        else:
            crouch_idx = int(indices[safe_nanargmax(final_score, default=len(final_score) - 1)])
            method = "single_best_crouch_fallback"
            note = "未找到接近地面的下蹲候选，使用窗口内压缩综合分最高帧"
            reliability = "低"

    crouch_idx = clamp_idx(crouch_idx, n)

    # 强制保持：预摆 < 下蹲 < 起跳。
    if crouch_idx <= pre_idx:
        crouch_idx = min(n - 1, pre_idx + 1)
        method += "_force_after_preswing"
        reliability = "低"
        note += "；下蹲帧过早，已强制放到预摆之后"
    if crouch_idx >= takeoff_idx:
        crouch_idx = max(0, takeoff_idx - 1)
        method += "_force_before_takeoff"
        reliability = "低"
        note += "；下蹲帧过晚，已强制放到起跳之前"

    crouch_knee = knee_s[crouch_idx] if 0 <= crouch_idx < len(knee_s) else np.nan
    crouch_hip = hip_angle_s[crouch_idx] if 0 <= crouch_idx < len(hip_angle_s) else np.nan
    crouch_foot = foot_h_s[crouch_idx] if 0 <= crouch_idx < len(foot_h_s) else np.nan

    return int(crouch_idx), {
        "下蹲判定方法": method,
        "下蹲说明": note,
        "下蹲可靠性": reliability,
        "下蹲搜索起始索引": int(search_start),
        "下蹲搜索结束索引": int(search_end),
        "下蹲连续帧最小长度": int(run_len),
        "下蹲帧双脚最低离地": float(crouch_foot) if not np.isnan(crouch_foot) else np.nan,
        "下蹲帧可见侧膝角": float(crouch_knee) if not np.isnan(crouch_knee) else np.nan,
        "下蹲帧可见侧髋角": float(crouch_hip) if not np.isnan(crouch_hip) else np.nan,
        "下蹲与预摆间隔帧数": int(crouch_idx - pre_idx),
        "起跳与下蹲间隔帧数": int(takeoff_idx - crouch_idx),
    }


# =========================
# 更稳的准备阶段关键帧兜底机制
# =========================
# 说明：
# 旧逻辑是先找“预摆”，再在预摆和起跳之间找“下蹲”。
# 如果视频起跳前动作很短，或者预摆被裁掉，就容易出现：预摆、下蹲都贴到起跳前一两帧。
# 新逻辑改成：先在起跳前的大窗口里找真正的“下蹲最低点”，再回头在下蹲之前找“预摆候选帧”。
# 这样能保证报告里一定输出 预摆 -> 下蹲 -> 起跳 -> 腾空 -> 落地 五张图，
# 同时用“可靠性/说明”告诉你这个候选帧是否真的可信。

MIN_PRE_CROUCH_GAP_SECONDS = 0.08
MIN_CROUCH_TAKEOFF_GAP_SECONDS = 0.08
PRE_CROUCH_SEARCH_SECONDS = 1.00

# 下蹲帧必须绑定“真正起跳前最后一次蓄力”。
# 旧版在起跳前 0.90 秒里找全局最低点，容易把预摆甩手过程中的假下蹲当成下蹲。
# 新版只在起跳前短窗口中找下蹲，并要求该帧后面出现连续蹬伸趋势。
CROUCH_SEARCH_SECONDS = 0.90
FINAL_CROUCH_BEFORE_TAKEOFF_SECONDS = 0.40
CROUCH_END_BEFORE_TAKEOFF_SECONDS = 0.06
CROUCH_EXTENSION_CHECK_SECONDS = 0.18
MIN_CROUCH_EXTENSION_KNEE_DELTA = 8.0
MIN_CROUCH_EXTENSION_HIP_RISE_PX = 4.0


def _fallback_numeric_series(metric_df, primary_col, fallback_cols, fps, seconds=0.06):
    """优先读取 primary_col；如果全空，就用多个备用列的均值。"""
    arr = smooth_metric_column(metric_df, primary_col, fps, seconds)
    if not np.all(np.isnan(arr)):
        return arr

    parts = []
    for col in fallback_cols:
        if col in metric_df.columns:
            parts.append(smooth_metric_column(metric_df, col, fps, seconds))
    if len(parts) == 0:
        return arr
    return np.nanmean(np.vstack(parts), axis=0)


def detect_crouch_frame_anchor(metric_df, fps, zero_threshold, takeoff_idx, max_h):
    """
    先找下蹲最低点，再找预摆。

    重要修正：
    下蹲帧不再取“起跳前整个准备阶段里蹲得最低的一帧”，
    而是取“真正起跳前最后一次连续蓄力下蹲”。

    这样可以避免：
    - 测试者预摆甩手时先蹲得很深；
    - 之后又起来一点；
    - 最后才真正起跳；
    程序却把前面那次“假下蹲/预备下蹲”误当成正式下蹲。
    """
    n = len(metric_df)
    if n == 0:
        return 0, {
            "下蹲判定方法": "empty_metric_df",
            "下蹲说明": "没有有效运动数据",
            "下蹲可靠性": "低",
        }

    fps = max(float(fps), 1.0)
    takeoff_idx = clamp_idx(takeoff_idx, n)

    foot_h_s = smooth_metric_column(metric_df, "双脚最低离地", fps, SMOOTH_FOOT_SECONDS)
    hip_y_s = smooth_metric_column(metric_df, "hip_y", fps, SMOOTH_HIP_SECONDS)
    knee_s = _fallback_numeric_series(metric_df, "可见侧膝角度", ["右膝角度", "左膝角度"], fps, 0.08)
    hip_angle_s = _fallback_numeric_series(metric_df, "可见侧髋角度", ["右髋角度", "左髋角度"], fps, 0.08)

    # 只在“起跳前最后短窗口”内找下蹲。
    # 这一步是本次修正的关键：排除更早的预摆甩手假下蹲。
    guard = max(1, int(round(fps * CROUCH_END_BEFORE_TAKEOFF_SECONDS)))
    final_window = max(3, int(round(fps * FINAL_CROUCH_BEFORE_TAKEOFF_SECONDS)))

    search_end = takeoff_idx - guard
    search_start = takeoff_idx - final_window

    if search_start < 0:
        search_start = 0
    if search_end < 0:
        search_end = max(0, takeoff_idx - 1)

    # 如果短窗口太短，才轻微放宽，但不再回到 0.90 秒的大窗口。
    if search_end < search_start:
        search_start = max(0, takeoff_idx - max(2, int(round(fps * 0.25))))
        search_end = max(0, takeoff_idx - 1)

    search_start = clamp_idx(search_start, n)
    search_end = clamp_idx(search_end, n)

    if search_end < search_start:
        fallback = max(0, takeoff_idx - max(1, int(round(fps * 0.15))))
        return clamp_idx(fallback, n), {
            "下蹲判定方法": "anchor_fallback_no_final_window",
            "下蹲说明": "起跳前最后蓄力窗口太短，使用起跳前短间隔帧作为下蹲候选帧",
            "下蹲可靠性": "低",
        }

    indices = np.arange(search_start, search_end + 1)
    foot_seg = foot_h_s[indices]
    hip_y_seg = hip_y_s[indices]
    knee_seg = knee_s[indices]
    hip_angle_seg = hip_angle_s[indices]

    near_ground_threshold = max(float(zero_threshold) * 1.60, float(max_h) * PRE_SWING_NEAR_GROUND_MAXH_RATIO)
    if np.all(np.isnan(foot_seg)):
        near_ground = np.ones(len(indices), dtype=bool)
        method_suffix = "no_foot_height"
    else:
        near_ground = np.nan_to_num(foot_seg <= near_ground_threshold, nan=False).astype(bool)
        if not np.any(near_ground):
            near_ground = np.ones(len(indices), dtype=bool)
            method_suffix = "relaxed_ground"
        else:
            method_suffix = "near_ground"

    # 下蹲后必须很快出现“蹬伸趋势”：
    # 1. 膝角变大：腿开始蹬直；
    # 2. 髋部上升：身体开始向上/向前上方送出。
    # 注意图像 y 坐标越小表示位置越高，所以 hip_y 下降代表髋部上升。
    check_len = max(2, int(round(fps * CROUCH_EXTENSION_CHECK_SECONDS)))
    extension_score = np.zeros(len(indices), dtype=np.float32)
    extension_mask = np.zeros(len(indices), dtype=bool)

    for p, idx in enumerate(indices):
        future_end = min(n - 1, int(idx + check_len))
        if future_end <= idx:
            continue

        cur_knee = knee_s[idx] if idx < len(knee_s) else np.nan
        cur_hip_y = hip_y_s[idx] if idx < len(hip_y_s) else np.nan

        future_knee = knee_s[idx + 1:future_end + 1]
        future_hip_y = hip_y_s[idx + 1:future_end + 1]

        knee_delta = np.nan
        hip_rise = np.nan

        if len(future_knee) > 0 and not np.all(np.isnan(future_knee)) and not np.isnan(cur_knee):
            knee_delta = float(np.nanmax(future_knee) - cur_knee)

        if len(future_hip_y) > 0 and not np.all(np.isnan(future_hip_y)) and not np.isnan(cur_hip_y):
            hip_rise = float(cur_hip_y - np.nanmin(future_hip_y))

        knee_ok = (not np.isnan(knee_delta)) and knee_delta >= MIN_CROUCH_EXTENSION_KNEE_DELTA
        hip_ok = (not np.isnan(hip_rise)) and hip_rise >= MIN_CROUCH_EXTENSION_HIP_RISE_PX

        # 两个条件满足一个就可作为候选；两个都满足分数更高。
        extension_mask[p] = bool(knee_ok or hip_ok)

        knee_part = max(0.0, knee_delta / 25.0) if not np.isnan(knee_delta) else 0.0
        hip_part = max(0.0, hip_rise / 30.0) if not np.isnan(hip_rise) else 0.0
        extension_score[p] = float(min(1.0, 0.55 * knee_part + 0.45 * hip_part))

    # 下蹲最低点综合评分：
    # 髋部低、膝角小、髋角小，并且后面能接上起跳蹬伸。
    hip_low_score = normalize_array_score(hip_y_seg, higher_better=True)
    knee_bend_score = normalize_array_score(knee_seg, higher_better=False)
    hip_bend_score = normalize_array_score(hip_angle_seg, higher_better=False)

    # 偏好靠近起跳但仍在起跳前的帧，避免选到短窗口最前面的残余预摆。
    position_score = normalize_array_score(indices, higher_better=True)

    final_score = (
        0.34 * hip_low_score
        + 0.28 * knee_bend_score
        + 0.16 * hip_bend_score
        + 0.14 * extension_score
        + 0.08 * position_score
    )

    if len(final_score) == 0 or np.all(np.isnan(final_score)):
        fallback = int((search_start + search_end) / 2)
        return clamp_idx(fallback, n), {
            "下蹲判定方法": "anchor_fallback_empty_score",
            "下蹲说明": "下蹲评分为空，使用起跳前最后短窗口中间帧作为下蹲候选帧",
            "下蹲可靠性": "低",
            "下蹲搜索起始索引": int(search_start),
            "下蹲搜索结束索引": int(search_end),
        }

    score_threshold = float(np.nanpercentile(final_score, 50))

    # 第一优先：近地 + 分数足够 + 后面有蹬伸趋势。
    valid_mask = (
        near_ground
        & np.nan_to_num(final_score >= score_threshold, nan=False).astype(bool)
        & extension_mask
    )

    run_len = continuous_run_len(fps, 0.04, 1)
    runs = find_true_runs(valid_mask, run_len)

    reliability = "高"
    if len(runs) > 0:
        crouch_idx = choose_best_from_runs(runs, indices, final_score, prefer="best")
        method = f"final_crouch_before_takeoff_extension_{method_suffix}"
        note = "在起跳前最后短窗口内选择下蹲帧，并确认该帧后接连续蹬伸，避免把预摆甩手时的假下蹲当成正式下蹲"
    else:
        # 第二优先：短窗口内即使蹬伸趋势不明显，也只在最后短窗口找最像下蹲的一帧。
        relaxed_mask = near_ground & np.nan_to_num(final_score >= score_threshold, nan=False).astype(bool)
        relaxed_runs = find_true_runs(relaxed_mask, 1)
        if len(relaxed_runs) > 0:
            crouch_idx = choose_best_from_runs(relaxed_runs, indices, final_score, prefer="best")
            method = f"final_crouch_before_takeoff_relaxed_{method_suffix}"
            note = "未检测到足够明显的连续蹬伸趋势，但仍限制在起跳前最后短窗口内选择下蹲帧，避免选到过早的预摆假下蹲"
            reliability = "中"
        else:
            crouch_idx = int(indices[safe_nanargmax(final_score, default=len(final_score) - 1)])
            method = "final_crouch_before_takeoff_fallback"
            note = "起跳前最后短窗口内未形成稳定下蹲片段，使用该窗口内压缩综合分最高帧作为候选"
            reliability = "低"

    crouch_idx = clamp_idx(crouch_idx, n)

    min_gap = max(1, int(round(fps * MIN_CROUCH_TAKEOFF_GAP_SECONDS)))
    if crouch_idx >= takeoff_idx - min_gap:
        target = max(0, takeoff_idx - min_gap)
        lo = max(search_start, target - max(1, int(round(fps * 0.05))))
        hi = min(search_end, target + max(1, int(round(fps * 0.05))))
        local_indices = np.arange(lo, hi + 1)
        if len(local_indices) > 0:
            local_pos = [int(np.where(indices == x)[0][0]) for x in local_indices if x in set(indices.tolist())]
            if len(local_pos) > 0:
                best_local = local_pos[safe_nanargmax(final_score[local_pos], default=0)]
                crouch_idx = int(indices[best_local])
            else:
                crouch_idx = target
        else:
            crouch_idx = target

        method += "_guard_before_takeoff"
        note += "；下蹲候选过于接近起跳，已向前回退以避免把起跳伸展帧当下蹲"
        reliability = "中" if reliability == "高" else reliability

    # 保险：如果某些极端情况下还是选到短窗口外，强制拉回最后短窗口。
    if crouch_idx < search_start:
        crouch_idx = int(search_start)
        method += "_forced_into_final_window"
        note += "；下蹲候选过早，已强制限制到起跳前最后蓄力窗口内"
        reliability = "中" if reliability == "高" else reliability

    crouch_foot = foot_h_s[crouch_idx] if 0 <= crouch_idx < len(foot_h_s) else np.nan
    crouch_knee = knee_s[crouch_idx] if 0 <= crouch_idx < len(knee_s) else np.nan
    crouch_hip = hip_angle_s[crouch_idx] if 0 <= crouch_idx < len(hip_angle_s) else np.nan

    return int(crouch_idx), {
        "下蹲判定方法": method,
        "下蹲说明": note,
        "下蹲可靠性": reliability,
        "下蹲搜索起始索引": int(search_start),
        "下蹲搜索结束索引": int(search_end),
        "下蹲最后蓄力窗口秒": float(FINAL_CROUCH_BEFORE_TAKEOFF_SECONDS),
        "下蹲蹬伸检查窗口秒": float(CROUCH_EXTENSION_CHECK_SECONDS),
        "下蹲连续帧最小长度": int(run_len),
        "下蹲帧双脚最低离地": float(crouch_foot) if not np.isnan(crouch_foot) else np.nan,
        "下蹲帧可见侧膝角": float(crouch_knee) if not np.isnan(crouch_knee) else np.nan,
        "下蹲帧可见侧髋角": float(crouch_hip) if not np.isnan(crouch_hip) else np.nan,
        "起跳与下蹲间隔帧数": int(takeoff_idx - crouch_idx),
    }


def detect_preswing_frame_before_crouch(metric_df, fps, zero_threshold, crouch_idx, takeoff_idx, max_h):
    """
    在下蹲最低点之前寻找预摆候选帧。

    强规则：预摆必须优先从“手在身体后方”的帧里选。
    - 只要起跳前存在手在身后的候选帧，就不会选择手往前伸的帧作为预摆。
    - 先在下蹲前 1 秒内找；找不到就扩展到视频开头到下蹲前。
    - 如果整段下蹲前都没有检测到手在身后的帧，才输出低可信参考帧，并明确标记“未检测到手在身后”。
    """
    n = len(metric_df)
    if n == 0:
        return 0, {
            "预摆判定方法": "empty_metric_df",
            "预摆说明": "没有有效运动数据",
            "预摆可靠性": "低",
            "预摆是否严格后摆": False,
            "预摆是否手在身后": False,
        }

    crouch_idx = clamp_idx(crouch_idx, n)
    takeoff_idx = clamp_idx(takeoff_idx, n)
    foot_h_s = smooth_metric_column(metric_df, "双脚最低离地", fps, SMOOTH_FOOT_SECONDS)
    hip_y_s = smooth_metric_column(metric_df, "hip_y", fps, 0.08)
    knee_s = _fallback_numeric_series(metric_df, "可见侧膝角度", ["右膝角度", "左膝角度"], fps, 0.08)

    min_gap = max(1, int(round(float(fps) * MIN_PRE_CROUCH_GAP_SECONDS)))
    search_end = crouch_idx - min_gap
    primary_start = crouch_idx - int(round(float(fps) * PRE_CROUCH_SEARCH_SECONDS))

    if search_end < 0:
        search_end = max(0, crouch_idx - 1)
    primary_start = max(0, primary_start)

    if search_end < 0 or search_end >= n or search_end < 0:
        fallback = max(0, crouch_idx - 1)
        return clamp_idx(fallback, n), {
            "预摆判定方法": "fallback_no_before_crouch_window",
            "预摆说明": "下蹲前有效帧太少，视频可能缺少完整预摆准备过程；没有足够帧判断手臂后摆",
            "预摆可靠性": "低",
            "预摆搜索起始索引": 0,
            "预摆搜索结束索引": int(max(0, fallback)),
            "预摆与下蹲间隔帧数": int(crouch_idx - fallback),
            "预摆与起跳间隔帧数": int(takeoff_idx - fallback),
            "预摆手臂后摆分": np.nan,
            "预摆手臂前伸分": np.nan,
            "预摆是否严格后摆": False,
            "预摆是否手在身后": False,
        }

    search_end = clamp_idx(search_end, n)
    primary_start = clamp_idx(primary_start, n)

    direction = get_jump_direction(metric_df)
    run_len = continuous_run_len(fps, 0.04, 1)

    def _select_from_window(start_idx, end_idx, window_name):
        """只从手在身后的候选帧里选预摆。"""
        if end_idx < start_idx:
            return None

        indices = np.arange(int(start_idx), int(end_idx) + 1)
        if len(indices) == 0:
            return None

        foot_seg = foot_h_s[indices]
        hip_seg = hip_y_s[indices]
        knee_seg = knee_s[indices]

        near_ground_threshold = max(float(zero_threshold) * 1.70, float(max_h) * PRE_SWING_NEAR_GROUND_MAXH_RATIO)
        if np.all(np.isnan(foot_seg)):
            near_ground = np.ones(len(indices), dtype=bool)
            method_suffix = f"{window_name}_no_foot_height"
        else:
            near_ground = np.nan_to_num(foot_seg <= near_ground_threshold, nan=False).astype(bool)
            if not np.any(near_ground):
                near_ground = np.ones(len(indices), dtype=bool)
                method_suffix = f"{window_name}_relaxed_ground"
            else:
                method_suffix = f"{window_name}_near_ground"

        arm_back_raw = calculate_arm_back_raw_scores(metric_df, indices, direction)
        arm_front_raw = calculate_arm_front_raw_scores(metric_df, indices, direction)
        arm_back_raw = np.asarray(arm_back_raw, dtype=np.float32)
        arm_front_raw = np.asarray(arm_front_raw, dtype=np.float32)

        has_arm_data = np.any(~np.isnan(arm_back_raw)) or np.any(~np.isnan(arm_front_raw))
        if not has_arm_data:
            return {
                "kind": "no_arm_data",
                "indices": indices,
                "near_ground_threshold": near_ground_threshold,
                "arm_back_raw": arm_back_raw,
                "arm_front_raw": arm_front_raw,
                "method_suffix": method_suffix,
                "pre_idx": None,
                "score": None,
            }

        # 原始后摆/前伸分：向右跳时手在肩左侧为后；向左跳时手在肩右侧为后。
        # 严格后摆：后摆量足够，且不能同时明显前伸。
        strict_back_min = max(float(PRE_SWING_ARM_BACK_MIN_SCORE), 0.040)
        weak_back_min = 0.012
        front_abs_limit = 0.035
        margin_strict = 0.012
        margin_weak = 0.004

        back = np.nan_to_num(arm_back_raw, nan=-1.0, posinf=-1.0, neginf=-1.0)
        front = np.nan_to_num(arm_front_raw, nan=0.0, posinf=1.0, neginf=1.0)

        strict_back_mask = (
            near_ground
            & (back >= strict_back_min)
            & ((front <= front_abs_limit) | (back >= front + margin_strict))
        )

        # 弱后摆：后摆分不一定很大，但必须确实比前伸更明显。
        # 这一步保证：只要存在“手在身后”的帧，就不选择手明显前伸的帧。
        weak_back_mask = (
            near_ground
            & (back >= weak_back_min)
            & (back >= front + margin_weak)
        )

        time_before_crouch = (float(crouch_idx) - indices.astype(np.float32)) / max(float(fps), 1.0)
        target_t = 0.18
        distance_score = 1.0 - np.abs(time_before_crouch - target_t) / max(target_t, 1e-6)
        distance_score = np.clip(distance_score, 0.0, 1.0)

        hip_drop_score = normalize_array_score(hip_seg, higher_better=True)
        knee_bend_score = normalize_array_score(knee_seg, higher_better=False)
        prep_score = 0.45 * hip_drop_score + 0.35 * knee_bend_score + 0.20 * distance_score
        arm_back_score = normalize_array_score(back, higher_better=True)
        arm_front_score = normalize_array_score(front, higher_better=True)

        # 预摆展示分：手在身后是主条件，准备姿态和距离只是辅助。
        final_score = (
            0.78 * arm_back_score
            + 0.10 * prep_score
            + 0.12 * distance_score
            - 0.75 * arm_front_score
        )
        final_score = np.nan_to_num(final_score, nan=-1.0, posinf=-1.0, neginf=-1.0)

        strict_runs = find_true_runs(strict_back_mask, run_len)
        if len(strict_runs) > 0:
            pre_idx = choose_best_from_runs(strict_runs, indices, final_score, prefer="best")
            pos = int(np.where(indices == pre_idx)[0][0])
            return {
                "kind": "strict",
                "indices": indices,
                "near_ground_threshold": near_ground_threshold,
                "arm_back_raw": arm_back_raw,
                "arm_front_raw": arm_front_raw,
                "method_suffix": method_suffix,
                "pre_idx": int(pre_idx),
                "score": final_score,
                "pos": pos,
                "strict_mask": strict_back_mask,
                "hand_back_mask": weak_back_mask | strict_back_mask,
            }

        weak_runs = find_true_runs(weak_back_mask, run_len)
        if len(weak_runs) > 0:
            pre_idx = choose_best_from_runs(weak_runs, indices, final_score, prefer="best")
            pos = int(np.where(indices == pre_idx)[0][0])
            return {
                "kind": "weak",
                "indices": indices,
                "near_ground_threshold": near_ground_threshold,
                "arm_back_raw": arm_back_raw,
                "arm_front_raw": arm_front_raw,
                "method_suffix": method_suffix,
                "pre_idx": int(pre_idx),
                "score": final_score,
                "pos": pos,
                "strict_mask": strict_back_mask,
                "hand_back_mask": weak_back_mask | strict_back_mask,
            }

        # 窗口里有手臂数据，但没有任何“手在身后”的合格帧。
        return {
            "kind": "no_hand_back",
            "indices": indices,
            "near_ground_threshold": near_ground_threshold,
            "arm_back_raw": arm_back_raw,
            "arm_front_raw": arm_front_raw,
            "method_suffix": method_suffix,
            "pre_idx": None,
            "score": final_score,
            "strict_mask": strict_back_mask,
            "hand_back_mask": weak_back_mask | strict_back_mask,
        }

    # 1. 先在下蹲前短窗口找真正手在身后的帧。
    result = _select_from_window(primary_start, search_end, "primary")

    # 2. 短窗口找不到时，扩展到视频开头到下蹲前，避免漏掉较早的后摆帧。
    if result is None or result.get("pre_idx") is None:
        expanded = _select_from_window(0, search_end, "expanded")
        if expanded is not None and expanded.get("pre_idx") is not None:
            result = expanded

    # 3. 如果整段下蹲前都没有手在身后的帧，只能输出低可信参考帧；但明确说明不是合格预摆。
    if result is None:
        fallback = max(0, crouch_idx - min_gap)
        result = {
            "kind": "no_window",
            "indices": np.array([fallback], dtype=int),
            "near_ground_threshold": np.nan,
            "arm_back_raw": np.array([np.nan], dtype=np.float32),
            "arm_front_raw": np.array([np.nan], dtype=np.float32),
            "method_suffix": "no_window",
            "pre_idx": int(fallback),
            "pos": 0,
            "score": np.array([-1.0], dtype=np.float32),
            "strict_mask": np.array([False], dtype=bool),
            "hand_back_mask": np.array([False], dtype=bool),
        }

    if result.get("pre_idx") is not None:
        pre_idx = int(result["pre_idx"])
        indices = result["indices"]
        pos = int(result.get("pos", np.where(indices == pre_idx)[0][0] if pre_idx in set(indices.tolist()) else 0))
        kind = result.get("kind", "unknown")
    else:
        # 没有手在身后帧：为保证五张图，选“最不前伸、最靠近下蹲前准备”的参考帧。
        # 注意：这个帧不会被标记为合格预摆。
        indices = result["indices"]
        back = np.nan_to_num(result["arm_back_raw"], nan=-1.0, posinf=-1.0, neginf=-1.0)
        front = np.nan_to_num(result["arm_front_raw"], nan=0.0, posinf=1.0, neginf=1.0)
        time_before_crouch = (float(crouch_idx) - indices.astype(np.float32)) / max(float(fps), 1.0)
        early_score = normalize_array_score(time_before_crouch, higher_better=True)
        fallback_score = 0.70 * back - 1.20 * front + 0.20 * early_score
        fallback_score = np.nan_to_num(fallback_score, nan=-1.0, posinf=-1.0, neginf=-1.0)
        pos = safe_nanargmax(fallback_score, default=0)
        pre_idx = int(indices[pos])
        kind = result.get("kind", "no_hand_back")

    pre_idx = clamp_idx(pre_idx, n)
    if pre_idx >= crouch_idx:
        pre_idx = max(0, crouch_idx - min_gap)
        kind = "force_before_crouch"

    indices = result.get("indices", np.array([pre_idx], dtype=int))
    idx_list = indices.tolist() if hasattr(indices, "tolist") else list(indices)
    if pre_idx in set(int(x) for x in idx_list):
        pos = idx_list.index(pre_idx)
    else:
        pos = 0

    arm_back_raw = result.get("arm_back_raw", np.array([np.nan], dtype=np.float32))
    arm_front_raw = result.get("arm_front_raw", np.array([np.nan], dtype=np.float32))
    strict_mask = result.get("strict_mask", np.array([False] * len(indices), dtype=bool))
    hand_back_mask = result.get("hand_back_mask", np.array([False] * len(indices), dtype=bool))

    pre_arm_back = float(arm_back_raw[pos]) if pos < len(arm_back_raw) and not np.isnan(arm_back_raw[pos]) else np.nan
    pre_arm_front = float(arm_front_raw[pos]) if pos < len(arm_front_raw) and not np.isnan(arm_front_raw[pos]) else np.nan
    pre_is_strict_back = bool(pos < len(strict_mask) and bool(strict_mask[pos]))
    pre_is_hand_back = bool(pos < len(hand_back_mask) and bool(hand_back_mask[pos]))

    if kind == "strict":
        method = f"strict_hand_back_before_crouch_{result.get('method_suffix', '')}"
        reliability = "高"
        note = "检测到手臂明确在身体后方，作为高可信预摆关键帧"
    elif kind == "weak":
        method = f"weak_hand_back_before_crouch_{result.get('method_suffix', '')}"
        reliability = "中"
        note = "检测到手臂在身体后方的候选帧，作为预摆关键帧；后摆幅度不大，建议人工复核"
    else:
        method = f"no_hand_back_found_reference_{result.get('method_suffix', '')}"
        reliability = "低"
        note = "下蹲前没有检测到手在身体后方的合格帧；为保证五张图仅输出参考帧，不应把该帧当作真正预摆评价"

    if takeoff_idx - pre_idx <= max(2, int(round(float(fps) * 0.12))):
        reliability = "低"
        note += "；预摆到起跳间隔很短，视频可能缺少完整准备阶段"

    pre_height = foot_h_s[pre_idx] if 0 <= pre_idx < len(foot_h_s) else np.nan

    return int(pre_idx), {
        "预摆判定方法": method,
        "预摆说明": note,
        "预摆可靠性": reliability,
        "预摆搜索起始索引": int(max(0, min(primary_start, 0 if kind not in ["strict", "weak"] else primary_start))),
        "预摆搜索结束索引": int(search_end),
        "预摆接近地面阈值": float(result.get("near_ground_threshold", np.nan)) if not pd.isna(result.get("near_ground_threshold", np.nan)) else np.nan,
        "预摆连续帧最小长度": int(run_len),
        "预摆帧双脚最低离地": float(pre_height) if not np.isnan(pre_height) else np.nan,
        "预摆与下蹲间隔帧数": int(crouch_idx - pre_idx),
        "预摆与起跳间隔帧数": int(takeoff_idx - pre_idx),
        "预摆手臂后摆分": pre_arm_back,
        "预摆手臂前伸分": pre_arm_front,
        "预摆是否严格后摆": pre_is_strict_back,
        "预摆是否手在身后": pre_is_hand_back,
    }



def select_hand_back_preswing_before_takeoff(metric_df, fps, zero_threshold, takeoff_idx, max_h, preferred_end_idx=None):
    """
    终极预摆修正：只要起跳前存在“手在身体后方”的帧，就强制用它作为预摆展示帧。

    这个函数不再受“下蹲帧是否提前/滞后”的限制，因为下蹲一旦误判，
    再只在下蹲前找预摆会把真正的后摆帧排除掉。
    """
    n = len(metric_df)
    if n == 0:
        return None, {
            "预摆二次修正方法": "empty_metric_df",
            "预摆二次修正说明": "没有有效运动数据，无法二次修正预摆",
            "预摆是否手在身后": False,
        }

    takeoff_idx = clamp_idx(takeoff_idx, n)
    fps = max(float(fps), 1.0)
    before_takeoff_gap = max(1, int(round(fps * 0.02)))
    search_end_all = min(n - 1, max(0, takeoff_idx - before_takeoff_gap))

    if search_end_all <= 0:
        return None, {
            "预摆二次修正方法": "no_before_takeoff_window",
            "预摆二次修正说明": "起跳前有效帧太少，无法找到手在身后的预摆帧",
            "预摆是否手在身后": False,
        }

    foot_h_s = smooth_metric_column(metric_df, "双脚最低离地", fps, SMOOTH_FOOT_SECONDS)
    hip_y_s = smooth_metric_column(metric_df, "hip_y", fps, 0.08)
    knee_s = _fallback_numeric_series(metric_df, "可见侧膝角度", ["右膝角度", "左膝角度"], fps, 0.08)
    direction = get_jump_direction(metric_df)
    run_len = continuous_run_len(fps, 0.04, 1)

    near_ground_threshold = max(float(zero_threshold) * 1.90, float(max_h) * PRE_SWING_NEAR_GROUND_MAXH_RATIO)
    strict_back_min = max(float(PRE_SWING_ARM_BACK_MIN_SCORE), 0.035)
    weak_back_min = 0.010
    front_abs_limit = 0.032
    margin_strict = 0.010
    margin_weak = 0.003

    def _search(start_idx, end_idx, tag):
        start_idx = clamp_idx(start_idx, n)
        end_idx = clamp_idx(end_idx, n)
        if end_idx < start_idx:
            return None

        indices = np.arange(int(start_idx), int(end_idx) + 1)
        if len(indices) == 0:
            return None

        foot_seg = foot_h_s[indices]
        if np.all(np.isnan(foot_seg)):
            near_ground = np.ones(len(indices), dtype=bool)
        else:
            near_ground = np.nan_to_num(foot_seg <= near_ground_threshold, nan=False).astype(bool)
            # 如果地面估计失败导致全不接地，放宽接地条件，但仍然必须满足手在身后。
            if not np.any(near_ground):
                near_ground = np.ones(len(indices), dtype=bool)

        arm_back_raw = np.asarray(calculate_arm_back_raw_scores(metric_df, indices, direction), dtype=np.float32)
        arm_front_raw = np.asarray(calculate_arm_front_raw_scores(metric_df, indices, direction), dtype=np.float32)

        if not (np.any(~np.isnan(arm_back_raw)) or np.any(~np.isnan(arm_front_raw))):
            return None

        back = np.nan_to_num(arm_back_raw, nan=-1.0, posinf=-1.0, neginf=-1.0)
        front = np.nan_to_num(arm_front_raw, nan=0.0, posinf=1.0, neginf=1.0)

        strict_mask = near_ground & (back >= strict_back_min) & ((front <= front_abs_limit) | (back >= front + margin_strict))
        weak_mask = near_ground & (back >= weak_back_min) & (back >= front + margin_weak)

        # 越靠近起跳前 0.15~0.45 秒越像预摆后摆；但手在身后仍是第一优先。
        time_before_takeoff = (float(takeoff_idx) - indices.astype(np.float32)) / fps
        time_score = 1.0 - np.abs(time_before_takeoff - 0.28) / 0.36
        time_score = np.clip(time_score, 0.0, 1.0)

        hip_score = normalize_array_score(hip_y_s[indices], higher_better=True)
        knee_bend_score = normalize_array_score(knee_s[indices], higher_better=False)
        back_score = normalize_array_score(back, higher_better=True)
        front_score = normalize_array_score(front, higher_better=True)

        final_score = 0.82 * back_score + 0.08 * time_score + 0.05 * hip_score + 0.05 * knee_bend_score - 0.90 * front_score
        final_score = np.nan_to_num(final_score, nan=-1.0, posinf=-1.0, neginf=-1.0)

        strict_runs = find_true_runs(strict_mask, run_len)
        if len(strict_runs) > 0:
            idx = choose_best_from_runs(strict_runs, indices, final_score, prefer="best")
            pos = int(np.where(indices == idx)[0][0])
            return int(idx), pos, indices, arm_back_raw, arm_front_raw, strict_mask, (strict_mask | weak_mask), "strict", tag

        weak_runs = find_true_runs(weak_mask, run_len)
        if len(weak_runs) > 0:
            idx = choose_best_from_runs(weak_runs, indices, final_score, prefer="best")
            pos = int(np.where(indices == idx)[0][0])
            return int(idx), pos, indices, arm_back_raw, arm_front_raw, strict_mask, (strict_mask | weak_mask), "weak", tag

        return None

    windows = []
    if preferred_end_idx is not None:
        preferred_end = min(search_end_all, int(preferred_end_idx))
        if preferred_end >= 0:
            windows.append((0, preferred_end, "before_current_crouch"))
    windows.append((0, search_end_all, "before_takeoff_global"))

    result = None
    for s, e, tag in windows:
        result = _search(s, e, tag)
        if result is not None:
            break

    if result is None:
        return None, {
            "预摆二次修正方法": "no_hand_back_before_takeoff",
            "预摆二次修正说明": "起跳前没有检测到手在身体后方的合格帧；不能把手前伸帧当作真正预摆",
            "预摆可靠性": "低",
            "预摆是否严格后摆": False,
            "预摆是否手在身后": False,
        }

    idx, pos, indices, arm_back_raw, arm_front_raw, strict_mask, hand_back_mask, kind, tag = result
    is_strict = bool(kind == "strict")
    reliability = "高" if is_strict else "中"
    note = "已二次修正：从起跳前所有帧中重新选择手在身体后方的预摆帧"
    if not is_strict:
        note += "；后摆信号偏弱，建议人工复核"

    return int(idx), {
        "预摆二次修正方法": f"{kind}_hand_back_global_{tag}",
        "预摆二次修正说明": note,
        "预摆可靠性": reliability,
        "预摆手臂后摆分": float(arm_back_raw[pos]) if pos < len(arm_back_raw) and not np.isnan(arm_back_raw[pos]) else np.nan,
        "预摆手臂前伸分": float(arm_front_raw[pos]) if pos < len(arm_front_raw) and not np.isnan(arm_front_raw[pos]) else np.nan,
        "预摆是否严格后摆": is_strict,
        "预摆是否手在身后": True,
    }


def select_crouch_between_preswing_and_takeoff(metric_df, fps, zero_threshold, pre_idx, takeoff_idx, max_h):
    """当预摆被二次修正到当前下蹲之后时，重新在预摆和起跳之间找下蹲最低点。"""
    n = len(metric_df)
    if n == 0:
        return None, {}

    fps = max(float(fps), 1.0)
    pre_idx = clamp_idx(pre_idx, n)
    takeoff_idx = clamp_idx(takeoff_idx, n)
    # 预摆二次修正后重找下蹲时，也不能回到过早的预摆假下蹲。
    # 搜索范围取：预摆之后 与 起跳前最后蓄力窗口 的交集。
    start_after_pre = pre_idx + max(1, int(round(fps * 0.03)))
    start_final_window = takeoff_idx - max(3, int(round(fps * FINAL_CROUCH_BEFORE_TAKEOFF_SECONDS)))
    start = max(start_after_pre, start_final_window)
    end = takeoff_idx - max(1, int(round(fps * MIN_CROUCH_TAKEOFF_GAP_SECONDS)))
    if end < start:
        # 如果交集太短，优先保证“靠近起跳”，而不是回到很早的假下蹲。
        start = max(0, takeoff_idx - max(2, int(round(fps * 0.25))))
        end = takeoff_idx - max(1, int(round(fps * MIN_CROUCH_TAKEOFF_GAP_SECONDS)))
        if end < start:
            return None, {}

    indices = np.arange(int(start), int(end) + 1)
    if len(indices) == 0:
        return None, {}

    foot_h_s = smooth_metric_column(metric_df, "双脚最低离地", fps, SMOOTH_FOOT_SECONDS)
    hip_y_s = smooth_metric_column(metric_df, "hip_y", fps, 0.08)
    knee_s = _fallback_numeric_series(metric_df, "可见侧膝角度", ["右膝角度", "左膝角度"], fps, 0.08)
    hip_angle_s = _fallback_numeric_series(metric_df, "可见侧髋角度", ["右髋角度", "左髋角度"], fps, 0.08)

    foot_seg = foot_h_s[indices]
    near_ground_threshold = max(float(zero_threshold) * 1.90, float(max_h) * PRE_SWING_NEAR_GROUND_MAXH_RATIO)
    if np.all(np.isnan(foot_seg)):
        near_ground = np.ones(len(indices), dtype=bool)
    else:
        near_ground = np.nan_to_num(foot_seg <= near_ground_threshold, nan=False).astype(bool)
        if not np.any(near_ground):
            near_ground = np.ones(len(indices), dtype=bool)

    knee_score = normalize_array_score(knee_s[indices], higher_better=False)
    hip_angle_score = normalize_array_score(hip_angle_s[indices], higher_better=False)
    hip_low_score = normalize_array_score(hip_y_s[indices], higher_better=True)
    time_after_pre = (indices.astype(np.float32) - float(pre_idx)) / fps
    time_score = np.clip(time_after_pre / 0.25, 0.0, 1.0)

    score = 0.42 * knee_score + 0.32 * hip_angle_score + 0.20 * hip_low_score + 0.06 * time_score
    score = np.nan_to_num(score, nan=-1.0, posinf=-1.0, neginf=-1.0)
    score[~near_ground] -= 1.0

    pos = safe_nanargmax(score, default=0)
    idx = int(indices[pos])
    return idx, {
        "下蹲二次修正方法": "between_repaired_preswing_and_takeoff",
        "下蹲二次修正说明": "由于预摆被二次修正，重新在预摆和起跳之间选择下蹲最低点",
        "下蹲可靠性": "中",
        "预摆与下蹲间隔帧数": int(idx - pre_idx),
        "起跳与下蹲间隔帧数": int(takeoff_idx - idx),
    }

def enforce_ordered_display_keyframes(pre_idx, crouch_idx, takeoff_idx, flight_idx, landing_idx, n, fps):
    """
    最终兜底：保证五张展示图一定有顺序，并尽量避免前 3 张挤在相邻帧。
    注意：这是展示层兜底，不代表这些帧一定高可信；可靠性由 info 字段说明。
    """
    min_pre_crouch = max(1, int(round(float(fps) * MIN_PRE_CROUCH_GAP_SECONDS)))
    min_crouch_takeoff = max(1, int(round(float(fps) * MIN_CROUCH_TAKEOFF_GAP_SECONDS)))
    min_basic = 1

    pre_idx = clamp_idx(pre_idx, n)
    crouch_idx = clamp_idx(crouch_idx, n)
    takeoff_idx = clamp_idx(takeoff_idx, n)
    flight_idx = clamp_idx(flight_idx, n)
    landing_idx = clamp_idx(landing_idx, n)

    changed = []

    if crouch_idx >= takeoff_idx - min_crouch_takeoff:
        old = crouch_idx
        crouch_idx = max(0, takeoff_idx - min_crouch_takeoff)
        if crouch_idx != old:
            changed.append("下蹲回退到起跳前")

    if pre_idx >= crouch_idx - min_pre_crouch:
        old = pre_idx
        pre_idx = max(0, crouch_idx - min_pre_crouch)
        if pre_idx != old:
            changed.append("预摆回退到下蹲前")

    # 后三帧只要求严格递增，避免极短腾空视频被过度改动。
    if takeoff_idx <= crouch_idx:
        old = takeoff_idx
        takeoff_idx = min(n - 1, crouch_idx + min_basic)
        if takeoff_idx != old:
            changed.append("起跳后移保持顺序")

    if flight_idx <= takeoff_idx:
        old = flight_idx
        flight_idx = min(n - 1, takeoff_idx + min_basic)
        if flight_idx != old:
            changed.append("腾空后移保持顺序")

    if landing_idx <= flight_idx:
        old = landing_idx
        landing_idx = min(n - 1, flight_idx + min_basic)
        if landing_idx != old:
            changed.append("落地后移保持顺序")

    # 如果后移导致越界，再从落地往前反向压缩，至少保持顺序。
    vals = [pre_idx, crouch_idx, takeoff_idx, flight_idx, landing_idx]
    vals[-1] = min(vals[-1], n - 1)
    for i in range(len(vals) - 2, -1, -1):
        if vals[i] >= vals[i + 1]:
            vals[i] = max(0, vals[i + 1] - 1)
            changed.append("越界后反向压缩关键帧顺序")

    return [int(clamp_idx(x, n)) for x in vals], "；".join(dict.fromkeys(changed))


# =========================
# 五个关键帧检测
# =========================

def detect_keyframes(metric_df, fps, zero_threshold):
    n = len(metric_df)

    if n == 0:
        return {}, {}

    if n < 5:
        keyframes = {
            "预摆": 0,
            "下蹲": min(1, n - 1),
            "起跳": min(2, n - 1),
            "腾空": min(3, n - 1),
            "落地": n - 1,
        }
        return keyframes, {
            "落地判定方法": "too_few_frames",
            "落地可靠性": "低",
            "落地说明": "有效帧太少，使用兜底关键帧",
            "关键帧判定版本": "预摆下蹲起跳腾空落地_完整函数_无标准目录版_v17",
        }

    foot_h_s = smooth_metric_column(metric_df, "双脚最低离地", fps, 0.08)
    if np.all(np.isnan(foot_h_s)):
        keyframes = {
            "预摆": 0,
            "下蹲": int(n * 0.25),
            "起跳": int(n * 0.40),
            "腾空": int(n * 0.60),
            "落地": n - 1,
        }
        return keyframes, {
            "落地判定方法": "all_foot_height_nan",
            "落地可靠性": "低",
            "落地说明": "脚部高度全为空，使用比例兜底关键帧",
            "关键帧判定版本": "预摆下蹲起跳腾空落地_完整函数_无标准目录版_v17",
        }

    air_start, air_end, flight_idx, max_h, air_threshold, reliable_air, air_event_info = detect_air_phase(metric_df, fps, zero_threshold)

    takeoff_idx, takeoff_info = detect_takeoff_frame(
        metric_df=metric_df,
        fps=fps,
        zero_threshold=zero_threshold,
        air_start=air_start,
        flight_idx=flight_idx,
        max_h=max_h,
        reliable_air=reliable_air,
    )

    # 新版准备阶段逻辑：先找下蹲最低点，再回头找预摆。
    # 这样可以避免“预摆选晚 -> 下蹲也被迫选到起跳前一帧”的连锁错误。
    crouch_idx, crouch_info = detect_crouch_frame_anchor(
        metric_df=metric_df,
        fps=fps,
        zero_threshold=zero_threshold,
        takeoff_idx=takeoff_idx,
        max_h=max_h,
    )

    pre_idx, preswing_info = detect_preswing_frame_before_crouch(
        metric_df=metric_df,
        fps=fps,
        zero_threshold=zero_threshold,
        crouch_idx=crouch_idx,
        takeoff_idx=takeoff_idx,
        max_h=max_h,
    )

    touchdown_idx, landing_idx, landing_info = detect_touchdown_and_landing(
        metric_df=metric_df,
        air_start=air_start,
        air_end=air_end,
        flight_idx=flight_idx,
        max_h=max_h,
        fps=fps,
        zero_threshold=zero_threshold,
        reliable_air=reliable_air,
    )

    # 关键修正：
    # 预摆“手在身后”必须依赖真实跳跃方向。
    # 这里用“起跳附近 -> 落地附近”的人体中心 x 位移判断方向，
    # 避免旧版用准备阶段/全视频首尾中心点导致左右方向被判反。
    fixed_direction, direction_info = infer_jump_direction_from_takeoff_landing(
        metric_df=metric_df,
        takeoff_idx=takeoff_idx,
        landing_idx=touchdown_idx,
        fps=fps,
    )
    metric_df["jump_direction_fixed"] = fixed_direction
    landing_info.update(direction_info)
    landing_info.update(air_event_info)

    # v29：用户版“05_落地”图片用第一次触地附近，而不是缓冲最深帧。
    # landing_idx 仍保留在 landing_info 里，供报告判断缓冲/稳定性使用。
    landing_display_idx = clamp_idx(
        touchdown_idx + int(round(float(fps) * LANDING_DISPLAY_AFTER_TOUCHDOWN_SECONDS)),
        n
    )

    key_idxs, display_guard_note = enforce_ordered_display_keyframes(
        pre_idx=pre_idx,
        crouch_idx=crouch_idx,
        takeoff_idx=takeoff_idx,
        flight_idx=flight_idx,
        landing_idx=landing_display_idx,
        n=n,
        fps=fps,
    )

    if landing_display_idx != landing_idx:
        display_guard_note = (
            (display_guard_note + "；") if display_guard_note else ""
        ) + "v29落地展示帧改为第一次触地附近"
        landing_info["落地展示索引"] = int(landing_display_idx)
        landing_info["落地展示说明"] = "用户版05_落地图片使用第一次触地附近帧，落地缓冲索引仍用于内部稳定性分析"

    # 最终修正：展示顺序兜底可能会把预摆回退到“手前伸”的帧。
    # 因此在最终输出前，再从起跳前全局搜索一次“手在身体后方”的帧。
    min_pre_crouch = max(1, int(round(float(fps) * MIN_PRE_CROUCH_GAP_SECONDS)))
    repaired_pre_idx, repaired_pre_info = select_hand_back_preswing_before_takeoff(
        metric_df=metric_df,
        fps=fps,
        zero_threshold=zero_threshold,
        takeoff_idx=key_idxs[2],
        max_h=max_h,
        preferred_end_idx=key_idxs[1] - min_pre_crouch,
    )
    if repaired_pre_idx is not None:
        if repaired_pre_idx != key_idxs[0]:
            display_guard_note = (display_guard_note + "；" if display_guard_note else "") + "预摆二次修正为手在身后帧"
        key_idxs[0] = int(repaired_pre_idx)
        preswing_info.update(repaired_pre_info)

        # 如果二次修正后的预摆跑到了当前下蹲之后，说明原下蹲也可能被选早了，重找下蹲。
        if key_idxs[1] <= key_idxs[0]:
            new_crouch_idx, new_crouch_info = select_crouch_between_preswing_and_takeoff(
                metric_df=metric_df,
                fps=fps,
                zero_threshold=zero_threshold,
                pre_idx=key_idxs[0],
                takeoff_idx=key_idxs[2],
                max_h=max_h,
            )
            if new_crouch_idx is not None:
                key_idxs[1] = int(new_crouch_idx)
                crouch_info.update(new_crouch_info)
                display_guard_note = (display_guard_note + "；" if display_guard_note else "") + "下蹲随预摆二次修正"
            else:
                key_idxs[1] = min(max(key_idxs[0] + min_pre_crouch, key_idxs[1]), max(key_idxs[0] + 1, key_idxs[2] - 1))
                display_guard_note = (display_guard_note + "；" if display_guard_note else "") + "下蹲顺序兜底调整"
    else:
        preswing_info.update(repaired_pre_info)

    keyframes = {
        "预摆": int(key_idxs[0]),
        "下蹲": int(key_idxs[1]),
        "起跳": int(key_idxs[2]),
        "腾空": int(key_idxs[3]),
        "落地": int(key_idxs[4]),
    }

    landing_info["腾空阈值"] = float(air_threshold)
    landing_info.update(takeoff_info)
    landing_info.update(preswing_info)
    landing_info.update(crouch_info)
    if display_guard_note:
        landing_info["关键帧展示兜底调整"] = display_guard_note
    landing_info["关键帧判定版本"] = "v46_首跳锁定_忽略落地后二次蹦跳_第一触地测距"

    return keyframes, landing_info



# =========================
# v46 首次起跳锁定辅助函数
# =========================
def _v46_zero_abs_cm_near_index(metric_df, idx, fps, window_seconds=0.18):
    """
    返回某一帧附近，离 0cm 起跳线最近的脚部距离绝对值。
    用于判断某个运动段/腾空段是否从起跳线附近开始。
    """
    try:
        axis_info, axis_msg = _load_zero_line_axis(MAT_CONFIG_PATH)
        if axis_info is None:
            return np.nan, axis_msg

        wf = max(2, int(round(max(float(fps), 1.0) * float(window_seconds))))
        res = _stage_nearest_zero_foot_cm(metric_df, int(idx), axis_info, window_frames=wf)
        return float(res.get("abs_cm", np.nan)), str(res.get("note", ""))
    except Exception as e:
        return np.nan, str(e)


def _v46_is_near_zero_start(metric_df, idx, fps, tolerance_cm):
    abs_cm, msg = _v46_zero_abs_cm_near_index(metric_df, idx, fps)
    try:
        if np.isnan(float(abs_cm)):
            return False, abs_cm, msg
        return abs(float(abs_cm)) <= float(tolerance_cm), float(abs_cm), msg
    except Exception:
        return False, np.nan, msg



def detect_primary_action_window(metric_df, fps):
    """
    自动截取本次立定跳远动作窗口。

    解决的问题：
    - 使用者跳完后自然走出画面；
    - 后面的离场/出画帧污染地面估计、腾空段检测和落地判断。

    思路：
    - 不直接用“全视频最高离地”找腾空，因为后面离场时脚点可能乱跳；
    - 先找第一次明显的水平位移，认为这是本次起跳动作开始附近；
    - 截取它前后一段时间作为正式分析窗口；
    - 后续在该窗口内重新估计地面和关键帧。
    """
    info = {
        "动作窗口方法": "未截取",
        "动作窗口起始索引": 0,
        "动作窗口结束索引": max(0, len(metric_df) - 1) if metric_df is not None else 0,
        "动作窗口起始帧": np.nan,
        "动作窗口结束帧": np.nan,
        "动作窗口说明": "",
    }

    if metric_df is None or len(metric_df) < 10 or "target_center_x" not in metric_df.columns:
        info["动作窗口说明"] = "数据过少或缺少人体中心，使用全视频"
        return 0, max(0, len(metric_df) - 1), info

    n = len(metric_df)

    try:
        fps = max(float(fps), 1.0)
    except Exception:
        fps = 30.0

    center = pd.to_numeric(metric_df["target_center_x"], errors="coerce").values.astype(float)
    if np.all(np.isnan(center)):
        info["动作窗口说明"] = "人体中心全为空，使用全视频"
        return 0, n - 1, info

    # 简单插值，避免少量缺失导致速度断裂。
    center_s = pd.Series(center).interpolate(limit_direction="both").values
    center_s = smooth_series(center_s, max(2, int(round(fps * 0.10)))).values

    ph = get_person_height(metric_df)
    if pd.isna(ph) or ph <= 1:
        ph = 300.0

    dx = np.diff(center_s, prepend=center_s[0])
    abs_dx = np.abs(dx)

    look = max(2, int(round(fps * ACTION_MOTION_LOOKAHEAD_SECONDS)))
    run_len = max(2, int(round(fps * ACTION_MOTION_RUN_SECONDS)))

    # 单帧速度阈值 + 未来一小段的累计位移阈值。
    # 这样可以避开站立时的骨骼点抖动。
    speed_thr = max(2.5, float(ph) * 0.010)
    disp_thr = max(25.0, float(ph) * 0.080)

    candidate = np.zeros(n, dtype=bool)

    valid_kpts = np.ones(n, dtype=bool)
    if "target_valid_kpts" in metric_df.columns:
        kpts = pd.to_numeric(metric_df["target_valid_kpts"], errors="coerce").fillna(0).values
        valid_kpts &= kpts >= 8

    for i in range(0, max(1, n - look)):
        future_disp = abs(float(center_s[i + look]) - float(center_s[i]))
        if abs_dx[i] >= speed_thr and future_disp >= disp_thr and valid_kpts[i]:
            candidate[i] = True

    runs = find_true_runs(candidate, run_len)

    if len(runs) == 0:
        info["动作窗口说明"] = "未找到明显起跳运动，使用全视频"
        if "frame" in metric_df.columns:
            info["动作窗口起始帧"] = int(metric_df.loc[0, "frame"])
            info["动作窗口结束帧"] = int(metric_df.loc[n - 1, "frame"])
        return 0, n - 1, info

    # v28：不再选择“第一个”候选运动段，而是在多个候选里选主跳跃段。
    # 评分依据：未来一段时间的人体中心水平位移 + 脚离地峰值 + 连续运动长度。
    # 这样可以避开视频开头站立微动、起跳前身体前倾、小幅假动作。
    ignore_initial = int(round(fps * ACTION_IGNORE_INITIAL_MOTION_SECONDS))

    try:
        foot_h_for_window = smooth_metric_column(metric_df, "双脚最低离地", fps, 0.08)
    except Exception:
        foot_h_for_window = np.full(n, np.nan, dtype=np.float32)

    main_jump_air_threshold = max(
        ACTION_MAIN_JUMP_MIN_AIR_PX,
        float(ph) * ACTION_MAIN_JUMP_MIN_AIR_PERSON_RATIO
    )

    def _run_peak_height(run):
        s = int(run[0])
        future = min(n - 1, s + int(round(fps * ACTION_MAIN_JUMP_FUTURE_SECONDS)))
        seg = foot_h_for_window[s:future + 1]
        if len(seg) == 0 or np.all(np.isnan(seg)):
            return 0.0
        return float(np.nanmax(seg))

    def _run_future_disp(run):
        s = int(run[0])
        pre = max(0, s - int(round(fps * 0.10)))
        future = min(n - 1, s + int(round(fps * ACTION_MAIN_JUMP_FUTURE_SECONDS)))
        return abs(float(center_s[future]) - float(center_s[pre]))

    def _score_action_run(run):
        s, e = int(run[0]), int(run[1])
        disp = _run_future_disp(run)
        peak_h = _run_peak_height(run)
        duration = max(1, e - s + 1)
        score = (
            disp
            + ACTION_MAIN_JUMP_FOOT_WEIGHT * peak_h
            + ACTION_MAIN_JUMP_DURATION_WEIGHT * duration
        )
        # 视频刚开始的候选只有在没有后续主跳时才考虑。
        if s < ignore_initial:
            score -= 1000.0
        return float(score)

    later_runs = [r for r in runs if int(r[0]) >= ignore_initial]
    candidate_runs = later_runs if len(later_runs) > 0 else runs

    # 如果存在有明显离地峰值的候选，优先在这些候选中选，避免后续走步/离场抢占。
    jump_like_runs = [r for r in candidate_runs if _run_peak_height(r) >= main_jump_air_threshold]
    if len(jump_like_runs) > 0:
        candidate_runs = jump_like_runs

    # v46：优先锁定“从 0cm 起跳线附近开始的第一段跳跃”。
    # 这样落地后又向前小跳/调整步时，不会把后面那一下选成主跳跃。
    zero_start_runs = []
    zero_debug = []
    if FIRST_JUMP_LOCK_ENABLE:
        for r in candidate_runs:
            s = int(r[0])
            ok_zero, abs_cm, zmsg = _v46_is_near_zero_start(
                metric_df, s, fps, FIRST_JUMP_START_ZERO_TOLERANCE_CM
            )
            zero_debug.append(f"{s}:{abs_cm:.1f}" if not np.isnan(_zero_check_safe_float(abs_cm)) else f"{s}:nan")
            if ok_zero:
                zero_start_runs.append(r)

    used_first_jump_lock = False
    if FIRST_JUMP_LOCK_ENABLE and len(zero_start_runs) > 0:
        # 重点：不是选分数最高，而是选“起跳线附近的第一段”。
        chosen_run = sorted(zero_start_runs, key=lambda r: int(r[0]))[0]
        used_first_jump_lock = True
    else:
        chosen_run = sorted(candidate_runs, key=_score_action_run, reverse=True)[0]

    chosen_score = _score_action_run(chosen_run)
    chosen_disp = _run_future_disp(chosen_run)
    chosen_peak = _run_peak_height(chosen_run)

    if used_first_jump_lock:
        ok_zero, chosen_zero_abs, _ = _v46_is_near_zero_start(
            metric_df, int(chosen_run[0]), fps, FIRST_JUMP_START_ZERO_TOLERANCE_CM
        )
        info["动作窗口说明"] = (
            f"v46首跳锁定：从{len(runs)}个候选运动段中，选择起跳线附近的第一段；"
            f"start={int(chosen_run[0])}, zero_abs={chosen_zero_abs:.1f}cm, "
            f"score={chosen_score:.1f}, future_disp={chosen_disp:.1f}px, peak_h={chosen_peak:.1f}px"
        )
    elif chosen_run != runs[0]:
        info["动作窗口说明"] = (
            f"v46未找到起跳线附近候选，沿用得分最高主跳跃段；"
            f"候选zero_abs={','.join(zero_debug[:8])}；"
            f"score={chosen_score:.1f}, future_disp={chosen_disp:.1f}px, peak_h={chosen_peak:.1f}px"
        )
    elif not info.get("动作窗口说明"):
        info["动作窗口说明"] = (
            f"v46主跳跃段选择：使用首个候选；"
            f"score={chosen_score:.1f}, future_disp={chosen_disp:.1f}px, peak_h={chosen_peak:.1f}px"
        )

    motion_start = int(chosen_run[0])

    start_idx = max(0, motion_start - int(round(fps * ACTION_WINDOW_BEFORE_MOTION_SECONDS)))
    after_seconds = FIRST_JUMP_WINDOW_AFTER_MOTION_SECONDS if used_first_jump_lock else ACTION_WINDOW_AFTER_MOTION_SECONDS
    end_idx = min(n - 1, motion_start + int(round(fps * after_seconds)))

    # 防止窗口过短。
    min_window = int(round(fps * 1.2))
    if end_idx - start_idx < min_window:
        end_idx = min(n - 1, start_idx + min_window)

    info["动作窗口方法"] = "first_zero_line_jump_lock_v46" if used_first_jump_lock else "best_main_jump_motion_v28"
    info["动作窗口起始索引"] = int(start_idx)
    info["动作窗口结束索引"] = int(end_idx)
    if "frame" in metric_df.columns:
        info["动作窗口起始帧"] = int(metric_df.loc[start_idx, "frame"])
        info["动作窗口结束帧"] = int(metric_df.loc[end_idx, "frame"])
    if not info.get("动作窗口说明"):
        info["动作窗口说明"] = (
            "已自动截取本次跳跃动作窗口；窗口后的自然离场不参与关键帧检测"
        )
    return int(start_idx), int(end_idx), info



def get_action_end_index_after_touchdown(metric_df, landing_info, keyframes, fps):
    """
    本次立定跳远动作的有效分析结束点。

    逻辑：
    - 以第一次触地帧为基准；
    - 触地后一小段时间用于落地缓冲和稳定性观察；
    - 再往后的走路、离场、出画，不再参与阶段均值和动作建议。

    注意：
    这不是说视频后面的帧无效，而是它们已经不属于本次立定跳远动作本身。
    """
    n = len(metric_df)
    if n == 0:
        return 0

    try:
        fps = max(float(fps), 1.0)
    except Exception:
        fps = 30.0

    touchdown_idx = None
    if landing_info is not None:
        touchdown_idx = landing_info.get("落地触地索引", None)

    if touchdown_idx is None:
        touchdown_idx = keyframes.get("落地", n - 1) if keyframes is not None else n - 1

    touchdown_idx = clamp_idx(int(touchdown_idx), n)
    action_end_idx = touchdown_idx + int(round(fps * ACTION_END_AFTER_TOUCHDOWN_SECONDS))
    return clamp_idx(action_end_idx, n)


def mark_after_action_end(metric_df, action_end_idx):
    """
    把动作结束后的帧标记为“动作结束后”。
    这样它们仍保留在逐帧 CSV 里，方便调试；
    但阶段均值只会统计 预摆/下蹲/起跳/腾空/落地 五个正式阶段。
    """
    if metric_df is None or len(metric_df) == 0:
        return metric_df

    n = len(metric_df)
    action_end_idx = clamp_idx(action_end_idx, n)

    metric_df = metric_df.copy()
    if "阶段" not in metric_df.columns:
        return metric_df

    if action_end_idx + 1 < n:
        metric_df.loc[action_end_idx + 1:, "阶段"] = "动作结束后"

    return metric_df



def assign_stage_by_keyframes(metric_df, keyframes):
    n = len(metric_df)

    if n == 0:
        return metric_df

    key_order = [clamp_idx(keyframes[s], n) for s in STAGES if s in keyframes]
    stage_order = [s for s in STAGES if s in keyframes]

    if len(key_order) == 0:
        metric_df["阶段"] = ""
        return metric_df

    boundaries = []
    for i in range(len(key_order) - 1):
        boundaries.append((key_order[i] + key_order[i + 1]) / 2)

    assigned = []
    for i in range(n):
        stage_idx = 0
        while stage_idx < len(boundaries) and i > boundaries[stage_idx]:
            stage_idx += 1
        stage_idx = min(stage_idx, len(stage_order) - 1)
        assigned.append(stage_order[stage_idx])

    metric_df["阶段"] = assigned

    return metric_df

# =========================
# 保存关键帧图片 + 角度中文标注
# =========================

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False


CHINESE_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",      # 微软雅黑
    r"C:\Windows\Fonts\simhei.ttf",    # 黑体
    r"C:\Windows\Fonts\simsun.ttc",    # 宋体
    r"C:\Windows\Fonts\simkai.ttf",    # 楷体
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]


def get_chinese_font(size=26):
    if not PIL_AVAILABLE:
        return None

    for font_path in CHINESE_FONT_CANDIDATES:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                pass

    # Windows 下有时可以直接按字体名加载
    for font_name in ["msyh.ttc", "simhei.ttf", "simsun.ttc"]:
        try:
            return ImageFont.truetype(font_name, size)
        except Exception:
            pass

    try:
        return ImageFont.load_default()
    except Exception:
        return None


def format_number(value, digits=1, suffix=""):
    try:
        if pd.isna(value):
            return "--"
        return f"{float(value):.{digits}f}{suffix}"
    except Exception:
        return "--"


def bool_to_cn(value):
    if isinstance(value, str):
        return "是" if value.lower() in ["true", "1", "yes", "是"] else "否"
    return "是" if bool(value) else "否"


def draw_keypoints(frame, kp):
    for i, p in enumerate(kp):
        if is_kp_valid(kp, i):
            cv2.circle(frame, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)

    for a, b in skeleton_pairs:
        if is_kp_valid(kp, a) and is_kp_valid(kp, b):
            p1 = (int(kp[a][0]), int(kp[a][1]))
            p2 = (int(kp[b][0]), int(kp[b][1]))
            cv2.line(frame, p1, p2, (255, 0, 0), 2)

    return frame


def build_keyframe_panel_lines(stage, frame_number, metric_row=None, landing_info=None):
    lines = [f"{stage} | 第 {frame_number} 帧"]

    if metric_row is not None:
        visible_side = metric_row.get("可见侧", "未知") if "可见侧" in metric_row.index else "未知"
        lines.append(f"可见侧：{visible_side}")
        lines.append(
            f"膝角：右 {format_number(metric_row.get('右膝角度'), 1, '°')}  左 {format_number(metric_row.get('左膝角度'), 1, '°')}  可见侧 {format_number(metric_row.get('可见侧膝角度'), 1, '°')}"
        )
        lines.append(
            f"髋角：右 {format_number(metric_row.get('右髋角度'), 1, '°')}  左 {format_number(metric_row.get('左髋角度'), 1, '°')}  可见侧 {format_number(metric_row.get('可见侧髋角度'), 1, '°')}"
        )
        lines.append(
            f"躯干前倾：{format_number(metric_row.get('身体前倾'), 1, '°')}  来源：{metric_row.get('身体前倾来源', '未知')}"
        )
        lines.append(
            f"肩角：右 {format_number(metric_row.get('右肩角度'), 1, '°')}  左 {format_number(metric_row.get('左肩角度'), 1, '°')}"
        )
        lines.append(
            f"肘角：右 {format_number(metric_row.get('右肘角度'), 1, '°')}  左 {format_number(metric_row.get('左肘角度'), 1, '°')}"
        )
        lines.append(
            f"踝角：右 {format_number(metric_row.get('右踝角度'), 1, '°')}  左 {format_number(metric_row.get('左踝角度'), 1, '°')}  双脚最低离地：{format_number(metric_row.get('双脚最低离地'), 1, 'px')}"
        )

        if 'target_edge' in metric_row.index:
            lines.append(f"人物出画/贴边：{bool_to_cn(metric_row.get('target_edge'))}")

        if 'target_valid_kpts' in metric_row.index:
            lines.append(f"有效关键点数：{format_number(metric_row.get('target_valid_kpts'), 0)}")

    if stage == "落地" and landing_info is not None:
        lines.append(f"落地可靠性：{landing_info.get('落地可靠性', '未知')}")
        lines.append(f"疑似手撑地：{landing_info.get('疑似手撑地', '未知')}")

    return lines


def draw_chinese_panel(frame, lines):
    """在图片左上角画中文信息面板。优先用 PIL 中文字体，失败则用 OpenCV 英文兜底。"""
    if PIL_AVAILABLE:
        try:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
            overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            title_font = get_chinese_font(34)
            text_font = get_chinese_font(22)

            # 根据文字数量估算面板大小，避免挡住太多画面
            line_heights = []
            max_width = 0
            for i, line in enumerate(lines):
                font = title_font if i == 0 else text_font
                try:
                    bbox = draw.textbbox((0, 0), line, font=font)
                    w = bbox[2] - bbox[0]
                    h = bbox[3] - bbox[1]
                except Exception:
                    w = len(line) * 18
                    h = 26
                max_width = max(max_width, w)
                line_heights.append(max(24, h + 8))

            x0, y0 = 20, 20
            panel_w = min(image.size[0] - 40, max_width + 28)
            panel_h = min(image.size[1] - 40, sum(line_heights) + 24)

            draw.rounded_rectangle(
                (x0, y0, x0 + panel_w, y0 + panel_h),
                radius=12,
                fill=(0, 0, 0, 145),
                outline=(255, 255, 255, 90),
                width=2,
            )

            y = y0 + 12
            for i, line in enumerate(lines):
                if y > y0 + panel_h - 24:
                    break
                font = title_font if i == 0 else text_font
                fill = (255, 60, 60, 255) if i == 0 else (255, 255, 255, 255)
                draw.text((x0 + 14, y), line, font=font, fill=fill)
                y += line_heights[i]

            result = Image.alpha_composite(image, overlay).convert("RGB")
            return cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
        except Exception:
            pass

    # 兜底：OpenCV 不支持中文，这里用英文避免乱码
    fallback = ["Angle Check"] + [str(x).encode("ascii", "ignore").decode("ascii") for x in lines[1:4]]
    y = 45
    for i, line in enumerate(fallback):
        cv2.putText(
            frame,
            line,
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8 if i > 0 else 1.0,
            (0, 0, 255) if i == 0 else (255, 255, 255),
            2,
        )
        y += 32
    return frame


def _metric_row_to_annotation(stage, frame_number, metric_row=None, landing_info=None):
    """把关键帧图片原本显示的中文标注改为结构化 CSV 行。"""
    row = {
        "阶段": stage,
        "帧号": int(frame_number),
    }

    if metric_row is not None:
        for col in [
            "可见侧",
            "右膝角度", "左膝角度", "可见侧膝角度",
            "右髋角度", "左髋角度", "可见侧髋角度",
            "右髋角度来源", "左髋角度来源",
            "右踝角度", "左踝角度",
            "右肩角度", "左肩角度", "右肘角度", "左肘角度",
            "肩中心躯干前倾", "可见侧躯干前倾", "身体前倾", "身体前倾来源",
            "右脚离地", "左脚离地", "双脚最低离地",
            "target_state", "target_valid_kpts", "target_area_ratio", "target_edge", "target_track_dist_ratio",
        ]:
            try:
                if col in metric_row.index:
                    row[col] = metric_row.get(col)
            except Exception:
                pass

    if stage == "落地" and landing_info is not None:
        for col in [
            "落地可靠性", "疑似手撑地", "落地判定方法", "落地说明",
            "是否检测到完整腾空段", "脚接地阈值", "最大离地高度",
            "落地缓冲选择方法", "起跳判定方法", "起跳说明",
            "起跳帧双脚最低离地", "起跳帧可见侧膝角", "起跳帧可见侧髋角",
        ]:
            if col in landing_info:
                row[col] = landing_info.get(col)

    return row


def save_keyframe_images(video_path, keyframe_frames, save_dir, keypoints_by_frame=None, metric_df=None, keyframes=None, landing_info=None, annotation_save_path=None):
    """
    保存用户版关键帧图片。
    默认不画 YOLO 骨架、不写角度文字，只保存原始视频画面，方便使用者观看。
    关键帧角度、可靠性、起跳/落地说明仍会另存为 annotation_save_path 指定的 CSV，方便开发者调试。
    """
    os.makedirs(save_dir, exist_ok=True)

    # v37：每次保存关键帧前先清理旧关键帧图片。
    # 否则距离恢复后重新保存落地帧时，目录里可能同时存在旧的 05_落地_frame_149.jpg
    # 和新的 05_落地_frame_xxx.jpg，结果窗口容易显示到旧图。
    try:
        for old_img in glob.glob(os.path.join(save_dir, "*.jpg")):
            os.remove(old_img)
    except Exception:
        pass

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"⚠️ 无法打开视频保存关键帧: {video_path}")
        return None

    name_map = {
        "预摆": "01_预摆",
        "下蹲": "02_下蹲",
        "起跳": "03_起跳",
        "腾空": "04_腾空",
        "落地": "05_落地",
    }

    annotation_rows = []

    for stage in STAGES:
        frame_number = keyframe_frames[stage]

        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_number) - 1))
        success, frame = cap.read()

        if not success:
            print(f"⚠️ 保存关键帧失败: {stage}, frame={frame_number}")
            continue

        # 关键点必须使用主运动员跟踪时保存下来的结果。
        # 不要在这里重新 YOLO 检测并重新选人，否则可能又选到背景人。
        kp = None
        if keypoints_by_frame is not None:
            kp = keypoints_by_frame.get(int(frame_number), None)

        if kp is None:
            kp = extract_keypoints(frame)

        # 用户版关键帧默认不绘制 YOLO 骨架。
        # 如果后续需要调试骨架，可以把 KEYFRAME_DRAW_SKELETON 改成 True。
        clean_frame = frame.copy()
        if KEYFRAME_DRAW_SKELETON and kp is not None:
            clean_frame = draw_keypoints(clean_frame, kp)

        save_path = os.path.join(save_dir, f"{name_map[stage]}_frame_{frame_number}.jpg")
        cv2.imwrite(save_path, clean_frame)

        metric_row = None
        if metric_df is not None and keyframes is not None and stage in keyframes:
            try:
                idx = clamp_idx(keyframes[stage], len(metric_df))
                metric_row = metric_df.loc[idx]
            except Exception:
                metric_row = None

        annotation_rows.append(_metric_row_to_annotation(stage, frame_number, metric_row=metric_row, landing_info=landing_info))

    cap.release()

    if annotation_save_path is not None:
        os.makedirs(os.path.dirname(annotation_save_path), exist_ok=True)
        annotation_df = pd.DataFrame(annotation_rows)
        annotation_df.to_csv(annotation_save_path, index=False, encoding="utf-8-sig", float_format="%.2f")
        return annotation_save_path

    return None


def save_per_frame_angle_csv(metric_df, video_name, keyframes, landing_info, save_dir):
    """保存每个视频的逐帧角度和跟踪质量，方便检查模型角度是否可靠。"""
    os.makedirs(save_dir, exist_ok=True)

    export_df = metric_df.copy()
    export_df.insert(0, "视频名", video_name)

    export_df["是否关键帧"] = "否"
    export_df["关键帧类型"] = ""

    for stage, idx in keyframes.items():
        if len(export_df) == 0:
            continue
        idx = clamp_idx(idx, len(export_df))
        export_df.loc[idx, "是否关键帧"] = "是"
        old_value = str(export_df.loc[idx, "关键帧类型"])
        export_df.loc[idx, "关键帧类型"] = stage if old_value == "" else old_value + ";" + stage

    export_df["是否落地触地帧"] = "否"
    export_df["是否落地缓冲帧"] = "否"

    touchdown_idx = landing_info.get("落地触地索引", None)
    landing_idx = landing_info.get("落地缓冲索引", keyframes.get("落地", None))

    if touchdown_idx is not None and len(export_df) > 0:
        export_df.loc[clamp_idx(touchdown_idx, len(export_df)), "是否落地触地帧"] = "是"

    if landing_idx is not None and len(export_df) > 0:
        export_df.loc[clamp_idx(landing_idx, len(export_df)), "是否落地缓冲帧"] = "是"

    # 把主要检查列放到前面，其余列保留在后面
    first_cols = [
        "视频名", "frame", "timestamp", "阶段", "是否关键帧", "关键帧类型",
        "是否落地触地帧", "是否落地缓冲帧",
        "右膝角度", "左膝角度", "可见侧膝角度",
        "右髋角度", "左髋角度", "可见侧髋角度",
        "右髋角度来源", "左髋角度来源",
        "右踝角度", "左踝角度",
        "右肩角度", "左肩角度", "右肘角度", "左肘角度",
        "肩中心躯干前倾", "可见侧躯干前倾", "身体前倾", "身体前倾来源", "可见侧",
        "右脚离地", "左脚离地", "双脚最低离地",
        "target_state", "target_valid_kpts", "target_area_ratio", "target_edge", "target_track_dist_ratio",
    ]
    ordered_cols = [c for c in first_cols if c in export_df.columns]
    other_cols = [c for c in export_df.columns if c not in ordered_cols]
    export_df = export_df[ordered_cols + other_cols]

    safe_name = os.path.splitext(os.path.basename(video_name))[0]
    save_path = os.path.join(save_dir, f"{safe_name}_逐帧角度.csv")
    export_df.to_csv(save_path, index=False, encoding="utf-8-sig", float_format="%.2f")
    return save_path


# =========================
# 单视频处理
# =========================

def get_frame_from_index(metric_df, idx):
    if metric_df is None or len(metric_df) == 0:
        return np.nan
    idx = clamp_idx(idx, len(metric_df))
    return int(metric_df.loc[idx, "frame"])



def keyframes_are_obviously_wrong(metric_df, keyframes, fps):
    """
    判断五个关键帧是否明显异常。
    主要防止动作窗口被视频开头误运动带偏，导致：
    预摆=第1帧、下蹲=第1帧、起跳=第2帧、腾空=第3帧 这种情况。
    """
    if metric_df is None or len(metric_df) == 0 or not keyframes:
        return True, "关键帧数据为空"

    try:
        fps = max(float(fps), 1.0)
    except Exception:
        fps = 30.0

    first_frame = int(metric_df["frame"].iloc[0]) if "frame" in metric_df.columns else 0
    last_frame = int(metric_df["frame"].iloc[-1]) if "frame" in metric_df.columns else len(metric_df) - 1

    pre_frame = int(metric_df.loc[clamp_idx(keyframes.get("预摆", 0), len(metric_df)), "frame"])
    crouch_frame = int(metric_df.loc[clamp_idx(keyframes.get("下蹲", 0), len(metric_df)), "frame"])
    takeoff_frame = int(metric_df.loc[clamp_idx(keyframes.get("起跳", 0), len(metric_df)), "frame"])
    flight_frame = int(metric_df.loc[clamp_idx(keyframes.get("腾空", 0), len(metric_df)), "frame"])
    landing_frame = int(metric_df.loc[clamp_idx(keyframes.get("落地", 0), len(metric_df)), "frame"])

    early_guard_frames = max(5, int(round(fps * 0.25)))

    if takeoff_frame <= first_frame + early_guard_frames and landing_frame <= first_frame + int(round(fps * 0.60)):
        return True, f"关键帧集中在视频/动作窗口开头：预摆{pre_frame}、起跳{takeoff_frame}、落地{landing_frame}"

    if not (pre_frame <= crouch_frame <= takeoff_frame <= flight_frame <= landing_frame):
        return True, f"关键帧顺序异常：{pre_frame}, {crouch_frame}, {takeoff_frame}, {flight_frame}, {landing_frame}"

    min_takeoff_landing_gap = max(6, int(round(fps * KEYFRAME_MIN_TAKEOFF_LANDING_SECONDS)))
    if landing_frame - takeoff_frame <= min_takeoff_landing_gap:
        return True, f"v28判定起跳到落地间隔过短：{takeoff_frame}->{landing_frame}，最少需要{min_takeoff_landing_gap}帧"

    # v28：所谓“起跳->落地”期间如果人体中心几乎没有水平位移，也多半是站立微动/假动作窗口。
    if "target_center_x" in metric_df.columns:
        try:
            take_i = clamp_idx(keyframes.get("起跳", 0), len(metric_df))
            land_i = clamp_idx(keyframes.get("落地", len(metric_df) - 1), len(metric_df))
            xs = pd.to_numeric(metric_df["target_center_x"], errors="coerce").values
            if not np.isnan(xs[take_i]) and not np.isnan(xs[land_i]):
                forward_px = abs(float(xs[land_i]) - float(xs[take_i]))
                ph = get_person_height(metric_df)
                if pd.isna(ph) or ph <= 1:
                    ph = 300.0
                min_forward_px = max(KEYFRAME_MIN_FORWARD_PX, float(ph) * KEYFRAME_MIN_FORWARD_PERSON_RATIO)
                if forward_px < min_forward_px and (landing_frame - takeoff_frame) < int(round(fps * 0.80)):
                    return True, f"v28判定起跳到落地水平位移过小：{forward_px:.1f}px < {min_forward_px:.1f}px"
        except Exception:
            pass

    # v46：如果落地后仍然出现明显前进 + 腾空，不再直接判定“关键帧错误”。
    # 实测中这常常是测试者第一次落地后又向前小跳/调整步。
    # 旧版会因此从后面重试，反而把落地后的二次蹦跳当成起跳，导致距离和关键帧全错。
    late_wrong, late_reason = _detect_large_motion_after_detected_landing(metric_df, keyframes, fps)
    if late_wrong and not POST_LANDING_REBOUND_IS_NOT_NEW_TAKEOFF:
        return True, late_reason

    if last_frame - first_frame < max(10, int(round(fps * 0.50))):
        return True, "动作窗口过短"

    return False, ""


def run_keyframe_detection_on_records(records_for_analysis, fps):
    """
    对指定 records 执行一次地面估计、指标计算和关键帧检测。
    用于主流程和异常重试流程复用。
    """
    raw_df = build_raw_df(records_for_analysis)
    ground_y, zero_threshold = estimate_ground(raw_df)
    metric_df = build_metric_df(records_for_analysis, raw_df, ground_y, zero_threshold)
    keyframes, landing_info = detect_keyframes(metric_df, fps, zero_threshold)
    return raw_df, ground_y, zero_threshold, metric_df, keyframes, landing_info





# =========================
# v33 距离测量稳定保护
# =========================
def _extract_distance_m_from_info(info):
    """从 distance_meter 返回字典中安全提取米数。"""
    if not isinstance(info, dict):
        return np.nan

    for key in ["本次成绩_m", "成绩_m", "distance_m"]:
        if key in info:
            try:
                v = float(info.get(key))
                if not np.isnan(v):
                    return v
            except Exception:
                pass

    for key in ["本次成绩_cm", "成绩_cm", "distance_cm"]:
        if key in info:
            try:
                v = float(info.get(key))
                if not np.isnan(v):
                    return v / 100.0
            except Exception:
                pass

    txt = str(info.get("本次成绩_显示", "") or "")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", txt)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            pass

    return np.nan



def _extract_plateau_gain_cm_from_info(info):
    """从 distance_meter 的选择模式字符串里解析 short_forward_plateau 的 gain。"""
    try:
        mode = str(info.get("距离测量图像接触点选择模式", info.get("selection_mode", "")) or "")
        m = re.search(r"gain([0-9]+(?:\.[0-9]+)?)", mode)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return np.nan


def _is_short_forward_plateau_info(info):
    try:
        mode = str(info.get("距离测量图像接触点选择模式", info.get("selection_mode", "")) or "")
        return "short_forward_plateau" in mode
    except Exception:
        return False

def _format_distance_info_m(score_m, base_info=None, status_suffix=""):
    """把最终米数写回 distance_info。"""
    info = dict(base_info or {})
    try:
        score_m = float(score_m)
    except Exception:
        score_m = np.nan

    if np.isnan(score_m):
        return info

    info["本次成绩_m"] = float(score_m)
    info["本次成绩_cm"] = float(score_m * 100.0)
    info["本次成绩_显示"] = f"约 {score_m:.2f} 米"

    old_status = str(info.get("距离测量状态", "成功"))
    info["距离测量状态"] = (old_status + status_suffix) if status_suffix and status_suffix not in old_status else old_status
    return info




# =========================
# v61 单一 debug 输出 + 高距离早期稳定候选保护 + 机位参数debug
# =========================
OLD_DISTANCE_DEBUG_DIR_NAMES = [
    "distance_debug_v43",
    "distance_debug_v44",
    "distance_debug_v45",
    "distance_debug_v46",
    "distance_debug_v47",
    "distance_debug_v48",
    "distance_debug_v58",
    "distance_debug_v60",
]
CURRENT_DISTANCE_DEBUG_DIR_NAME = "distance_debug_v62"


def _set_distance_meter_internal_debug(enabled):
    """
    distance_meter.py 里原本也会写自己的 debug 文件。
    analyzer 外层稳定保护会多次调用 distance_meter，若不关闭内部 debug，
    一个视频会同时在 v43/v46/v47/v48 等目录下生成多份文件，且明显拖慢速度。
    """
    try:
        dm = sys.modules.get("distance_meter")
        if dm is None:
            return None
        if not hasattr(dm, "DISTANCE_DEBUG_ENABLE"):
            return None
        old = bool(getattr(dm, "DISTANCE_DEBUG_ENABLE"))
        setattr(dm, "DISTANCE_DEBUG_ENABLE", bool(enabled))
        return old
    except Exception:
        return None


def _set_distance_meter_debug_dir_override(debug_dir):
    """让 distance_meter 的内部标注图写入 analyzer 当前 v62 调试包。"""
    try:
        dm = sys.modules.get("distance_meter")
        if dm is None or not hasattr(dm, "DISTANCE_DEBUG_DIR_OVERRIDE"):
            return None
        old = str(getattr(dm, "DISTANCE_DEBUG_DIR_OVERRIDE") or "")
        setattr(dm, "DISTANCE_DEBUG_DIR_OVERRIDE", str(debug_dir or ""))
        return old
    except Exception:
        return None


def _cleanup_old_distance_debug_for_video(video_path):
    """清理当前视频在旧 debug 目录里的重复子文件夹，只保留 v60 单一调试包。"""
    try:
        stem = Path(str(video_path)).stem if video_path else "unknown_video"
        for name in OLD_DISTANCE_DEBUG_DIR_NAMES:
            p = PROJECT_ROOT / "output" / name / stem
            if p.exists() and p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass


def _call_distance_meter_once(df_for_distance, landing_info_for_distance, video_path=None):
    """兼容新版/旧版 distance_meter 调用。"""
    try:
        return measure_jump_distance(
            df_for_distance,
            landing_info_for_distance,
            MAT_CONFIG_PATH,
            video_path=video_path,
        )
    except TypeError:
        return measure_jump_distance(df_for_distance, landing_info_for_distance, MAT_CONFIG_PATH)


def _slice_distance_window(distance_metric_df, landing_info, center_idx, fps, before_s=0.08, after_s=0.18):
    """
    以第一次触地附近构造短窗口。
    这样 distance_meter 不会扫到落地后的二次蹦跳/调整步。
    """
    n = len(distance_metric_df)
    if n == 0:
        return distance_metric_df, dict(landing_info or {})

    center_idx = clamp_idx(center_idx, n)
    fps = max(float(fps), 1.0)

    start = max(0, center_idx - int(round(fps * before_s)))
    end = min(n - 1, center_idx + int(round(fps * after_s)))

    # 至少保留几帧，避免窗口过短导致旧版 distance_meter 无法判断。
    if end - start + 1 < 4:
        start = max(0, center_idx - 2)
        end = min(n - 1, center_idx + 3)

    sub = distance_metric_df.iloc[start:end + 1].copy().reset_index(drop=True)

    li = dict(landing_info or {})
    for k in [
        "落地触地索引",
        "落地缓冲索引",
        "落地展示索引",
        "v30双脚触地候选索引",
        "v30单脚触地候选索引",
        "腾空起始索引",
        "腾空结束索引",
        "腾空最高索引",
        "落地搜索起始索引",
        "落地搜索结束索引",
    ]:
        if k in li and li.get(k) is not None:
            try:
                li[k] = clamp_idx(int(li[k]) - start, len(sub))
            except Exception:
                pass

    li["距离测量原始窗口起始索引"] = int(start)
    li["距离测量原始窗口结束索引"] = int(end)
    li["距离测量窗口中心索引"] = int(center_idx)
    li["距离测量窗口说明"] = "v47在第一次触地附近稍长窗口内测距，允许落地脚压实/前伸，同时仍避免落地后二次蹦跳污染成绩"
    return sub, li



# =========================
# v61 当前标定机位参数debug
# =========================
def _safe_float_v61(x, default=None):
    try:
        if x is None:
            return default
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return default
        return v
    except Exception:
        return default


def _dist2_v61(a, b):
    try:
        ax, ay = float(a.get("x")), float(a.get("y"))
        bx, by = float(b.get("x")), float(b.get("y"))
        return float(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)
    except Exception:
        return np.nan


def _midpoint_v61(a, b):
    try:
        return {"x": (float(a.get("x")) + float(b.get("x"))) / 2.0,
                "y": (float(a.get("y")) + float(b.get("y"))) / 2.0}
    except Exception:
        return {"x": np.nan, "y": np.nan}


def _line_angle_deg_v61(a, b):
    try:
        dx = float(b.get("x")) - float(a.get("x"))
        dy = float(b.get("y")) - float(a.get("y"))
        return float(np.degrees(np.arctan2(dy, dx)))
    except Exception:
        return np.nan


def _polygon_area_v61(pts):
    try:
        arr = [(float(p.get("x")), float(p.get("y"))) for p in pts]
        area = 0.0
        for i in range(len(arr)):
            x1, y1 = arr[i]
            x2, y2 = arr[(i + 1) % len(arr)]
            area += x1 * y2 - x2 * y1
        return abs(area) / 2.0
    except Exception:
        return np.nan


def _read_camera_pose_debug_from_mat_config(mat_config_path=MAT_CONFIG_PATH):
    """
    v61：从 mat_config.json 里读取当前标定的机位几何参数。
    这些参数不直接改成绩，只写入 debug，方便判断：
    - 摄像头是否拉得太高/俯拍太重；
    - 垫子在画面里是否太扁；
    - 0cm线、270cm线角度是否异常；
    - 不同批次标定之间差别有多大。
    """
    info = {
        "camera_pose_debug_version": "v61_camera_pose_debug",
        "mat_config_path": str(mat_config_path),
        "status": "failed",
    }
    try:
        if not mat_config_path or not os.path.exists(mat_config_path):
            info["status"] = "missing_mat_config"
            info["message"] = "未找到 mat_config.json"
            return info
        with open(mat_config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        pts = cfg.get("mat_polygon") or []
        if len(pts) < 4:
            info["status"] = "invalid_mat_polygon"
            info["message"] = "mat_polygon 少于4个点"
            return info

        # 约定：M1左上、M2右上、M3右下、M4左下
        m1, m2, m3, m4 = pts[0], pts[1], pts[2], pts[3]
        zero = cfg.get("zero_line") or {}
        known = cfg.get("known_line") or {}
        z_left, z_right = zero.get("left") or {}, zero.get("right") or {}
        k_left, k_right = known.get("left") or {}, known.get("right") or {}

        top_len = _dist2_v61(m1, m2)
        bottom_len = _dist2_v61(m4, m3)
        left_width = _dist2_v61(m1, m4)
        right_width = _dist2_v61(m2, m3)
        mat_length_px = float(np.nanmean([top_len, bottom_len]))
        mat_width_px = float(np.nanmean([left_width, right_width]))
        width_length_ratio = float(mat_width_px / mat_length_px) if mat_length_px and not np.isnan(mat_length_px) else np.nan
        length_width_ratio = float(mat_length_px / mat_width_px) if mat_width_px and not np.isnan(mat_width_px) else np.nan

        zero_len = _dist2_v61(z_left, z_right)
        known_len = _dist2_v61(k_left, k_right)
        zero_angle = _line_angle_deg_v61(z_left, z_right)
        known_angle = _line_angle_deg_v61(k_left, k_right)
        zero_mid = _midpoint_v61(z_left, z_right)
        known_mid = _midpoint_v61(k_left, k_right)
        jump_axis_px = _dist2_v61(zero_mid, known_mid)
        jump_axis_angle = _line_angle_deg_v61(zero_mid, known_mid)
        line_angle_diff = abs(float(zero_angle) - float(known_angle)) if not np.isnan(zero_angle) and not np.isnan(known_angle) else np.nan
        if not np.isnan(line_angle_diff):
            line_angle_diff = min(line_angle_diff, 360.0 - line_angle_diff)

        known_cm = _safe_float_v61(cfg.get("known_distance_cm"), 270.0)
        cm_per_jump_axis_px = float(known_cm / jump_axis_px) if jump_axis_px and not np.isnan(jump_axis_px) else np.nan
        cm_per_length_px = float(known_cm / mat_length_px) if mat_length_px and not np.isnan(mat_length_px) else np.nan

        ys = [_safe_float_v61(p.get("y"), np.nan) for p in pts]
        xs = [_safe_float_v61(p.get("x"), np.nan) for p in pts]
        bbox_w = float(np.nanmax(xs) - np.nanmin(xs)) if xs else np.nan
        bbox_h = float(np.nanmax(ys) - np.nanmin(ys)) if ys else np.nan

        # 只给提示，不强行判违规。阈值后续可以根据你实际测试再定。
        risk_flags = []
        if not np.isnan(mat_width_px) and mat_width_px < 45:
            risk_flags.append("垫子画面宽度偏小，摄像头可能过高或画面过远")
        if not np.isnan(width_length_ratio) and width_length_ratio < 0.055:
            risk_flags.append("垫子宽长比偏小，俯拍/过高风险较大")
        if not np.isnan(jump_axis_px) and jump_axis_px < 650:
            risk_flags.append("垫子长度像素偏小，1px对应厘米数变大，测距更容易抖动")
        if not np.isnan(line_angle_diff) and line_angle_diff > 8:
            risk_flags.append("0cm线与270cm线角度差较大，手动标定点可能不平行")

        info.update({
            "status": "ok",
            "created_at": cfg.get("created_at", ""),
            "created_by": cfg.get("created_by", ""),
            "source_image": cfg.get("source_image", ""),
            "known_distance_cm": known_cm,
            "mat_top_edge_px": top_len,
            "mat_bottom_edge_px": bottom_len,
            "mat_left_edge_px": left_width,
            "mat_right_edge_px": right_width,
            "mat_length_px_avg": mat_length_px,
            "mat_width_px_avg": mat_width_px,
            "mat_width_length_ratio": width_length_ratio,
            "mat_length_width_ratio": length_width_ratio,
            "mat_polygon_area_px2": _polygon_area_v61(pts),
            "mat_bbox_width_px": bbox_w,
            "mat_bbox_height_px": bbox_h,
            "zero_line_length_px": zero_len,
            "known_line_length_px": known_len,
            "zero_line_angle_deg": zero_angle,
            "known_line_angle_deg": known_angle,
            "zero_known_line_angle_diff_deg": line_angle_diff,
            "jump_axis_midline_px": jump_axis_px,
            "jump_axis_angle_deg": jump_axis_angle,
            "cm_per_jump_axis_px": cm_per_jump_axis_px,
            "cm_per_mat_length_px": cm_per_length_px,
            "camera_pose_risk_flags": risk_flags,
            "camera_pose_summary": "；".join(risk_flags) if risk_flags else "当前标定几何参数未触发明显机位风险提示",
        })
        return info
    except Exception as e:
        info["status"] = "error"
        info["message"] = str(e)
        return info


# =========================
# v61 距离测量链路调试输出（单一debug包 + 机位参数）
# =========================
def _dm_debug_safe_value(v, max_len=500):
    try:
        if isinstance(v, (dict, list, tuple)):
            s = json.dumps(v, ensure_ascii=False, default=str)
        else:
            s = str(v)
    except Exception:
        s = repr(v)
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


def _write_distance_guard_debug(video_path, touchdown_idx, fps, landing_info, candidate_infos, valid, keep, chosen_m=None, best_off=None, best_info=None, note=""):
    """把 analyzer 外层稳定保护的候选测距结果写入 output/distance_debug_v62，并写入当前标定机位参数。"""
    try:
        stem = Path(str(video_path)).stem if video_path else "unknown_video"
        _cleanup_old_distance_debug_for_video(video_path)
        debug_dir = PROJECT_ROOT / "output" / CURRENT_DISTANCE_DEBUG_DIR_NAME / stem
        debug_dir.mkdir(parents=True, exist_ok=True)

        camera_pose_info = _read_camera_pose_debug_from_mat_config(MAT_CONFIG_PATH)
        try:
            (debug_dir / "03_camera_pose_info.json").write_text(
                json.dumps(camera_pose_info, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

        dm_file = ""
        try:
            dm_file = str(measure_jump_distance.__code__.co_filename) if measure_jump_distance is not None else "measure_jump_distance=None"
        except Exception as e:
            dm_file = f"无法读取 distance_meter 路径: {e}"

        meta = {
            "debug_version": "analyzer_distance_guard_debug_v62_camera_pose_debug",
            "video_path": str(video_path),
            "distance_meter_file_loaded": dm_file,
            "touchdown_idx": int(touchdown_idx) if touchdown_idx is not None else None,
            "fps": float(fps) if fps is not None else None,
            "note": note,
            "landing_info_keys": sorted([str(k) for k in (landing_info or {}).keys()]),
            "landing_info": {str(k): _dm_debug_safe_value(v, 300) for k, v in dict(landing_info or {}).items()},
            "chosen_m": None if chosen_m is None else float(chosen_m),
            "best_off": None if best_off is None else int(best_off),
            "camera_pose_info": camera_pose_info,
        }
        (debug_dir / "00_import_and_selection.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        rows = []
        for order, item in enumerate(candidate_infos or []):
            try:
                m, off, info = item
            except Exception:
                continue
            info = info or {}
            is_valid = False
            try:
                is_valid = not np.isnan(float(m))
            except Exception:
                is_valid = False
            rows.append({
                "order": int(order),
                "offset": int(off) if str(off).lstrip('-').isdigit() else off,
                "score_m": "" if not is_valid else float(m),
                "score_cm": "" if not is_valid else float(m) * 100.0,
                "is_valid": is_valid,
                "is_keep": any((int(off) == int(koff) and abs(float(m) - float(km)) < 1e-6) for km, koff, _ in (keep or []) if is_valid),
                "is_selected": (best_off is not None and is_valid and int(off) == int(best_off) and chosen_m is not None and abs(float(m) - float(chosen_m)) < 1e-6),
                "状态": _dm_debug_safe_value(info.get("距离测量状态", ""), 200),
                "方法": _dm_debug_safe_value(info.get("距离测量方法", ""), 200),
                "测距帧": _dm_debug_safe_value(info.get("距离测量帧", ""), 100),
                "测距脚": _dm_debug_safe_value(info.get("距离测量脚", info.get("距离测量使用脚", "")), 100),
                "选择模式": _dm_debug_safe_value(info.get("距离测量图像接触点选择模式", info.get("selection_mode", "")), 250),
                "接触点摘要": _dm_debug_safe_value(info.get("距离测量图像接触点摘要", ""), 1200),
                "原始早期值_cm": _dm_debug_safe_value(info.get("距离测量图像接触点原始早期值_cm", ""), 500),
                "早期稳定值_cm": _dm_debug_safe_value(info.get("距离测量图像接触点早期稳定值_cm", ""), 500),
                "说明": _dm_debug_safe_value(info.get("距离测量说明", ""), 1200),
            })

        pd.DataFrame(rows).to_csv(debug_dir / "01_stable_guard_candidates.csv", index=False, encoding="utf-8-sig")

        if best_info is not None:
            (debug_dir / "02_selected_info.json").write_text(
                json.dumps({str(k): _dm_debug_safe_value(v, 1500) for k, v in dict(best_info).items()}, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

        print(f"[距离测量-v62-debug] 单一调试包已输出：{debug_dir}")
    except Exception as e:
        print(f"[距离测量-v62-debug] 单一调试包输出失败：{e}")

def measure_jump_distance_stable_guard(distance_metric_df, landing_info, fps, video_path=None):
    """
    对原 distance_meter 做稳定保护：
    1. 只在第一次触地附近短窗口内测距；
    2. 对触地帧附近多个小窗口进行候选测距；
    3. 过滤明显异常值；
    4. 大幅偏大通常来自落地后又蹦/走，短窗口会直接避免；
    5. 小幅偏小则通过相邻候选帧的稳定结果做修正。
    """
    if measure_jump_distance is None:
        raise RuntimeError("未找到 distance_meter.py")

    # v58：统一由 analyzer 写一个 distance_debug_v58 调试包，
    # 关闭 distance_meter 内部多版本 debug 输出，避免 v43/v46/v47/v48 同时生成并拖慢分析。
    _set_distance_meter_internal_debug(False)

    if distance_metric_df is None or len(distance_metric_df) == 0:
        return _call_distance_meter_once(distance_metric_df, landing_info, video_path=video_path)

    n = len(distance_metric_df)
    fps = max(float(fps), 1.0)

    touchdown_idx = None
    for k in ["落地触地索引", "落地展示索引", "落地缓冲索引"]:
        try:
            v = landing_info.get(k, None) if landing_info is not None else None
            if v is not None:
                touchdown_idx = clamp_idx(int(v), n)
                break
        except Exception:
            pass

    if touchdown_idx is None:
        touchdown_idx = n - 1

    # 候选窗口：中心略微前后移动，解决脚底模糊/单帧抖动导致的偶发偏小。
    candidate_offsets = [-2, -1, 0, 1, 2, 3, 4, 5, 6]
    candidate_infos = []
    debug_stem = Path(str(video_path)).stem if video_path else "unknown_video"
    inner_debug_base = PROJECT_ROOT / "output" / CURRENT_DISTANCE_DEBUG_DIR_NAME / debug_stem / "inner_distance_meter"

    for off in candidate_offsets:
        center = clamp_idx(touchdown_idx + int(off), n)
        sub_df, sub_landing_info = _slice_distance_window(
            distance_metric_df,
            landing_info,
            center_idx=center,
            fps=fps,
            before_s=0.08,
            after_s=0.26,
        )

        old_debug_enabled = None
        old_debug_override = None
        try:
            offset_dir = inner_debug_base / f"offset_{off:+d}_center_{center}"
            old_debug_enabled = _set_distance_meter_internal_debug(True)
            old_debug_override = _set_distance_meter_debug_dir_override(offset_dir)
            info = _call_distance_meter_once(sub_df, sub_landing_info, video_path=video_path)
            m_val = _extract_distance_m_from_info(info)
            if not np.isnan(m_val) and 0.20 <= m_val <= 3.20:
                candidate_infos.append((float(m_val), int(off), info))
        except Exception as e:
            candidate_infos.append((np.nan, int(off), {"距离测量状态": "候选失败", "距离测量说明": str(e)}))
        finally:
            if old_debug_override is not None:
                _set_distance_meter_debug_dir_override(old_debug_override)
            else:
                _set_distance_meter_debug_dir_override("")
            if old_debug_enabled is not None:
                _set_distance_meter_internal_debug(old_debug_enabled)
            else:
                _set_distance_meter_internal_debug(False)

    valid = [(m, off, info) for (m, off, info) in candidate_infos if not np.isnan(m)]
    if len(valid) == 0:
        _write_distance_guard_debug(
            video_path, touchdown_idx, fps, landing_info,
            candidate_infos, valid=[], keep=[], chosen_m=None, best_off=None, best_info=None,
            note="所有稳定保护候选都失败，准备退回原始 distance_meter"
        )
        # 所有候选都失败时，退回原始 distance_meter，保持兼容。
        return _call_distance_meter_once(distance_metric_df, landing_info, video_path=video_path)

    values = np.array([m for (m, _, _) in valid], dtype=np.float32)
    median_v = float(np.nanmedian(values))
    q1 = float(np.nanpercentile(values, 25))
    q3 = float(np.nanpercentile(values, 75))
    spread = float(np.nanmax(values) - np.nanmin(values))

    # 过滤离中位数太远的候选。阈值保守，不影响本来稳定的视频。
    keep = []
    for m, off, info in valid:
        if abs(float(m) - median_v) <= max(0.14, spread * 0.65):
            keep.append((m, off, info))

    if not keep:
        keep = valid

    keep_values = np.array([m for (m, _, _) in keep], dtype=np.float32)

    # 选择策略：
    # - 少数样例偏小，不能简单取最小；
    # - 也不能简单取最大，避免误识别鞋边/反光；
    # - 用 75 分位，倾向修正小幅偏小，但不至于被单个极大值带飞。
    chosen_m = float(np.nanpercentile(keep_values, 75))

    # 找一个最接近 chosen_m 的原始 info 作为基础字段。
    best_m, best_off, best_info = min(keep, key=lambda x: abs(float(x[0]) - chosen_m))

    # =========================
    # v48：短距离“脚底压实平台”优先
    # =========================
    # 例：候选中同时有 1.28 和 1.37。1.37 来自 distance_meter 的 short_forward_plateau，
    # 表示后面连续两帧稳定在更远位置，更接近真实落地点。旧版取 75 分位会被多个 1.28 拉回。
    plateau_priority_used = False
    plateau_priority_reason = ""
    try:
        if DISTANCE_PLATEAU_PRIORITY_ENABLE:
            plateau_candidates = []
            for m, off, info in valid:
                if not _is_short_forward_plateau_info(info):
                    continue
                gain_cm = _extract_plateau_gain_cm_from_info(info)
                if np.isnan(gain_cm):
                    gain_cm = 0.0
                if (
                    float(m) <= DISTANCE_PLATEAU_PRIORITY_MAX_SCORE_M
                    and float(m) >= median_v + DISTANCE_PLATEAU_PRIORITY_MIN_ABOVE_MEDIAN_M
                    and float(gain_cm) >= DISTANCE_PLATEAU_PRIORITY_MIN_GAIN_CM
                ):
                    plateau_candidates.append((float(m), int(off), info, float(gain_cm)))

            if plateau_candidates:
                # 选择平台候选中成绩最大的一个；这种模式已经要求连续稳定，且限制了最大值。
                pm, poff, pinfo, pgain = sorted(plateau_candidates, key=lambda x: x[0], reverse=True)[0]
                chosen_m = float(pm)
                best_m, best_off, best_info = float(pm), int(poff), pinfo
                plateau_priority_used = True
                plateau_priority_reason = (
                    f"v48检测到短距离脚底压实平台，平台候选={pm:.3f}m，"
                    f"整体中位数={median_v:.3f}m，gain={pgain:.1f}cm，已优先采用平台帧"
                )
    except Exception as e:
        plateau_priority_reason = f"v48平台优先检查失败：{e}"

    # =========================
    # v36：晚落地恢复
    # =========================
    recovery_used = False
    recovery_infos = []
    recovery_reason = ""

    try:
        flight_idx = None
        for k in ["腾空最高索引", "腾空结束索引", "腾空起始索引"]:
            v = landing_info.get(k, None) if landing_info is not None else None
            if v is not None:
                flight_idx = clamp_idx(int(v), n)
                break

        landing_reliability = str(landing_info.get("落地可靠性", "")) if landing_info is not None else ""
        landing_mode = str(landing_info.get("落地模式", "")) if landing_info is not None else ""

        gap_frames = int(touchdown_idx - flight_idx) if flight_idx is not None else 0
        gap_too_long = flight_idx is not None and gap_frames >= int(round(fps * LATE_LANDING_GAP_SECONDS))
        score_too_high = chosen_m >= LATE_LANDING_SCORE_VERY_HIGH_M or (
            chosen_m >= LATE_LANDING_SCORE_HIGH_M and ("低" in landing_reliability or "低腾空" in landing_mode)
        )

        if LATE_LANDING_RECOVERY_ENABLE and gap_too_long and score_too_high:
            start_c = clamp_idx(
                int(flight_idx) + max(1, int(round(fps * LATE_LANDING_SEARCH_AFTER_FLIGHT_SECONDS))),
                n
            )
            end_c = clamp_idx(
                min(
                    int(touchdown_idx) - max(1, int(round(fps * LATE_LANDING_SEARCH_END_BEFORE_TOUCHDOWN_SECONDS))),
                    int(flight_idx) + max(2, int(round(fps * LATE_LANDING_SEARCH_MAX_SECONDS)))
                ),
                n
            )

            if end_c >= start_c:
                for center in range(start_c, end_c + 1, max(1, int(LATE_LANDING_SEARCH_STEP_FRAMES))):
                    sub_df, sub_landing_info = _slice_distance_window(
                        distance_metric_df,
                        landing_info,
                        center_idx=center,
                        fps=fps,
                        before_s=0.04,
                        after_s=0.14,
                    )
                    try:
                        info = _call_distance_meter_once(sub_df, sub_landing_info, video_path=video_path)
                        m_val = _extract_distance_m_from_info(info)
                        if not np.isnan(m_val) and 0.40 <= m_val <= 2.80:
                            recovery_infos.append((float(m_val), int(center), info))
                    except Exception:
                        pass

            better = [
                (m, center, info) for (m, center, info) in recovery_infos
                if m <= chosen_m - LATE_LANDING_MIN_IMPROVE_M
            ]

            if better:
                # 选择最早几个候选中的偏高值，避免选到刚接触但还没压实的过小值。
                better_sorted = sorted(better, key=lambda x: x[1])
                early_group = better_sorted[:min(4, len(better_sorted))]
                vals2 = np.array([m for (m, _, _) in early_group], dtype=np.float32)
                recovered_m = float(np.nanpercentile(vals2, 65))
                rec_m, rec_center, rec_info = min(early_group, key=lambda x: abs(float(x[0]) - recovered_m))

                chosen_m = recovered_m
                best_m, best_off, best_info = rec_m, int(rec_center - touchdown_idx), rec_info
                recovery_used = True
                recovery_reason = (
                    f"原落地距离过大且落地帧晚于腾空最高约{gap_frames}帧，"
                    f"已回扫腾空后早期接触点，避免后续蹦跳/走步污染"
                )
    except Exception as e:
        recovery_reason = f"v36晚落地恢复检查失败：{e}"

    # =========================
    # v60：高距离早期稳定候选保护
    # =========================
    # 新标定 19 例中，12 号视频出现一种特殊情况：
    # - offset -2~2 连续稳定给出约 1.49m；
    # - offset +3 以后切换到另一组更靠前的鞋底区域，给出约 1.55m；
    # - 外层原本取 75 分位会选到 +3，导致偏大。
    # 因此只有当“早期 high_compact_rear_edge 候选连续稳定，且比最终候选低 4cm 以上”时，
    # 才回退到早期稳定候选。这个规则不影响普通 default_min_p0，也不影响中距离 p10/p15 修正。
    v60_outer_early_compact_used = False
    v60_outer_early_compact_reason = ""
    try:
        early_compact = []
        for m, off, info in valid:
            try:
                mode_s = str((info or {}).get("距离测量图像接触点选择模式", (info or {}).get("selection_mode", "")) or "")
                if int(off) <= 2 and "v59_high_compact_rear_edge_extrap" in mode_s:
                    early_compact.append((float(m), int(off), info))
            except Exception:
                pass
        if len(early_compact) >= 3:
            ec_vals = np.array([m for m, _, _ in early_compact], dtype=np.float32)
            ec_med = float(np.nanmedian(ec_vals))
            ec_range = float(np.nanmax(ec_vals) - np.nanmin(ec_vals))
            if ec_range <= 0.02 and float(chosen_m) >= ec_med + 0.04:
                em, eo, einfo = min(early_compact, key=lambda x: abs(float(x[0]) - ec_med))
                chosen_m = ec_med
                best_m, best_off, best_info = float(em), int(eo), einfo
                v60_outer_early_compact_used = True
                v60_outer_early_compact_reason = (
                    f"v60检测到早期高距离稳定候选连续一致：early_med={ec_med:.3f}m，"
                    f"early_range={ec_range:.3f}m，原候选={float(best_m):.3f}m，已采用早期稳定候选，避免落地后鞋底区域前移污染"
                )
    except Exception as e:
        v60_outer_early_compact_reason = f"v60早期稳定候选保护检查失败：{e}"

    # =========================
    # v62：外层候选选择修正
    # =========================
    # distance_meter 已经会给出多组候选；这里只处理“候选存在但外层取错”的情况。
    v62_outer_candidate_used = False
    v62_outer_candidate_reason = ""
    try:
        def _v62_mode(info):
            return str((info or {}).get("距离测量图像接触点选择模式", (info or {}).get("selection_mode", "")) or "")

        def _v62_switch(candidates, target_m, reason):
            nonlocal_best = min(candidates, key=lambda x: abs(float(x[0]) - float(target_m)))
            return float(target_m), float(nonlocal_best[0]), int(nonlocal_best[1]), nonlocal_best[2], reason

        current_mode = _v62_mode(best_info)
        current_off = int(best_off)

        if not v60_outer_early_compact_used:
            long_high_p0_stable = [
                (float(m), int(off), info)
                for m, off, info in valid
                if 1.90 <= float(m) <= 2.35 and "v68_tag_long_high_p0_stable_med_p0" in _v62_mode(info)
            ]
            if len(long_high_p0_stable) >= 2:
                high_p0_vals = np.array([m for m, _, _ in long_high_p0_stable], dtype=np.float32)
                high_p0_target = float(np.nanmedian(high_p0_vals))
                high_p0_range = float(np.nanmax(high_p0_vals) - np.nanmin(high_p0_vals))
                if high_p0_range <= 0.012 and float(chosen_m) >= high_p0_target + 0.04:
                    chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                        long_high_p0_stable,
                        high_p0_target,
                        f"v68检测到远距离p0稳定候选连续一致：target={high_p0_target:.3f}m，"
                        f"range={high_p0_range:.3f}m，原候选={float(best_m):.3f}m，已采用p0稳定候选"
                    )
                    v62_outer_candidate_used = True

        if not v60_outer_early_compact_used and not v62_outer_candidate_used:
            long_moderate = []
            for m, off, info in valid:
                mode_s = _v62_mode(info)
                if 1.90 <= float(m) <= 2.35 and "v62_long_moderate_p0range_use_min_p40" in mode_s:
                    long_moderate.append((float(m), int(off), info))

            if len(long_moderate) >= 2:
                long_vals = np.array([m for m, _, _ in long_moderate], dtype=np.float32)
                long_target = float(np.nanpercentile(long_vals, 20))
                if abs(long_target - float(chosen_m)) >= 0.025:
                    chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                        long_moderate,
                        long_target,
                        f"v62检测到远距离中等p0波动候选：target={long_target:.3f}m，"
                        f"原候选={float(best_m):.3f}m，已采用较早接触区域候选"
                    )
                    v62_outer_candidate_used = True

        if not v60_outer_early_compact_used and not v62_outer_candidate_used:
            early_stable = [(float(m), int(off), info) for m, off, info in valid if int(off) <= 2]
            late_stable = [(float(m), int(off), info) for m, off, info in valid if 3 <= int(off) <= 5]
            if len(early_stable) >= 5:
                early_vals = np.array([m for m, _, _ in early_stable], dtype=np.float32)
                early_med = float(np.nanmedian(early_vals))
                early_range = float(np.nanmax(early_vals) - np.nanmin(early_vals))
                late_vals = np.array([m for m, _, _ in late_stable], dtype=np.float32) if late_stable else np.array([], dtype=np.float32)
                late_med = float(np.nanmedian(late_vals)) if len(late_vals) else np.nan
                late_range = float(np.nanmax(late_vals) - np.nanmin(late_vals)) if len(late_vals) else np.nan

                early_modes = [_v62_mode(info) for _, _, info in early_stable]
                early_mid_or_high = any(
                    ("v59_mid_keep_min_p0" in s)
                    or ("v59_mid_low_keep_min_p0" in s)
                    or ("v59_high_use_med_p0" in s)
                    or ("v63_mid" in s)
                    or ("v63_high" in s)
                    or ("v63_compact" in s)
                    or ("v63_short" in s)
                    or ("v63_long" in s)
                    or ("v66_tag_mid_high" in s)
                    or ("v66_tag_high" in s)
                    or ("v68_tag_long_high" in s)
                    for s in early_modes
                )

                # 落地后 3~5 帧常出现鞋底区域前移。若起跳附近候选已连续稳定，
                # 且后续候选整体高出 2.5cm 以上，优先保留早期稳定值。
                if (
                    early_mid_or_high
                    and early_range <= 0.012
                    and len(late_stable) >= 2
                    and not np.isnan(late_med)
                    and late_med >= early_med + 0.025
                ):
                    chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                        early_stable,
                        early_med,
                        f"v63检测到早期稳定脚底候选且后续前移：early={early_med:.3f}m，"
                        f"late={late_med:.3f}m，early_range={early_range:.3f}m，已采用早期稳定候选"
                    )
                    v62_outer_candidate_used = True

                # 反向情况：default_min 早期簇偏低，但 offset 4/5 出现连续同值，
                # offset 6 又继续前冲。此时 4/5 更像真正压实落地点，避免取到刚擦边的过低点。
                if not v62_outer_candidate_used and "v59_default_min_p0" in current_mode:
                    late_45 = [
                        (float(m), int(off), info)
                        for m, off, info in valid
                        if int(off) in (4, 5) and "v59_default_min_p0" in _v62_mode(info)
                    ]
                    off6 = [
                        float(m) for m, off, info in valid
                        if int(off) >= 6 and float(m) >= early_med + 0.12
                    ]
                    if len(late_45) >= 2:
                        late45_vals = np.array([m for m, _, _ in late_45], dtype=np.float32)
                        late45_med = float(np.nanmedian(late45_vals))
                        late45_range = float(np.nanmax(late45_vals) - np.nanmin(late45_vals))
                        if (
                            early_range <= 0.012
                            and late45_range <= 0.012
                            and 1.48 <= early_med <= 1.62
                            and late45_med >= early_med + 0.06
                            and off6
                        ):
                            chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                                late_45,
                                late45_med,
                                f"v63检测到早期default候选疑似刚擦边偏低，offset4/5连续压实："
                                f"early={early_med:.3f}m，late45={late45_med:.3f}m，已采用压实候选"
                            )
                            v62_outer_candidate_used = True

                # 若后续 high_compact_rear_edge 候选连续稳定且低于当前 default 值，
                # 说明 default 可能取到偏前鞋边，采用 compact 的后沿外推值。
                if not v62_outer_candidate_used:
                    compact_late = [
                        (float(m), int(off), info)
                        for m, off, info in valid
                        if 3 <= int(off) <= 5 and "v59_high_compact_rear_edge_extrap" in _v62_mode(info)
                    ]
                    if len(compact_late) >= 2 and "v59_default_min_p0" in current_mode:
                        cv = np.array([m for m, _, _ in compact_late], dtype=np.float32)
                        c_med = float(np.nanmedian(cv))
                        c_range = float(np.nanmax(cv) - np.nanmin(cv))
                        if c_range <= 0.012 and float(chosen_m) >= c_med + 0.015:
                            chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                                compact_late,
                                c_med,
                                f"v63检测到后续compact后沿候选稳定且低于当前default：compact={c_med:.3f}m，"
                                f"原候选={float(best_m):.3f}m，已采用后沿候选"
                            )
                            v62_outer_candidate_used = True

                if not v62_outer_candidate_used:
                    early_default = [
                        (float(m), int(off), info)
                        for m, off, info in valid
                        if int(off) <= 3 and "v59_default_min_p0" in _v62_mode(info)
                    ]
                    late_compact_high = [
                        (float(m), int(off), info)
                        for m, off, info in valid
                        if 4 <= int(off) <= 5 and "v59_high_compact_rear_edge_extrap" in _v62_mode(info)
                    ]
                    if len(early_default) >= 4 and late_compact_high:
                        ed_vals = np.array([m for m, _, _ in early_default], dtype=np.float32)
                        ed_med = float(np.nanmedian(ed_vals))
                        ed_range = float(np.nanmax(ed_vals) - np.nanmin(ed_vals))
                        lc_med = float(np.nanmedian([m for m, _, _ in late_compact_high]))
                        gap_m = lc_med - ed_med
                        if ed_range <= 0.012 and 1.45 <= ed_med <= 1.56 and 0.05 <= gap_m <= 0.10:
                            split_target = float((ed_med + lc_med) * 0.5)
                            chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                                early_default + late_compact_high,
                                split_target,
                                f"v63检测到早期default刚触地与后续compact压实之间存在分裂簇："
                                f"early={ed_med:.3f}m，compact={lc_med:.3f}m，已取中间稳定估计"
                            )
                            v62_outer_candidate_used = True

        if not v60_outer_early_compact_used and not v62_outer_candidate_used:
            late_mid = []
            for m, off, info in valid:
                mode_s = _v62_mode(info)
                if int(off) < 3:
                    continue
                if not (1.30 <= float(m) <= 1.60):
                    continue
                if (
                    "v59_mid_guarded_rear_edge_extrap" in mode_s
                    or "v59_mid_stable_keep_min_p0" in mode_s
                    or "v59_mid_keep_min_p0" in mode_s
                ):
                    late_mid.append((float(m), int(off), info))

            if "v59_default_min_p0" in current_mode and len(late_mid) >= 2:
                late_vals = np.array([m for m, _, _ in late_mid], dtype=np.float32)
                late_range = float(np.nanmax(late_vals) - np.nanmin(late_vals))
                late_target = float(np.nanpercentile(late_vals, 25))
                if late_range <= 0.04 and abs(late_target - float(chosen_m)) >= 0.025:
                    chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                        late_mid,
                        late_target,
                        f"v62检测到后续中距离稳定候选：target={late_target:.3f}m，range={late_range:.3f}m，"
                        f"原候选={float(best_m):.3f}m，已采用后续稳定候选"
                    )
                    v62_outer_candidate_used = True

        if not v62_outer_candidate_used and "v59_default_min_p0" in current_mode:
            default_candidates = [
                (float(m), int(off), info)
                for m, off, info in valid
                if "v59_default_min_p0" in _v62_mode(info)
            ]

            if default_candidates:
                default_vals = np.array([m for m, _, _ in default_candidates], dtype=np.float32)
                default_range = float(np.nanmax(default_vals) - np.nanmin(default_vals))

                if current_off <= 0 and 1.40 <= float(chosen_m) <= 1.55 and default_range <= 0.04:
                    later_default = [(m, off, info) for m, off, info in default_candidates if int(off) >= 3]
                    if len(later_default) >= 2:
                        later_target = float(np.nanmax([m for m, _, _ in later_default]))
                        if later_target >= float(chosen_m) + 0.015:
                            chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                                later_default,
                                later_target,
                                f"v62检测到早期default_min偏低且后续default候选稳定：target={later_target:.3f}m，"
                                f"range={default_range:.3f}m，原候选={float(best_m):.3f}m，已采用后续较高稳定候选"
                            )
                            v62_outer_candidate_used = True

                elif current_off >= 3 and 1.30 <= float(chosen_m) <= 1.80:
                    early_default = [(m, off, info) for m, off, info in default_candidates if int(off) <= 0]
                    if len(early_default) >= 2:
                        early_target = float(np.nanmin([m for m, _, _ in early_default]))
                        if float(chosen_m) >= early_target + 0.015:
                            chosen_m, best_m, best_off, best_info, v62_outer_candidate_reason = _v62_switch(
                                early_default,
                                early_target,
                                f"v62检测到后续default_min偏大：target={early_target:.3f}m，"
                                f"range={default_range:.3f}m，原候选={float(best_m):.3f}m，已回退早期较低稳定候选"
                            )
                            v62_outer_candidate_used = True

    except Exception as e:
        v62_outer_candidate_reason = f"v62外层候选修正检查失败：{e}"

    out = _format_distance_info_m(chosen_m, best_info, status_suffix="_v58单一调试包稳定保护")

    out["距离测量稳定保护"] = "已启用"
    out["距离测量debug版本"] = "distance_debug_v62_single_package_camera_pose"
    out["v48平台优先"] = "已启用" if plateau_priority_used else "未启用"
    out["v48平台优先说明"] = plateau_priority_reason
    out["距离测量候选成绩_m"] = ",".join(f"{m:.3f}" for m, _, _ in valid)
    out["距离测量保留候选成绩_m"] = ",".join(f"{m:.3f}" for m, _, _ in keep)
    out["距离测量候选偏移帧"] = ",".join(str(off) for _, off, _ in valid)
    out["距离测量最终候选偏移帧"] = int(best_off)
    out["v36晚落地恢复"] = "已启用" if recovery_used else "未启用"
    out["v36晚落地恢复候选_m"] = ",".join(f"{m:.3f}@{c}" for m, c, _ in recovery_infos)
    out["v36晚落地恢复说明"] = recovery_reason
    out["v60早期高距离稳定候选保护"] = "已启用" if v60_outer_early_compact_used else "未启用"
    out["v60早期高距离稳定候选保护说明"] = v60_outer_early_compact_reason
    out["v62外层候选修正"] = "已启用" if v62_outer_candidate_used else "未启用"
    out["v62外层候选修正说明"] = v62_outer_candidate_reason
    out["距离测量说明"] = (
        str(out.get("距离测量说明", "")) +
        f"；v62保留v60外层候选保护和v62测距逻辑，统一debug输出，并增加当前标定机位参数记录，候选={len(valid)}，保留={len(keep)}"
        + (f"；{plateau_priority_reason}" if plateau_priority_used and plateau_priority_reason else "")
        + (f"；{recovery_reason}" if recovery_used else "")
        + (f"；{v60_outer_early_compact_reason}" if v60_outer_early_compact_used and v60_outer_early_compact_reason else "")
        + (f"；{v62_outer_candidate_reason}" if v62_outer_candidate_used and v62_outer_candidate_reason else "")
    ).strip("；")

    _write_distance_guard_debug(
        video_path, touchdown_idx, fps, landing_info,
        candidate_infos, valid=valid, keep=keep,
        chosen_m=chosen_m, best_off=best_off, best_info=best_info,
        note="v62稳定保护正常完成，已记录所有候选、最终选择与当前标定机位参数"
    )
    return out



def build_distance_metric_df_for_measurement(records_all, records_for_analysis, metric_df, ground_y, zero_threshold, landing_info, fps):
    """
    v27：构建距离测量专用 metric_df。

    原因：
    analyzer.py 会为了避免走步污染报告，把动作窗口截断；
    但距离测量如果只拿到触地附近 1~2 帧，就无法判断稳定落地点。
    因此这里在不改变关键帧/报告分析的前提下，从原始 records_all 里补充落地后的少量帧，
    专门给 distance_meter 使用。

    注意：
    - 补充帧只用于距离测量；
    - 不参与阶段均值、关键帧图片、报告动作建议；
    - touchdown_idx 仍保持和原 metric_df 对齐，因为补充帧只追加在后面。
    """
    try:
        if records_all is None or records_for_analysis is None or metric_df is None or len(metric_df) == 0:
            return metric_df, {"距离扩展状态": "未扩展", "距离扩展说明": "输入为空"}

        fps = max(float(fps), 1.0)

        touchdown_idx = landing_info.get("落地触地索引", None) if landing_info is not None else None
        landing_idx = landing_info.get("落地缓冲索引", None) if landing_info is not None else None

        # v33：距离测量必须锁定第一次有效触地附近。
        # 旧版用 max(touchdown_idx, landing_idx)，容易把落地缓冲、调整步甚至二次蹦跳带入测距。
        try:
            center_idx = clamp_idx(int(touchdown_idx), len(metric_df))
        except Exception:
            try:
                center_idx = clamp_idx(int(landing_idx), len(metric_df))
            except Exception:
                center_idx = len(metric_df) - 1

        center_frame = int(metric_df.loc[center_idx, "frame"])
        current_last_frame = int(pd.to_numeric(metric_df["frame"], errors="coerce").max())

        extra_frames = int(round(fps * DISTANCE_EXTRA_AFTER_LANDING_SECONDS))
        # v33：只补到第一次触地后很短一段，避免后续蹦跳/走步污染距离。
        target_end_frame = max(center_frame, center_frame + extra_frames)

        existing_frames = set()
        records_distance = []
        for r in records_for_analysis:
            try:
                fr = int(r.get("frame", -1))
            except Exception:
                fr = -1
            records_distance.append(r)
            existing_frames.add(fr)

        added = 0
        for r in records_all:
            try:
                fr = int(r.get("frame", -1))
            except Exception:
                continue

            if fr in existing_frames:
                continue

            if current_last_frame < fr <= target_end_frame:
                records_distance.append(r)
                existing_frames.add(fr)
                added += 1

        if added <= 0:
            return metric_df, {
                "距离扩展状态": "未扩展",
                "距离扩展说明": "原视频中没有可追加的落地后帧",
                "距离扩展追加帧数": 0,
                "距离扩展当前结束帧": current_last_frame,
                "距离扩展目标结束帧": target_end_frame,
            }

        records_distance.sort(key=lambda r: int(r.get("frame", 0)))

        raw_df_distance = build_raw_df(records_distance)
        metric_df_distance = build_metric_df(records_distance, raw_df_distance, ground_y, zero_threshold)

        return metric_df_distance, {
            "距离扩展状态": "已扩展",
            "距离扩展说明": "已为距离测量追加落地后少量帧，不影响报告阶段分析",
            "距离扩展追加帧数": int(added),
            "距离扩展原始行数": int(len(metric_df)),
            "距离扩展后行数": int(len(metric_df_distance)),
            "距离扩展当前结束帧": int(current_last_frame),
            "距离扩展目标结束帧": int(target_end_frame),
        }

    except Exception as e:
        return metric_df, {
            "距离扩展状态": "失败",
            "距离扩展说明": str(e),
            "距离扩展追加帧数": 0,
        }



def safe_filename_part(text):
    """把视频名转成适合作为文件夹名的文本。"""
    text = str(text or "").strip()
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text)
    text = re.sub(r"\s+", "_", text)
    text = text.strip("._ ")
    return text or "jump_result"


def extract_clean_test_time_from_name(base_name):
    """
    v39：从很长的视频名中提取最前面的时间戳。
    例如：
        20260610_213826_20260610_205534_..._jump_20260610_174315
    会变成：
        20260610_213826
    如果没找到时间戳，就使用当前时间。
    """
    text = str(base_name or "")
    m = re.search(r"(20\d{6}_\d{6})", text)
    if m:
        return m.group(1)

    try:
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    except Exception:
        return "unknown_time"


def make_unique_result_dir(folder_name):
    """
    如果同一秒内重复测试，避免覆盖旧结果：
        20260610_213826_立定跳远
        20260610_213826_立定跳远_02
        20260610_213826_立定跳远_03
    """
    base_dir = Path(OUTPUT_DIR) / folder_name
    if not base_dir.exists():
        base_dir.mkdir(parents=True, exist_ok=True)
        return str(base_dir)

    for i in range(2, 1000):
        candidate = Path(OUTPUT_DIR) / f"{folder_name}_{i:02d}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=True)
            return str(candidate)

    # 极端兜底
    fallback = Path(OUTPUT_DIR) / f"{folder_name}_{datetime.now().strftime('%H%M%S')}"
    fallback.mkdir(parents=True, exist_ok=True)
    return str(fallback)


def make_test_result_dir(base_name):
    """
    v39：每次测试一个独立结果文件夹，文件夹名统一为：
        20260610_213826_立定跳远

    不再使用完整原始视频名，避免出现：
        20260610_213826_20260610_205534_..._jump_...
    """
    clean_time = extract_clean_test_time_from_name(base_name)
    folder_name = f"{clean_time}_立定跳远"
    folder_name = safe_filename_part(folder_name)
    return make_unique_result_dir(folder_name)


# =========================
# v56：同一原始视频防重复处理锁
# =========================
def _safe_lock_name_from_video(video_path_or_name):
    """
    以原始视频文件名生成锁文件名。
    例如：20260617_164501_立定跳远.mp4 -> 20260617_164501_立定跳远.lock
    """
    try:
        stem = Path(str(video_path_or_name)).stem
    except Exception:
        stem = str(video_path_or_name or "unknown_video")
    stem = safe_filename_part(stem)
    if not stem:
        stem = "unknown_video"
    return stem + ".lock"


def acquire_video_process_lock(video_path):
    """
    v56：防止同一个视频被两个 analyzer 进程同时处理，导致 output 下出现：
        20260617_164501_立定跳远
        20260617_164501_立定跳远_02

    设计原则：
    1. 使用 os.open(..., O_CREAT | O_EXCL) 原子创建锁文件；
       两个进程同时抢锁时，只有一个会成功。
    2. 锁文件保留在 status/video_process_locks 下；
       因为每次录制的视频名本身带时间戳，正常不会重复。
    3. 如果锁文件超过 12 小时，认为是旧残留，自动删除后重新抢锁。
    """
    lock_path = ""
    try:
        lock_dir = PROJECT_ROOT / "status" / "video_process_locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / _safe_lock_name_from_video(video_path)

        # 旧残留锁自动清理，避免崩溃后永远不能重测同名视频。
        try:
            if lock_path.exists():
                age = time.time() - lock_path.stat().st_mtime
                if age > 12 * 3600:
                    lock_path.unlink(missing_ok=True)
        except Exception:
            pass

        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        fd = os.open(str(lock_path), flags)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"video={video_path}\n")
            f.write(f"pid={os.getpid()}\n")
            f.write(f"created_at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("status=running\n")
        return True, str(lock_path)
    except FileExistsError:
        return False, str(lock_path)
    except Exception as e:
        # 锁失败时不要阻断正式测试，只记录提示。
        print(f"   ⚠️ v56防重复处理锁创建失败，将继续处理: {e}")
        return True, ""


def mark_video_process_lock_done(lock_path):
    """v56：处理结束后把锁文件标记为 done，但不删除，避免第二个进程随后又处理一遍。"""
    if not lock_path:
        return
    try:
        with open(lock_path, "a", encoding="utf-8") as f:
            f.write(f"done_at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("status=done\n")
    except Exception:
        pass


def copy_original_video_to_result(video_path, result_dir):
    """把本次原始视频复制到对应结果文件夹，便于后续查看。"""
    try:
        src_path = Path(video_path)
        ext = src_path.suffix if src_path.suffix else ".mp4"
        dst_path = Path(result_dir) / f"原始视频{ext}"
        try:
            if src_path.resolve() != dst_path.resolve():
                shutil.copy2(str(src_path), str(dst_path))
        except Exception:
            shutil.copy2(str(src_path), str(dst_path))
        return str(dst_path)
    except Exception as e:
        print(f"   ⚠️ 原始视频复制到结果文件夹失败: {e}")
        return ""


def copy_calibration_snapshot_to_result(result_dir):
    """Freeze the exact automatic calibration inputs used for this result."""
    snapshot_dir = Path(result_dir) / "自动标定快照"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    config_path = Path(MAT_CONFIG_PATH)
    bound_job = dict(ACTIVE_RECORDING_JOB or {})
    if bound_job:
        asset_dir = config_path.parent
        sources = [
            (config_path, "mat_config.json"),
            (asset_dir / "empty_mat.jpg", "empty_mat.jpg"),
            (asset_dir / "apriltag_distance_overlay.jpg", "apriltag_distance_overlay.jpg"),
            (asset_dir / "self_check.json", "self_check.json"),
            (asset_dir / "self_check.jpg", "self_check.jpg"),
        ]
    else:
        sources = [
            (config_path, "mat_config.json"),
            (PROJECT_ROOT / "calibration" / "empty_mat.jpg", "empty_mat.jpg"),
            (PROJECT_ROOT / "calibration" / "manual_calibration_check.jpg", "apriltag_distance_overlay.jpg"),
            (PROJECT_ROOT / "calibration" / "mat_config_self_check.json", "self_check.json"),
            (PROJECT_ROOT / "calibration" / "mat_config_self_check.jpg", "self_check.jpg"),
        ]
    manifest_source = Path(str(bound_job.get("manifest_path") or "")) if bound_job else None
    if manifest_source and manifest_source.exists():
        sources.append((manifest_source, "recording_job.json"))
    copied = []
    config_sha256 = ""
    calibration_id = ""

    for src, name in sources:
        try:
            if not src.exists():
                continue
            dst = snapshot_dir / name
            shutil.copy2(str(src), str(dst))
            copied.append(name)
            if name == "mat_config.json":
                raw = dst.read_bytes()
                config_sha256 = hashlib.sha256(raw).hexdigest()
                try:
                    calibration_id = str(json.loads(raw.decode("utf-8")).get("calibration_id") or "")
                except Exception:
                    calibration_id = ""
        except Exception as e:
            print(f"   ⚠️ 自动标定快照复制失败: {src}，原因: {e}")

    manifest = {
        "snapshot_version": "auto_calibration_result_snapshot_v1",
        "copied_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "calibration_id": calibration_id,
        "mat_config_sha256": config_sha256,
        "analyzer_version": ANALYZER_VERSION,
        "recording_calibration_bound": bool(bound_job),
        "recording_video_name": str(bound_job.get("video_name") or ""),
        "recording_job_schema_version": str(bound_job.get("schema_version") or ""),
        "files": copied,
    }
    try:
        (snapshot_dir / "snapshot_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as e:
        print(f"   ⚠️ 自动标定快照清单保存失败: {e}")
    return str(snapshot_dir)


def _clean_csv_value(value):
    """把写入用户版 CSV 的值整理得更容易看。"""
    try:
        if value is None:
            return ""
        if isinstance(value, float):
            if np.isnan(value):
                return ""
            return round(float(value), 2)
        if isinstance(value, (np.floating,)):
            if np.isnan(float(value)):
                return ""
            return round(float(value), 2)
        if isinstance(value, (int, np.integer)):
            return int(value)
        text = str(value).strip()
        if text.lower() in ("nan", "none"):
            return ""
        return text
    except Exception:
        return ""


# =========================
# v45 起跳线零点校验
# =========================
def _zero_check_safe_float(v, default=np.nan):
    try:
        x = float(v)
        if np.isnan(x) or np.isinf(x):
            return default
        return x
    except Exception:
        return default


def _zero_check_point(obj):
    if not isinstance(obj, dict):
        return None
    x = _zero_check_safe_float(obj.get("x", np.nan))
    y = _zero_check_safe_float(obj.get("y", np.nan))
    if np.isnan(x) or np.isnan(y):
        return None
    return np.array([x, y], dtype=np.float32)


def _load_zero_line_axis(mat_config_path):
    """
    从 mat_config.json 中读取 0cm 线和已知距离线，构造“0cm -> 终点线”的厘米投影轴。
    """
    if not mat_config_path or not os.path.exists(mat_config_path):
        return None, "未找到 mat_config.json，无法进行起跳线检查"

    try:
        with open(mat_config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as e:
        return None, f"读取 mat_config.json 失败：{e}"

    zero_line = cfg.get("zero_line", {}) or {}
    known_line = cfg.get("known_line", {}) or {}

    z1 = _zero_check_point(zero_line.get("left"))
    z2 = _zero_check_point(zero_line.get("right"))
    k1 = _zero_check_point(known_line.get("left"))
    k2 = _zero_check_point(known_line.get("right"))

    known_cm = _zero_check_safe_float(
        known_line.get("distance_cm", cfg.get("known_distance_cm", np.nan))
    )

    if z1 is None or z2 is None or k1 is None or k2 is None or np.isnan(known_cm) or known_cm <= 0:
        return None, "mat_config.json 缺少 0cm 线、已知距离线或 known_cm 无效"

    zero_center = (z1 + z2) / 2.0
    known_center = (k1 + k2) / 2.0
    axis = known_center - zero_center
    denom = float(np.dot(axis, axis))
    if denom <= 1e-6:
        return None, "mat_config.json 中 0cm 线和已知距离线过近，无法投影"

    return {
        "zero_center": zero_center,
        "known_center": known_center,
        "axis": axis,
        "denom": denom,
        "known_cm": float(known_cm),
    }, "ok"


def _project_point_to_mat_cm(point_xy, axis_info):
    """
    把图像点投影到垫子 0cm -> 终点线方向，返回厘米。
    0 附近表示站在起跳线附近；正数表示向落地方向；负数表示在起跳线后方。
    """
    try:
        p = np.array(point_xy, dtype=np.float32)
        zero_center = axis_info["zero_center"]
        axis = axis_info["axis"]
        denom = axis_info["denom"]
        known_cm = axis_info["known_cm"]
        t = float(np.dot(p - zero_center, axis) / max(denom, 1e-6))
        return float(t * known_cm)
    except Exception:
        return np.nan


def _stage_nearest_zero_foot_cm(metric_df, frame_idx, axis_info, window_frames=2):
    """
    在某个关键帧附近取 ±window_frames 帧，估计脚部离 0cm 线的距离。
    每一帧先取左右脚中“离 0cm 最近”的脚，再对窗口做中位数，减少单帧抖动。
    """
    if metric_df is None or len(metric_df) == 0:
        return {
            "cm": np.nan,
            "abs_cm": np.nan,
            "foot": "",
            "frame": "",
            "sample_count": 0,
            "note": "metric_df 为空",
        }

    n = len(metric_df)
    center = clamp_idx(int(frame_idx), n)
    start = max(0, center - int(window_frames))
    end = min(n - 1, center + int(window_frames))

    per_frame_best = []
    all_candidates = []

    for i in range(start, end + 1):
        row = metric_df.iloc[i]
        frame_no = row.get("frame", i)

        candidates = []
        for foot_name, x_col, y_col in [
            ("左脚", "left_ankle_x", "left_ankle_y"),
            ("右脚", "right_ankle_x", "right_ankle_y"),
        ]:
            x = _zero_check_safe_float(row.get(x_col, np.nan))
            y = _zero_check_safe_float(row.get(y_col, np.nan))
            if np.isnan(x) or np.isnan(y):
                continue

            cm = _project_point_to_mat_cm([x, y], axis_info)
            if np.isnan(cm):
                continue

            item = {
                "idx": int(i),
                "frame": int(frame_no) if not pd.isna(frame_no) else int(i),
                "foot": foot_name,
                "cm": float(cm),
                "abs_cm": abs(float(cm)),
            }
            candidates.append(item)
            all_candidates.append(item)

        if candidates:
            per_frame_best.append(min(candidates, key=lambda d: d["abs_cm"]))

    if not per_frame_best:
        return {
            "cm": np.nan,
            "abs_cm": np.nan,
            "foot": "",
            "frame": "",
            "sample_count": 0,
            "note": "关键帧附近没有可用脚踝点",
        }

    signed_vals = np.array([float(x["cm"]) for x in per_frame_best], dtype=np.float32)
    abs_vals = np.array([float(x["abs_cm"]) for x in per_frame_best], dtype=np.float32)

    cm_med = float(np.nanmedian(signed_vals))
    abs_med = float(np.nanmedian(abs_vals))
    best = min(per_frame_best, key=lambda d: abs(float(d["abs_cm"]) - abs_med))

    return {
        "cm": cm_med,
        "abs_cm": abs_med,
        "foot": best.get("foot", ""),
        "frame": best.get("frame", ""),
        "sample_count": int(len(per_frame_best)),
        "note": "窗口中位数",
    }


def build_zero_line_start_check(metric_df, keyframes, mat_config_path=MAT_CONFIG_PATH):
    """
    v45：分析时检查预摆和起跳是否都在 0cm 起跳线附近。

    输出字段会写入“成绩与关键数据.csv”和用户报告：
    - 起跳线检查结果：正常 / 轻微偏离 / 严重偏离 / 无法判断 / 未启用
    - 预摆脚距0cm / 起跳脚距0cm
    - 起跳线检查是否建议重测
    """
    info = {
        "起跳线检查启用": "是" if ZERO_LINE_CHECK_ENABLE else "否",
        "起跳线检查结果": "未启用",
        "起跳线检查说明": "",
        "起跳线检查是否建议重测": "否",
        "起跳线检查正常阈值_cm": float(ZERO_LINE_OK_TOLERANCE_CM),
        "起跳线检查警告阈值_cm": float(ZERO_LINE_WARN_TOLERANCE_CM),
        "预摆脚距0cm_cm": np.nan,
        "起跳脚距0cm_cm": np.nan,
        "预摆脚距0cm_绝对值_cm": np.nan,
        "起跳脚距0cm_绝对值_cm": np.nan,
        "预摆零点参考脚": "",
        "起跳零点参考脚": "",
        "预摆零点参考帧": "",
        "起跳零点参考帧": "",
    }

    if not ZERO_LINE_CHECK_ENABLE:
        info["起跳线检查说明"] = "ZERO_LINE_CHECK_ENABLE=False"
        return info

    axis_info, axis_msg = _load_zero_line_axis(mat_config_path)
    if axis_info is None:
        info["起跳线检查结果"] = "未启用"
        info["起跳线检查说明"] = axis_msg
        return info

    try:
        pre_idx = keyframes.get("预摆", None)
        take_idx = keyframes.get("起跳", None)
        if pre_idx is None or take_idx is None:
            info["起跳线检查结果"] = "无法判断"
            info["起跳线检查说明"] = "未找到预摆或起跳关键帧"
            return info

        pre = _stage_nearest_zero_foot_cm(
            metric_df,
            int(pre_idx),
            axis_info,
            window_frames=ZERO_LINE_CHECK_WINDOW_FRAMES,
        )
        take = _stage_nearest_zero_foot_cm(
            metric_df,
            int(take_idx),
            axis_info,
            window_frames=ZERO_LINE_CHECK_WINDOW_FRAMES,
        )

        info["预摆脚距0cm_cm"] = pre["cm"]
        info["起跳脚距0cm_cm"] = take["cm"]
        info["预摆脚距0cm_绝对值_cm"] = pre["abs_cm"]
        info["起跳脚距0cm_绝对值_cm"] = take["abs_cm"]
        info["预摆零点参考脚"] = pre.get("foot", "")
        info["起跳零点参考脚"] = take.get("foot", "")
        info["预摆零点参考帧"] = pre.get("frame", "")
        info["起跳零点参考帧"] = take.get("frame", "")

        vals = [
            float(x)
            for x in [pre.get("abs_cm", np.nan), take.get("abs_cm", np.nan)]
            if not np.isnan(_zero_check_safe_float(x))
        ]

        if not vals:
            info["起跳线检查结果"] = "无法判断"
            info["起跳线检查说明"] = "预摆和起跳关键帧附近没有可用脚部位置"
            return info

        max_abs = float(max(vals))
        pre_abs = info["预摆脚距0cm_绝对值_cm"]
        take_abs = info["起跳脚距0cm_绝对值_cm"]

        def fmt(v):
            try:
                if np.isnan(float(v)):
                    return "无法判断"
                return f"{float(v):.1f}cm"
            except Exception:
                return "无法判断"

        if max_abs <= ZERO_LINE_OK_TOLERANCE_CM:
            result = "正常"
            retest = "否"
            note = f"预摆约{fmt(pre_abs)}，起跳约{fmt(take_abs)}，均在 0cm 起跳线附近"
        elif max_abs <= ZERO_LINE_WARN_TOLERANCE_CM:
            result = "轻微偏离"
            retest = "否"
            note = f"预摆约{fmt(pre_abs)}，起跳约{fmt(take_abs)}，略微偏离 0cm，建议起跳前双脚更靠近起跳线"
        else:
            result = "严重偏离"
            retest = "是"
            note = f"预摆约{fmt(pre_abs)}，起跳约{fmt(take_abs)}，明显偏离 0cm 起跳线，建议重新站到起跳线附近后再测试"

        info["起跳线检查结果"] = result
        info["起跳线检查是否建议重测"] = retest
        info["起跳线检查说明"] = note
        return info
    except Exception as e:
        info["起跳线检查结果"] = "无法判断"
        info["起跳线检查说明"] = f"起跳线检查失败：{e}"
        return info


def _get_zero_line_text_for_user(vg):
    """
    给用户报告显示的起跳线检查文本。
    """
    if vg is None or len(vg) == 0:
        return ""

    row = vg.iloc[0]
    result = str(row.get("起跳线检查结果", "")).strip()
    note = str(row.get("起跳线检查说明", "")).strip()

    if not result or result.lower() == "nan" or result == "未启用":
        return ""

    if result == "正常":
        return "起跳线检查：正常，预摆和起跳都在 0cm 起跳线附近。"

    if result == "轻微偏离":
        return "起跳线检查：起跳位置略微偏离 0cm 起跳线，建议起跳前双脚更靠近起跳线。"

    if result == "严重偏离":
        return "起跳线检查：起跳位置明显偏离 0cm 起跳线，建议重新站到起跳线附近后再测试。"

    if note:
        return f"起跳线检查：{note}"

    return f"起跳线检查：{result}"



# =========================
# v53 违规检查：起跳越线 / 落地出垫
# =========================
def _safe_series_float_value(row, key, default=np.nan):
    try:
        v = row.get(key, default) if hasattr(row, "get") else default
        return float(pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0])
    except Exception:
        return default


def _format_cm_for_user(v):
    try:
        if np.isnan(float(v)):
            return "无法判断"
        return f"{float(v):.1f}cm"
    except Exception:
        return "无法判断"


def _format_px_for_user(v):
    try:
        if np.isnan(float(v)):
            return "无法判断"
        return f"{float(v):.1f}px"
    except Exception:
        return "无法判断"


def _mat_poly_distance_for_xy(x, y, poly):
    try:
        if poly is None or np.isnan(float(x)) or np.isnan(float(y)):
            return np.nan
        return float(cv2.pointPolygonTest(poly, (float(x), float(y)), True))
    except Exception:
        return np.nan


def _mat_axis_units_from_poly(poly):
    try:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        if len(pts) >= 4:
            left_center = (pts[0] + pts[3]) * 0.5
            right_center = (pts[1] + pts[2]) * 0.5
            axis = right_center - left_center
        elif len(pts) >= 2:
            axis = pts[1] - pts[0]
        else:
            axis = np.array([1.0, 0.0], dtype=np.float32)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-6:
            axis = np.array([1.0, 0.0], dtype=np.float32)
            norm = 1.0
        axis = axis / norm
        cross = np.array([-axis[1], axis[0]], dtype=np.float32)
        return axis, cross
    except Exception:
        return np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)


def _metric_person_height_near(metric_df, center_idx, window_frames=6):
    try:
        if metric_df is None or len(metric_df) <= 0 or "person_height" not in metric_df.columns:
            return 300.0
        n = len(metric_df)
        center_idx = clamp_idx(int(center_idx), n)
        start = max(0, center_idx - int(window_frames))
        end = min(n - 1, center_idx + int(window_frames))
        vals = pd.to_numeric(metric_df.iloc[start:end + 1]["person_height"], errors="coerce").dropna()
        vals = vals[vals > 1]
        if len(vals) == 0:
            return 300.0
        return float(np.nanmedian(vals))
    except Exception:
        return 300.0


def _foot_proxy_outside_ratio(x, y, poly, person_height, anchor_kind="ankle"):
    """
    用脚踝/接触点生成一个保守的脚部代理区域，计算采样点在垫外的比例。
    目的不是精确分割鞋底，而是避免单个脚踝点或接触点越界就直接判出界。
    """
    try:
        x = float(x)
        y = float(y)
        if poly is None or np.isnan(x) or np.isnan(y):
            return np.nan, 0, np.nan

        ph = float(person_height)
        if not np.isfinite(ph) or ph <= 1:
            ph = 300.0
        foot_len = float(np.clip(ph * float(LANDING_FOOT_PROXY_LENGTH_PERSON_RATIO),
                                 float(LANDING_FOOT_PROXY_MIN_LENGTH_PX),
                                 float(LANDING_FOOT_PROXY_MAX_LENGTH_PX)))
        foot_w = float(np.clip(ph * float(LANDING_FOOT_PROXY_WIDTH_PERSON_RATIO),
                               float(LANDING_FOOT_PROXY_MIN_WIDTH_PX),
                               float(LANDING_FOOT_PROXY_MAX_WIDTH_PX)))

        axis, cross = _mat_axis_units_from_poly(poly)
        if anchor_kind == "contact":
            # 测距点通常更接近鞋底后沿，脚部主体更可能在跳跃方向前方。
            along_values = np.linspace(-0.15, 0.85, 5) * foot_len
        else:
            along_values = np.linspace(-0.50, 0.50, 5) * foot_len
        cross_values = np.linspace(-0.50, 0.50, 3) * foot_w

        outside = 0
        total = 0
        min_dist = np.nan
        for along in along_values:
            for side in cross_values:
                px = x + float(axis[0]) * float(along) + float(cross[0]) * float(side)
                py = y + float(axis[1]) * float(along) + float(cross[1]) * float(side)
                d = _mat_poly_distance_for_xy(px, py, poly)
                if np.isnan(d):
                    continue
                total += 1
                if np.isnan(min_dist) or d < min_dist:
                    min_dist = float(d)
                if d < -float(LANDING_OUT_MAT_MARGIN_PX):
                    outside += 1

        if total <= 0:
            return np.nan, 0, min_dist
        return float(outside) / float(total), int(total), min_dist
    except Exception:
        return np.nan, 0, np.nan


def _check_takeoff_line_violation(keyframe_row):
    """
    v53：检查起跳时是否已经越过 0cm 起跳线。
    约定：_project_point_to_mat_cm 返回值为正数时，表示脚点已经进入落地方向；
          返回负数时，表示脚点在起跳线后方。
    """
    info = {
        "起跳越线检查结果": "未启用" if not VIOLATION_GUARD_ENABLE else "无法判断",
        "起跳越线检查说明": "",
        "起跳越线是否违规": "否",
        "起跳越线容差_cm": float(TAKEOFF_LINE_CROSS_TOLERANCE_CM),
    }

    if not VIOLATION_GUARD_ENABLE:
        info["起跳越线检查说明"] = "VIOLATION_GUARD_ENABLE=False"
        return info

    if not TAKEOFF_LINE_CROSS_CHECK_ENABLE:
        info["起跳越线检查结果"] = "已关闭"
        info["起跳越线是否违规"] = "否"
        info["起跳越线检查说明"] = "v57已关闭起跳线外/起跳越线强制违规项，避免正常起跳被误判为无成绩。"
        return info

    take_cm = _zero_check_safe_float(keyframe_row.get("起跳脚距0cm_cm", np.nan))
    pre_cm = _zero_check_safe_float(keyframe_row.get("预摆脚距0cm_cm", np.nan))

    if np.isnan(take_cm) and np.isnan(pre_cm):
        info["起跳越线检查结果"] = "无法判断"
        info["起跳越线检查说明"] = "缺少预摆/起跳脚部到 0cm 线的投影数据"
        return info

    # 以起跳帧为主；预摆帧只作为辅助提示。
    crossed_takeoff = (not np.isnan(take_cm)) and take_cm > float(TAKEOFF_LINE_CROSS_TOLERANCE_CM)
    crossed_pre = (not np.isnan(pre_cm)) and pre_cm > float(TAKEOFF_LINE_CROSS_TOLERANCE_CM)

    if crossed_takeoff:
        info["起跳越线检查结果"] = "违规"
        info["起跳越线是否违规"] = "是"
        info["起跳越线检查说明"] = (
            f"起跳时脚部位置约为 +{take_cm:.1f}cm，已经超过 0cm 起跳线；"
            f"系统判定为起跳越线，成绩不显示。"
        )
    elif crossed_pre:
        info["起跳越线检查结果"] = "疑似违规"
        info["起跳越线是否违规"] = "是"
        info["起跳越线检查说明"] = (
            f"预摆时脚部位置约为 +{pre_cm:.1f}cm，已超过 0cm 起跳线；"
            f"虽然起跳帧未明显越线，但起跳前站位不合规，系统判定为违规，成绩不显示。"
        )
    else:
        info["起跳越线检查结果"] = "正常"
        info["起跳越线是否违规"] = "否"
        info["起跳越线检查说明"] = (
            f"起跳时脚部未明显超过 0cm 起跳线；"
            f"预摆={_format_cm_for_user(pre_cm)}，起跳={_format_cm_for_user(take_cm)}。"
        )

    return info


def _check_landing_out_of_mat(metric_df, keyframes, keyframe_row):
    """
    v58：检查最终落地点是否明显跳出标定垫子范围。
    不再用单个测距点/脚踝点直接判出界；优先估计落地附近脚部代理区域，
    只有可用脚部区域大半在垫子外时，才判定跳出垫子范围。
    """
    info = {
        "落地垫内检查结果": "未启用" if not VIOLATION_GUARD_ENABLE else "无法判断",
        "落地垫内检查说明": "",
        "落地出垫是否违规": "否",
        "落地垫内检查容差_px": float(LANDING_OUT_MAT_MARGIN_PX),
        "落地垫外脚部比例阈值": float(LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO),
        "落地最大脚部垫外比例": np.nan,
        "落地点到垫子边界px_v53": np.nan,
        "落地垫内检查来源": "",
    }

    if not VIOLATION_GUARD_ENABLE:
        info["落地垫内检查说明"] = "VIOLATION_GUARD_ENABLE=False"
        return info

    poly = get_mat_polygon_np()
    if poly is None:
        info["落地垫内检查结果"] = "未启用"
        info["落地垫内检查说明"] = "没有可用 mat_polygon，无法检查是否跳出垫子范围"
        return info

    # 1. 最终测距点只作为参考；单个接触点越界不再直接判违规。
    mx = _zero_check_safe_float(keyframe_row.get("距离测量x", np.nan))
    my = _zero_check_safe_float(keyframe_row.get("距离测量y", np.nan))
    md = _mat_poly_distance_for_xy(mx, my, poly)
    if not np.isnan(md):
        info["落地点到垫子边界px_v53"] = float(md)
        info["落地垫内检查来源"] = "最终测距接触点参考"

    # 2. 主判断：检查落地关键帧附近左右脚的代理区域。
    try:
        land_idx = keyframes.get("落地", None) if keyframes else None
        if land_idx is None:
            if not np.isnan(md):
                ratio, total, min_d = _foot_proxy_outside_ratio(mx, my, poly, 300.0, anchor_kind="contact")
                info["落地最大脚部垫外比例"] = ratio
                info["落地垫内检查来源"] = "最终测距接触点代理区域"
                if not np.isnan(ratio) and ratio > float(LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO):
                    info["落地垫内检查结果"] = "违规"
                    info["落地出垫是否违规"] = "是"
                    info["落地垫内检查说明"] = (
                        f"没有落地关键帧索引，按最终测距点估计脚部区域；"
                        f"约 {ratio * 100.0:.0f}% 采样点在垫子外，超过阈值 {LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO * 100.0:.0f}%，"
                        f"判定为跳出垫子范围。"
                    )
                else:
                    info["落地垫内检查结果"] = "正常"
                    info["落地出垫是否违规"] = "否"
                    ratio_text = f"{ratio * 100.0:.0f}%" if not np.isnan(ratio) else "无法判断"
                    info["落地垫内检查说明"] = (
                        f"没有落地关键帧索引，按最终测距点估计脚部区域；"
                        f"垫外比例 {ratio_text}，"
                        f"未超过半只脚在垫外的判定阈值。"
                    )
                return info
            info["落地垫内检查结果"] = "无法判断"
            info["落地垫内检查说明"] = "没有最终测距点，也没有落地关键帧索引"
            return info

        n = len(metric_df) if metric_df is not None else 0
        if n <= 0:
            if not np.isnan(md):
                ratio, total, min_d = _foot_proxy_outside_ratio(mx, my, poly, 300.0, anchor_kind="contact")
                info["落地最大脚部垫外比例"] = ratio
                info["落地垫内检查来源"] = "最终测距接触点代理区域"
                if not np.isnan(ratio) and ratio > float(LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO):
                    info["落地垫内检查结果"] = "违规"
                    info["落地出垫是否违规"] = "是"
                    info["落地垫内检查说明"] = (
                        f"metric_df 为空，按最终测距点估计脚部区域；约 {ratio * 100.0:.0f}% 采样点在垫子外，"
                        f"超过阈值 {LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO * 100.0:.0f}%。"
                    )
                else:
                    info["落地垫内检查结果"] = "正常"
                    info["落地出垫是否违规"] = "否"
                    info["落地垫内检查说明"] = "metric_df 为空，但最终测距点代理区域未显示大半只脚在垫外。"
            else:
                info["落地垫内检查结果"] = "无法判断"
                info["落地垫内检查说明"] = "metric_df 为空，无法用落地帧脚部区域检查"
            return info

        center = clamp_idx(int(land_idx), n)
        start = max(0, center - int(LANDING_FEET_CHECK_WINDOW_FRAMES))
        end = min(n - 1, center + int(LANDING_FEET_CHECK_WINDOW_FRAMES))

        foot_checks = []
        person_height = _metric_person_height_near(metric_df, center)
        for i in range(start, end + 1):
            row = metric_df.iloc[i]
            for x_col, y_col, foot in [
                ("left_ankle_x", "left_ankle_y", "左脚"),
                ("right_ankle_x", "right_ankle_y", "右脚"),
            ]:
                x = _zero_check_safe_float(row.get(x_col, np.nan))
                y = _zero_check_safe_float(row.get(y_col, np.nan))
                d = _mat_poly_distance_for_xy(x, y, poly)
                if not np.isnan(d):
                    ratio, sample_count, proxy_min_d = _foot_proxy_outside_ratio(
                        x, y, poly, person_height, anchor_kind="ankle"
                    )
                    if sample_count > 0 and not np.isnan(ratio):
                        foot_checks.append((float(ratio), float(d), float(proxy_min_d), int(i), foot, int(sample_count)))

        if not foot_checks:
            if not np.isnan(md):
                ratio, total, min_d = _foot_proxy_outside_ratio(mx, my, poly, person_height, anchor_kind="contact")
                info["落地最大脚部垫外比例"] = ratio
                info["落地垫内检查来源"] = "最终测距接触点代理区域"
                if not np.isnan(ratio) and ratio > float(LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO):
                    info["落地垫内检查结果"] = "违规"
                    info["落地出垫是否违规"] = "是"
                    info["落地垫内检查说明"] = (
                        f"落地帧附近没有可用脚踝点，按最终测距点估计脚部区域；"
                        f"约 {ratio * 100.0:.0f}% 采样点在垫子外，超过半只脚阈值。"
                    )
                else:
                    info["落地垫内检查结果"] = "正常"
                    info["落地出垫是否违规"] = "否"
                    info["落地垫内检查说明"] = (
                        f"落地帧附近没有可用脚踝点，按最终测距点估计脚部区域；"
                        f"未发现大半只脚在垫外。"
                    )
                return info
            info["落地垫内检查结果"] = "无法判断"
            info["落地垫内检查说明"] = "落地帧附近没有可用脚部点"
            return info

        best_inside = min(foot_checks, key=lambda x: x[0])
        worst_outside = max(foot_checks, key=lambda x: x[0])
        min_boundary = min(foot_checks, key=lambda x: x[1])
        info["落地点到垫子边界px_v53"] = float(md if not np.isnan(md) else min_boundary[1])
        info["落地最大脚部垫外比例"] = float(worst_outside[0])
        info["落地垫内检查来源"] = (
            f"落地帧附近脚部代理区域：{len(foot_checks)}个脚部样本；"
            f"最少垫外={best_inside[0] * 100.0:.0f}%({best_inside[4]} 索引{best_inside[3]})，"
            f"最多垫外={worst_outside[0] * 100.0:.0f}%({worst_outside[4]} 索引{worst_outside[3]})"
        )

        # 只有所有可用脚部样本都超过阈值，才认为明显跳出；只要有一只脚大半还在垫内，就放行。
        all_feet_mostly_outside = all(
            item[0] > float(LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO) for item in foot_checks
        )
        if all_feet_mostly_outside:
            info["落地垫内检查结果"] = "违规"
            info["落地出垫是否违规"] = "是"
            info["落地垫内检查说明"] = (
                f"落地附近所有可用脚部代理区域均有超过 {LANDING_OUT_MAT_FOOT_OUTSIDE_RATIO * 100.0:.0f}% 在垫子外；"
                f"最高垫外比例 {worst_outside[0] * 100.0:.0f}%，判定为跳出垫子范围，成绩不显示。"
            )
        else:
            info["落地垫内检查结果"] = "正常"
            info["落地出垫是否违规"] = "否"
            info["落地垫内检查说明"] = (
                f"落地附近至少有一只脚的大半区域仍在垫内；"
                f"最低垫外比例 {best_inside[0] * 100.0:.0f}%，最高垫外比例 {worst_outside[0] * 100.0:.0f}%，不判出界。"
            )
        return info
    except Exception as e:
        info["落地垫内检查结果"] = "无法判断"
        info["落地垫内检查说明"] = f"落地垫内检查失败：{e}"
        return info


# =========================
# v55 违规检查扩展：助跑/跨步、单脚起跳、标定移动；已去掉起跳区域误判项
# =========================
def _v54_get_fps(keyframe_row, default=30.0):
    try:
        v = _zero_check_safe_float((keyframe_row or {}).get("视频FPS", default))
        if np.isnan(v) or v <= 1:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _v54_get_axis_info():
    axis_info, msg = _load_zero_line_axis(MAT_CONFIG_PATH)
    return axis_info, msg


def _v54_project_row_point_cm(row, x_col, y_col, axis_info):
    try:
        x = _zero_check_safe_float(row.get(x_col, np.nan))
        y = _zero_check_safe_float(row.get(y_col, np.nan))
        if np.isnan(x) or np.isnan(y):
            return np.nan
        return _project_point_to_mat_cm([x, y], axis_info)
    except Exception:
        return np.nan


def _v54_stage_both_feet_projection_stats(metric_df, center_idx, axis_info, window_frames=2):
    """
    取关键帧附近左右脚分别到 0cm 线的投影距离。
    返回每只脚的中位数、双脚最大绝对偏离、双脚有效数量等。
    """
    out = {
        "left_cm": np.nan,
        "right_cm": np.nan,
        "left_abs_cm": np.nan,
        "right_abs_cm": np.nan,
        "max_abs_cm": np.nan,
        "valid_foot_count": 0,
        "sample_count": 0,
    }
    try:
        if metric_df is None or len(metric_df) == 0 or axis_info is None:
            return out
        n = len(metric_df)
        center = clamp_idx(int(center_idx), n)
        start = max(0, center - int(window_frames))
        end = min(n - 1, center + int(window_frames))
        left_vals, right_vals = [], []
        for i in range(start, end + 1):
            row = metric_df.iloc[i]
            l = _v54_project_row_point_cm(row, "left_ankle_x", "left_ankle_y", axis_info)
            r = _v54_project_row_point_cm(row, "right_ankle_x", "right_ankle_y", axis_info)
            if not np.isnan(l):
                left_vals.append(float(l))
            if not np.isnan(r):
                right_vals.append(float(r))
        if left_vals:
            out["left_cm"] = float(np.nanmedian(left_vals))
            out["left_abs_cm"] = abs(out["left_cm"])
            out["valid_foot_count"] += 1
        if right_vals:
            out["right_cm"] = float(np.nanmedian(right_vals))
            out["right_abs_cm"] = abs(out["right_cm"])
            out["valid_foot_count"] += 1
        abs_vals = [x for x in [out["left_abs_cm"], out["right_abs_cm"]] if not np.isnan(_zero_check_safe_float(x))]
        if abs_vals:
            out["max_abs_cm"] = float(max(abs_vals))
        out["sample_count"] = int(len(left_vals) + len(right_vals))
        return out
    except Exception:
        return out


def _v54_foot_center_projection_series(metric_df, start, end, axis_info):
    vals = []
    try:
        for i in range(int(start), int(end) + 1):
            if i < 0 or i >= len(metric_df):
                continue
            row = metric_df.iloc[i]
            feet = []
            for x_col, y_col in [("left_ankle_x", "left_ankle_y"), ("right_ankle_x", "right_ankle_y")]:
                cm = _v54_project_row_point_cm(row, x_col, y_col, axis_info)
                if not np.isnan(cm):
                    feet.append(float(cm))
            if feet:
                vals.append((int(i), float(np.nanmean(feet))))
    except Exception:
        pass
    return vals


def _v54_body_center_projection_series(metric_df, start, end, axis_info):
    vals = []
    try:
        for i in range(int(start), int(end) + 1):
            if i < 0 or i >= len(metric_df):
                continue
            row = metric_df.iloc[i]
            xs = [_zero_check_safe_float(row.get("left_hip_x", np.nan)), _zero_check_safe_float(row.get("right_hip_x", np.nan))]
            ys = [_zero_check_safe_float(row.get("left_hip_y", np.nan)), _zero_check_safe_float(row.get("right_hip_y", np.nan))]
            xs = [x for x in xs if not np.isnan(x)]
            ys = [y for y in ys if not np.isnan(y)]
            if not xs or not ys:
                continue
            cm = _project_point_to_mat_cm([float(np.nanmean(xs)), float(np.nanmean(ys))], axis_info)
            if not np.isnan(cm):
                vals.append((int(i), float(cm)))
    except Exception:
        pass
    return vals


def _v54_median_head_tail_delta(vals):
    try:
        if not vals or len(vals) < 4:
            return np.nan, np.nan, np.nan
        arr = np.array([v for _, v in vals], dtype=np.float32)
        k = max(2, int(round(len(arr) * 0.25)))
        start_v = float(np.nanmedian(arr[:k]))
        end_v = float(np.nanmedian(arr[-k:]))
        return start_v, end_v, float(end_v - start_v)
    except Exception:
        return np.nan, np.nan, np.nan


def _check_runup_stride_violation(metric_df, keyframes, keyframe_row):
    """v54：检查起跳前是否有明显助跑/跨步。"""
    info = {
        "助跑跨步检查结果": "未启用" if not RUNUP_STRIDE_CHECK_ENABLE else "无法判断",
        "助跑跨步是否违规": "否",
        "助跑跨步检查说明": "",
        "助跑跨步脚部前移_cm": np.nan,
        "助跑跨步身体前移_cm": np.nan,
        "助跑跨步脚部阈值_cm": float(RUNUP_FOOT_FORWARD_THRESHOLD_CM),
        "助跑跨步身体阈值_cm": float(RUNUP_BODY_FORWARD_THRESHOLD_CM),
    }
    if not VIOLATION_GUARD_ENABLE or not RUNUP_STRIDE_CHECK_ENABLE:
        info["助跑跨步检查说明"] = "助跑/跨步检查未启用"
        return info
    try:
        if metric_df is None or len(metric_df) == 0 or not keyframes or keyframes.get("起跳") is None:
            info["助跑跨步检查说明"] = "缺少逐帧数据或起跳关键帧"
            return info
        axis_info, msg = _v54_get_axis_info()
        if axis_info is None:
            info["助跑跨步检查结果"] = "未启用"
            info["助跑跨步检查说明"] = msg
            return info
        fps = _v54_get_fps(keyframe_row)
        take_idx = clamp_idx(int(keyframes.get("起跳")), len(metric_df))
        start = max(0, take_idx - int(round(fps * RUNUP_CHECK_WINDOW_SECONDS)))
        end = max(start, take_idx - int(round(fps * RUNUP_END_BEFORE_TAKEOFF_SECONDS)))
        foot_vals = _v54_foot_center_projection_series(metric_df, start, end, axis_info)
        body_vals = _v54_body_center_projection_series(metric_df, start, end, axis_info)
        fs, fe, fd = _v54_median_head_tail_delta(foot_vals)
        bs, be, bd = _v54_median_head_tail_delta(body_vals)
        info["助跑跨步脚部前移_cm"] = fd
        info["助跑跨步身体前移_cm"] = bd
        if len(foot_vals) < int(RUNUP_MIN_VALID_SAMPLES):
            info["助跑跨步检查结果"] = "无法判断"
            info["助跑跨步检查说明"] = f"起跳前可用脚部样本不足：{len(foot_vals)}"
            return info
        foot_bad = (not np.isnan(fd)) and fd > float(RUNUP_FOOT_FORWARD_THRESHOLD_CM)
        body_bad = (not np.isnan(bd)) and bd > float(RUNUP_BODY_FORWARD_THRESHOLD_CM)
        if foot_bad or body_bad:
            info["助跑跨步检查结果"] = "违规"
            info["助跑跨步是否违规"] = "是"
            info["助跑跨步检查说明"] = (
                f"起跳前约 {RUNUP_CHECK_WINDOW_SECONDS:.1f}s 内检测到明显前移："
                f"脚部前移 {_format_cm_for_user(fd)}，身体中心前移 {_format_cm_for_user(bd)}；"
                f"疑似助跑或跨步起跳，成绩不显示。"
            )
        else:
            info["助跑跨步检查结果"] = "正常"
            info["助跑跨步是否违规"] = "否"
            info["助跑跨步检查说明"] = (
                f"起跳前未检测到明显助跑/跨步；脚部前移 {_format_cm_for_user(fd)}，身体中心前移 {_format_cm_for_user(bd)}。"
            )
        return info
    except Exception as e:
        info["助跑跨步检查结果"] = "无法判断"
        info["助跑跨步检查说明"] = f"助跑/跨步检查失败：{e}"
        return info


def _v54_first_lift_index(height_arr, start, end, threshold, run_frames):
    try:
        start = max(0, int(start)); end = min(len(height_arr) - 1, int(end))
        mask = np.asarray(height_arr, dtype=np.float32) > float(threshold)
        for i in range(start, end + 1):
            j2 = min(end + 1, i + int(run_frames))
            if j2 <= i:
                continue
            if np.all(np.nan_to_num(mask[i:j2], nan=False)):
                return int(i)
    except Exception:
        pass
    return None


def _check_single_foot_takeoff_violation(metric_df, keyframes, keyframe_row):
    """v54：检查是否明显单脚起跳。"""
    info = {
        "单脚起跳检查结果": "未启用" if not SINGLE_FOOT_TAKEOFF_CHECK_ENABLE else "无法判断",
        "单脚起跳是否违规": "否",
        "单脚起跳检查说明": "",
        "左脚离地帧_v54": "",
        "右脚离地帧_v54": "",
        "左右脚离地差帧_v54": np.nan,
        "单脚起跳允许差帧_v54": np.nan,
    }
    if not VIOLATION_GUARD_ENABLE or not SINGLE_FOOT_TAKEOFF_CHECK_ENABLE:
        info["单脚起跳检查说明"] = "单脚起跳检查未启用"
        return info
    try:
        if metric_df is None or len(metric_df) == 0 or not keyframes or keyframes.get("起跳") is None:
            info["单脚起跳检查说明"] = "缺少逐帧数据或起跳关键帧"
            return info
        if "左脚离地" not in metric_df.columns or "右脚离地" not in metric_df.columns:
            info["单脚起跳检查说明"] = "逐帧数据缺少左右脚离地高度"
            return info
        fps = _v54_get_fps(keyframe_row)
        n = len(metric_df)
        take_idx = clamp_idx(int(keyframes.get("起跳")), n)
        start = max(0, take_idx - int(round(fps * 0.10)))
        end = min(n - 1, take_idx + int(round(fps * 0.22)))
        left_h = smooth_metric_column(metric_df, "左脚离地", fps, 0.035)
        right_h = smooth_metric_column(metric_df, "右脚离地", fps, 0.035)
        zero_thr = _zero_check_safe_float(keyframe_row.get("离地归零阈值", np.nan))
        take_lift_thr = _zero_check_safe_float(keyframe_row.get("起跳明显离地阈值", np.nan))
        thr = max(float(SINGLE_FOOT_MIN_LIFT_PX), float(zero_thr) * 1.25 if not np.isnan(zero_thr) else 0.0, float(take_lift_thr) if not np.isnan(take_lift_thr) else 0.0)
        run_frames = max(2, int(SINGLE_FOOT_LIFT_RUN_FRAMES))
        l_idx = _v54_first_lift_index(left_h, start, end, thr, run_frames)
        r_idx = _v54_first_lift_index(right_h, start, end, thr, run_frames)
        info["左脚离地帧_v54"] = "" if l_idx is None else int(l_idx)
        info["右脚离地帧_v54"] = "" if r_idx is None else int(r_idx)
        allow = max(3, int(round(fps * float(SINGLE_FOOT_MAX_ASYNC_SECONDS))))
        info["单脚起跳允许差帧_v54"] = int(allow)
        if l_idx is None or r_idx is None:
            info["单脚起跳检查结果"] = "无法判断"
            info["单脚起跳检查说明"] = "未能稳定找到左右脚离地帧，可能是遮挡或关键点缺失"
            return info
        diff = abs(int(l_idx) - int(r_idx))
        info["左右脚离地差帧_v54"] = int(diff)
        if diff > allow:
            early = "左脚" if l_idx < r_idx else "右脚"
            late = "右脚" if l_idx < r_idx else "左脚"
            info["单脚起跳检查结果"] = "违规"
            info["单脚起跳是否违规"] = "是"
            info["单脚起跳检查说明"] = (
                f"检测到{early}比{late}提前约 {diff} 帧离地，超过允许差 {allow} 帧；"
                f"疑似单脚起跳或双脚不同步起跳，成绩不显示。"
            )
        else:
            info["单脚起跳检查结果"] = "正常"
            info["单脚起跳是否违规"] = "否"
            info["单脚起跳检查说明"] = f"左右脚离地差约 {diff} 帧，在允许范围 {allow} 帧内。"
        return info
    except Exception as e:
        info["单脚起跳检查结果"] = "无法判断"
        info["单脚起跳检查说明"] = f"单脚起跳检查失败：{e}"
        return info


def _check_takeoff_start_region_violation(metric_df, keyframes, keyframe_row):
    """v54：检查起跳前双脚是否在垫子/0cm 起跳区域附近。"""
    info = {
        "起跳区域检查结果": "未启用" if not TAKEOFF_START_REGION_CHECK_ENABLE else "无法判断",
        "起跳区域是否违规": "否",
        "起跳区域检查说明": "",
        "起跳区域双脚最大偏离_cm": np.nan,
        "起跳区域允许偏离_cm": float(TAKEOFF_START_REGION_MAX_ABS_CM),
        "起跳区域垫子边界距离_px": np.nan,
    }
    if not VIOLATION_GUARD_ENABLE or not TAKEOFF_START_REGION_CHECK_ENABLE:
        info["起跳区域检查说明"] = "起跳区域检查未启用"
        return info
    try:
        if metric_df is None or len(metric_df) == 0 or not keyframes:
            info["起跳区域检查说明"] = "缺少逐帧数据或关键帧"
            return info
        axis_info, msg = _v54_get_axis_info()
        if axis_info is None:
            info["起跳区域检查结果"] = "未启用"
            info["起跳区域检查说明"] = msg
            return info
        idxs = [keyframes.get("预摆", None), keyframes.get("下蹲", None), keyframes.get("起跳", None)]
        idxs = [int(x) for x in idxs if x is not None]
        if not idxs:
            info["起跳区域检查说明"] = "缺少预摆/下蹲/起跳关键帧"
            return info
        stats = []
        for idx in idxs:
            stats.append(_v54_stage_both_feet_projection_stats(metric_df, idx, axis_info, window_frames=2))
        abs_vals = [s.get("max_abs_cm", np.nan) for s in stats if not np.isnan(_zero_check_safe_float(s.get("max_abs_cm", np.nan)))]
        max_abs = float(max(abs_vals)) if abs_vals else np.nan
        info["起跳区域双脚最大偏离_cm"] = max_abs
        # 垫子横向范围兜底：如果起跳附近所有脚点都明显在垫子多边形外，也判起跳区域错误。
        poly = get_mat_polygon_np()
        best_poly_d = np.nan
        if poly is not None:
            dists = []
            for idx in idxs:
                center = clamp_idx(idx, len(metric_df))
                for j in range(max(0, center - 2), min(len(metric_df) - 1, center + 2) + 1):
                    row = metric_df.iloc[j]
                    for x_col, y_col in [("left_ankle_x", "left_ankle_y"), ("right_ankle_x", "right_ankle_y")]:
                        x = _zero_check_safe_float(row.get(x_col, np.nan))
                        y = _zero_check_safe_float(row.get(y_col, np.nan))
                        d = _mat_poly_distance_for_xy(x, y, poly)
                        if not np.isnan(d):
                            dists.append(float(d))
            if dists:
                best_poly_d = max(dists)
                info["起跳区域垫子边界距离_px"] = float(best_poly_d)
        too_far_cm = (not np.isnan(max_abs)) and max_abs > float(TAKEOFF_START_REGION_MAX_ABS_CM)
        too_far_poly = (not np.isnan(best_poly_d)) and best_poly_d < -float(TAKEOFF_START_REGION_MAT_MARGIN_PX)
        if too_far_cm or too_far_poly:
            info["起跳区域检查结果"] = "违规"
            info["起跳区域是否违规"] = "是"
            reason = []
            if too_far_cm:
                reason.append(f"双脚距离 0cm 起跳区域最大偏离约 {max_abs:.1f}cm，超过允许 {TAKEOFF_START_REGION_MAX_ABS_CM:.1f}cm")
            if too_far_poly:
                reason.append(f"起跳附近脚点明显偏离垫子区域，边界距离 {best_poly_d:.1f}px")
            info["起跳区域检查说明"] = "；".join(reason) + "；起跳前站位不合规，成绩不显示。"
        else:
            info["起跳区域检查结果"] = "正常"
            info["起跳区域是否违规"] = "否"
            info["起跳区域检查说明"] = (
                f"起跳前双脚位于 0cm 起跳区域附近；最大偏离 {_format_cm_for_user(max_abs)}。"
            )
        return info
    except Exception as e:
        info["起跳区域检查结果"] = "无法判断"
        info["起跳区域检查说明"] = f"起跳区域检查失败：{e}"
        return info


def _v54_read_frame_at(video_path, frame_idx=0):
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        if frame_idx and frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return None
        return frame
    except Exception:
        return None


def _v54_edge_similarity_score(ref_img, cur_img, poly):
    try:
        if ref_img is None or cur_img is None or poly is None:
            return np.nan, np.nan
        if ref_img.shape[:2] != cur_img.shape[:2]:
            cur_img = cv2.resize(cur_img, (ref_img.shape[1], ref_img.shape[0]))
        x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
        pad = 20
        x0 = max(0, x - pad); y0 = max(0, y - pad)
        x1 = min(ref_img.shape[1], x + w + pad); y1 = min(ref_img.shape[0], y + h + pad)
        if x1 <= x0 + 10 or y1 <= y0 + 10:
            return np.nan, np.nan
        r = ref_img[y0:y1, x0:x1]
        c = cur_img[y0:y1, x0:x1]
        rg = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY) if len(r.shape) == 3 else r
        cg = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if len(c.shape) == 3 else c
        rg = cv2.equalizeHist(rg)
        cg = cv2.equalizeHist(cg)
        re = cv2.Canny(rg, 60, 160)
        ce = cv2.Canny(cg, 60, 160)
        rf = re.astype(np.float32).reshape(-1)
        cf = ce.astype(np.float32).reshape(-1)
        if np.std(rf) < 1e-6 or np.std(cf) < 1e-6:
            corr = 0.0
        else:
            corr = float(np.corrcoef(rf, cf)[0, 1])
        diff = float(np.mean(cv2.absdiff(rg, cg)))
        return corr, diff
    except Exception:
        return np.nan, np.nan


def _check_calibration_stability_violation(metric_df, keyframes, keyframe_row):
    """v54：检查当前画面与标定时画面是否强烈不一致，疑似摄像头/垫子移动。"""
    info = {
        "标定稳定检查结果": "未启用" if not CALIBRATION_STABILITY_CHECK_ENABLE else "无法判断",
        "标定移动是否违规": "否",
        "标定稳定检查说明": "",
        "标定边缘相似度_v54": np.nan,
        "标定灰度差_v54": np.nan,
        "标定相似度阈值_v54": float(CALIBRATION_EDGE_CORR_MIN),
    }
    if not VIOLATION_GUARD_ENABLE or not CALIBRATION_STABILITY_CHECK_ENABLE:
        info["标定稳定检查说明"] = "标定稳定性检查未启用"
        return info
    try:
        if not os.path.exists(MAT_CONFIG_PATH):
            info["标定稳定检查结果"] = "未启用"
            info["标定稳定检查说明"] = "未找到 mat_config.json"
            return info
        with open(MAT_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        source_image_raw = str(cfg.get("source_image", "") or "").strip()
        source_candidates = []
        if source_image_raw:
            if Path(source_image_raw).is_absolute():
                source_candidates.append(Path(source_image_raw))
            else:
                source_candidates.append(Path(MAT_CONFIG_PATH).resolve().parent / source_image_raw)
                source_candidates.append(PROJECT_ROOT / source_image_raw)
                source_candidates.append(Path(source_image_raw))
        source_candidates.append(PROJECT_ROOT / "calibration" / "empty_mat.jpg")
        source_path = next((p for p in source_candidates if p.exists()), None)
        if source_path is None:
            info["标定稳定检查结果"] = "无法判断"
            info["标定稳定检查说明"] = "mat_config.json 中没有可用的 source_image，无法比较标定画面"
            return info
        source_image = str(source_path)
        video_path = str((keyframe_row or {}).get("原始视频路径", "") or "")
        if not video_path or not os.path.exists(video_path):
            info["标定稳定检查结果"] = "无法判断"
            info["标定稳定检查说明"] = "没有可用原始视频路径，无法比较当前画面"
            return info
        poly = get_mat_polygon_np()
        if poly is None:
            info["标定稳定检查结果"] = "未启用"
            info["标定稳定检查说明"] = "没有可用 mat_polygon，无法比较标定区域"
            return info
        ref = cv2.imread(source_image)
        if ref is None:
            info["标定稳定检查结果"] = "无法判断"
            info["标定稳定检查说明"] = "无法读取标定源图"
            return info
        fps = _v54_get_fps(keyframe_row)
        pre_idx = keyframes.get("预摆", 0) if keyframes else 0
        sample_idxs = [0, max(0, int(pre_idx) - int(round(fps * 0.15))), max(0, int(pre_idx) - 2)]
        sample_idxs = list(dict.fromkeys([int(x) for x in sample_idxs]))[:int(CALIBRATION_STABILITY_SAMPLE_FRAMES)]
        scores = []
        diffs = []
        for idx in sample_idxs:
            cur = _v54_read_frame_at(video_path, idx)
            if cur is None:
                continue
            corr, diff = _v54_edge_similarity_score(ref, cur, poly)
            if not np.isnan(corr):
                scores.append(float(corr))
            if not np.isnan(diff):
                diffs.append(float(diff))
        if not scores:
            info["标定稳定检查结果"] = "无法判断"
            info["标定稳定检查说明"] = "未能读取到可比较的视频帧"
            return info
        best_corr = float(max(scores))
        best_diff = float(min(diffs)) if diffs else np.nan
        info["标定边缘相似度_v54"] = best_corr
        info["标定灰度差_v54"] = best_diff
        moved = best_corr < float(CALIBRATION_EDGE_CORR_MIN) and (np.isnan(best_diff) or best_diff > float(CALIBRATION_EDGE_DIFF_MAX))
        if moved:
            info["标定稳定检查结果"] = "违规"
            info["标定移动是否违规"] = "是"
            info["标定稳定检查说明"] = (
                f"当前视频开头画面与标定源图差异过大，边缘相似度 {best_corr:.3f}，灰度差 {_format_px_for_user(best_diff)}；"
                f"疑似摄像头或垫子移动，原标定可能失效，成绩不显示。"
            )
        else:
            info["标定稳定检查结果"] = "正常"
            info["标定移动是否违规"] = "否"
            info["标定稳定检查说明"] = f"标定区域画面未发现强烈移动迹象，边缘相似度 {best_corr:.3f}。"
        return info
    except Exception as e:
        info["标定稳定检查结果"] = "无法判断"
        info["标定稳定检查说明"] = f"标定稳定性检查失败：{e}"
        return info

def apply_violation_guard_to_score(keyframe_row, metric_df, keyframes):
    """
    v57：统一执行规则违规检查。已去掉“起跳前站位错误/起跳区域”违规项，并关闭“起跳线外/起跳越线”强制无成绩项。
    如果触发违规，则保留原始测距字段备查，但把用户可见成绩改成“违规，不显示成绩”。
    """
    keyframe_row = keyframe_row or {}

    result = {
        "规则违规检查启用": "是" if VIOLATION_GUARD_ENABLE else "否",
        "测试是否违规": "否",
        "违规类型": "",
        "违规说明": "",
        "是否显示成绩": "是",
        "成绩无效原因": "",
    }

    if not VIOLATION_GUARD_ENABLE:
        result["违规说明"] = "VIOLATION_GUARD_ENABLE=False"
        keyframe_row.update(result)
        return keyframe_row

    takeoff_info = _check_takeoff_line_violation(keyframe_row)
    landing_info2 = _check_landing_out_of_mat(metric_df, keyframes, keyframe_row)

    # v54 新增违规检查。
    runup_info = _check_runup_stride_violation(metric_df, keyframes, keyframe_row)
    single_foot_info = _check_single_foot_takeoff_violation(metric_df, keyframes, keyframe_row)
    # v55：去掉“起跳前双脚不在起跳区域附近”违规检查，避免正常起跳误判。
    start_region_info = {
        "起跳区域检查结果": "已去掉",
        "起跳区域是否违规": "否",
        "起跳区域检查说明": "v55已去掉起跳区域/站位错误违规检查"
    }
    calibration_info = _check_calibration_stability_violation(metric_df, keyframes, keyframe_row)

    result.update(takeoff_info)
    result.update(landing_info2)
    result.update(runup_info)
    result.update(single_foot_info)
    result.update(start_region_info)
    result.update(calibration_info)

    violations = []
    if takeoff_info.get("起跳越线是否违规") == "是":
        violations.append("起跳越线")
    if landing_info2.get("落地出垫是否违规") == "是":
        violations.append("跳出垫子范围")
    if runup_info.get("助跑跨步是否违规") == "是":
        violations.append("起跳前助跑/跨步")
    if single_foot_info.get("单脚起跳是否违规") == "是":
        violations.append("单脚起跳")
    if calibration_info.get("标定移动是否违规") == "是":
        violations.append("摄像头或垫子移动")

    if violations:
        old_cm = keyframe_row.get("本次成绩_cm", np.nan)
        old_m = keyframe_row.get("本次成绩_m", np.nan)
        old_display = keyframe_row.get("本次成绩_显示", "")

        result["测试是否违规"] = "是"
        result["违规类型"] = "、".join(violations)
        result["是否显示成绩"] = "否"
        result["成绩无效原因"] = "；".join([
            x for x in [
                takeoff_info.get("起跳越线检查说明", "") if takeoff_info.get("起跳越线是否违规") == "是" else "",
                landing_info2.get("落地垫内检查说明", "") if landing_info2.get("落地出垫是否违规") == "是" else "",
                runup_info.get("助跑跨步检查说明", "") if runup_info.get("助跑跨步是否违规") == "是" else "",
                single_foot_info.get("单脚起跳检查说明", "") if single_foot_info.get("单脚起跳是否违规") == "是" else "",
                calibration_info.get("标定稳定检查说明", "") if calibration_info.get("标定移动是否违规") == "是" else "",
            ] if str(x).strip()
        ])
        result["违规说明"] = result["成绩无效原因"]
        result["违规前成绩_cm"] = old_cm
        result["违规前成绩_m"] = old_m
        result["违规前成绩_显示"] = old_display

        keyframe_row.update(result)
        keyframe_row["本次成绩_cm"] = np.nan
        keyframe_row["本次成绩_m"] = np.nan
        keyframe_row["本次成绩_显示"] = "违规，不显示成绩"
        keyframe_row["距离测量状态"] = "违规"
        old_note = str(keyframe_row.get("距离测量说明", "") or "")
        keyframe_row["距离测量说明"] = (old_note + "；" if old_note else "") + "v57规则违规检查触发：" + result["违规类型"]
    else:
        result["测试是否违规"] = "否"
        result["违规类型"] = "无"
        result["违规说明"] = "未触发跳出垫子范围、助跑/跨步、单脚起跳或标定移动违规；v57已关闭起跳线外/起跳越线强制违规项，且已去掉起跳区域/站位错误违规检查"
        keyframe_row.update(result)

    return keyframe_row


def _get_violation_text_for_user(vg):
    if vg is None or len(vg) == 0:
        return ""
    row = vg.iloc[0]
    is_bad = str(row.get("测试是否违规", "")).strip()
    if is_bad != "是":
        return ""
    vtype = str(row.get("违规类型", "")).strip()
    reason = str(row.get("成绩无效原因", row.get("违规说明", ""))).strip()
    if reason and reason.lower() != "nan":
        return f"违规提醒：{vtype}，本次不显示成绩。{reason}"
    return f"违规提醒：{vtype}，本次不显示成绩。"


def write_score_keydata_csv(csv_path, video_path, keyframe_row, keyframe_frames, metric_df, keyframes, landing_info):
    """
    v42：把原来的“关键帧数据.csv”和“检测汇总.csv”合并成一个用户更容易理解的：
        成绩与关键数据.csv

    格式采用“类型 / 阶段 / 项目 / 数值 / 单位 / 说明”，避免一个 CSV 里横向列太多。
    """
    rows = []

    def add(kind, item, value="", unit="", note="", stage=""):
        rows.append({
            "类型": kind,
            "阶段": stage,
            "项目": item,
            "数值": _clean_csv_value(value),
            "单位": unit,
            "说明": _clean_csv_value(note),
        })

    keyframe_row = keyframe_row or {}
    landing_info = landing_info or {}

    add("成绩", "本次成绩", keyframe_row.get("本次成绩_显示", ""), "", "最终给用户看的成绩")
    add("成绩", "本次成绩_m", keyframe_row.get("本次成绩_m", ""), "米", "")
    add("成绩", "本次成绩_cm", keyframe_row.get("本次成绩_cm", ""), "厘米", "")
    add("违规检查", "测试是否违规", keyframe_row.get("测试是否违规", ""), "", "是则本次不显示成绩")
    add("违规检查", "违规类型", keyframe_row.get("违规类型", ""), "", "例如：起跳越线、跳出垫子范围")
    add("违规检查", "违规说明", keyframe_row.get("违规说明", ""), "", "")
    add("违规检查", "是否显示成绩", keyframe_row.get("是否显示成绩", ""), "", "")
    add("违规检查", "成绩无效原因", keyframe_row.get("成绩无效原因", ""), "", "")
    add("违规检查", "违规前成绩", keyframe_row.get("违规前成绩_显示", ""), "", "违规前算法测得的成绩，仅供调试")

    add("视频", "原始视频", Path(video_path).name if video_path else "", "", "")
    add("视频", "视频FPS", keyframe_row.get("视频FPS", ""), "fps", "")
    add("视频", "原始视频路径", keyframe_row.get("原始视频路径", ""), "", "")
    add("视频", "关键帧图片目录", keyframe_row.get("关键帧图片目录", ""), "", "")

    for stage in STAGES:
        add("关键帧", f"{stage}帧", keyframe_frames.get(stage, ""), "帧", "", stage)

    add("起跳线检查", "检查结果", keyframe_row.get("起跳线检查结果", ""), "", "正常表示预摆和起跳都在 0cm 起跳线附近")
    add("起跳线检查", "检查说明", keyframe_row.get("起跳线检查说明", ""), "", "")
    add("起跳线检查", "是否建议重测", keyframe_row.get("起跳线检查是否建议重测", ""), "", "")
    add("起跳线检查", "预摆脚距0cm", keyframe_row.get("预摆脚距0cm_cm", ""), "厘米", "正负号表示在 0cm 线前后，绝对值越小越接近起跳线")
    add("起跳线检查", "起跳脚距0cm", keyframe_row.get("起跳脚距0cm_cm", ""), "厘米", "正负号表示在 0cm 线前后，绝对值越小越接近起跳线")
    add("起跳线检查", "预摆距0cm绝对值", keyframe_row.get("预摆脚距0cm_绝对值_cm", ""), "厘米", "")
    add("起跳线检查", "起跳距0cm绝对值", keyframe_row.get("起跳脚距0cm_绝对值_cm", ""), "厘米", "")
    add("起跳越线检查", "检查结果", keyframe_row.get("起跳越线检查结果", ""), "", "")
    add("起跳越线检查", "是否违规", keyframe_row.get("起跳越线是否违规", ""), "", "")
    add("起跳越线检查", "检查说明", keyframe_row.get("起跳越线检查说明", ""), "", "")
    add("落地垫内检查", "检查结果", keyframe_row.get("落地垫内检查结果", ""), "", "")
    add("落地垫内检查", "是否违规", keyframe_row.get("落地出垫是否违规", ""), "", "")
    add("落地垫内检查", "检查说明", keyframe_row.get("落地垫内检查说明", ""), "", "")
    add("落地垫内检查", "落地点到垫子边界", keyframe_row.get("落地点到垫子边界px_v53", ""), "px", "正数在垫子内，负数在垫子外")
    add("落地垫内检查", "最大脚部垫外比例", keyframe_row.get("落地最大脚部垫外比例", ""), "", "超过阈值且所有可用脚部样本都大半在垫外，才判定出界")
    add("落地垫内检查", "脚部垫外比例阈值", keyframe_row.get("落地垫外脚部比例阈值", ""), "", "")

    add("助跑跨步检查", "检查结果", keyframe_row.get("助跑跨步检查结果", ""), "", "")
    add("助跑跨步检查", "是否违规", keyframe_row.get("助跑跨步是否违规", ""), "", "")
    add("助跑跨步检查", "检查说明", keyframe_row.get("助跑跨步检查说明", ""), "", "")
    add("助跑跨步检查", "脚部前移", keyframe_row.get("助跑跨步脚部前移_cm", ""), "厘米", "起跳前短窗口内脚部中心前移量")
    add("助跑跨步检查", "身体前移", keyframe_row.get("助跑跨步身体前移_cm", ""), "厘米", "起跳前短窗口内身体中心前移量")

    add("单脚起跳检查", "检查结果", keyframe_row.get("单脚起跳检查结果", ""), "", "")
    add("单脚起跳检查", "是否违规", keyframe_row.get("单脚起跳是否违规", ""), "", "")
    add("单脚起跳检查", "检查说明", keyframe_row.get("单脚起跳检查说明", ""), "", "")
    add("单脚起跳检查", "左右脚离地差", keyframe_row.get("左右脚离地差帧_v54", ""), "帧", "差值过大则疑似单脚起跳")

    add("起跳区域检查", "检查结果", keyframe_row.get("起跳区域检查结果", ""), "", "")
    add("起跳区域检查", "是否违规", keyframe_row.get("起跳区域是否违规", ""), "", "")
    add("起跳区域检查", "检查说明", keyframe_row.get("起跳区域检查说明", ""), "", "")
    add("起跳区域检查", "双脚最大偏离", keyframe_row.get("起跳区域双脚最大偏离_cm", ""), "厘米", "起跳前双脚相对 0cm 起跳区域的最大偏离")

    add("标定稳定检查", "检查结果", keyframe_row.get("标定稳定检查结果", ""), "", "")
    add("标定稳定检查", "是否违规", keyframe_row.get("标定移动是否违规", ""), "", "")
    add("标定稳定检查", "检查说明", keyframe_row.get("标定稳定检查说明", ""), "", "")
    add("标定稳定检查", "边缘相似度", keyframe_row.get("标定边缘相似度_v54", ""), "", "越低越可能标定失效")

    add("关键帧", "落地触地帧", keyframe_row.get("落地触地帧", ""), "帧", "第一次接触地面附近")
    add("关键帧", "落地缓冲帧", keyframe_row.get("落地缓冲帧", ""), "帧", "用于用户版落地展示")
    add("关键帧", "动作分析结束帧", keyframe_row.get("动作分析结束帧", ""), "帧", "")

    # 每个关键帧的几个核心动作指标
    core_metrics = [
        ("可见侧膝角度", "度"),
        ("可见侧髋角度", "度"),
        ("身体前倾", "度"),
        ("双脚最低离地", "像素"),
    ]
    for stage in STAGES:
        try:
            idx = clamp_idx(keyframes[stage], len(metric_df))
            metric_row = metric_df.loc[idx]
            for col, unit in core_metrics:
                if col in metric_row.index:
                    add("关键帧指标", col, metric_row.get(col), unit, "", stage)
        except Exception:
            pass

    add("测距", "距离测量状态", keyframe_row.get("距离测量状态", ""), "", "")
    add("测距", "距离测量方法", keyframe_row.get("距离测量方法", ""), "", "")
    add("测距", "距离测量帧", keyframe_row.get("距离测量帧", ""), "帧", "")
    add("测距", "距离测量使用脚", keyframe_row.get("距离测量使用脚", ""), "", "")
    add("测距", "距离测量轴投影影子值_cm", keyframe_row.get("距离测量轴投影影子值_cm", ""), "cm", "")
    add("测距", "距离测量透视影子值_cm", keyframe_row.get("距离测量透视影子值_cm", ""), "cm", "")
    add("测距", "距离测量轴减透视差值_cm", keyframe_row.get("距离测量轴减透视差值_cm", ""), "cm", "")
    add("测距", "距离测量说明", keyframe_row.get("距离测量说明", ""), "", "")

    add("检测", "落地可靠性", keyframe_row.get("落地可靠性", landing_info.get("落地可靠性", "")), "", "")
    add("检测", "落地判定方法", keyframe_row.get("落地判定方法", landing_info.get("落地判定方法", "")), "", "")
    add("检测", "是否检测到完整腾空段", keyframe_row.get("是否检测到完整腾空段", landing_info.get("是否检测到完整腾空段", "")), "", "")
    add("检测", "未检测帧数", keyframe_row.get("未检测帧数", ""), "帧", "")
    add("检测", "落地人物是否出画", keyframe_row.get("落地人物是否出画", ""), "", "")

    try:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.2f")
        return csv_path
    except Exception as e:
        print(f"   ⚠️ 成绩与关键数据CSV保存失败: {e}")
        return ""


def process_one_video(video_path):
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"\n▶️ 处理普通视频: {base_name}")

    # v56：同一原始视频防重复处理锁。
    # 如果旧进程没有关干净，或者同一个视频被两个监听流程同时扫到，第二个进程会直接跳过，
    # 避免 output 下同时出现 xxx_立定跳远 和 xxx_立定跳远_02。
    lock_acquired, video_lock_path = acquire_video_process_lock(video_path)
    if not lock_acquired:
        print(f"   ⏭️ v56防重复处理锁：该视频已经被另一个进程处理，跳过本次重复输出: {video_lock_path}")
        return None, None

    # v38：每次测试一个独立结果文件夹。
    test_result_dir = make_test_result_dir(base_name)
    test_keyframe_dir = os.path.join(test_result_dir, "关键帧图片")
    test_keyframe_csv_path = os.path.join(test_result_dir, "成绩与关键数据.csv")
    test_original_video_path = copy_original_video_to_result(video_path, test_result_dir)
    calibration_snapshot_dir = copy_calibration_snapshot_to_result(test_result_dir)
    print(f"   本次结果文件夹: {test_result_dir}")
    print(f"   本次自动标定快照: {calibration_snapshot_dir}")

    records, fps, total_frames, missing = collect_video_keypoints(video_path)

    if len(records) == 0:
        print(f"❌ {base_name} 没有有效关键点")
        return None, None

    if missing > 0:
        print(f"⚠️ {base_name} 未检测帧数: {missing}")

    # 第一次粗算：用于自动寻找本次跳跃动作窗口。
    raw_df_full = build_raw_df(records)
    ground_y_full, zero_threshold_full = estimate_ground(raw_df_full)
    metric_df_full = build_metric_df(records, raw_df_full, ground_y_full, zero_threshold_full)

    action_start_idx, action_end_idx0, action_window_info = detect_primary_action_window(metric_df_full, fps)

    # 用自动动作窗口截取 records，再在窗口内重新估计地面和关键帧。
    # 这样跳完后自然走出画面的帧不会污染正式分析。
    if action_end_idx0 > action_start_idx:
        start_frame = int(metric_df_full.loc[action_start_idx, "frame"])
        end_frame = int(metric_df_full.loc[action_end_idx0, "frame"])
        records_for_analysis = [
            r for r in records
            if start_frame <= int(r.get("frame", -1)) <= end_frame
        ]
        if len(records_for_analysis) < 8:
            records_for_analysis = records
            action_window_info["动作窗口方法"] = "窗口帧过少_退回全视频"
            action_window_info["动作窗口说明"] = "自动窗口内有效帧过少，退回全视频分析"
    else:
        records_for_analysis = records

    raw_df, ground_y, zero_threshold, metric_df, keyframes, landing_info = run_keyframe_detection_on_records(
        records_for_analysis, fps
    )
    landing_info.update(action_window_info)

    # 如果自动动作窗口仍然被视频开头误运动带偏，自动扩大/回退后重试一次。
    wrong_keyframes, wrong_reason = keyframes_are_obviously_wrong(metric_df, keyframes, fps)
    if wrong_keyframes:
        print(f"   ⚠️ 初次关键帧明显异常，准备重试：{wrong_reason}")

        # 重试策略：
        # 1. 如果 v43 判断“落地后仍有明显前进和腾空”，说明落地选早了，
        #    直接从当前错误落地帧之后重试，优先锁定真正的跳远；
        # 2. 否则从全视频中去掉最开始 0.5 秒，再重新估计；
        # 3. 如果帧数太少，再退回全视频。
        min_frame_allowed = None
        try:
            if "落地后仍有明显前进和腾空" in str(wrong_reason):
                # v46：这通常是落地后二次小跳/调整步，不应该从后面重试，
                # 否则会把第二次小跳当成正式起跳。这里改为只忽略开头误运动。
                all_first_frame = int(records[0].get("frame", 1))
                min_frame_allowed = all_first_frame + int(round(float(fps) * ACTION_IGNORE_INITIAL_MOTION_SECONDS))
            else:
                all_first_frame = int(records[0].get("frame", 1))
                min_frame_allowed = all_first_frame + int(round(float(fps) * ACTION_IGNORE_INITIAL_MOTION_SECONDS))
        except Exception:
            min_frame_allowed = None

        if min_frame_allowed is not None:
            retry_records = [
                r for r in records
                if int(r.get("frame", -1)) >= min_frame_allowed
            ]
        else:
            retry_records = records

        if len(retry_records) < 10:
            retry_records = records

        retry_raw_df, retry_ground_y, retry_zero_threshold, retry_metric_df, retry_keyframes, retry_landing_info = run_keyframe_detection_on_records(
            retry_records, fps
        )

        retry_wrong, retry_reason = keyframes_are_obviously_wrong(retry_metric_df, retry_keyframes, fps)
        if not retry_wrong:
            records_for_analysis = retry_records
            raw_df = retry_raw_df
            ground_y = retry_ground_y
            zero_threshold = retry_zero_threshold
            metric_df = retry_metric_df
            keyframes = retry_keyframes
            landing_info = retry_landing_info
            landing_info["动作窗口方法"] = "异常重试_忽略开头误运动"
            landing_info["动作窗口说明"] = "初次关键帧集中在开头，已自动忽略视频开头误运动并重新检测"
        else:
            # v44：如果重试后的落地帧明显比初次更靠后，不再保留初次结果。
            # 这类视频里，初次结果经常把“真正起跳前的下蹲/摆臂”当成落地，
            # 导致测距窗口停在起跳线附近，最终显示 0.00 米。
            # 即使重试后仍有“落地后继续前进”的提示，也通常比初次落地更接近真实跳远。
            try:
                old_land_i = clamp_idx(keyframes.get("落地", 0), len(metric_df))
                new_land_i = clamp_idx(retry_keyframes.get("落地", 0), len(retry_metric_df))
                old_land_frame = int(metric_df.loc[old_land_i, "frame"])
                new_land_frame = int(retry_metric_df.loc[new_land_i, "frame"])
                min_late_gap = max(8, int(round(float(fps) * 0.35)))

                if new_land_frame >= old_land_frame + min_late_gap:
                    print(
                        f"   ⚠️ 重试后仍有提示：{retry_reason}，"
                        f"但重试落地帧 {new_land_frame} 明显晚于初次落地帧 {old_land_frame}，"
                        "v44采用重试结果，避免成绩被压成0米"
                    )
                    records_for_analysis = retry_records
                    raw_df = retry_raw_df
                    ground_y = retry_ground_y
                    zero_threshold = retry_zero_threshold
                    metric_df = retry_metric_df
                    keyframes = retry_keyframes
                    landing_info = retry_landing_info
                    landing_info["动作窗口方法"] = "异常重试_采用较晚落地帧"
                    landing_info["动作窗口说明"] = (
                        "初次落地帧过早，重试后虽然仍有后续移动提示，但落地帧明显更靠后，"
                        "已采用重试结果以避免0米成绩"
                    )
                else:
                    print(f"   ⚠️ 重试后仍异常：{retry_reason}，保留初次结果供检查")
            except Exception as e:
                print(f"   ⚠️ 重试后仍异常：{retry_reason}，且采用重试结果失败：{e}，保留初次结果供检查")

    print(f"   动作窗口: {landing_info.get('动作窗口起始帧', action_window_info.get('动作窗口起始帧', '未知'))} → {landing_info.get('动作窗口结束帧', action_window_info.get('动作窗口结束帧', '未知'))}，方法: {landing_info.get('动作窗口方法', action_window_info.get('动作窗口方法', '未知'))}")
    print(f"   地面估计 y: {ground_y:.2f}")
    print(f"   离地归零阈值: {zero_threshold:.2f}")

    # 先按关键帧分配阶段，再把第一次落地后一小段时间之后的帧标记为“动作结束后”。
    # 这样测试者跳完自然走出画面，不会继续污染“落地”阶段均值和建议。
    metric_df = assign_stage_by_keyframes(metric_df, keyframes)

    action_end_idx = get_action_end_index_after_touchdown(metric_df, landing_info, keyframes, fps)
    metric_df = mark_after_action_end(metric_df, action_end_idx)

    keyframe_frames = {
        stage: int(metric_df.loc[keyframes[stage], "frame"])
        for stage in STAGES
    }

    touchdown_idx = landing_info.get("落地触地索引", keyframes.get("落地", len(metric_df) - 1))
    landing_buffer_idx = landing_info.get("落地缓冲索引", keyframes.get("落地", len(metric_df) - 1))
    touchdown_frame = get_frame_from_index(metric_df, touchdown_idx)
    landing_buffer_frame = get_frame_from_index(metric_df, landing_buffer_idx)
    action_end_frame = get_frame_from_index(metric_df, action_end_idx)

    # 主运动员跟踪可靠性统计
    if "target_edge" in metric_df.columns:
        target_edge_count = int(pd.Series(metric_df["target_edge"]).fillna(False).astype(bool).sum())
        landing_target_edge = bool(metric_df.loc[clamp_idx(landing_buffer_idx, len(metric_df)), "target_edge"])
    else:
        target_edge_count = 0
        landing_target_edge = False

    if "target_area_ratio" in metric_df.columns:
        target_area_median = float(pd.to_numeric(metric_df["target_area_ratio"], errors="coerce").median())
    else:
        target_area_median = np.nan

    if landing_target_edge:
        old_rel = landing_info.get("落地可靠性", "未知")
        landing_info["落地可靠性"] = "低_人物出画" if old_rel in ["高", "中", "未知"] else old_rel
        landing_info["落地说明"] = str(landing_info.get("落地说明", "")) + "；落地关键帧人物靠近画面边界，角度可能不可靠"


    print("   五个关键帧:")
    for stage in STAGES:
        print(f"   {stage}: 第 {keyframe_frames[stage]} 帧")

    print(f"   落地触地帧: 第 {touchdown_frame} 帧")
    print(f"   落地缓冲帧: 第 {landing_buffer_frame} 帧")
    print(f"   动作分析结束帧: 第 {action_end_frame} 帧")
    print(f"   落地可靠性: {landing_info.get('落地可靠性', '未知')}")
    print(f"   落地方法: {landing_info.get('落地判定方法', '未知')}")
    print(f"   落地模式: {landing_info.get('落地模式', '未知')}")
    print(f"   垫子区域约束: {landing_info.get('垫子区域约束', '未启用')}")

    # v38：关键帧图片和成绩与关键数据 CSV 保存到本次独立结果文件夹。
    save_dir = test_keyframe_dir
    keypoints_by_frame = {
        int(r["frame"]): r["keypoints"]
        for r in records
    }
    annotation_csv_path = None  # v42：不再单独生成关键帧数据.csv，最后统一写入 成绩与关键数据.csv
    save_keyframe_images(
        video_path,
        keyframe_frames,
        save_dir,
        keypoints_by_frame=keypoints_by_frame,
        metric_df=metric_df,
        keyframes=keyframes,
        landing_info=landing_info,
        annotation_save_path=annotation_csv_path,
    )

    if not USER_ONLY_OUTPUT:
        print(f"   关键帧标注CSV: {annotation_csv_path}")
        frame_csv_path = save_per_frame_angle_csv(
            metric_df=metric_df,
            video_name=os.path.basename(video_path),
            keyframes=keyframes,
            landing_info=landing_info,
            save_dir=FRAME_ANGLE_CSV_DIR,
        )
        print(f"   逐帧角度CSV: {frame_csv_path}")

    formal_metric_df = metric_df[metric_df["阶段"].isin(STAGES)].copy()

    stage_mean = (
        formal_metric_df
        .groupby("阶段")[OUTPUT_METRICS]
        .mean()
        .reindex(STAGES)
        .reset_index()
    )

    stage_mean.insert(0, "视频名", os.path.basename(video_path))

    keyframe_row = {
        "视频名": os.path.basename(video_path),
        "结果目录": test_result_dir,
        "原始视频路径": test_original_video_path,
        "关键帧图片目录": test_keyframe_dir,
        "成绩与关键数据CSV": test_keyframe_csv_path,
        "视频FPS": fps,
        "预摆帧": keyframe_frames["预摆"],
        "起跳帧": keyframe_frames["起跳"],
        "腾空帧": keyframe_frames["腾空"],
        "下蹲帧": keyframe_frames["下蹲"],
        "落地帧": keyframe_frames["落地"],
        "落地触地帧": touchdown_frame,
        "落地缓冲帧": landing_buffer_frame,
        "动作分析结束帧": action_end_frame,
        "动作分析结束索引": int(action_end_idx),
        "落地后截断秒数": ACTION_END_AFTER_TOUCHDOWN_SECONDS,
        "地面y": ground_y,
        "离地归零阈值": zero_threshold,
        "未检测帧数": missing,
        "主运动员边界帧数": target_edge_count,
        "落地人物是否出画": "是" if landing_target_edge else "否",
        "主运动员面积占比中位数": target_area_median,
    }

    # 写入距离测量字段。
    # v27：距离测量使用专用扩展 metric_df，避免动作窗口截断后只剩 1~2 帧落地候选。
    if measure_jump_distance is not None:
        try:
            distance_metric_df, distance_extend_info = build_distance_metric_df_for_measurement(
                records_all=records,
                records_for_analysis=records_for_analysis,
                metric_df=metric_df,
                ground_y=ground_y,
                zero_threshold=zero_threshold,
                landing_info=landing_info,
                fps=fps,
            )
            keyframe_row.update(distance_extend_info)

            print(
                f"   距离测量扩展: {distance_extend_info.get('距离扩展状态', '未知')}，"
                f"追加帧数: {distance_extend_info.get('距离扩展追加帧数', 0)}"
            )

            # v33：通过稳定保护包装器调用 distance_meter。
            # 它会把测距限制在第一次触地附近，并用多候选窗口减少少数偏小/偏大的异常。
            distance_info = measure_jump_distance_stable_guard(
                distance_metric_df,
                landing_info,
                fps=fps,
                video_path=video_path,
            )
            keyframe_row.update(distance_info)
            print(f"   距离测量: {distance_info.get('本次成绩_显示', '暂未测量')}（{distance_info.get('距离测量状态', '未知')}）")
            print(f"   距离测量说明: {distance_info.get('距离测量说明', '')}")
            if "距离测量候选点数" in distance_info:
                print(f"   距离测量候选点: {distance_info.get('距离测量候选点数', 0)}，垫内候选点: {distance_info.get('距离测量垫内候选点数', 0)}")

            # v49：用户版 05_落地 图片必须同步到“最终测距帧”。
            #
            # v48 的 bug：
            #   最终测距帧可能是 frame=130，但 metric_df 的动作窗口只到 frame=123。
            #   旧同步代码用 metric_df 找最近帧，会把 130 又夹回 123，
            #   所以成绩已经是 1.37m，但 05_落地 图片仍然显示 frame_123。
            #
            # v49 修正：
            #   视觉展示用 measured_frame 原始帧号，不再用 metric_df 夹回动作窗口末尾。
            #   这样 05_落地_frame_130.jpg 会真正生成出来。
            try:
                measured_frame_raw = distance_info.get("距离测量帧", None)
                measured_frame = None
                try:
                    if measured_frame_raw is not None:
                        measured_frame_float = float(measured_frame_raw)
                        if np.isfinite(measured_frame_float):
                            measured_frame = int(measured_frame_float)
                except Exception:
                    measured_frame = None

                current_landing_frame = int(keyframe_frames.get("落地", 10**9))
                frame_delta = int(measured_frame - current_landing_frame) if measured_frame is not None else 0

                should_sync = False
                sync_reason = ""

                recovery_flag = str(distance_info.get("v36晚落地恢复", "") or "")
                plateau_flag = str(distance_info.get("v48平台优先", "") or "")
                select_mode = str(distance_info.get("距离测量图像接触点选择模式", distance_info.get("selection_mode", "")) or "")

                if measured_frame is not None and "已启用" in recovery_flag and measured_frame < current_landing_frame - 1:
                    should_sync = True
                    sync_reason = "根据晚落地恢复结果同步到更早的真实接触帧"

                if (
                    LANDING_DISPLAY_SYNC_TO_DISTANCE_FRAME_ENABLE
                    and measured_frame is not None
                    and frame_delta >= LANDING_DISPLAY_SYNC_MIN_LATE_FRAMES
                    and frame_delta <= LANDING_DISPLAY_SYNC_MAX_LATE_FRAMES
                ):
                    should_sync = True
                    sync_reason = "根据测距帧同步到脚部压实/前伸后的落地帧"

                # v49：只要平台优先已启用，也强制同步到最终测距帧。
                # 因为平台优先本身就是在说“更晚的压实平台才是成绩依据”。
                if measured_frame is not None and ("已启用" in plateau_flag or "short_forward_plateau" in select_mode):
                    if abs(frame_delta) <= LANDING_DISPLAY_SYNC_MAX_LATE_FRAMES:
                        should_sync = True
                        sync_reason = "根据v48脚底压实平台优先结果同步到最终测距帧"

                if should_sync:
                    recovered_frame_real = int(measured_frame)

                    # keyframes 的索引用于角度注释，原 metric_df 可能没有 frame=130。
                    # 这里尽量在 distance_metric_df 中找真实索引；找不到就保留原索引，不影响图片保存。
                    recovered_idx = keyframes.get("落地", None)
                    try:
                        if "frame" in distance_metric_df.columns:
                            frame_series_ext = pd.to_numeric(distance_metric_df["frame"], errors="coerce")
                            diffs_ext = (frame_series_ext - recovered_frame_real).abs()
                            recovered_idx_ext = int(diffs_ext.idxmin())
                            # 如果扩展表中确实能找到该帧，就记录；但 save_keyframe_images 只需要 keyframe_frames。
                            recovered_idx = clamp_idx(recovered_idx_ext, len(distance_metric_df))
                    except Exception:
                        try:
                            frame_series = pd.to_numeric(metric_df["frame"], errors="coerce")
                            diffs = (frame_series - recovered_frame_real).abs()
                            recovered_idx = clamp_idx(int(diffs.idxmin()), len(metric_df))
                        except Exception:
                            recovered_idx = keyframes.get("落地", 0)

                    # 关键：图片保存使用 keyframe_frames，因此这里必须写入 measured_frame，
                    # 不能再从 metric_df 取 recovered_frame_real。
                    keyframes["落地"] = int(recovered_idx) if recovered_idx is not None else keyframes.get("落地", 0)
                    keyframe_frames["落地"] = recovered_frame_real

                    landing_info["落地展示索引"] = int(keyframes["落地"])
                    landing_info["落地展示帧"] = int(recovered_frame_real)
                    landing_info["落地展示说明"] = (
                        str(landing_info.get("落地展示说明", "")) +
                        f"；v49已{sync_reason}，用户版落地图片同步到第{recovered_frame_real}帧"
                    ).strip("；")

                    keyframe_row["落地帧"] = recovered_frame_real
                    keyframe_row["v49落地展示帧同步"] = "已同步"
                    keyframe_row["v49落地展示帧同步说明"] = landing_info["落地展示说明"]

                    print(
                        f"   v49落地展示帧同步: 第 {current_landing_frame} 帧 → 第 {recovered_frame_real} 帧，原因：{sync_reason}"
                    )

                    # 重新保存关键帧图片。save_keyframe_images 内部会清理旧图片。
                    save_keyframe_images(
                        video_path,
                        keyframe_frames,
                        save_dir,
                        keypoints_by_frame=keypoints_by_frame,
                        metric_df=metric_df,
                        keyframes=keyframes,
                        landing_info=landing_info,
                        annotation_save_path=annotation_csv_path,
                    )
                else:
                    keyframe_row["v49落地展示帧同步"] = "未触发"
            except Exception as sync_e:
                keyframe_row["v49落地展示帧同步"] = "失败"
                keyframe_row["v49落地展示帧同步说明"] = str(sync_e)
                print(f"   ⚠️ v49落地展示帧同步失败: {sync_e}")
        except Exception as e:
            keyframe_row.update({
                "距离测量状态": "失败",
                "距离测量说明": str(e),
                "本次成绩_cm": np.nan,
                "本次成绩_m": np.nan,
                "本次成绩_显示": "暂未测量",
            })
            print(f"   ⚠️ 距离测量失败: {e}")
    else:
        keyframe_row.update({
            "距离测量状态": "未启用",
            "距离测量说明": "未找到 distance_meter.py",
            "本次成绩_cm": np.nan,
            "本次成绩_m": np.nan,
            "本次成绩_显示": "暂未测量",
        })
        print("   距离测量: 未启用，未找到 distance_meter.py")

    # v45：起跳线零点校验。检查预摆和起跳是否在 0cm 附近。
    try:
        zero_line_info = build_zero_line_start_check(metric_df, keyframes, MAT_CONFIG_PATH)
        keyframe_row.update(zero_line_info)
        print(
            f"   起跳线检查: {zero_line_info.get('起跳线检查结果', '未知')}，"
            f"{zero_line_info.get('起跳线检查说明', '')}"
        )
    except Exception as e:
        keyframe_row.update({
            "起跳线检查启用": "是",
            "起跳线检查结果": "无法判断",
            "起跳线检查说明": str(e),
            "起跳线检查是否建议重测": "否",
        })
        print(f"   ⚠️ 起跳线检查失败: {e}")

    # v53：规则违规检查。
    # 起跳越线或跳出垫子范围时，不删除调试数据，但用户可见成绩改为“违规，不显示成绩”。
    try:
        keyframe_row = apply_violation_guard_to_score(keyframe_row, metric_df, keyframes)
        print(
            f"   规则违规检查: {keyframe_row.get('测试是否违规', '未知')}，"
            f"{keyframe_row.get('违规类型', '')} {keyframe_row.get('违规说明', '')}"
        )
    except Exception as e:
        keyframe_row.update({
            "规则违规检查启用": "是",
            "测试是否违规": "无法判断",
            "违规类型": "",
            "违规说明": f"v54规则违规检查失败：{e}",
            "是否显示成绩": "是",
            "成绩无效原因": "",
        })
        print(f"   ⚠️ 规则违规检查失败: {e}")

    # 写入常见错误诊断字段，供用户报告生成动作建议。
    common_error_info = build_common_error_diagnostics(metric_df, keyframes, landing_info, fps)
    keyframe_row.update(common_error_info)

    # 把落地检测详情也写进关键帧 CSV，方便你检查问题
    for k, v in landing_info.items():
        if k.endswith("索引"):
            continue
        keyframe_row[k] = v

    # v42：每次测试只保留一个 CSV：成绩与关键数据.csv。
    # 不再生成“关键帧数据.csv”和“检测汇总.csv”两个文件。
    try:
        score_keydata_path = write_score_keydata_csv(
            test_keyframe_csv_path,
            video_path,
            keyframe_row,
            keyframe_frames,
            metric_df,
            keyframes,
            landing_info,
        )
        keyframe_row["成绩与关键数据CSV"] = score_keydata_path
        print(f"   成绩与关键数据CSV: {score_keydata_path}")
    except Exception as e:
        keyframe_row["成绩与关键数据CSV"] = ""
        print(f"   ⚠️ 成绩与关键数据CSV保存失败: {e}")

    # v56：保留锁文件并标记完成，防止第二个旧进程稍后又生成 _02 结果。
    try:
        mark_video_process_lock_done(video_lock_path)
    except Exception:
        pass

    return stage_mean, keyframe_row


# =========================
# 主程序
# =========================

def run_normal_processing():
    print("=" * 60)
    print("立定跳远动作阶段提取 - 普通视频")
    print("逻辑：主运动员跟踪 + 触地帧 + 触地后短窗口内膝角最小的落地缓冲帧")
    print(f"输入目录: {INPUT_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # v40：用户版新结构已改为 output/时间_立定跳远/。
    # 不再创建旧目录：
    #   output/普通动作关键帧图片
    #   output/用户版报告
    if not USER_ONLY_OUTPUT:
        os.makedirs(KEYFRAME_IMAGE_DIR, exist_ok=True)
        os.makedirs(USER_REPORT_DIR, exist_ok=True)
        os.makedirs(FRAME_ANGLE_CSV_DIR, exist_ok=True)
        os.makedirs(KEYFRAME_ANNOTATION_DIR, exist_ok=True)

    # 避免上一次运行留下的旧总表让你误以为这次又生成了。
    for old_path in [OUTPUT_CSV, OUTPUT_KEYFRAME_CSV]:
        if os.path.exists(old_path):
            try:
                os.remove(old_path)
                print(f"   已删除旧文件: {old_path}")
            except Exception as e:
                print(f"   ⚠️ 旧文件删除失败，可手动删除: {old_path}，原因: {e}")

    video_files = []

    for ext in ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.flv"]:
        video_files.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
        video_files.extend(glob.glob(os.path.join(INPUT_DIR, ext.upper())))

    video_files = sorted(list(set(video_files)))

    if len(video_files) == 0:
        print(f"❌ 没有找到普通视频，请检查 INPUT_DIR 是否正确: {INPUT_DIR}")
        input("按回车键退出...")
        return None, None

    print(f"📁 找到 {len(video_files)} 个普通视频")

    all_stage_means = []
    all_keyframes = []

    for video_path in video_files:
        stage_mean, keyframe_row = process_one_video(video_path)

        if stage_mean is not None:
            all_stage_means.append(stage_mean)

        if keyframe_row is not None:
            all_keyframes.append(keyframe_row)

    if len(all_stage_means) == 0:
        print("❌ 没有生成有效数据")
        input("按回车键退出...")
        return None, None

    all_stage_df = pd.concat(all_stage_means, ignore_index=True)

    if IS_STANDARD:
        if AGG_METHOD == "median":
            result_df = (
                all_stage_df
                .groupby("阶段")[OUTPUT_METRICS]
                .median()
                .reindex(STAGES)
                .reset_index()
            )
        else:
            result_df = (
                all_stage_df
                .groupby("阶段")[OUTPUT_METRICS]
                .mean()
                .reindex(STAGES)
                .reset_index()
            )
    else:
        result_df = all_stage_df

    # 用户当前需求：不再单独生成“普通动作阶段均值.csv”和“普通动作关键帧索引.csv”。
    # 这两个 DataFrame 只保留在内存中，直接传给后面的自动对比流程。
    keyframe_df = pd.DataFrame(all_keyframes)

    print(f"\n✅ 普通动作处理完成")
    print("✅ 已跳过生成：普通动作阶段均值.csv")
    print("✅ 已跳过生成：普通动作关键帧索引.csv")
    print(f"✅ 用户版结果保存到: {OUTPUT_DIR} 下的每次测试独立文件夹")
    if USER_ONLY_OUTPUT:
        print("✅ 用户版模式：每次测试保留原始视频、报告、关键帧图片和成绩与关键数据CSV。")
    else:
        print(f"✅ 关键帧标注CSV保存到: {KEYFRAME_ANNOTATION_DIR}")
        print(f"✅ 逐帧角度CSV保存到: {FRAME_ANGLE_CSV_DIR}")
    print("\n说明：")
    print("1. 05_落地 图片代表第一次落地附近的落地缓冲帧。")
    print("2. 用户版关键帧图片不显示 YOLO 骨架和角度文字。")
    print("3. 普通动作阶段数据和关键帧索引会在内存中进入自动对比，不额外保留 CSV。")

    return result_df, keyframe_df




# =========================
# 对比功能代码：标准动作 vs 普通动作 + 人工标注 vs 模型逐帧角度
# =========================
# -*- coding: utf-8 -*-
"""
动作角度对比脚本：标准动作 vs 普通动作 + 人工标注 vs 模型逐帧角度

用途：
1. 标准动作阶段均值.csv  vs  普通动作阶段均值.csv
   输出每个普通视频、每个阶段、每个核心指标与标准模板的差异。

2. 人工标注CSV  vs  模型逐帧角度CSV
   输出模型角度相对人工标注的误差统计、异常帧 TOP 表。

运行顺序建议：
1）先运行 标准动作生成CSV.py，得到 标准动作阶段均值.csv
2）再运行 普通动作生成CSV.py，得到 普通动作阶段均值.csv 和 普通动作逐帧角度CSV
3）把人工标注 CSV 路径填到 LABEL_CSV_PATH
4）运行本脚本

注意：
- 本脚本不改动你的原始 CSV，只生成新的对比结果。
- 本脚本不依赖 YOLO，不需要重新跑视频。
"""

import os
import glob
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
# 1. 路径配置区：已改为相对路径，无需按电脑盘符修改
# ============================================================

STANDARD_STAGE_CSV = str(PROJECT_ROOT / "standard_csv" / "标准动作阶段均值.csv")
NORMAL_STAGE_CSV = OUTPUT_CSV
NORMAL_KEYFRAME_CSV = OUTPUT_KEYFRAME_CSV
AUTO_FRAME_CSV_DIR = FRAME_ANGLE_CSV_DIR
LABEL_CSV_PATH = str(PROJECT_ROOT / "config" / "人工标注.csv")  # 没有人工标注就留着，程序会自动跳过
COMPARE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "对比输出")


# ============================================================
# 2. 对比指标配置区
# ============================================================

CORE_METRICS = [
    "可见侧膝角度",
    "可见侧髋角度",
    "身体前倾",
    "双脚最低离地",
]

OPTIONAL_METRICS = [
    "右膝角度", "左膝角度",
    "右髋角度", "左髋角度",
    "右脚离地", "左脚离地",
    "右踝角度", "左踝角度",
    "右肩角度", "左肩角度",
    "右肘角度", "左肘角度",
]

STAGES = ["预摆", "下蹲", "起跳", "腾空", "落地"]

METRIC_WEIGHTS = {
    "可见侧膝角度": 1.0,
    "可见侧髋角度": 1.0,
    "身体前倾": 0.8,
    "双脚最低离地": 0.4,
}

ANGLE_METRICS = [
    "右膝角度", "左膝角度", "可见侧膝角度",
    "右髋角度", "左髋角度", "可见侧髋角度",
    "右踝角度", "左踝角度",
    "右肩角度", "左肩角度", "右肘角度", "左肘角度",
    "肩中心躯干前倾", "可见侧躯干前倾", "身体前倾",
]


# ============================================================
# 3. 人工标注 CSV 列名映射
# ============================================================

MANUAL_ANGLE_ALIASES = {
    "可见侧膝角度": [
        "人工可见侧膝角度", "标注可见侧膝角度", "可见侧膝角度_人工",
        "人工膝角", "标注膝角", "膝角", "knee_angle", "manual_knee_angle",
        "可见侧膝角度",
    ],
    "可见侧髋角度": [
        "人工可见侧髋角度", "标注可见侧髋角度", "可见侧髋角度_人工",
        "人工髋角", "标注髋角", "髋角", "hip_angle", "manual_hip_angle",
        "可见侧髋角度",
    ],
    "身体前倾": [
        "人工身体前倾", "标注身体前倾", "身体前倾_人工",
        "人工躯干前倾", "标注躯干前倾", "躯干前倾", "trunk_lean", "manual_trunk_lean",
        "身体前倾",
    ],
    "右膝角度": ["人工右膝角度", "标注右膝角度", "右膝角度_人工", "右膝角度"],
    "左膝角度": ["人工左膝角度", "标注左膝角度", "左膝角度_人工", "左膝角度"],
    "右髋角度": ["人工右髋角度", "标注右髋角度", "右髋角度_人工", "右髋角度"],
    "左髋角度": ["人工左髋角度", "标注左髋角度", "左髋角度_人工", "左髋角度"],
}


# ============================================================
# 4. 工具函数
# ============================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_csv_smart(path: str) -> pd.DataFrame:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"找不到文件: {path}")

    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue

    return pd.read_csv(path)


def to_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def normalize_video_name(value) -> str:
    if pd.isna(value):
        return ""
    return os.path.basename(str(value).strip())


def normalize_stage(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    stage_map = {
        "PreSwing": "预摆",
        "Crouch": "下蹲",
        "Squat": "下蹲",
        "Takeoff": "起跳",
        "Flight": "腾空",
        "Landing": "落地",
        "LandingBuffer": "落地",
    }
    return stage_map.get(s, s)

def pick_existing_columns(df: pd.DataFrame, columns: List[str]) -> List[str]:
    return [c for c in columns if c in df.columns]


def get_metric_unit(metric: str) -> str:
    return "度" if metric in ANGLE_METRICS or "角" in metric or "前倾" in metric else "px"


def judgement_for_angle_mae(mae: float) -> str:
    if pd.isna(mae):
        return "无数据"
    if mae <= 5:
        return "很好"
    if mae <= 8:
        return "较好"
    if mae <= 15:
        return "勉强可用"
    return "不建议作为核心指标"


def find_column_by_alias(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    cols = list(df.columns)
    lower_map = {str(c).strip().lower(): c for c in cols}
    for name in aliases:
        if name in df.columns:
            return name
        key = str(name).strip().lower()
        if key in lower_map:
            return lower_map[key]
    return None


# ============================================================
# 5. 标准动作 vs 普通动作阶段对比
# ============================================================


def load_standard_stage_template(standard_csv: str) -> pd.DataFrame:
    """
    读取标准动作阶段均值 CSV。

    用户版正式流程只需要一个标准模板文件：
        STANDARD_STAGE_CSV = 标准动作阶段均值.csv

    不再使用标准单视频阶段 CSV 目录。
    """
    if not standard_csv or not os.path.exists(standard_csv):
        raise FileNotFoundError(f"找不到标准动作阶段均值 CSV：{standard_csv}")

    std = read_csv_smart(standard_csv)
    if "阶段" not in std.columns:
        raise ValueError(f"标准动作阶段均值 CSV 缺少“阶段”列：{standard_csv}")

    print(f"✅ 使用标准动作阶段均值CSV: {standard_csv}")
    return std


def _direction_text(diff: float, metric: str) -> str:
    if pd.isna(diff):
        return "无数据"
    if metric == "双脚最低离地":
        return "低于标准" if diff < 0 else "高于标准"
    return "小于标准" if diff < 0 else "大于标准"


def get_stage_order(stage: str) -> int:
    try:
        return STAGES.index(normalize_stage(stage)) + 1
    except Exception:
        return 99


def get_metric_plain_name(metric: str) -> str:
    mapping = {
        "可见侧膝角度": "膝盖动作",
        "可见侧髋角度": "身体展开/收紧",
        "身体前倾": "上身姿态",
        "双脚最低离地": "离地高度",
    }
    return mapping.get(metric, metric)


def metric_used_in_stage(metric: str, stage: str) -> bool:
    """
    控制不同动作阶段使用哪些指标参与核心评分和动作建议。

    重点：
    - “双脚最低离地”只在“腾空”阶段使用；
    - 预摆、下蹲、起跳、落地阶段不再用离地高度做核心差异判断；
    - 这样可以避免非腾空阶段的脚部高度误差影响动作建议。
    """
    stage = normalize_stage(stage)

    if metric == "双脚最低离地":
        return stage == "腾空"

    return metric in [
        "可见侧膝角度",
        "可见侧髋角度",
        "身体前倾",
    ]

def build_single_stage_advice(stage: str, metric: str, diff: float, abs_diff: float) -> str:
    """
    把指标差异翻译成面向使用者的训练建议。

    输出原则：
    1. 不直接把每个数值差异都说成错误；
    2. 尽量不在用户报告里写具体角度差和 px；
    3. 小差异不输出，没问题的阶段由后面的“基本没有明显问题”补齐；
    4. 具体常见错误优先由 build_common_error_stage_advice() 输出。
    """
    if pd.isna(abs_diff):
        return ""

    stage = normalize_stage(stage)
    d = float(diff)
    a = float(abs_diff)

    # 普通角度差异过小不提示，避免报告过于敏感。
    # 腾空离地高度不再用 px 做正向评价，只在明显低于标准时温和提示。
    if metric == "双脚最低离地":
        # v26：腾空建议不再过度敏感。
        # 只有明显低于标准时才提示，避免腾空画面已经很明显却仍提示“不够明显”。
        if stage == "腾空" and d < -55:
            return "腾空阶段离地略低，建议继续加强蹬地和摆臂配合，让身体向前上方送出。"
        return ""

    if a < 12.0:
        return ""

    if metric == "可见侧膝角度":
        if stage == "预摆":
            if d > 0:
                return "预摆时身体进入蓄力略晚，建议手臂后摆时身体同步开始下压。"
            if a >= 18:
                return "预摆时下压过早，建议先完成自然摆臂，再顺势进入下蹲蓄力。"
        if stage == "下蹲":
            if d > 0:
                return "下蹲蓄力略浅，建议起跳前主动下压重心，让腿部完成更充分的蓄力。"
            if a >= 18:
                return "下蹲幅度偏大，可能影响起跳速度，建议保持有力但不要过度下坐。"
        if stage == "起跳":
            if d < 0:
                return "起跳时蹬伸还不够充分，建议下蹲后快速伸膝蹬地，把身体送向前上方。"
            if a >= 18:
                return "起跳时腿部打开过早，建议先完成蓄力，再连贯蹬伸起跳。"
        if stage == "腾空":
            if d > 0:
                return "腾空时收腿不够主动，建议离地后把膝盖向前上方带，为落地做准备。"
            if a >= 18:
                return "腾空时身体收得偏紧，建议空中保持稳定，不要过早蜷缩。"
        if stage == "落地":
            if d > 0:
                return "落地缓冲不够明显，建议落地时主动屈膝缓冲，不要硬着腿落地。"
            if a >= 18:
                return "落地时下坐较明显，建议脚落稳后控制上身，不要直接坐下去。"

    if metric == "可见侧髋角度":
        if stage == "预摆":
            if d > 0:
                return "预摆时身体打开较多，建议手臂后摆时身体逐渐前倾并进入蓄力状态。"
            if a >= 18:
                return "预摆时身体收得过紧，建议准备动作保持自然，不要过早缩成一团。"
        if stage == "下蹲":
            if d > 0:
                return "下蹲时髋部压得不够，建议膝盖和髋部一起弯曲，形成更明显的蓄力。"
            if a >= 18:
                return "下蹲时身体收得过紧，建议保持能快速蹬伸的姿态，不要压得过低过死。"
        if stage == "起跳":
            if d < 0:
                return "起跳时髋部打开不够，建议主动顶髋，把身体向前上方送出去。"
            if a >= 18:
                return "起跳时身体打开过早，建议先完成下蹲蓄力，再快速向前上方蹬出。"
        if stage == "腾空":
            if d < 0:
                return "腾空时身体收得偏紧，建议空中收腿时保持身体稳定，不要过分蜷缩。"
            if a >= 18:
                return "腾空时身体打开较多，建议空中主动收腿，为落地做准备。"
        if stage == "落地":
            if d > 0:
                return "落地时髋膝缓冲不够连贯，建议落地时膝盖和髋部一起弯曲减震。"
            if a >= 18:
                return "落地时身体折叠较明显，建议落地后稳住上身，避免前扑或坐下。"

    if metric == "身体前倾":
        if d > 0:
            if stage == "落地":
                return "落地时身体前扑明显，建议落地时屈膝缓冲，同时抬一点胸，先把身体稳住。"
            if stage == "起跳":
                return "起跳时身体前冲偏多，建议向前上方起跳，不要只往前扑。"
            if stage == "下蹲" and a >= 18:
                return "下蹲时上身前倾过多，建议保持重心稳定，不要过度向前趴。"
            if a >= 18:
                return f"{stage}阶段身体前倾偏多，建议保持动作稳定。"
        else:
            if stage == "下蹲":
                return "下蹲时身体前倾不够，容易变成原地下蹲，建议重心稍向前下方压。"
            if stage == "起跳":
                return "起跳时上身带动不足，建议蹬地时身体稍微向前上方送出。"
            if a >= 18:
                return f"{stage}阶段身体带动不够明显，建议结合关键帧调整动作节奏。"

    return ""

def _row_number(row, col: str, default=np.nan):
    """安全读取 detail/keyframe 合并表中的数值列。"""
    try:
        value = row.get(col, default)
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _get_fps_from_row(row, default=30.0):
    """从关键帧质量信息中读取 FPS；没有时按 30fps 兜底。"""
    for col in ["视频FPS", "FPS", "fps", "帧率", "视频帧率"]:
        v = _row_number(row, col, np.nan)
        if not pd.isna(v) and v > 1:
            return float(v)
    return float(default)


def _frames_to_seconds(frame_gap, fps):
    """把帧间隔转换成秒；缺失时返回 nan。"""
    try:
        if pd.isna(frame_gap) or fps <= 1e-6:
            return np.nan
        return float(frame_gap) / float(fps)
    except Exception:
        return np.nan


def build_timing_stage_advice(row) -> List[str]:
    """
    根据关键帧之间的时间间隔生成“动作节奏”建议。

    注意：实际立定跳远里，预摆到下蹲本来就可能非常短，
    所以新版不再单独因为“预摆和下蹲间隔短”就给负面建议。
    更重点判断：下蹲后是否马上起跳，以及预摆到起跳整体是否过急。
    """
    stage = normalize_stage(row.get("阶段", ""))
    advices = []

    fps = _get_fps_from_row(row, default=30.0)
    pre_to_crouch = _row_number(row, "下蹲与预摆间隔帧数")
    crouch_to_takeoff = _row_number(row, "起跳与下蹲间隔帧数")
    pre_to_takeoff = _row_number(row, "预摆与起跳间隔帧数")

    pre_to_crouch_sec = _frames_to_seconds(pre_to_crouch, fps)
    crouch_to_takeoff_sec = _frames_to_seconds(crouch_to_takeoff, fps)
    pre_to_takeoff_sec = _frames_to_seconds(pre_to_takeoff, fps)

    # 预摆到下蹲短，通常是正常的连贯动作，不单独作为错误建议。
    # 真正更值得提醒的是：下蹲到起跳过短，说明最低点几乎没有稳定蓄力。
    if stage == "起跳" and not pd.isna(crouch_to_takeoff_sec) and crouch_to_takeoff_sec < 0.12:
        advices.append(
            f"下蹲到起跳间隔约 {crouch_to_takeoff_sec:.2f} 秒，最低点停留偏短，容易出现刚蹲下就急着蹬出的情况。"
            "建议下蹲到最低点后保持动作稳定，再快速用腿蹬地起跳。"
        )

    # 整个准备到起跳都太短，才提示整体节奏偏急。
    # 这里用秒数而不是固定帧数，避免 30fps/60fps 视频判断不一致。
    if stage == "起跳" and not pd.isna(pre_to_takeoff_sec) and pre_to_takeoff_sec < 0.25:
        advices.append(
            f"预摆到起跳总共约 {pre_to_takeoff_sec:.2f} 秒，准备动作整体偏急。"
            "建议把节奏分清楚：先完成摆臂和下蹲蓄力，再快速蹬伸起跳。"
        )

    return advices


def build_no_problem_stage_text(stage: str) -> str:
    """
    当某个阶段没有触发任何明显动作建议时，给报告补一句正向/中性提示。
    这样最终 TXT 不会把“没问题的阶段”直接空出来。
    """
    stage = normalize_stage(stage)
    if stage == "预摆":
        return "预摆阶段和标准差异不大，基本没有明显问题。"
    if stage == "下蹲":
        return "下蹲蓄力阶段和标准差异不大，基本没有明显问题。"
    if stage == "起跳":
        return "起跳阶段和标准差异不大，基本没有明显问题。"
    if stage == "腾空":
        return "腾空阶段和标准差异不大，基本没有明显问题。"
    if stage == "落地":
        return "落地阶段和标准差异不大，基本没有明显问题。"
    return f"{stage}阶段和标准差异不大，基本没有明显问题。"


def _safe_row_num(row, col: str, default=np.nan):
    try:
        value = row.get(col, default)
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _mean_valid_numbers(values):
    vals = []
    for v in values:
        try:
            if not pd.isna(v):
                vals.append(float(v))
        except Exception:
            pass
    if len(vals) == 0:
        return np.nan
    return float(np.nanmean(vals))


def _direction_from_metric_df(metric_df):
    if metric_df is None or len(metric_df) == 0:
        return 1.0
    if "jump_direction_fixed" in metric_df.columns:
        vals = pd.to_numeric(metric_df["jump_direction_fixed"], errors="coerce").dropna()
        if len(vals) > 0:
            return 1.0 if float(np.nanmedian(vals)) >= 0 else -1.0
    return get_jump_direction(metric_df)


def _stage_row(metric_df, idx):
    if metric_df is None or len(metric_df) == 0:
        return None
    try:
        return metric_df.loc[clamp_idx(idx, len(metric_df))]
    except Exception:
        return None


def _arm_back_score_at(metric_df, idx, direction):
    try:
        return float(calculate_arm_back_raw_scores(metric_df, np.array([clamp_idx(idx, len(metric_df))]), direction)[0])
    except Exception:
        return np.nan


def _arm_front_score_at(metric_df, idx, direction):
    try:
        return float(calculate_arm_front_raw_scores(metric_df, np.array([clamp_idx(idx, len(metric_df))]), direction)[0])
    except Exception:
        return np.nan


def _leg_forward_ratio_at(metric_df, idx, direction):
    """
    判断落地前是否有主动前伸腿。
    返回值越大，脚踝越在跳跃方向前方；越小说明落地前容易缩腿。
    """
    row = _stage_row(metric_df, idx)
    if row is None:
        return np.nan

    ph = _safe_row_num(row, "person_height", 300.0)
    if pd.isna(ph) or ph <= 1e-6:
        ph = 300.0

    hip_x = _mean_valid_numbers([row.get("left_hip_x", np.nan), row.get("right_hip_x", np.nan)])
    ankle_x = _mean_valid_numbers([row.get("left_ankle_x", np.nan), row.get("right_ankle_x", np.nan)])

    if pd.isna(hip_x) or pd.isna(ankle_x):
        return np.nan

    # 向右跳时，脚在髋部右侧算前伸；向左跳时，脚在髋部左侧算前伸。
    return float(direction) * (float(ankle_x) - float(hip_x)) / max(float(ph), 1.0)



def analyze_first_landing_stability(metric_df, touchdown_idx, landing_idx, fps, landing_info=None):
    """
    检测第一次落地后的稳定性。

    目的：
    - 第一次触地附近仍然作为“落地关键帧”；
    - 触地后如果继续跳步、二次离地、大幅移动或蹦出画面，
      不再把这些后续动作当成落地关键帧，而是作为“落地稳定性不足”输出建议。
    """
    result = {
        "常见错误_落地后稳定性": "未判断",
        "常见错误_落地后是否二次离地": "否",
        "常见错误_落地后中心位移比例": np.nan,
        "常见错误_落地后是否贴边出画": "否",
        "常见错误_落地后调整说明": "",
    }

    if metric_df is None or len(metric_df) == 0:
        return result

    n = len(metric_df)
    touchdown_idx = clamp_idx(touchdown_idx, n)
    landing_idx = clamp_idx(landing_idx, n)

    try:
        fps = max(float(fps), 1.0)
    except Exception:
        fps = 30.0

    # 从第一次触地后略微延后开始看，避免把正常落地缓冲误判成二次跳步。
    # 只观察第一次落地后的短时间；超过这个时间的走路离场不再算落地问题。
    watch_start = clamp_idx(touchdown_idx + int(round(fps * LANDING_STABILITY_WATCH_START_SECONDS)), n)
    watch_end = clamp_idx(touchdown_idx + int(round(fps * LANDING_STABILITY_WATCH_END_SECONDS)), n)

    if watch_end <= watch_start:
        result["常见错误_落地后稳定性"] = "较好"
        result["常见错误_落地后调整说明"] = "第一次落地后短时间内未发现明显连续调整"
        return result

    person_height = get_person_height(metric_df)
    if person_height <= 1e-6 or pd.isna(person_height):
        person_height = 300.0

    # 1) 检测第一次落地后是否再次明显离地。
    re_air = False
    try:
        foot_h = smooth_metric_column(metric_df, "双脚最低离地", fps, SMOOTH_FOOT_SECONDS)
        max_h = np.nan
        contact_th = np.nan
        if landing_info is not None:
            max_h = _safe_row_num(landing_info, "最大离地高度")
            contact_th = _safe_row_num(landing_info, "脚接地阈值")
        if pd.isna(max_h) or max_h <= 0:
            max_h = float(np.nanmax(foot_h)) if not np.all(np.isnan(foot_h)) else 0.0
        if pd.isna(contact_th) or contact_th <= 0:
            contact_th = 8.0

        re_air_threshold = max(float(contact_th) * 1.8, float(max_h) * 0.18, 12.0)
        re_air_mask = foot_h[watch_start:watch_end + 1] > re_air_threshold
        runs = find_true_runs(np.nan_to_num(re_air_mask, nan=False).astype(bool), max(2, int(round(fps * 0.04))))
        re_air = len(runs) > 0
    except Exception:
        re_air = False

    # 2) 检测第一次落地后人体中心是否大幅移动。
    move_ratio = np.nan
    try:
        if "target_center_x" in metric_df.columns:
            center = pd.to_numeric(metric_df["target_center_x"], errors="coerce").values
            base_start = max(0, touchdown_idx - int(round(fps * 0.05)))
            base_end = min(n - 1, touchdown_idx + int(round(fps * 0.05)))
            base_vals = center[base_start:base_end + 1]
            watch_vals = center[watch_start:watch_end + 1]
            base_vals = base_vals[~np.isnan(base_vals)]
            watch_vals = watch_vals[~np.isnan(watch_vals)]
            if len(base_vals) > 0 and len(watch_vals) > 0:
                base_x = float(np.nanmedian(base_vals))
                max_delta = float(np.nanmax(np.abs(watch_vals - base_x)))
                move_ratio = max_delta / max(float(person_height), 1.0)
    except Exception:
        move_ratio = np.nan

    # 3) 检测第一次落地后是否出现贴边/出画。
    edge_after = False
    try:
        if "target_edge" in metric_df.columns:
            edge_vals = metric_df["target_edge"].iloc[watch_start:watch_end + 1].values
            edge_after = bool(np.any(edge_vals == True))
    except Exception:
        edge_after = False

    unstable = False
    reasons = []

    if re_air:
        unstable = True
        reasons.append("落地后出现再次离地或跳步调整")

    if not pd.isna(move_ratio) and move_ratio > 0.38:
        unstable = True
        reasons.append("落地后身体继续明显移动")

    if edge_after:
        unstable = True
        reasons.append("落地后身体移动到画面边缘")

    result["常见错误_落地后是否二次离地"] = "是" if re_air else "否"
    result["常见错误_落地后中心位移比例"] = float(move_ratio) if not pd.isna(move_ratio) else np.nan
    result["常见错误_落地后是否贴边出画"] = "是" if edge_after else "否"
    result["常见错误_落地后稳定性"] = "不足" if unstable else "较好"
    result["常见错误_落地后调整说明"] = "；".join(reasons) if reasons else "第一次落地后未发现明显连续调整"
    return result



def build_common_error_diagnostics(metric_df, keyframes, landing_info, fps):
    """
    生成常见错误诊断用的内部数据。
    这些字段会写入关键帧 CSV 和阶段差异明细 CSV，最终报告只输出动作建议，不暴露算法术语。
    """
    info = {}
    if metric_df is None or len(metric_df) == 0 or keyframes is None:
        return info

    direction = _direction_from_metric_df(metric_df)
    info["常见错误_跳跃方向"] = "向右" if direction > 0 else "向左"

    crouch_idx = keyframes.get("下蹲", None)
    takeoff_idx = keyframes.get("起跳", None)

    if crouch_idx is not None:
        crouch_idx = clamp_idx(crouch_idx, len(metric_df))
        crouch_row = _stage_row(metric_df, crouch_idx)
        info["常见错误_下蹲身体前倾"] = _safe_row_num(crouch_row, "身体前倾")
        info["常见错误_下蹲手臂后摆得分"] = _arm_back_score_at(metric_df, crouch_idx, direction)
        info["常见错误_下蹲手臂前伸得分"] = _arm_front_score_at(metric_df, crouch_idx, direction)

    if takeoff_idx is not None:
        takeoff_idx = clamp_idx(takeoff_idx, len(metric_df))
        takeoff_row = _stage_row(metric_df, takeoff_idx)
        info["常见错误_起跳左肘角"] = _safe_row_num(takeoff_row, "左肘角度")
        info["常见错误_起跳右肘角"] = _safe_row_num(takeoff_row, "右肘角度")
        info["常见错误_起跳平均肘角"] = _mean_valid_numbers([
            takeoff_row.get("左肘角度", np.nan),
            takeoff_row.get("右肘角度", np.nan),
        ])
        info["常见错误_起跳可见侧髋角"] = _safe_row_num(takeoff_row, "可见侧髋角度")

    # 落地前伸腿：优先用触地前一帧；若触地索引缺失，用落地帧前 1~3 帧兜底。
    touchdown_idx = None
    if landing_info is not None:
        touchdown_idx = landing_info.get("落地触地索引", None)

    if touchdown_idx is not None:
        pre_land_idx = clamp_idx(int(touchdown_idx) - 1, len(metric_df))
    else:
        landing_idx = keyframes.get("落地", len(metric_df) - 1)
        pre_land_idx = clamp_idx(int(landing_idx) - max(1, int(round(float(fps) * 0.04))), len(metric_df))

    pre_land_row = _stage_row(metric_df, pre_land_idx)
    info["常见错误_落地前帧"] = int(metric_df.loc[pre_land_idx, "frame"]) if "frame" in metric_df.columns else int(pre_land_idx)
    info["常见错误_落地前伸腿比例"] = _leg_forward_ratio_at(metric_df, pre_land_idx, direction)
    info["常见错误_落地前可见侧膝角"] = _safe_row_num(pre_land_row, "可见侧膝角度")

    landing_key_idx = keyframes.get("落地", touchdown_idx if touchdown_idx is not None else pre_land_idx)
    if touchdown_idx is None:
        touchdown_idx = max(0, int(landing_key_idx) - 1)

    stability_info = analyze_first_landing_stability(
        metric_df=metric_df,
        touchdown_idx=touchdown_idx,
        landing_idx=landing_key_idx,
        fps=fps,
        landing_info=landing_info,
    )
    info.update(stability_info)
    return info


def build_common_error_stage_advice(row) -> List[dict]:
    """
    根据常见立定跳远错误生成用户可读建议。
    不在用户报告里暴露“可信度”“像素差”等调试词。
    """
    stage = normalize_stage(row.get("阶段", ""))
    advices = []

    def add(observation, metric, advice):
        advices.append({
            "观察点": observation,
            "指标": metric,
            "动作修改建议": advice,
        })

    if stage == "下蹲":
        lean = _safe_row_num(row, "常见错误_下蹲身体前倾")
        # 下蹲身体前倾太小：容易原地下蹲。
        if not pd.isna(lean) and lean < 28:
            add(
                "下蹲身体姿态",
                "下蹲身体前倾",
                "下蹲时身体前倾不够，容易变成原地下蹲。建议下蹲蓄力时上身稍微向前，重心向前下方压，为起跳做准备。"
            )

        back_score = _safe_row_num(row, "常见错误_下蹲手臂后摆得分")
        front_score = _safe_row_num(row, "常见错误_下蹲手臂前伸得分")
        # 下蹲阶段手臂应在身后，后摆得分太低或前伸明显时提示。
        if (
            (not pd.isna(back_score) and back_score < 0.055)
            or (not pd.isna(front_score) and front_score > 0.10)
        ):
            add(
                "下蹲摆臂",
                "下蹲手臂后摆",
                "下蹲蓄力时手臂后摆不够，手臂没有充分参与蓄力。建议下蹲时双手继续向后摆开，起跳时再快速向前上方摆动。"
            )

    elif stage == "起跳":
        elbow_avg = _safe_row_num(row, "常见错误_起跳平均肘角")
        # 肘角越接近 180 越直；过小说明摆臂弯曲明显。
        if not pd.isna(elbow_avg) and elbow_avg < 150:
            add(
                "起跳摆臂",
                "起跳肘角",
                "起跳摆臂时手臂弯曲较明显，摆臂带动不够充分。建议起跳时双臂尽量伸直，向前上方快速摆动，帮助身体起跳。"
            )

        hip_angle = _safe_row_num(row, "常见错误_起跳可见侧髋角")
        hip_diff = _safe_row_num(row, "可见侧髋角度_差值")
        # 起跳时髋角太小，或明显小于标准，说明屈髋、顶髋不足。
        if (
            (not pd.isna(hip_angle) and hip_angle < 158)
            or (not pd.isna(hip_diff) and hip_diff < -12)
        ):
            add(
                "起跳顶髋",
                "起跳髋角",
                "起跳时髋部打开不够，身体还保持折叠状态，容易影响蹬伸力量。建议起跳时主动顶髋，把身体向前上方送出去。"
            )

    elif stage == "落地":
        leg_forward = _safe_row_num(row, "常见错误_落地前伸腿比例")
        pre_land_knee = _safe_row_num(row, "常见错误_落地前可见侧膝角")
        # 落地前脚没有明显在髋部前方，或膝盖过早收得太紧，提示前伸腿。
        if (
            (not pd.isna(leg_forward) and leg_forward < 0.10)
            or (not pd.isna(pre_land_knee) and pre_land_knee < 95)
        ):
            add(
                "落地前伸腿",
                "落地前脚踝-髋部位置",
                "落地前双腿前伸不够，容易让落地点靠近身体、影响成绩。建议腾空后主动向前伸腿，再屈膝缓冲落地。"
            )

        # 第一次落地后如果继续跳步、移动很大或蹦到画面边缘，不判为视频无效，
        # 而是作为“落地稳定性不足”的动作问题。
        stability = str(row.get("常见错误_落地后稳定性", ""))
        if stability == "不足":
            add(
                "落地稳定性",
                "第一次落地后身体控制",
                "第一次落地后短时间内没有马上站稳，出现了调整步或身体继续向前冲。建议落地时双脚同时接地，主动屈膝缓冲，并把重心控制在两脚之间。"
            )

    return advices



def build_action_suggestion_outputs(detail_df: pd.DataFrame, output_dir: str) -> Tuple[str, str]:
    """根据阶段差异明细生成动作修改建议 CSV 和 TXT，并按立定跳远动作顺序输出。"""
    suggestion_rows = []

    for _, row in detail_df.iterrows():
        video_name = row.get("视频名", "")
        stage = normalize_stage(row.get("阶段", ""))
        for metric in CORE_METRICS:
            if not metric_used_in_stage(metric, stage):
                continue

            diff_col = f"{metric}_差值"
            abs_col = f"{metric}_绝对差"
            if diff_col not in detail_df.columns or abs_col not in detail_df.columns:
                continue
            diff = row.get(diff_col, np.nan)
            abs_diff = row.get(abs_col, np.nan)
            advice = build_single_stage_advice(stage, metric, diff, abs_diff)
            if advice:
                suggestion_rows.append({
                    "视频名": video_name,
                    "动作顺序": get_stage_order(stage),
                    "动作环节": stage,
                    "观察点": get_metric_plain_name(metric),
                    "指标": metric,
                    "差值_普通减标准": diff,
                    "绝对差": abs_diff,
                    "动作修改建议": advice,
                })

        # 额外加入“动作节奏”建议：不依赖标准角度差，用关键帧间隔判断。
        for timing_advice in build_timing_stage_advice(row):
            suggestion_rows.append({
                "视频名": video_name,
                "动作顺序": get_stage_order(stage),
                "动作环节": stage,
                "观察点": "动作节奏",
                "指标": "关键帧间隔",
                "差值_普通减标准": np.nan,
                "绝对差": np.nan,
                "动作修改建议": timing_advice,
            })

        # 常见立定跳远错误建议：把指标翻译成更像教练反馈的语言。
        for common_item in build_common_error_stage_advice(row):
            suggestion_rows.append({
                "视频名": video_name,
                "动作顺序": get_stage_order(stage),
                "动作环节": stage,
                "观察点": common_item.get("观察点", "常见动作问题"),
                "指标": common_item.get("指标", "常见错误"),
                "差值_普通减标准": np.nan,
                "绝对差": np.nan,
                "动作修改建议": common_item.get("动作修改建议", ""),
            })

    suggestion_df = pd.DataFrame(suggestion_rows)
    if not suggestion_df.empty:
        suggestion_df = suggestion_df.sort_values(["视频名", "动作顺序", "观察点"], kind="stable")

    suggestion_path = os.path.join(output_dir, "06_动作修改建议.csv")
    suggestion_df.to_csv(suggestion_path, index=False, encoding="utf-8-sig", float_format="%.2f")

    txt_path = os.path.join(output_dir, "07_动作修改建议_按视频汇总.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        # 用 detail_df 作为视频/阶段清单来源。这样即使某阶段没有触发建议，
        # TXT 里也会显示“基本没有明显问题”，不会空掉。
        if detail_df is None or detail_df.empty:
            f.write("没有可用的阶段对比数据\n")
        else:
            video_order = detail_df["视频名"].dropna().drop_duplicates().tolist()
            for video_name in video_order:
                f.write(f"\n【{video_name}】\n")
                vg = suggestion_df[suggestion_df["视频名"] == video_name] if not suggestion_df.empty else pd.DataFrame()

                for stage in STAGES:
                    # 如果 detail_df 里完全没有这个阶段，说明不是“没问题”，而是缺数据。
                    stage_detail = detail_df[
                        (detail_df["视频名"] == video_name)
                        & (detail_df["阶段"].apply(normalize_stage) == stage)
                    ]
                    if stage_detail.empty:
                        f.write(f"  {get_stage_order(stage)}. {stage}：缺少阶段数据，建议先检查关键帧是否识别成功。\n")
                        continue

                    sg = vg[vg["动作环节"] == stage] if not vg.empty else pd.DataFrame()
                    if sg.empty:
                        f.write(f"  {get_stage_order(stage)}. {stage}：基本没有明显问题。\n")
                        continue

                    f.write(f"  {get_stage_order(stage)}. {stage}：\n")
                    seen = set()
                    for advice in sg["动作修改建议"].tolist():
                        if advice in seen:
                            continue
                        seen.add(advice)
                        f.write(f"    - {advice}\n")

    return suggestion_path, txt_path


def _split_user_advices(text_value):
    """把内部建议字段拆成用户可读建议列表，并过滤明显调试口径。"""
    if text_value is None or pd.isna(text_value):
        return []

    parts = []
    for item in str(text_value).replace("\\n", "；").split("；"):
        item = item.strip()
        if not item:
            continue

        # 用户版报告不暴露算法/调试口径。
        debug_words = [
            "可信度", "可靠性", "识别", "关键帧", "检测", "数据缺失",
            "缺少阶段数据", "仅供参考", "像素", "px"
        ]
        if any(w in item for w in debug_words):
            continue

        parts.append(item)

    return parts


def _stage_user_ok_text(stage):
    stage = normalize_stage(stage)
    if stage == "预摆":
        return "准备动作整体较自然，基本没有明显问题。"
    if stage == "下蹲":
        return "下蹲蓄力整体较稳定，基本没有明显问题。"
    if stage == "起跳":
        return "起跳阶段整体较连贯，基本没有明显问题。"
    if stage == "腾空":
        return "腾空阶段整体较稳定，基本没有明显问题。"
    if stage == "落地":
        return "落地阶段整体较稳定，基本没有明显问题。"
    return f"{stage}阶段基本没有明显问题。"


def _stage_missing_user_text(stage):
    stage = normalize_stage(stage)
    return f"{stage}阶段画面记录不够完整，建议重新测试时让身体始终完整出现在画面中。"


def _score_user_advice(stage, advice):
    """
    给用户版建议排序：优先展示更具体、可执行、像教练反馈的建议；
    弱化重复的角度差异类描述。
    """
    stage = normalize_stage(stage)
    advice = str(advice)

    score = 0

    # 通用：越具体越优先
    for kw in ["建议", "主动", "控制", "向前上方", "重心", "缓冲", "蓄力", "顶髋", "前伸", "后摆"]:
        if kw in advice:
            score += 2

    if stage == "预摆":
        for kw in ["手臂后摆", "身体同步", "蓄力", "前倾"]:
            if kw in advice:
                score += 5
    elif stage == "下蹲":
        for kw in ["原地下蹲", "身体前倾", "重心", "手臂后摆", "膝盖和髋部", "蓄力"]:
            if kw in advice:
                score += 5
    elif stage == "起跳":
        for kw in ["顶髋", "双臂", "伸直", "向前上方", "蹬地", "蹬伸"]:
            if kw in advice:
                score += 5
    elif stage == "腾空":
        for kw in ["收腿", "身体稳定", "离地", "落地"]:
            if kw in advice:
                score += 5
    elif stage == "落地":
        for kw in ["稳定", "调整步", "前伸", "屈膝缓冲", "重心", "前扑", "坐下"]:
            if kw in advice:
                score += 5

    # “基本没有明显问题”只在没有其他建议时使用。
    if "基本没有明显问题" in advice:
        score -= 100

    # 太泛的句子降权
    for kw in ["结合", "差异不大", "自然"]:
        if kw in advice:
            score -= 1

    return score


def _pick_user_stage_advice(stage, advices):
    """
    用户版每个阶段只保留一句最重要的建议，避免报告像问题列表。
    """
    clean = []
    for a in advices:
        a = str(a).strip()
        if not a:
            continue
        if a not in clean:
            clean.append(a)

    if len(clean) == 0:
        return _stage_user_ok_text(stage)

    # 若只有“基本没问题”，直接返回。
    non_ok = [a for a in clean if "基本没有明显问题" not in a]
    if len(non_ok) == 0:
        return _stage_user_ok_text(stage)

    non_ok.sort(key=lambda a: _score_user_advice(stage, a), reverse=True)
    return non_ok[0]


def _get_distance_text_for_user(vg):
    """
    从当前视频的 detail_df 分组中提取成绩显示文本。
    """
    if vg is None or len(vg) == 0:
        return "本次成绩：暂未测量"

    row = vg.iloc[0]

    display = str(row.get("本次成绩_显示", "")).strip()
    status = str(row.get("距离测量状态", "")).strip()

    if display and display.lower() != "nan" and display != "暂未测量":
        if status == "成功":
            return f"本次成绩：{display}"
        return f"本次成绩：{display}"

    cm = pd.to_numeric(pd.Series([row.get("本次成绩_cm", np.nan)]), errors="coerce").iloc[0]
    if not pd.isna(cm):
        return f"本次成绩：约 {float(cm) / 100.0:.2f} 米"

    return "本次成绩：暂未测量"



def _get_score_m_for_user(vg):
    """
    从当前视频 detail_df 中提取成绩，供报告语气判断。
    """
    if vg is None or len(vg) == 0:
        return np.nan

    row = vg.iloc[0]

    m = pd.to_numeric(pd.Series([row.get("本次成绩_m", np.nan)]), errors="coerce").iloc[0]
    if not pd.isna(m):
        return float(m)

    cm = pd.to_numeric(pd.Series([row.get("本次成绩_cm", np.nan)]), errors="coerce").iloc[0]
    if not pd.isna(cm):
        return float(cm) / 100.0

    display = str(row.get("本次成绩_显示", "")).strip()
    try:
        m2 = re.search(r"([0-9]+(?:\.[0-9]+)?)", display)
        if m2:
            return float(m2.group(1))
    except Exception:
        pass

    return np.nan


def _is_good_score_for_user(score_m):
    """
    当前项目临时口径：
    >=2.00m 认为成绩较好，报告语气应更正向；
    1.80~2.00m 认为完成度尚可，不应输出过多负面建议。
    后续可按学生年龄/性别/评分标准再细分。
    """
    try:
        return (not pd.isna(score_m)) and float(score_m) >= 2.00
    except Exception:
        return False


def _is_ok_score_for_user(score_m):
    try:
        return (not pd.isna(score_m)) and float(score_m) >= 1.80
    except Exception:
        return False


def _soften_stage_text_by_score(stage, text, score_m):
    """
    v26：成绩较好时，避免报告像“问题清单”。
    只保留真正有意义的建议；明显不符合画面的建议改成正向/中性描述。
    """
    stage = normalize_stage(stage)
    text = str(text).strip()

    if not text:
        return _stage_user_ok_text(stage)

    good = _is_good_score_for_user(score_m)
    ok = _is_ok_score_for_user(score_m)

    # 腾空明显且成绩较好时，不再写“不明显”
    if stage == "腾空" and (good or ok):
        if "离地表现不够明显" in text or "离地略低" in text or "腾空阶段离地" in text:
            return "腾空表现较明显，整体较稳定，基本没有明显问题。"

    # 成绩较好时，预摆不再因为细小差异给过多负面建议
    if stage == "预摆" and good:
        if any(k in text for k in ["收得过紧", "下压过早", "进入蓄力略晚"]):
            return "准备动作整体较自然，基本没有明显问题。"

    # 成绩较好时，起跳可以保留“继续优化”，但语气更正向
    if stage == "起跳" and good:
        if any(k in text for k in ["髋部打开不够", "身体还保持折叠", "容易影响蹬伸力量"]):
            return "起跳前送比较明显，整体表现较好。后续可继续加强摆臂和蹬地同步。"

    # 成绩较好时，落地建议不要写得像识别失败或严重错误
    if stage == "落地" and (good or ok):
        if any(k in text for k in ["调整步", "身体继续向前冲", "没有马上站稳", "手撑地"]):
            return "落地后身体下压较深，建议双脚同时接地，主动屈膝缓冲，避免身体继续向前倒。"

    return text


def _build_overall_user_text(unique_focus, score_m, stage_texts):
    """
    v26：总体评价结合成绩与阶段建议，不再简单说“重点改进很多环节”。
    """
    good = _is_good_score_for_user(score_m)
    ok = _is_ok_score_for_user(score_m)

    # 过滤掉“基本没有明显问题”的阶段
    focus = []
    for s in unique_focus:
        txt = str(stage_texts.get(s, ""))
        if "基本没有明显问题" in txt:
            continue
        if s not in focus:
            focus.append(s)

    if good:
        if len(focus) == 0:
            return "本次动作整体完成度较好，起跳前送和腾空表现比较明显，各阶段比较稳定。"
        if len(focus) == 1:
            return f"本次动作整体完成度较好，成绩表现较好。后续可重点优化{focus[0]}环节。"
        return "本次动作整体完成度较好，成绩表现较好。后续可重点优化" + "、".join(focus[:2]) + "等细节。"

    if ok:
        if len(focus) == 0:
            return "本次动作整体完成较稳定，各阶段没有明显大问题。"
        if len(focus) == 1:
            return f"本次动作整体较稳定，后续可重点优化{focus[0]}环节。"
        return "本次动作整体较稳定，后续可重点优化" + "、".join(focus[:2]) + "等环节。"

    if len(focus) == 0:
        return "本次动作整体完成较好，各阶段动作比较稳定。"
    if len(focus) == 1:
        return f"本次动作建议重点改进{focus[0]}环节。"
    if len(focus) == 2:
        return f"本次动作建议重点改进{focus[0]}和{focus[1]}环节。"
    return "本次动作建议重点改进" + "、".join(focus[:3]) + "等环节。"



def build_user_report_outputs(detail_df, output_dir):
    """
    生成最终给使用者看的用户版报告。

    v38 输出规则：
    1. 每个视频一个独立结果文件夹；
    2. 报告直接写到该文件夹：用户版动作分析报告.txt；
    3. 不生成汇总报告；
    4. 不显示角度差、px、可信度、识别等调试信息；
    5. 没明显问题的阶段明确写“基本没有明显问题”。
    """
    # v40：不再默认创建 output/用户版报告。
    # 只有极端兜底时才直接写到 output 根目录。
    fallback_report_dir = output_dir

    if detail_df is None or detail_df.empty:
        empty_path = os.path.join(fallback_report_dir, "本次测试未生成报告.txt")
        with open(empty_path, "w", encoding="utf-8") as f:
            f.write("本次没有生成可用的动作分析结果。请重新测试，并确保画面完整记录准备、起跳、腾空和落地过程。\n")
        return [empty_path]

    df = detail_df.copy()
    df["视频名"] = df["视频名"].apply(normalize_video_name)
    if "阶段" in df.columns:
        df["阶段"] = df["阶段"].apply(normalize_stage)

    video_names = df["视频名"].dropna().drop_duplicates().tolist()
    report_paths = []

    for video_name in video_names:
        vg = df[df["视频名"] == video_name].copy()

        stage_texts = {}
        focus_stages = []
        score_m = _get_score_m_for_user(vg)

        for stage in STAGES:
            sg = vg[vg["阶段"] == stage]
            if sg.empty:
                stage_text = _stage_missing_user_text(stage)
                stage_texts[stage] = stage_text
                focus_stages.append(stage)
                continue

            advices = []
            raw_list = sg["动作修改建议"].dropna().tolist() if "动作修改建议" in sg.columns else []
            for raw_advice in raw_list:
                for advice in _split_user_advices(raw_advice):
                    if advice not in advices:
                        advices.append(advice)

            stage_text = _pick_user_stage_advice(stage, advices)
            stage_text = _soften_stage_text_by_score(stage, stage_text, score_m)
            stage_texts[stage] = stage_text

            if "基本没有明显问题" not in stage_text:
                focus_stages.append(stage)

        unique_focus = []
        for s in focus_stages:
            if s not in unique_focus:
                unique_focus.append(s)

        overall = _build_overall_user_text(unique_focus, score_m, stage_texts)

        lines = []
        lines.append("立定跳远动作分析报告")
        lines.append(f"视频：{video_name}")
        lines.append(_get_distance_text_for_user(vg))
        violation_text = _get_violation_text_for_user(vg)
        if violation_text:
            lines.append(violation_text)
        zero_line_text = _get_zero_line_text_for_user(vg)
        if zero_line_text:
            lines.append(zero_line_text)
        lines.append("")
        lines.append("总体评价：")
        lines.append(overall)
        lines.append("")
        lines.append("分阶段建议：")
        for stage in STAGES:
            lines.append(f"{get_stage_order(stage)}. {stage}：{stage_texts.get(stage, _stage_user_ok_text(stage))}")

        block = "\n".join(lines).rstrip() + "\n"

        safe_name = os.path.splitext(os.path.basename(str(video_name)))[0]

        # v38：优先写入该视频对应的独立结果文件夹。
        per_video_report_dir = ""
        try:
            if "结果目录" in vg.columns:
                vals = [str(x).strip() for x in vg["结果目录"].dropna().tolist() if str(x).strip()]
                if vals:
                    per_video_report_dir = vals[0]
        except Exception:
            per_video_report_dir = ""

        if per_video_report_dir:
            ensure_dir(per_video_report_dir)
            per_video_path = os.path.join(per_video_report_dir, "用户版动作分析报告.txt")
        else:
            per_video_path = os.path.join(fallback_report_dir, f"{safe_name}_用户版动作分析报告.txt")

        with open(per_video_path, "w", encoding="utf-8") as f:
            f.write(block)

        report_paths.append(per_video_path)

    return report_paths



def compare_stage_csvs(
    standard_csv: str,
    normal_csv: Optional[str],
    keyframe_csv: Optional[str],
    output_dir: str,
    normal_df: Optional[pd.DataFrame] = None,
    keyframe_df: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[str], Optional[str]]:
    print("\n" + "=" * 60)
    print("阶段均值对比：普通动作 vs 标准动作")
    print("=" * 60)

    try:
        std = load_standard_stage_template(standard_csv)
    except Exception as e:
        print(f"⚠️ 未找到可用标准数据，跳过标准对比: {e}")
        return None, None

    if normal_df is not None:
        normal = normal_df.copy()
        print("✅ 使用本次普通视频处理得到的阶段数据进行对比，不再读取普通动作阶段均值.csv")
    else:
        if not normal_csv or not os.path.exists(normal_csv):
            print(f"⚠️ 未找到普通阶段数据，跳过标准对比: {normal_csv}")
            return None, None
        normal = read_csv_smart(normal_csv)

    if "阶段" not in std.columns or "阶段" not in normal.columns:
        print("❌ 标准 CSV 或普通 CSV 缺少“阶段”列，无法对比。")
        return None, None

    std = std.copy()
    normal = normal.copy()
    std["阶段"] = std["阶段"].apply(normalize_stage)
    normal["阶段"] = normal["阶段"].apply(normalize_stage)

    if "视频名" not in normal.columns:
        normal.insert(0, "视频名", "普通动作")
    normal["视频名"] = normal["视频名"].apply(normalize_video_name)

    metrics = pick_existing_columns(std, CORE_METRICS + OPTIONAL_METRICS)
    metrics = [m for m in metrics if m in normal.columns]
    if not metrics:
        print("❌ 标准 CSV 和普通 CSV 没有共同指标列，无法对比。")
        return None, None

    print(f"对比指标: {metrics}")

    std_small = std[["阶段"] + metrics].copy()
    for m in metrics:
        std_small[m] = to_numeric_series(std_small[m])

    normal_small = normal[["视频名", "阶段"] + metrics].copy()
    for m in metrics:
        normal_small[m] = to_numeric_series(normal_small[m])

    merged = normal_small.merge(std_small, on="阶段", how="left", suffixes=("_普通", "_标准"))

    result_rows = []
    for _, row in merged.iterrows():
        base = {"视频名": row["视频名"], "阶段": row["阶段"]}
        weighted_sum = 0.0
        weight_total = 0.0
        for m in metrics:
            normal_v = row.get(f"{m}_普通", np.nan)
            std_v = row.get(f"{m}_标准", np.nan)
            diff = normal_v - std_v if not pd.isna(normal_v) and not pd.isna(std_v) else np.nan
            abs_diff = abs(diff) if not pd.isna(diff) else np.nan
            base[f"{m}_普通"] = normal_v
            base[f"{m}_标准"] = std_v
            base[f"{m}_差值"] = diff
            base[f"{m}_绝对差"] = abs_diff
            if m in METRIC_WEIGHTS and not pd.isna(abs_diff):
                weighted_sum += abs_diff * METRIC_WEIGHTS[m]
                weight_total += METRIC_WEIGHTS[m]
        base["核心指标加权平均绝对差"] = weighted_sum / weight_total if weight_total > 0 else np.nan
        result_rows.append(base)

    detail_df = pd.DataFrame(result_rows)

    try:
        if keyframe_df is not None:
            kf = keyframe_df.copy()
        elif keyframe_csv and os.path.exists(keyframe_csv):
            kf = read_csv_smart(keyframe_csv)
        else:
            kf = None

        if kf is not None and "视频名" in kf.columns:
            kf = kf.copy()
            kf["视频名"] = kf["视频名"].apply(normalize_video_name)
            quality_cols = [
                "视频名", "结果目录", "原始视频路径", "关键帧图片目录", "成绩与关键数据CSV",
                "视频FPS", "落地可靠性", "疑似手撑地", "落地人物是否出画",
                "主运动员边界帧数", "未检测帧数", "是否检测到完整腾空段",
                "预摆判定方法", "预摆可靠性", "预摆帧双脚最低离地", "预摆与起跳间隔帧数",
                "下蹲判定方法", "下蹲可靠性", "下蹲帧双脚最低离地", "下蹲帧可见侧膝角", "下蹲帧可见侧髋角", "下蹲与预摆间隔帧数", "起跳与下蹲间隔帧数",
                "起跳判定方法", "起跳帧双脚最低离地", "起跳帧可见侧膝角", "起跳帧可见侧髋角",
                "常见错误_跳跃方向",
                "常见错误_下蹲身体前倾", "常见错误_下蹲手臂后摆得分", "常见错误_下蹲手臂前伸得分",
                "常见错误_起跳左肘角", "常见错误_起跳右肘角", "常见错误_起跳平均肘角", "常见错误_起跳可见侧髋角",
                "常见错误_落地前帧", "常见错误_落地前伸腿比例", "常见错误_落地前可见侧膝角",
                "常见错误_落地后稳定性", "常见错误_落地后是否二次离地",
                "常见错误_落地后中心位移比例", "常见错误_落地后是否贴边出画",
                "常见错误_落地后调整说明",
                "距离测量状态", "距离测量说明", "距离测量方法",
                "起跳线检查结果", "起跳线检查说明", "起跳线检查是否建议重测",
                "预摆脚距0cm_cm", "起跳脚距0cm_cm", "预摆脚距0cm_绝对值_cm", "起跳脚距0cm_绝对值_cm",
                "规则违规检查启用", "测试是否违规", "违规类型", "违规说明", "是否显示成绩", "成绩无效原因",
                "违规前成绩_cm", "违规前成绩_m", "违规前成绩_显示",
                "起跳越线检查结果", "起跳越线检查说明", "起跳越线是否违规", "起跳越线容差_cm",
                "落地垫内检查结果", "落地垫内检查说明", "落地出垫是否违规", "落地点到垫子边界px_v53", "落地最大脚部垫外比例", "落地垫外脚部比例阈值", "落地垫内检查来源",
                "助跑跨步检查结果", "助跑跨步检查说明", "助跑跨步是否违规", "助跑跨步脚部前移_cm", "助跑跨步身体前移_cm",
                "单脚起跳检查结果", "单脚起跳检查说明", "单脚起跳是否违规", "左脚离地帧_v54", "右脚离地帧_v54", "左右脚离地差帧_v54",
                "起跳区域检查结果", "起跳区域检查说明", "起跳区域是否违规", "起跳区域双脚最大偏离_cm", "起跳区域垫子边界距离_px",
                "标定稳定检查结果", "标定稳定检查说明", "标定移动是否违规", "标定边缘相似度_v54", "标定灰度差_v54",
                "本次成绩_cm", "本次成绩_m", "本次成绩_显示",
                "距离测量帧", "距离测量使用脚", "距离测量起点cm", "距离测量终点cm",
            ]
            quality_cols = [c for c in quality_cols if c in kf.columns]
            detail_df = detail_df.merge(kf[quality_cols], on="视频名", how="left")
    except Exception as e:
        print(f"⚠️ 关键帧质量信息合并失败，已跳过: {e}")

    # 给每个阶段直接生成可读的动作修改建议。
    stage_advice_list = []
    for _, advice_row in detail_df.iterrows():
        advices = []
        for metric in CORE_METRICS:
            diff = advice_row.get(f"{metric}_差值", np.nan)
            abs_diff = advice_row.get(f"{metric}_绝对差", np.nan)
            advice = build_single_stage_advice(advice_row.get("阶段", ""), metric, diff, abs_diff)
            if advice:
                advices.append(advice)
        # 加入根据关键帧间隔得到的节奏建议，例如“一摆就跳”。
        for timing_advice in build_timing_stage_advice(advice_row):
            if timing_advice not in advices:
                advices.append(timing_advice)

        # 加入常见立定跳远错误建议。
        for common_item in build_common_error_stage_advice(advice_row):
            common_advice = common_item.get("动作修改建议", "")
            if common_advice and common_advice not in advices:
                advices.append(common_advice)

        # 如果该阶段没有触发明显问题，也不要让报告空着。
        # 这类文本是“无明显问题提示”，不是负面动作建议。
        if len(advices) == 0:
            advices.append(build_no_problem_stage_text(advice_row.get("阶段", "")))

        stage_advice_list.append("；".join(advices))
    detail_df["动作修改建议"] = stage_advice_list

    # v41：用户版不再保存“对比输出”CSV。
    # 之前 v40 不创建 output/对比输出，但这里仍写 CSV，导致分析失败。
    if not USER_ONLY_OUTPUT:
        ensure_dir(output_dir)
        detail_path = os.path.join(output_dir, "01_普通动作_vs_标准动作_阶段差异明细.csv")
        detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig", float_format="%.2f")
    else:
        detail_path = None

    summary_rows = []
    for video_name, g in detail_df.groupby("视频名"):
        row = {
            "视频名": video_name,
            "阶段数": len(g),
            "核心指标加权平均绝对差": float(np.nanmean(g["核心指标加权平均绝对差"])) if "核心指标加权平均绝对差" in g else np.nan,
        }
        for m in CORE_METRICS:
            col = f"{m}_绝对差"
            if col in g.columns:
                row[f"{m}_平均绝对差"] = float(np.nanmean(g[col]))

        core_mae = row.get("核心指标加权平均绝对差", np.nan)
        if pd.isna(core_mae):
            advice = "这条视频数据不够完整，建议先检查关键帧是否识别正确"
        elif core_mae <= 8:
            advice = "整体动作和标准比较接近，保持当前动作即可"
        elif core_mae <= 15:
            advice = "动作和标准有一些差距，建议重点看下面的分阶段建议"
        else:
            advice = "动作和标准差距比较明显，建议从下蹲、起跳、腾空和落地几个环节逐项改进"

        risk_notes = []
        for risk_col in ["疑似手撑地", "落地人物是否出画"]:
            if risk_col in g.columns:
                vals = set(str(x) for x in g[risk_col].dropna().unique())
                if "是" in vals or "True" in vals:
                    risk_notes.append(risk_col)
        if "落地可靠性" in g.columns:
            vals = set(str(x) for x in g["落地可靠性"].dropna().unique())
            if any(v in vals for v in ["低", "低_人物出画"]):
                risk_notes.append("落地可靠性低")
        if "起跳线检查是否建议重测" in g.columns:
            vals = set(str(x) for x in g["起跳线检查是否建议重测"].dropna().unique())
            if "是" in vals:
                risk_notes.append("起跳位置明显偏离0cm")

        timing_notes = []
        fps_vals = pd.to_numeric(g["视频FPS"], errors="coerce").dropna() if "视频FPS" in g.columns else pd.Series(dtype=float)
        fps_val = float(fps_vals.iloc[0]) if len(fps_vals) > 0 and float(fps_vals.iloc[0]) > 1 else 30.0

        # 预摆到下蹲间隔短在真实跳跃中很常见，不再单独作为负面提示。
        if "起跳与下蹲间隔帧数" in g.columns:
            v = pd.to_numeric(g["起跳与下蹲间隔帧数"], errors="coerce").dropna()
            if len(v) > 0 and float(v.min()) / fps_val < 0.12:
                timing_notes.append("下蹲后马上起跳，最低点停留偏短")
        if "预摆与起跳间隔帧数" in g.columns:
            v = pd.to_numeric(g["预摆与起跳间隔帧数"], errors="coerce").dropna()
            if len(v) > 0 and float(v.min()) / fps_val < 0.25:
                timing_notes.append("预摆到起跳整体节奏偏急")

        summary_advice = advice
        if timing_notes:
            summary_advice += "；动作节奏提示：" + "、".join(dict.fromkeys(timing_notes))
        if risk_notes:
            summary_advice += "；另外，这条视频可能存在识别或拍摄问题：" + "、".join(risk_notes)
        row["综合建议"] = summary_advice
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    if not USER_ONLY_OUTPUT:
        ensure_dir(output_dir)
        summary_path = os.path.join(output_dir, "02_普通动作_vs_标准动作_视频汇总.csv")
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig", float_format="%.2f")
        suggestion_path, suggestion_txt_path = build_action_suggestion_outputs(detail_df, output_dir)
    else:
        summary_path = None
        suggestion_path = None
        suggestion_txt_path = None

    user_report_paths = build_user_report_outputs(detail_df, output_dir)

    if not USER_ONLY_OUTPUT:
        print(f"✅ 阶段差异明细: {detail_path}")
        print(f"✅ 视频汇总: {summary_path}")
        print(f"✅ 动作修改建议CSV: {suggestion_path}")
        print(f"✅ 动作修改建议TXT: {suggestion_txt_path}")

    print("✅ 用户版动作分析报告:")
    for p in user_report_paths:
        print(f"   {p}")
    return detail_path, summary_path


# ============================================================
# 6. 读取模型逐帧角度 CSV
# ============================================================

def load_auto_frame_csvs(frame_csv_dir: str) -> pd.DataFrame:
    if not frame_csv_dir or not os.path.isdir(frame_csv_dir):
        raise FileNotFoundError(f"找不到逐帧角度 CSV 文件夹: {frame_csv_dir}")

    paths = []
    for pattern in ["*.csv", "**/*.csv"]:
        paths.extend(glob.glob(os.path.join(frame_csv_dir, pattern), recursive=True))
    paths = sorted(list(set(paths)))
    if not paths:
        raise FileNotFoundError(f"文件夹中没有 CSV: {frame_csv_dir}")

    frames = []
    for p in paths:
        try:
            df = read_csv_smart(p)
            if "视频名" not in df.columns:
                base = os.path.basename(p)
                video_name = base.replace("_逐帧角度.csv", "")
                df.insert(0, "视频名", video_name)
            df["来源逐帧CSV"] = p
            frames.append(df)
        except Exception as e:
            print(f"⚠️ 读取逐帧角度 CSV 失败，跳过: {p}, 原因: {e}")

    if not frames:
        raise RuntimeError("没有成功读取任何逐帧角度 CSV。")

    auto = pd.concat(frames, ignore_index=True)
    auto["视频名"] = auto["视频名"].apply(normalize_video_name)
    if "frame" not in auto.columns:
        raise ValueError("模型逐帧角度 CSV 缺少 frame 列。")
    auto["frame"] = pd.to_numeric(auto["frame"], errors="coerce").astype("Int64")
    return auto


# ============================================================
# 7. 人工标注 vs 模型逐帧角度对比
# ============================================================

def prepare_manual_label_df(label_csv: str, auto_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    labels = read_csv_smart(label_csv).copy()

    frame_col = find_column_by_alias(labels, ["frame", "帧", "帧号", "帧编号", "frame_id", "Frame"])
    if frame_col is None:
        raise ValueError("人工标注 CSV 中找不到帧号列。请确保有 frame/帧号 之类的列。")
    labels["frame"] = pd.to_numeric(labels[frame_col], errors="coerce").astype("Int64")

    video_col = find_column_by_alias(labels, ["视频名", "video", "video_name", "文件名", "filename"])
    if video_col is not None:
        labels["视频名"] = labels[video_col].apply(normalize_video_name)
    else:
        unique_videos = auto_df["视频名"].dropna().unique()
        if len(unique_videos) == 1:
            labels["视频名"] = unique_videos[0]
            print(f"ℹ️ 人工标注 CSV 无视频名列，自动按唯一视频匹配: {unique_videos[0]}")
        else:
            raise ValueError(
                "人工标注 CSV 没有视频名列，但模型逐帧数据包含多个视频，无法只按 frame 匹配。"
                "请给人工标注 CSV 增加“视频名”列。"
            )

    manual_map = {}
    for metric, aliases in MANUAL_ANGLE_ALIASES.items():
        col = find_column_by_alias(labels, aliases)
        if col is not None:
            manual_map[metric] = col

    if not manual_map:
        raise ValueError(
            "人工标注 CSV 中没有识别到角度列。请把人工角度列命名为：人工膝角、人工髋角、人工躯干前倾，"
            "或者在 MANUAL_ANGLE_ALIASES 中添加你的列名。"
        )

    out_cols = ["视频名", "frame"]
    for metric, col in manual_map.items():
        new_col = f"人工_{metric}"
        labels[new_col] = pd.to_numeric(labels[col], errors="coerce")
        out_cols.append(new_col)
    return labels[out_cols].copy(), manual_map


def compare_manual_labels(label_csv: str, auto_frame_csv_dir: str, output_dir: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    print("\n" + "=" * 60)
    print("人工标注 vs 模型逐帧角度")
    print("=" * 60)

    if not label_csv or not os.path.exists(label_csv):
        print(f"⚠️ 未找到人工标注 CSV，跳过人工标注对比: {label_csv}")
        return None, None, None

    try:
        auto = load_auto_frame_csvs(auto_frame_csv_dir)
    except Exception as e:
        print(f"❌ 读取模型逐帧角度 CSV 失败: {e}")
        return None, None, None

    try:
        labels, manual_map = prepare_manual_label_df(label_csv, auto)
    except Exception as e:
        print(f"❌ 人工标注 CSV 准备失败: {e}")
        return None, None, None

    print("识别到人工角度列：")
    for metric, col in manual_map.items():
        print(f"  {metric} <- {col}")

    model_cols = ["视频名", "frame", "阶段", "是否关键帧", "关键帧类型"]
    for metric in manual_map.keys():
        if metric in auto.columns:
            model_cols.append(metric)
        else:
            print(f"⚠️ 模型逐帧 CSV 缺少指标列，跳过: {metric}")
    model_cols = [c for c in model_cols if c in auto.columns]
    auto_small = auto[model_cols].copy()

    merged = labels.merge(auto_small, on=["视频名", "frame"], how="left", suffixes=("_人工", "_模型"))

    compared_metrics = []
    for metric in manual_map.keys():
        manual_col = f"人工_{metric}"
        model_col = metric
        if manual_col not in merged.columns or model_col not in merged.columns:
            continue
        merged[f"模型_{metric}"] = pd.to_numeric(merged[model_col], errors="coerce")
        merged[f"{metric}_误差"] = merged[f"模型_{metric}"] - pd.to_numeric(merged[manual_col], errors="coerce")
        merged[f"{metric}_绝对误差"] = merged[f"{metric}_误差"].abs()
        compared_metrics.append(metric)

    detail_path = os.path.join(output_dir, "03_人工标注_vs_模型逐帧角度_明细.csv")
    merged.to_csv(detail_path, index=False, encoding="utf-8-sig", float_format="%.2f")

    stat_rows = []
    for metric in compared_metrics:
        abs_col = f"{metric}_绝对误差"
        err_col = f"{metric}_误差"
        vals = pd.to_numeric(merged[abs_col], errors="coerce").dropna()
        err_vals = pd.to_numeric(merged[err_col], errors="coerce").dropna()
        if len(vals) == 0:
            row = {
                "指标": metric, "有效对比帧数": 0,
                "MAE平均绝对误差": np.nan, "RMSE均方根误差": np.nan,
                "中位绝对误差": np.nan, "最大绝对误差": np.nan,
                "误差<=5°比例": np.nan, "误差<=10°比例": np.nan, "误差<=15°比例": np.nan,
                "建议": "无数据",
            }
        else:
            mae = float(vals.mean())
            rmse = float(np.sqrt(np.nanmean(np.square(err_vals))))
            row = {
                "指标": metric,
                "有效对比帧数": int(len(vals)),
                "MAE平均绝对误差": mae,
                "RMSE均方根误差": rmse,
                "中位绝对误差": float(vals.median()),
                "最大绝对误差": float(vals.max()),
                "误差<=5°比例": float((vals <= 5).mean()),
                "误差<=10°比例": float((vals <= 10).mean()),
                "误差<=15°比例": float((vals <= 15).mean()),
                "建议": judgement_for_angle_mae(mae) if get_metric_unit(metric) == "度" else "像素指标，仅作相对参考",
            }
        stat_rows.append(row)

    stats_df = pd.DataFrame(stat_rows)
    stats_path = os.path.join(output_dir, "04_人工标注_vs_模型逐帧角度_误差统计.csv")
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig", float_format="%.2f")

    top_rows = []
    for metric in compared_metrics:
        abs_col = f"{metric}_绝对误差"
        if abs_col not in merged.columns:
            continue
        cols = ["视频名", "frame", "阶段", "是否关键帧", "关键帧类型", f"人工_{metric}", f"模型_{metric}", f"{metric}_误差", abs_col]
        cols = [c for c in cols if c in merged.columns]
        tmp = merged[cols].copy()
        tmp["指标"] = metric
        tmp = tmp.rename(columns={abs_col: "绝对误差"})
        top_rows.append(tmp)

    if top_rows:
        top_df = pd.concat(top_rows, ignore_index=True).sort_values("绝对误差", ascending=False).head(100)
    else:
        top_df = pd.DataFrame()

    top_path = os.path.join(output_dir, "05_人工标注_vs_模型逐帧角度_异常帧TOP100.csv")
    top_df.to_csv(top_path, index=False, encoding="utf-8-sig", float_format="%.2f")

    print(f"✅ 人工对比明细: {detail_path}")
    print(f"✅ 误差统计: {stats_path}")
    print(f"✅ 异常帧TOP100: {top_path}")
    return detail_path, stats_path, top_path




# ============================================================
# 自动对比入口：普通视频跑完后，自动读取本次输出的普通 CSV，再和标准 CSV / 人工标注 CSV 对比
# ============================================================

def cleanup_user_only_csv_outputs():
    """
    v40 用户版不保留旧输出结构，只保留每次测试独立结果文件夹。
    会删除旧空目录：
    - output/普通动作关键帧图片
    - output/用户版报告
    """
    if not USER_ONLY_OUTPUT:
        return

    # 删除普通输出根目录下的 CSV
    for path in [
        OUTPUT_CSV,
        OUTPUT_KEYFRAME_CSV,
        os.path.join(OUTPUT_DIR, "普通动作阶段均值.csv"),
        os.path.join(OUTPUT_DIR, "普通动作关键帧索引.csv"),
    ]:
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass

    # 删除调试 CSV 目录和旧的用户版空目录。
    # 现在正式结果都在 output/时间_立定跳远/ 内。
    for d in [FRAME_ANGLE_CSV_DIR, KEYFRAME_ANNOTATION_DIR, COMPARE_OUTPUT_DIR, KEYFRAME_IMAGE_DIR, USER_REPORT_DIR]:
        try:
            if d and os.path.isdir(d):
                shutil.rmtree(d)
        except Exception:
            pass




def run_auto_compare_after_normal(normal_stage_df=None, keyframe_df=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # v40：用户版不创建旧的“对比输出”目录。
    if not USER_ONLY_OUTPUT:
        ensure_dir(COMPARE_OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("开始生成用户版动作分析报告")
    print(f"标准动作CSV: {STANDARD_STAGE_CSV}")
    print(f"用户版结果目录: {OUTPUT_DIR}\\时间_立定跳远")
    print("=" * 60)

    compare_stage_csvs(
        standard_csv=STANDARD_STAGE_CSV,
        normal_csv=NORMAL_STAGE_CSV,
        keyframe_csv=NORMAL_KEYFRAME_CSV,
        output_dir=COMPARE_OUTPUT_DIR,
        normal_df=normal_stage_df,
        keyframe_df=keyframe_df,
    )

    # 用户版不再做人工标注 CSV 对比，也不保留任何 CSV 调试文件。
    cleanup_user_only_csv_outputs()

    print("\n" + "=" * 60)
    print("✅ 用户版分析完成")
    print("建议查看：")
    print(f"1. 结果文件夹: {OUTPUT_DIR}\\时间_立定跳远")
    print(f"2. 每次测试独立文件夹: {OUTPUT_DIR}\\时间_立定跳远")
    print("=" * 60)



def main():
    normal_stage_df, keyframe_df = run_normal_processing()
    if normal_stage_df is not None:
        run_auto_compare_after_normal(normal_stage_df=normal_stage_df, keyframe_df=keyframe_df)
    else:
        print("⚠️ 普通视频处理没有得到有效结果，已跳过自动对比。")



if __name__ == "__main__":
    main()
