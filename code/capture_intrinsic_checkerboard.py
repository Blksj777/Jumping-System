# -*- coding: utf-8 -*-
"""Capture C922 checkerboard frames through the same Web camera pipeline."""

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jumping_web_step1.web_backend import app as web_camera


PATTERN_SIZE = (9, 6)
CAPTURE_DIR = PROJECT_ROOT / "calibration" / "intrinsic_calibration" / "captures"


def main():
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    print("Close the Web jumping system before using this tool.")
    print("SPACE: save a valid checkerboard frame; ESC/Q: exit.")
    print(f"Output: {CAPTURE_DIR}")

    web_camera.ensure_camera_capture_running(restart=True)
    saved_count = len(list(CAPTURE_DIR.glob("checkerboard_*.jpg")))
    last_seq = -1
    status = "Waiting for camera..."

    try:
        while True:
            with web_camera.camera_frame_lock:
                jpg = web_camera.camera_latest_jpg
                seq = int(web_camera.camera_latest_seq or 0)
            if not jpg or seq == last_seq:
                key = cv2.waitKey(10) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                time.sleep(0.01)
                continue

            last_seq = seq
            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(
                gray,
                PATTERN_SIZE,
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )

            preview = frame.copy()
            if found:
                cv2.drawChessboardCorners(preview, PATTERN_SIZE, corners, found)
                status = "FOUND - press SPACE to save"
                color = (40, 220, 40)
            else:
                status = "NOT FOUND - move/tilt board slowly"
                color = (30, 80, 255)
            cv2.putText(preview, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            cv2.putText(
                preview,
                f"Saved: {saved_count}/25   SPACE=save   ESC/Q=exit",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("C922 intrinsic calibration capture - 1280x720", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key == 32:
                if not found:
                    print("Not saved: checkerboard was not detected.")
                    continue
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                path = CAPTURE_DIR / f"checkerboard_{timestamp}.jpg"
                path.write_bytes(jpg)
                saved_count += 1
                print(f"Saved {saved_count}: {path.name}")
    finally:
        try:
            web_camera.stop_active_camera_process("intrinsic checkerboard capture finished")
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
