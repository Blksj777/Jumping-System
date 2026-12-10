# -*- coding: utf-8 -*-
"""Geometry checks for HQ AprilTag capture registration."""

import unittest
from unittest import mock

import cv2
import numpy as np

import jumping_web_step1.web_backend.app as web_app


class HqCalibrationAlignmentTests(unittest.TestCase):
    def _scene_and_mapping(self):
        rng = np.random.default_rng(20260916)
        h, w = 540, 960
        source = np.full((h, w, 3), 220, dtype=np.uint8)
        for _ in range(220):
            x = int(rng.integers(15, w - 15))
            y = int(rng.integers(15, h - 15))
            radius = int(rng.integers(3, 13))
            color = tuple(int(v) for v in rng.integers(0, 190, size=3))
            cv2.circle(source, (x, y), radius, color, -1)
        for i in range(20):
            cv2.putText(
                source,
                f"TAG{i}",
                (20 + (i % 5) * 180, 45 + (i // 5) * 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (10, 10, 10),
                2,
            )

        expected = np.array(
            [[1.008, 0.006, 8.0], [-0.004, 1.004, 5.0], [0.000008, -0.000006, 1.0]],
            dtype=np.float64,
        )
        recording = cv2.warpPerspective(source, expected, (w, h), borderValue=(230, 230, 230))
        return source, recording, expected

    def test_orb_registration_recovers_hq_to_recording_mapping(self):
        source, recording, expected = self._scene_and_mapping()
        estimated, metrics = web_app._estimate_hq_to_recording_homography(source, recording)

        sample = np.float32([[[100, 100], [480, 270], [850, 430]]])
        expected_points = cv2.perspectiveTransform(sample, expected)
        actual_points = cv2.perspectiveTransform(sample, estimated)
        errors = np.linalg.norm(expected_points - actual_points, axis=2)
        self.assertLess(float(np.max(errors)), 1.5)
        self.assertTrue(metrics["passed"])
        self.assertGreaterEqual(metrics["inliers"], 12)
        self.assertLessEqual(metrics["median_reprojection_error_px"], 3.0)

    def test_hq_tag_corners_are_mapped_into_recording_coordinates(self):
        source, recording, expected = self._scene_and_mapping()
        high_res = cv2.resize(source, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        nominal_tag = np.float32([[180, 170], [250, 170], [250, 240], [180, 240]])
        det = {
            "source": "photo_1920x1080_15fps_copy",
            "img": high_res,
            "found": {0: nominal_tag * 2.0},
            "rejected_count": 0,
            "detect_debug": {},
        }
        with mock.patch.object(web_app, "DEFAULT_WIDTH", 960), mock.patch.object(
            web_app, "DEFAULT_HEIGHT", 540
        ):
            mapped = web_app._scale_detection_to_default_resolution_v63(
                det, recording_reference_img=recording
            )

        expected_tag = cv2.perspectiveTransform(nominal_tag.reshape(-1, 1, 2), expected).reshape(4, 2)
        errors = np.linalg.norm(np.asarray(mapped["found"][0]) - expected_tag, axis=1)
        self.assertLess(float(np.max(errors)), 1.5)
        self.assertEqual(mapped["img"].shape[:2], recording.shape[:2])
        self.assertTrue(mapped["cross_mode_alignment"]["passed"])


if __name__ == "__main__":
    unittest.main()
