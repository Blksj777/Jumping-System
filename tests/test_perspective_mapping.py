# -*- coding: utf-8 -*-
"""Geometry-only tests for AprilTag image-to-mat distance mapping."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PROJECT_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import distance_meter as dm


class PerspectiveMappingTests(unittest.TestCase):
    def setUp(self):
        self.known_cm = 270.0
        self.mat_width = float(dm.VIRTUAL_MAT_WIDTH)

        # Deliberately strong perspective: the far line is shorter and shifted.
        self.zero_left = np.array([1120.0, 650.0], dtype=np.float32)
        self.zero_right = np.array([980.0, 510.0], dtype=np.float32)
        self.known_left = np.array([120.0, 620.0], dtype=np.float32)
        self.known_right = np.array([250.0, 535.0], dtype=np.float32)

        self.cfg = {
            "known_distance_cm": self.known_cm,
            "zero_line": {
                "left": {"x": float(self.zero_left[0]), "y": float(self.zero_left[1])},
                "right": {"x": float(self.zero_right[0]), "y": float(self.zero_right[1])},
            },
            "known_line": {
                "distance_cm": self.known_cm,
                "left": {"x": float(self.known_left[0]), "y": float(self.known_left[1])},
                "right": {"x": float(self.known_right[0]), "y": float(self.known_right[1])},
            },
            "mat_polygon": [
                {"x": float(self.zero_left[0]), "y": float(self.zero_left[1])},
                {"x": float(self.zero_right[0]), "y": float(self.zero_right[1])},
                {"x": float(self.known_right[0]), "y": float(self.known_right[1])},
                {"x": float(self.known_left[0]), "y": float(self.known_left[1])},
            ],
        }

        self.image_quad = np.array(
            [self.zero_left, self.zero_right, self.known_left, self.known_right],
            dtype=np.float32,
        )
        self.mat_quad = np.array(
            [[0.0, 0.0], [0.0, self.mat_width], [self.known_cm, 0.0], [self.known_cm, self.mat_width]],
            dtype=np.float32,
        )
        self.mat_to_image = cv2.getPerspectiveTransform(self.mat_quad, self.image_quad)

    def image_point_for(self, distance_cm, lateral_cm):
        p = np.array([[[float(distance_cm), float(lateral_cm)]]], dtype=np.float32)
        return cv2.perspectiveTransform(p, self.mat_to_image)[0, 0]

    def test_homography_recovers_all_30cm_checkpoints(self):
        image_to_mat, mode = dm._build_homography_from_lines(self.cfg, self.known_cm)
        self.assertIsNotNone(image_to_mat)
        self.assertEqual(mode, "normal")

        for distance_cm in range(0, 271, 30):
            for lateral_cm in (0.0, self.mat_width * 0.5, self.mat_width):
                x, y = self.image_point_for(distance_cm, lateral_cm)
                measured_cm, measured_lateral = dm._perspective_transform_point(image_to_mat, x, y)
                self.assertAlmostEqual(measured_cm, float(distance_cm), delta=0.02)
                self.assertAlmostEqual(measured_lateral, float(lateral_cm), delta=0.02)

    def test_image_axis_projection_is_not_perspective_invariant(self):
        zero_center = (self.zero_left + self.zero_right) * 0.5
        known_center = (self.known_left + self.known_right) * 0.5
        point = self.image_point_for(135.0, self.mat_width * 0.5)
        axis_cm = dm._project_distance_cm_axis(point, zero_center, known_center, self.known_cm)
        self.assertGreater(abs(float(axis_cm) - 135.0), 3.0)


if __name__ == "__main__":
    unittest.main()
