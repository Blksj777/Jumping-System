# -*- coding: utf-8 -*-
"""Tests for immutable per-recording calibration binding."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PROJECT_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import analyzer_service
import distance_meter
import jumping_web_step1.web_backend.app as web_app


class RecordingCalibrationBindingTests(unittest.TestCase):
    def _make_bound_job(self, root: Path):
        calibration_id = "20260916_120000_001"
        snapshot_dir = root / "calibration" / "history" / calibration_id
        snapshot_dir.mkdir(parents=True)
        config_path = snapshot_dir / "mat_config.json"
        config_path.write_text(
            json.dumps({"calibration_id": calibration_id, "source_image": "empty_mat.jpg"}),
            encoding="utf-8",
        )
        (snapshot_dir / "empty_mat.jpg").write_bytes(b"bound-empty-mat")
        digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
        job = {
            "schema_version": "recording_calibration_binding_v1",
            "calibration_id": calibration_id,
            "bound_mat_config": str(config_path.relative_to(root)).replace("\\", "/"),
            "mat_config_sha256": digest,
        }
        return job, config_path

    def test_resolves_exact_history_config_and_detects_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job, config_path = self._make_bound_job(root)
            with mock.patch.object(analyzer_service, "PROJECT_ROOT", root), mock.patch.object(
                analyzer_service, "CALIBRATION_HISTORY_DIR", root / "calibration" / "history"
            ):
                self.assertEqual(analyzer_service.resolve_bound_calibration(job), config_path.resolve())
                config_path.write_text(
                    json.dumps({"calibration_id": job["calibration_id"], "source_image": "changed.jpg"}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    analyzer_service.resolve_bound_calibration(job)

    def test_empty_mat_resolution_prefers_bound_snapshot_sibling(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job, config_path = self._make_bound_job(root)
            resolved = distance_meter._infer_empty_mat_path(
                {"source_image": "empty_mat.jpg"}, str(config_path)
            )
            self.assertEqual(Path(resolved).resolve(), (config_path.parent / "empty_mat.jpg").resolve())

    def test_later_global_calibration_does_not_change_recording_binding(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jobs_dir = root / "recording_jobs"
            jobs_dir.mkdir(parents=True)
            current_config = root / "config" / "mat_config.json"
            current_config.parent.mkdir(parents=True)
            job_a, history_config_a = self._make_bound_job(root)
            current_config.write_bytes(history_config_a.read_bytes())
            current_cfg = json.loads(current_config.read_text(encoding="utf-8"))

            with mock.patch.object(web_app, "PROJECT_ROOT", root), mock.patch.object(
                web_app, "CALIBRATION_HISTORY_DIR", root / "calibration" / "history"
            ), mock.patch.object(web_app, "MAT_CONFIG_FILE", current_config), mock.patch.object(
                web_app, "RECORDING_JOBS_DIR", jobs_dir
            ):
                binding_a = web_app._build_recording_calibration_binding(current_cfg)

                # Simulate a later automatic calibration replacing the global config.
                current_config.write_text(
                    json.dumps({"calibration_id": "CALIBRATION_B", "source_image": "empty_mat.jpg"}),
                    encoding="utf-8",
                )
                video = root / "incoming_videos" / "jump_a.mp4"
                video.parent.mkdir(parents=True)
                video.write_bytes(b"video")
                manifest_path = web_app._save_recording_job_manifest(video, binding_a, 1.0)

            with mock.patch.object(analyzer_service, "PROJECT_ROOT", root), mock.patch.object(
                analyzer_service, "CALIBRATION_HISTORY_DIR", root / "calibration" / "history"
            ), mock.patch.object(analyzer_service, "RECORDING_JOBS_DIR", jobs_dir):
                loaded_job, loaded_path = analyzer_service.load_recording_job(video)
                resolved = analyzer_service.resolve_bound_calibration(loaded_job)

            self.assertEqual(loaded_path, manifest_path)
            self.assertEqual(resolved, history_config_a.resolve())
            self.assertNotEqual(resolved, current_config.resolve())

    def test_recording_can_start_while_previous_video_is_analyzing(self):
        previous_recording_active = web_app.recording_active
        previous_analysis_waiting = web_app.analysis_waiting
        web_app.recording_active = False
        web_app.analysis_waiting = True
        calibration = {"calibration_id": "CAL_A"}
        try:
            with mock.patch.object(
                web_app, "_validate_current_auto_calibration_for_recording",
                return_value=(True, "ok", calibration),
            ), mock.patch.object(web_app, "start_record_process") as start_record, mock.patch.object(
                web_app, "_analysis_queue_snapshot",
                return_value={"busy": True, "pending_count": 1},
            ):
                result = web_app.api_record_start()
            self.assertTrue(result["ok"])
            self.assertIn("开始录制", result["message"])
            start_record.assert_called_once_with(calibration_binding=calibration)
        finally:
            web_app.recording_active = previous_recording_active
            web_app.analysis_waiting = previous_analysis_waiting

    def test_analysis_queue_snapshot_counts_queued_and_in_progress_videos(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            incoming = root / "incoming_videos"
            input_dir = root / "input_videos"
            status_dir = root / "status"
            incoming.mkdir()
            input_dir.mkdir()
            status_dir.mkdir()
            (incoming / "queued.mp4").write_bytes(b"video")
            (incoming / "ignore.txt").write_text("not video", encoding="utf-8")
            (input_dir / "analyzing.mp4").write_bytes(b"video")
            (status_dir / "analysis_status.json").write_text(
                json.dumps({"state": "analyzing", "video_name": "analyzing.mp4"}),
                encoding="utf-8",
            )
            with mock.patch.object(web_app, "INCOMING_DIR", incoming), mock.patch.object(
                web_app, "INPUT_DIR", input_dir
            ), mock.patch.object(web_app, "STATUS_DIR", status_dir):
                state = web_app._analysis_queue_snapshot()
            self.assertTrue(state["busy"])
            self.assertEqual(state["queued_count"], 1)
            self.assertEqual(state["in_progress_count"], 1)
            self.assertEqual(state["pending_count"], 2)
            self.assertEqual(state["current_video"], "analyzing.mp4")


if __name__ == "__main__":
    unittest.main()
