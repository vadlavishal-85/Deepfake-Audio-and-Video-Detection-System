"""API and integration tests for Phase 8 video detection endpoint.

Most unit tests mock model inference / detector outputs for deterministic
verification of API status codes, error handling, partial failures, interval
reporting, and non-reloading behavior. ``test_14_real_pipeline_synthetic_mp4_smoke``
exercises the actual initialized EfficientNet-B0 checkpoint and YuNet ONNX
detector on a synthetic OpenCV ``mp4v`` clip (NOT real-world deepfake accuracy).
"""

from __future__ import annotations

import math
import tempfile
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.schemas import BatchFrameInferenceResult, FrameInferenceResult


def _create_synthetic_mp4_bytes(
    frame_count: int = 20,
    fps: float = 10.0,
    width: int = 160,
    height: int = 120,
) -> bytes:
    """Create a valid synthetic MP4 clip using OpenCV ``VideoWriter``."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "sample.mp4"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("Failed to open mp4v VideoWriter.")
        try:
            for idx in range(frame_count):
                frame = np.full((height, width, 3), (idx * 11) % 256, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()
        return path.read_bytes()


def _make_batch(frames: list[FrameInferenceResult]) -> BatchFrameInferenceResult:
    succeeded = sum(1 for f in frames if f.inference_status == "success")
    failed = len(frames) - succeeded
    crops = sum(1 for f in frames if f.input_source == "face_crop")
    fallbacks = len(frames) - crops
    return BatchFrameInferenceResult(
        model_name="EfficientNet-B0",
        device="cpu",
        class_mapping={"FAKE": 0, "REAL": 1},
        total_frames=len(frames),
        succeeded_count=succeeded,
        failed_count=failed,
        face_crop_count=crops,
        fallback_count=fallbacks,
        frames=frames,
    )


def _success_frame(idx: int, ts: float, fake_p: float, source: str = "face_crop") -> FrameInferenceResult:
    real_p = round(1.0 - fake_p, 8)
    label = "FAKE" if fake_p >= real_p else "REAL"
    return FrameInferenceResult(
        frame_index=idx,
        timestamp_seconds=ts,
        input_source=source,  # type: ignore[arg-type]
        face_detected=(source == "face_crop"),
        fake_probability=fake_p,
        real_probability=real_p,
        predicted_label=label,
        confidence=max(fake_p, real_p),
        inference_status="success",
        error=None,
    )


def _error_frame(idx: int, ts: float, error: str = "frame boom") -> FrameInferenceResult:
    return FrameInferenceResult(
        frame_index=idx,
        timestamp_seconds=ts,
        input_source="full_frame_fallback",
        face_detected=False,
        fake_probability=None,
        real_probability=None,
        predicted_label=None,
        confidence=None,
        inference_status="error",
        error=error,
    )


class TestDetectionApiPhase8(unittest.TestCase):
    """Test suite covering all Phase 8 detection API requirements."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.valid_mp4 = _create_synthetic_mp4_bytes()
        cls.client_ctx = TestClient(app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_ctx.__exit__(None, None, None)

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self.tmpdir.name)
        self.upload_settings = replace(settings, uploads_dir=self.upload_dir)
        self.upload_patch = patch("app.upload_service.settings", self.upload_settings)
        self.detect_patch = patch("app.detection_service.settings", self.upload_settings)
        self.upload_patch.start()
        self.detect_patch.start()

    def tearDown(self) -> None:
        self.detect_patch.stop()
        self.upload_patch.stop()
        self.tmpdir.cleanup()

    def _upload_valid_video(self, filename: str = "clip.mp4") -> dict:
        resp = self.client.post(
            "/api/v1/videos/upload",
            files={"file": (filename, self.valid_mp4, "video/mp4")},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        return resp.json()

    def test_01_02_07_10_successful_detection_and_intervals(self) -> None:
        uploaded = self._upload_valid_video()
        vid_id = uploaded["video_id"]

        controlled_batch = _make_batch(
            [
                _success_frame(0, 0.0, 0.85, "face_crop"),
                _success_frame(2, 0.2, 0.90, "face_crop"),
                _success_frame(4, 0.4, 0.20, "full_frame_fallback"),
                _success_frame(6, 0.6, 0.80, "face_crop"),
            ]
        )
        loader = app.state.model_loader
        with patch.object(loader, "predict_processed_frames", return_value=controlled_batch):
            resp = self.client.post(f"/api/v1/videos/{vid_id}/detect")

        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["video_id"], vid_id)
        self.assertEqual(body["aggregation_status"], "success")
        self.assertEqual(body["aggregation_method"], "average_real_probability")
        self.assertEqual(body["threshold"], 0.70)
        self.assertEqual(body["predicted_label"], "FAKE")
        stats = body["stats"]
        self.assertTrue(
            math.isclose(
                stats["average_real_probability"] + stats["average_fake_probability"],
                1.0,
                abs_tol=1e-4,
            )
        )
        self.assertAlmostEqual(body["confidence"], stats["average_fake_probability"], places=6)
        self.assertEqual(body["summary"]["total_sampled_frames"], 4)
        self.assertEqual(body["summary"]["successful_frames"], 4)
        self.assertEqual(body["summary"]["failed_frames"], 0)
        self.assertEqual(body["summary"]["successful_face_crop_frames"], 3)
        self.assertEqual(body["summary"]["successful_fallback_frames"], 1)
        self.assertGreaterEqual(len(body["estimated_suspicious_intervals"]), 1)
        self.assertEqual(body["localization_method"], "heuristic_frame_score_grouping")
        self.assertIn("not ground-truth-validated", body["localization_warning"].lower())
        self.assertIn("heuristic", body["message"].lower())
        self.assertIsNotNone(body["video_metadata"])
        # Never leak local paths
        self.assertNotIn(str(self.upload_dir), resp.text)

    def test_03_unknown_video_id_returns_404(self) -> None:
        unknown_id = uuid.uuid4().hex
        resp = self.client.post(f"/api/v1/videos/{unknown_id}/detect")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.json()["error_type"], "VideoNotFound")

    def test_04_malformed_video_id_returns_400(self) -> None:
        bad_ids = [
            "not-a-valid-id",
            "ABCDEF0123456789ABCDEF0123456789",  # uppercase rejected
            "012345",                             # too short
            "a" * 33,                             # too long
            "a" * 31 + "g",                       # non-hex char
        ]
        for bad_id in bad_ids:
            resp = self.client.post(f"/api/v1/videos/{bad_id}/detect")
            self.assertEqual(resp.status_code, 400, bad_id)
            self.assertEqual(resp.json()["error_type"], "InvalidVideoId")

    def test_05_deleted_uploaded_file_returns_404(self) -> None:
        uploaded = self._upload_valid_video()
        saved_path = self.upload_dir / uploaded["stored_filename"]
        saved_path.unlink()
        resp = self.client.post(f"/api/v1/videos/{uploaded['video_id']}/detect")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.json()["error_type"], "VideoNotFound")

    def test_06_unreadable_video_returns_422(self) -> None:
        corrupt_id = uuid.uuid4().hex
        corrupt_path = self.upload_dir / f"{corrupt_id}.mp4"
        corrupt_path.write_bytes(b"corrupt mp4 payload" * 50)
        resp = self.client.post(f"/api/v1/videos/{corrupt_id}/detect")
        self.assertEqual(resp.status_code, 422)
        self.assertEqual(resp.json()["error_type"], "VideoProcessingFailed")
        self.assertNotIn(str(self.upload_dir), resp.text)

    def test_08_partial_frame_failures_return_200_with_errors(self) -> None:
        uploaded = self._upload_valid_video()
        controlled_batch = _make_batch(
            [
                _success_frame(0, 0.0, 0.15, "face_crop"),
                _error_frame(5, 0.5, "Corrupt frame tensor"),
                _success_frame(10, 1.0, 0.25, "face_crop"),
            ]
        )
        with patch.object(app.state.model_loader, "predict_processed_frames", return_value=controlled_batch):
            resp = self.client.post(f"/api/v1/videos/{uploaded['video_id']}/detect")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["aggregation_status"], "partial")
        self.assertEqual(body["predicted_label"], "REAL")  # avg real = 0.80 >= 0.70
        self.assertEqual(body["summary"]["successful_frames"], 2)
        self.assertEqual(body["summary"]["failed_frames"], 1)
        self.assertEqual(len(body["failed_errors"]), 1)
        self.assertEqual(body["failed_errors"][0]["frame_index"], 5)

    def test_09_all_frames_failed_returns_422_without_label(self) -> None:
        uploaded = self._upload_valid_video()
        controlled_batch = _make_batch(
            [
                _error_frame(0, 0.0, "fail-0"),
                _error_frame(10, 1.0, "fail-1"),
            ]
        )
        with patch.object(app.state.model_loader, "predict_processed_frames", return_value=controlled_batch):
            resp = self.client.post(f"/api/v1/videos/{uploaded['video_id']}/detect")
        self.assertEqual(resp.status_code, 422)
        body = resp.json()
        self.assertEqual(body["aggregation_status"], "failed")
        self.assertIsNone(body["predicted_label"])
        self.assertIsNone(body["confidence"])
        self.assertIsNone(body["stats"])
        self.assertEqual(body["summary"]["failed_frames"], 2)
        self.assertEqual(len(body["failed_errors"]), 2)

    def test_11_and_12_repeated_detection_no_reload_and_file_preserved(self) -> None:
        uploaded = self._upload_valid_video()
        vid_id = uploaded["video_id"]
        saved_path = self.upload_dir / uploaded["stored_filename"]
        original_size = saved_path.stat().st_size

        controlled_batch = _make_batch([_success_frame(0, 0.0, 0.10, "face_crop")])
        with (
            patch.object(app.state.model_loader, "load_model", side_effect=AssertionError("Must not reload model")),
            patch.object(
                app.state.video_processor,
                "initialize_face_detector",
                side_effect=AssertionError("Must not reload YuNet"),
            ),
            patch.object(app.state.model_loader, "predict_processed_frames", return_value=controlled_batch),
        ):
            r1 = self.client.post(f"/api/v1/videos/{vid_id}/detect")
            r2 = self.client.post(f"/api/v1/videos/{vid_id}/detect")

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(saved_path.is_file())
        self.assertEqual(saved_path.stat().st_size, original_size)

    def test_13_unexpected_pipeline_failure_returns_safe_500(self) -> None:
        uploaded = self._upload_valid_video()
        with patch(
            "app.detection_service.run_video_pipeline",
            side_effect=RuntimeError("SECRET_INTERNAL_TRACE /abs/path/secret.pth"),
        ):
            resp = self.client.post(f"/api/v1/videos/{uploaded['video_id']}/detect")
        self.assertEqual(resp.status_code, 500)
        body = resp.json()
        self.assertEqual(body["error_type"], "DetectionInternalError")
        self.assertNotIn("SECRET_INTERNAL_TRACE", resp.text)
        self.assertNotIn("/abs/path", resp.text)

    def test_14_real_pipeline_synthetic_mp4_smoke(self) -> None:
        """Real initialized EfficientNet-B0 + real YuNet ONNX on a synthetic MP4.

        Validates end-to-end API wiring only — does NOT validate real-world
        deepfake detection accuracy.
        """
        uploaded = self._upload_valid_video("smoke.mp4")
        vid_id = uploaded["video_id"]
        resp = self.client.post(f"/api/v1/videos/{vid_id}/detect")
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["video_id"], vid_id)
        self.assertEqual(body["aggregation_status"], "success")
        self.assertIn(body["predicted_label"], ("FAKE", "REAL"))
        self.assertEqual(body["summary"]["total_sampled_frames"], 10)
        self.assertEqual(body["summary"]["successful_frames"], 10)
        self.assertEqual(body["summary"]["failed_frames"], 0)
        stats = body["stats"]
        self.assertTrue(
            math.isclose(
                stats["average_real_probability"] + stats["average_fake_probability"],
                1.0,
                abs_tol=1e-4,
            )
        )
        # Uploaded file persists after detection
        self.assertTrue((self.upload_dir / uploaded["stored_filename"]).is_file())

    def test_15_root_and_health_endpoints_functional(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertTrue(r_root.json()["inference_enabled"])

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        body = r_health.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertTrue(body["face_detector_initialized"])
        self.assertTrue(body["detection_endpoint_registered"])
        self.assertTrue(body["inference_enabled"])


if __name__ == "__main__":
    unittest.main()
