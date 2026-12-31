"""Phase 9 backend integration, concurrency, resource, and readiness tests.

Tests cover:
- A. Full upload -> detect -> repeat workflow and state preservation
- B. Deterministic concurrency serialization and lock release on exceptions
- C. Failure handling (truncated/unreadable video, uninitialized components)
- D. Resource cleanup (VideoCapture release on errors, failed upload cleanup)
- E. Health/readiness accuracy when model or YuNet is unavailable
- F. OpenAPI and error-response contract consistency

Note: Concurrency and failure-injection tests use mocks and synchronization
primitives (Events/Locks) rather than arbitrary sleeps. The full workflow test
uses a synthetic OpenCV MP4 clip with real initialized components and does NOT
claim real-world deepfake detection accuracy.
"""

from __future__ import annotations

import concurrent.futures
import math
import tempfile
import threading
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
from app.schemas import ErrorResponse, VideoPredictionResult
from app.video_processor import VideoProcessingError, sample_video_frames


def _create_synthetic_mp4_bytes(
    frame_count: int = 20,
    fps: float = 10.0,
    width: int = 160,
    height: int = 120,
) -> bytes:
    """Create a valid synthetic MP4 clip using OpenCV ``VideoWriter``."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "integration.mp4"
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
                frame = np.full((height, width, 3), (idx * 13) % 256, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()
        return path.read_bytes()


class TestBackendReliabilityPhase9(unittest.TestCase):
    """Integration and reliability regression suite for Phase 9."""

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
        self.test_settings = replace(settings, uploads_dir=self.upload_dir)
        self.upload_patch = patch("app.upload_service.settings", self.test_settings)
        self.detect_patch = patch("app.detection_service.settings", self.test_settings)
        self.upload_patch.start()
        self.detect_patch.start()

    def tearDown(self) -> None:
        self.detect_patch.stop()
        self.upload_patch.stop()
        self.tmpdir.cleanup()

    def _upload_valid_mp4(self, name: str = "sample.mp4") -> dict:
        resp = self.client.post(
            "/api/v1/videos/upload",
            files={"file": (name, self.valid_mp4, "video/mp4")},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        return resp.json()

    # --- A. Complete API workflow ---

    def test_01_full_upload_detect_repeat_workflow(self) -> None:
        uploaded = self._upload_valid_mp4("workflow.mp4")
        video_id = uploaded["video_id"]
        saved_path = self.upload_dir / uploaded["stored_filename"]
        self.assertTrue(saved_path.is_file())

        r1 = self.client.post(f"/api/v1/videos/{video_id}/detect")
        self.assertEqual(r1.status_code, 200, r1.text)
        parsed1 = VideoPredictionResult.model_validate(r1.json())
        self.assertEqual(parsed1.video_id, video_id)
        self.assertEqual(parsed1.aggregation_status, "success")
        self.assertEqual(parsed1.threshold, 0.70)
        self.assertIsNotNone(parsed1.stats)
        self.assertTrue(
            math.isclose(
                parsed1.stats.average_real_probability + parsed1.stats.average_fake_probability,
                1.0,
                abs_tol=1e-4,
            )
        )
        self.assertTrue(saved_path.is_file())

        # Second detection on the exact same video must produce consistent indices & state
        r2 = self.client.post(f"/api/v1/videos/{video_id}/detect")
        self.assertEqual(r2.status_code, 200, r2.text)
        parsed2 = VideoPredictionResult.model_validate(r2.json())
        self.assertEqual(
            [f.frame_index for f in parsed1.frames],
            [f.frame_index for f in parsed2.frames],
        )
        self.assertEqual(
            [f.timestamp_seconds for f in parsed1.frames],
            [f.timestamp_seconds for f in parsed2.frames],
        )
        self.assertEqual(parsed1.predicted_label, parsed2.predicted_label)
        self.assertTrue(saved_path.is_file())

    # --- B. Concurrency and inference locking ---

    def test_02_concurrent_detection_requests_serialized_by_lock(self) -> None:
        uploaded = self._upload_valid_mp4("concurrent.mp4")
        vid_id = uploaded["video_id"]

        state_lock = threading.Lock()
        active = 0
        max_active = 0
        first_entered = threading.Event()
        allow_first_exit = threading.Event()

        def controlled_pipeline(*args, **kwargs) -> VideoPredictionResult:
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
                is_first = not first_entered.is_set()
                if is_first:
                    first_entered.set()
            try:
                if is_first:
                    # Wait deterministically until the test confirms thread 1 holds the lock
                    # and then releases it (no arbitrary sleep).
                    assert allow_first_exit.wait(timeout=5.0)
                return VideoPredictionResult.model_validate(
                    {
                        "aggregation_status": "success",
                        "aggregation_method": "average_real_probability",
                        "threshold": 0.70,
                        "predicted_label": "REAL",
                        "confidence": 0.80,
                        "stats": {
                            "average_real_probability": 0.80,
                            "average_fake_probability": 0.20,
                            "min_real_probability": 0.80,
                            "max_real_probability": 0.80,
                        },
                        "summary": {
                            "total_sampled_frames": 1,
                            "successful_frames": 1,
                            "failed_frames": 0,
                            "successful_face_crop_frames": 1,
                            "successful_fallback_frames": 0,
                        },
                        "failed_errors": [],
                        "frames": [],
                        "estimated_suspicious_intervals": [],
                        "localization_method": "heuristic_frame_score_grouping",
                        "localization_warning": "Estimated suspicious intervals; not ground-truth-validated.",
                    }
                )
            finally:
                with state_lock:
                    active -= 1

        with patch("app.detection_service.run_video_pipeline", side_effect=controlled_pipeline):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut1 = pool.submit(self.client.post, f"/api/v1/videos/{vid_id}/detect")
                self.assertTrue(first_entered.wait(timeout=5.0))
                # Submit second request while first holds app.state.inference_lock
                fut2 = pool.submit(self.client.post, f"/api/v1/videos/{vid_id}/detect")
                # Confirm lock is actively held before releasing first call
                self.assertTrue(app.state.inference_lock.locked())
                allow_first_exit.set()
                resp1 = fut1.result(timeout=5.0)
                resp2 = fut2.result(timeout=5.0)

        self.assertEqual(resp1.status_code, 200)
        self.assertEqual(resp2.status_code, 200)
        self.assertEqual(max_active, 1)
        self.assertFalse(app.state.inference_lock.locked())

    def test_03_lock_released_after_exception_and_next_request_succeeds(self) -> None:
        uploaded = self._upload_valid_mp4("lock_recovery.mp4")
        vid_id = uploaded["video_id"]

        with patch(
            "app.detection_service.run_video_pipeline",
            side_effect=RuntimeError("internal failure"),
        ):
            r_err = self.client.post(f"/api/v1/videos/{vid_id}/detect")
        self.assertEqual(r_err.status_code, 500)
        self.assertFalse(app.state.inference_lock.locked())

        # Subsequent request must succeed cleanly without deadlock
        r_ok = self.client.post(f"/api/v1/videos/{vid_id}/detect")
        self.assertEqual(r_ok.status_code, 200)
        self.assertFalse(app.state.inference_lock.locked())

    # --- C. Failure handling ---

    def test_04_truncated_mp4_rejected_without_leakage(self) -> None:
        truncated = self.valid_mp4[: max(1, len(self.valid_mp4) // 4)]
        r_up = self.client.post(
            "/api/v1/videos/upload",
            files={"file": ("truncated.mp4", truncated, "video/mp4")},
        )
        self.assertEqual(r_up.status_code, 400)
        self.assertEqual(list(self.upload_dir.iterdir()), [])
        self.assertNotIn(str(self.upload_dir), r_up.text)

        # Also test detection directly if a truncated file somehow exists on disk
        bad_id = uuid.uuid4().hex
        (self.upload_dir / f"{bad_id}.mp4").write_bytes(truncated)
        r_det = self.client.post(f"/api/v1/videos/{bad_id}/detect")
        self.assertEqual(r_det.status_code, 422)
        ErrorResponse.model_validate(r_det.json())
        self.assertNotIn(str(self.upload_dir), r_det.text)

    def test_05_uninitialized_components_return_safe_500(self) -> None:
        uploaded = self._upload_valid_mp4("not_ready.mp4")
        vid_id = uploaded["video_id"]

        orig_loader = app.state.model_loader
        orig_processor = app.state.video_processor
        try:
            app.state.model_loader = None
            r1 = self.client.post(f"/api/v1/videos/{vid_id}/detect")
            self.assertEqual(r1.status_code, 500)
            self.assertEqual(r1.json()["error_type"], "ModelNotReady")

            app.state.model_loader = orig_loader
            app.state.video_processor = None
            r2 = self.client.post(f"/api/v1/videos/{vid_id}/detect")
            self.assertEqual(r2.status_code, 500)
            self.assertEqual(r2.json()["error_type"], "FaceDetectorNotReady")
        finally:
            app.state.model_loader = orig_loader
            app.state.video_processor = orig_processor

    # --- D. Resource cleanup ---

    def test_06_videocapture_released_on_sampling_exception(self) -> None:
        video_path = self.upload_dir / "cleanup_mid_read.mp4"
        video_path.write_bytes(self.valid_mp4)

        release_calls = 0
        real_capture = cv2.VideoCapture
        call_index = 0

        class FailingReadCapture:
            def __init__(self, *args, **kwargs) -> None:
                nonlocal call_index
                call_index += 1
                self._instance_num = call_index
                self._cap = real_capture(*args, **kwargs)

            def read(self):
                # Allow inspect_video_metadata() (instance 1) to succeed,
                # then fail during sample_video_frames() (instance 2).
                if self._instance_num >= 2:
                    raise RuntimeError("simulated decode crash")
                return self._cap.read()

            def release(self) -> None:
                nonlocal release_calls
                release_calls += 1
                self._cap.release()

            def __getattr__(self, name: str):
                return getattr(self._cap, name)

        with patch("cv2.VideoCapture", FailingReadCapture):
            with self.assertRaises(RuntimeError):
                sample_video_frames(video_path, num_frames=4)
        self.assertEqual(release_calls, 2)

    def test_07_failed_upload_leaves_no_partial_files(self) -> None:
        # Empty upload
        r_empty = self.client.post(
            "/api/v1/videos/upload",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        self.assertEqual(r_empty.status_code, 400)

        # Oversized upload
        tiny_settings = replace(
            settings,
            uploads_dir=self.upload_dir,
            max_upload_size_bytes=256,
            upload_chunk_size_bytes=64,
        )
        with patch("app.upload_service.settings", tiny_settings):
            r_big = self.client.post(
                "/api/v1/videos/upload",
                files={"file": ("big.mp4", self.valid_mp4, "video/mp4")},
            )
        self.assertEqual(r_big.status_code, 413)
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    # --- E. Health and readiness accuracy ---

    def test_08_health_degraded_when_model_unavailable(self) -> None:
        orig_loaded = app.state.model_loader.is_loaded
        try:
            app.state.model_loader.is_loaded = False
            resp = self.client.get("/health")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "degraded")
            self.assertFalse(body["model_loaded"])
            self.assertTrue(body["face_detector_initialized"])
            self.assertTrue(body["detection_endpoint_registered"])
            self.assertFalse(body["inference_enabled"])
            self.assertTrue(any("EfficientNet-B0" in w for w in body["warnings"]))
        finally:
            app.state.model_loader.is_loaded = orig_loaded

    def test_09_health_degraded_when_face_detector_unavailable(self) -> None:
        orig_init = app.state.video_processor.face_detector_initialized
        try:
            app.state.video_processor.face_detector_initialized = False
            resp = self.client.get("/health")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "degraded")
            self.assertTrue(body["model_loaded"])
            self.assertFalse(body["face_detector_initialized"])
            self.assertTrue(body["detection_endpoint_registered"])
            self.assertFalse(body["inference_enabled"])
            self.assertTrue(any("YuNet" in w for w in body["warnings"]))
        finally:
            app.state.video_processor.face_detector_initialized = orig_init

    def test_10_health_ready_when_components_loaded(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertTrue(body["face_detector_initialized"])
        self.assertTrue(body["detection_endpoint_registered"])
        self.assertTrue(body["inference_enabled"])

    # --- F. API contract and OpenAPI ---

    def test_11_openapi_documents_upload_and_detect_endpoints(self) -> None:
        resp = self.client.get("/openapi.json")
        self.assertEqual(resp.status_code, 200)
        spec = resp.json()
        paths = spec["paths"]
        self.assertIn("/api/v1/videos/upload", paths)
        self.assertIn("post", paths["/api/v1/videos/upload"])
        upload_codes = set(paths["/api/v1/videos/upload"]["post"]["responses"].keys())
        self.assertTrue({"201", "400", "413", "415", "500"}.issubset(upload_codes))

        self.assertIn("/api/v1/videos/{video_id}/detect", paths)
        self.assertIn("post", paths["/api/v1/videos/{video_id}/detect"])
        detect_codes = set(paths["/api/v1/videos/{video_id}/detect"]["post"]["responses"].keys())
        self.assertTrue({"200", "400", "404", "422", "500"}.issubset(detect_codes))

    def test_12_error_responses_consistent_and_safe(self) -> None:
        checks = [
            (self.client.post("/api/v1/videos/bad-id/detect"), 400),
            (self.client.post(f"/api/v1/videos/{uuid.uuid4().hex}/detect"), 404),
            (
                self.client.post(
                    "/api/v1/videos/upload",
                    files={"file": ("clip.avi", self.valid_mp4, "video/mp4")},
                ),
                415,
            ),
        ]
        for resp, expected_code in checks:
            self.assertEqual(resp.status_code, expected_code)
            ErrorResponse.model_validate(resp.json())
            self.assertNotIn(str(self.upload_dir), resp.text)
            self.assertNotIn("Traceback", resp.text)


if __name__ == "__main__":
    unittest.main()
