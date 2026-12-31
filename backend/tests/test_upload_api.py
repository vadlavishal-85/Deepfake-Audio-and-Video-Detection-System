"""API and integration tests for Phase 7 video upload and validation.

Uses FastAPI's ``TestClient`` with real OpenCV ``mp4v`` synthetic videos inside
isolated temporary upload directories (cleaned up automatically). These tests
validate upload security, streaming size limits, OpenCV readability checks, and
response contracts — they do NOT claim real-world deepfake detection accuracy.
"""

from __future__ import annotations

from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.aggregator import aggregate_video_predictions
from app.config import load_model_config, settings
from app.localizer import identify_suspicious_intervals
from app.main import app
from app.schemas import BatchFrameInferenceResult, FrameInferenceResult


def _create_synthetic_mp4_bytes(
    frame_count: int = 12,
    fps: float = 10.0,
    width: int = 160,
    height: int = 120,
) -> bytes:
    """Generate a valid synthetic MP4 clip using OpenCV ``VideoWriter``."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "synthetic.mp4"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("OpenCV VideoWriter failed to open mp4v writer.")
        try:
            for idx in range(frame_count):
                frame = np.full((height, width, 3), (idx * 17) % 256, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()
        return path.read_bytes()


class TestVideoUploadApiPhase7(unittest.TestCase):
    """Test suite covering all 13 Phase 7 upload validation and regression cases."""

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
        test_settings = replace(settings, uploads_dir=self.upload_dir)
        self.upload_patch = patch("app.upload_service.settings", test_settings)
        self.upload_patch.start()

    def tearDown(self) -> None:
        self.upload_patch.stop()
        self.tmpdir.cleanup()

    def _post_upload(
        self,
        filename: str,
        content: bytes,
        content_type: str = "video/mp4",
    ):
        return self.client.post(
            "/api/v1/videos/upload",
            files={"file": (filename, content, content_type)},
        )

    def test_01_and_02_successful_upload_and_response_structure(self) -> None:
        resp = self._post_upload("clip.mp4", self.valid_mp4, "video/mp4")
        self.assertEqual(resp.status_code, 201, resp.text)
        body = resp.json()
        self.assertEqual(body["status"], "uploaded")
        self.assertTrue(len(body["video_id"]) == 32)
        self.assertTrue(body["stored_filename"].endswith(".mp4"))
        self.assertEqual(body["stored_filename"], f"{body['video_id']}.mp4")
        self.assertEqual(body["original_filename"], "clip.mp4")
        self.assertEqual(body["content_type"], "video/mp4")
        self.assertEqual(body["file_size_bytes"], len(self.valid_mp4))
        self.assertFalse(body["detection_executed"])
        self.assertIn("not yet", body["message"].lower())

        meta = body["metadata"]
        self.assertTrue(meta["can_open"])
        self.assertTrue(meta["can_decode"])
        self.assertEqual(meta["width"], 160)
        self.assertEqual(meta["height"], 120)
        self.assertGreater(meta["total_frames"], 0)
        self.assertGreater(meta["fps"], 0.0)
        self.assertGreater(meta["duration_seconds"], 0.0)

        # File must actually persist inside the configured upload directory
        saved_path = self.upload_dir / body["stored_filename"]
        self.assertTrue(saved_path.is_file())
        self.assertEqual(saved_path.stat().st_size, len(self.valid_mp4))

        # Must not leak local absolute paths
        self.assertNotIn(str(self.upload_dir), resp.text)

    def test_03_empty_file_rejection(self) -> None:
        resp = self._post_upload("empty.mp4", b"", "video/mp4")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["error_type"], "EmptyFile")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_04_invalid_extension_rejection(self) -> None:
        for bad_name in ("video.avi", "notes.txt", "noext"):
            resp = self._post_upload(bad_name, self.valid_mp4, "video/mp4")
            self.assertEqual(resp.status_code, 415, bad_name)
            self.assertEqual(resp.json()["error_type"], "UnsupportedFileExtension")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_05_unsupported_content_type_rejection(self) -> None:
        for bad_mime in ("text/plain", "image/png", "video/x-msvideo", "application/octet-stream"):
            resp = self._post_upload("clip.mp4", self.valid_mp4, bad_mime)
            self.assertEqual(resp.status_code, 415, bad_mime)
            self.assertEqual(resp.json()["error_type"], "UnsupportedContentType")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_06_oversized_upload_rejection_and_cleanup(self) -> None:
        tiny_settings = replace(
            settings,
            uploads_dir=self.upload_dir,
            max_upload_size_bytes=512,  # smaller than valid_mp4
            upload_chunk_size_bytes=128,
        )
        with patch("app.upload_service.settings", tiny_settings):
            resp = self._post_upload("big.mp4", self.valid_mp4, "video/mp4")
        self.assertEqual(resp.status_code, 413)
        self.assertEqual(resp.json()["error_type"], "FileTooLarge")
        # Partial file MUST be cleaned up
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_07_and_08_corrupt_and_disguised_mp4_rejection(self) -> None:
        corrupt_payloads = [
            b"corrupted binary payload" * 80,
            b"Hello, I am actually a plain text file pretending to be an MP4.",
        ]
        for payload in corrupt_payloads:
            resp = self._post_upload("fake.mp4", payload, "video/mp4")
            self.assertEqual(resp.status_code, 400)
            self.assertEqual(resp.json()["error_type"], "InvalidVideoFile")
            self.assertNotIn(str(self.upload_dir), resp.text)
        # Invalid files MUST be cleaned up
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_09_partial_file_cleanup_on_unexpected_stream_error(self) -> None:
        with patch(
            "app.upload_service.inspect_video_metadata",
            side_effect=RuntimeError("unexpected internal boom"),
        ):
            with self.assertRaises(RuntimeError):
                self._post_upload("boom.mp4", self.valid_mp4, "video/mp4")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_10_unique_filenames_for_repeated_uploads(self) -> None:
        r1 = self._post_upload("same.mp4", self.valid_mp4, "video/mp4")
        r2 = self._post_upload("same.mp4", self.valid_mp4, "video/mp4")
        self.assertEqual(r1.status_code, 201)
        self.assertEqual(r2.status_code, 201)
        b1, b2 = r1.json(), r2.json()
        self.assertNotEqual(b1["video_id"], b2["video_id"])
        self.assertNotEqual(b1["stored_filename"], b2["stored_filename"])
        self.assertEqual(len(list(self.upload_dir.iterdir())), 2)

    def test_11_path_traversal_filename_is_harmless(self) -> None:
        for hostile_name in ("../../etc/passwd.mp4", "..\\..\\evil.mp4", "C:\\temp\\clip.mp4"):
            resp = self._post_upload(hostile_name, self.valid_mp4, "video/mp4")
            self.assertEqual(resp.status_code, 201, hostile_name)
            body = resp.json()
            self.assertNotIn("/", body["stored_filename"])
            self.assertNotIn("\\", body["stored_filename"])
            self.assertNotIn("..", body["stored_filename"])
            self.assertNotIn("/", body["original_filename"])
            self.assertNotIn("\\", body["original_filename"])
            saved = (self.upload_dir / body["stored_filename"]).resolve()
            self.assertEqual(saved.parent, self.upload_dir.resolve())

    def test_12_phase5_and_phase6_integration_unaffected(self) -> None:
        cfg = load_model_config()
        frames = [
            FrameInferenceResult(
                frame_index=0,
                timestamp_seconds=0.0,
                input_source="face_crop",
                face_detected=True,
                fake_probability=0.85,
                real_probability=0.15,
                predicted_label="FAKE",
                confidence=0.85,
                inference_status="success",
            ),
            FrameInferenceResult(
                frame_index=1,
                timestamp_seconds=1.1,
                input_source="face_crop",
                face_detected=True,
                fake_probability=0.80,
                real_probability=0.20,
                predicted_label="FAKE",
                confidence=0.80,
                inference_status="success",
            ),
        ]
        batch = BatchFrameInferenceResult(
            model_name="EfficientNet-B0",
            device="cpu",
            class_mapping={"FAKE": 0, "REAL": 1},
            total_frames=2,
            succeeded_count=2,
            failed_count=0,
            face_crop_count=2,
            fallback_count=0,
            frames=frames,
        )
        result = aggregate_video_predictions(batch, cfg, filename="check.mp4")
        self.assertEqual(result.predicted_label, "FAKE")
        intervals = identify_suspicious_intervals(frames, cfg)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(len(result.estimated_suspicious_intervals), 1)

    def test_13_root_and_health_endpoints_still_work(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertEqual(r_root.json()["project"], "REALREEL")
        self.assertTrue(r_root.json()["inference_enabled"])

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        body = r_health.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["config_loaded"])
        self.assertTrue(body["model_loaded"])
        self.assertTrue(body["face_detector_initialized"])
        self.assertTrue(body["detection_endpoint_registered"])
        self.assertTrue(body["inference_enabled"])


if __name__ == "__main__":
    unittest.main()
