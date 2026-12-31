"""Unit tests for Phase 3A video inspection, frame sampling, and preprocessing.

Synthetic videos are generated exclusively with OpenCV ``VideoWriter`` inside
temporary directories that are automatically cleaned up after each test. These
tests validate video decoding, metadata extraction, uniform sampling, and
preprocessing — they do NOT claim real-world face-detection validation.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.config import load_model_config
from app.schemas import VideoMetadata, VideoSamplingResult
from app.video_processor import (
    VideoProcessingError,
    VideoProcessor,
    _calculate_timestamp,
    compute_uniform_frame_indices,
    inspect_video_metadata,
    preprocess_frame,
    sample_video_frames,
)


def _create_synthetic_video(
    output_path: Path,
    frame_count: int = 30,
    fps: float = 10.0,
    width: int = 320,
    height: int = 240,
    fourcc_str: str = "MJPG",
) -> Path:
    """Write a small synthetic video with distinct frame colors for testing."""
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create synthetic video with codec {fourcc_str}.")
    try:
        for idx in range(frame_count):
            # Encode frame index deterministically into BGR channels
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 7) % 256  # B
            frame[:, :, 1] = (idx * 13) % 256  # G
            frame[:, :, 2] = (idx * 29) % 256  # R
            writer.write(frame)
    finally:
        writer.release()
    return output_path


class TestVideoProcessorPhase3A(unittest.TestCase):
    """Test suite covering all Phase 3A video inspection and sampling requirements."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.tmpdir.name)
        self.model_config = load_model_config()
        self.processor = VideoProcessor(model_config=self.model_config)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_01_valid_video_metadata_extraction(self) -> None:
        video_path = _create_synthetic_video(
            self.temp_path / "valid_sample.avi",
            frame_count=30,
            fps=10.0,
            width=320,
            height=240,
        )
        metadata = inspect_video_metadata(video_path)
        self.assertIsInstance(metadata, VideoMetadata)
        self.assertEqual(metadata.filename, "valid_sample.avi")
        self.assertTrue(metadata.can_open)
        self.assertTrue(metadata.can_decode)
        self.assertIsNone(metadata.error)
        self.assertEqual(metadata.total_frames, 30)
        self.assertAlmostEqual(metadata.fps or 0.0, 10.0, places=2)
        self.assertAlmostEqual(metadata.duration_seconds or 0.0, 3.0, places=2)
        self.assertEqual(metadata.width, 320)
        self.assertEqual(metadata.height, 240)
        self.assertEqual(metadata.resolution, "320x240")
        self.assertIsNotNone(metadata.codec)

    def test_02_invalid_video_path(self) -> None:
        missing = self.temp_path / "does_not_exist.avi"
        metadata = inspect_video_metadata(missing)
        self.assertFalse(metadata.can_open)
        self.assertFalse(metadata.can_decode)
        self.assertIsNotNone(metadata.error)
        self.assertIn("not found", metadata.error.lower())
        with self.assertRaises(VideoProcessingError):
            sample_video_frames(missing)

    def test_03_empty_and_corrupted_video_files(self) -> None:
        empty_file = self.temp_path / "empty.avi"
        empty_file.write_bytes(b"")
        empty_meta = inspect_video_metadata(empty_file)
        self.assertFalse(empty_meta.can_open)
        self.assertFalse(empty_meta.can_decode)
        self.assertIn("empty", (empty_meta.error or "").lower())

        corrupted_file = self.temp_path / "corrupted.avi"
        corrupted_file.write_bytes(b"not a real video payload" * 100)
        corrupt_meta = inspect_video_metadata(corrupted_file)
        self.assertFalse(corrupt_meta.can_decode)
        self.assertIsNotNone(corrupt_meta.error)
        with self.assertRaises(VideoProcessingError):
            sample_video_frames(corrupted_file)

    def test_04_uniform_frame_sampling(self) -> None:
        video_path = _create_synthetic_video(
            self.temp_path / "uniform.avi",
            frame_count=55,
            fps=11.0,
            width=320,
            height=240,
        )
        result, frames = self.processor.sample_frames(video_path)
        self.assertIsInstance(result, VideoSamplingResult)
        self.assertEqual(result.sampling_strategy, "uniform")
        self.assertEqual(result.requested_frame_count, 10)
        self.assertEqual(result.sampled_frame_count, 10)
        self.assertEqual(len(frames), 10)
        self.assertEqual(result.frame_indices, [0, 6, 12, 18, 24, 30, 36, 42, 48, 54])
        # Original frame resolution must be preserved alongside preprocessed 224x224
        self.assertEqual(frames[0].original_frame.shape, (240, 320, 3))
        self.assertEqual(frames[0].preprocessed_frame.shape, (224, 224, 3))

    def test_05_deterministic_frame_indices(self) -> None:
        video_path = _create_synthetic_video(
            self.temp_path / "deterministic.avi",
            frame_count=47,
            fps=15.0,
        )
        result_a, _ = self.processor.sample_frames(video_path)
        result_b, _ = self.processor.sample_frames(video_path)
        self.assertEqual(result_a.frame_indices, result_b.frame_indices)
        self.assertEqual(
            [f.timestamp_seconds for f in result_a.frames],
            [f.timestamp_seconds for f in result_b.frames],
        )

    def test_06_no_duplicate_frame_indices(self) -> None:
        cases = [
            (100, 10),
            (55, 10),
            (11, 10),
            (10, 10),
            (25, 17),
            (12, 11),
            (50, 1),
            (50, 2),
        ]
        for total_frames, requested in cases:
            indices = compute_uniform_frame_indices(total_frames, requested)
            self.assertEqual(len(indices), min(total_frames, requested))
            self.assertEqual(len(indices), len(set(indices)), f"Duplicates for {(total_frames, requested)}")
            self.assertEqual(indices, sorted(indices))
            self.assertGreaterEqual(indices[0], 0)
            self.assertLess(indices[-1], total_frames)

    def test_07_video_shorter_than_requested_count(self) -> None:
        video_path = _create_synthetic_video(
            self.temp_path / "short.avi",
            frame_count=5,
            fps=5.0,
        )
        result, frames = self.processor.sample_frames(video_path, num_frames=10)
        self.assertEqual(result.requested_frame_count, 10)
        self.assertEqual(result.sampled_frame_count, 5)
        self.assertEqual(result.frame_indices, [0, 1, 2, 3, 4])
        self.assertEqual(len(frames), 5)

    def test_08_timestamp_calculation_and_zero_fps_guard(self) -> None:
        video_path = _create_synthetic_video(
            self.temp_path / "timestamps.avi",
            frame_count=40,
            fps=8.0,
        )
        result, _ = self.processor.sample_frames(video_path, num_frames=5)
        for info in result.frames:
            expected = info.frame_index / 8.0
            self.assertAlmostEqual(info.timestamp_seconds, expected, places=4)

        # Zero / None / NaN FPS must never raise ZeroDivisionError
        self.assertEqual(_calculate_timestamp(10, 0.0, None), 0.0)
        self.assertEqual(_calculate_timestamp(10, None, None), 0.0)
        self.assertEqual(_calculate_timestamp(10, math.nan, 2500.0), 2.5)

    def test_09_bgr_to_rgb_conversion(self) -> None:
        # Construct BGR image with distinct channel values
        bgr = np.zeros((100, 100, 3), dtype=np.uint8)
        bgr[:, :, 0] = 10   # B
        bgr[:, :, 1] = 20   # G
        bgr[:, :, 2] = 230  # R
        rgb = preprocess_frame(bgr, target_size=(224, 224))
        self.assertEqual(tuple(rgb[0, 0].tolist()), (230, 20, 10))

    def test_10_frame_resizing_to_224x224(self) -> None:
        bgr = np.full((480, 640, 3), 120, dtype=np.uint8)
        rgb = self.processor.preprocess_frame(bgr)
        self.assertEqual(rgb.shape, (224, 224, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(rgb.flags["C_CONTIGUOUS"])

    def test_11_empty_and_invalid_frame_handling(self) -> None:
        invalid_frames = [
            None,
            np.array([], dtype=np.uint8),
            np.zeros((100, 100), dtype=np.uint8),       # 2D grayscale
            np.zeros((100, 100, 4), dtype=np.uint8),    # 4-channel BGRA
            "not-an-array",
        ]
        for bad in invalid_frames:
            with self.assertRaises(VideoProcessingError):
                preprocess_frame(bad)  # type: ignore[arg-type]

    def test_12_resource_cleanup_on_success_and_error(self) -> None:
        video_path = _create_synthetic_video(
            self.temp_path / "cleanup.avi",
            frame_count=20,
            fps=10.0,
        )
        release_calls: list[bool] = []
        real_capture = cv2.VideoCapture

        class TrackingCapture:
            def __init__(self, *args, **kwargs) -> None:
                self._cap = real_capture(*args, **kwargs)

            def release(self) -> None:
                release_calls.append(True)
                self._cap.release()

            def __getattr__(self, name: str):
                return getattr(self._cap, name)

        with patch("cv2.VideoCapture", TrackingCapture):
            # Success path: inspect + sample (each opens and releases its handle)
            self.processor.sample_frames(video_path, num_frames=5)
            self.assertEqual(len(release_calls), 2)

            # Error path: invalid sampling strategy raises before open;
            # corrupted video still releases inside inspect_video_metadata
            corrupt = self.temp_path / "cleanup_bad.avi"
            corrupt.write_bytes(b"corrupt")
            with self.assertRaises(VideoProcessingError):
                self.processor.sample_frames(corrupt)
            self.assertEqual(len(release_calls), 3)

    def test_13_deferred_methods_raise_not_implemented(self) -> None:
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with self.assertRaises(NotImplementedError):
            self.processor.detect_and_crop_face(dummy_frame)
        with self.assertRaises(NotImplementedError):
            self.processor.process_video(self.temp_path / "dummy.avi")


if __name__ == "__main__":
    unittest.main()
