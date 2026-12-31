"""Unit tests for Phase 5 video-level score aggregation and pipeline integration.

Synthetic videos and mocked detector/model outputs are used to verify
aggregation math, frozen threshold (0.70) behavior, error isolation, metadata
preservation, and end-to-end stage wiring. Synthetic/mocked tests do NOT claim
real-world deepfake detection accuracy.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torch.nn as nn

from app.aggregator import aggregate_video_predictions, run_video_pipeline
from app.config import load_model_config
from app.model_loader import CheckpointMetadata, RealReelModelLoader, build_inference_transform
from app.schemas import (
    BatchFrameInferenceResult,
    FrameInferenceResult,
    VideoPredictionResult,
)
from app.video_processor import VideoProcessor


def _make_frame_result(
    frame_index: int,
    timestamp_seconds: float,
    real_prob: float | None = None,
    fake_prob: float | None = None,
    input_source: str = "face_crop",
    face_detected: bool = True,
    status: str = "success",
    error: str | None = None,
) -> FrameInferenceResult:
    if status == "success" and real_prob is not None and fake_prob is not None:
        if 0.0 <= real_prob <= 1.0 and 0.0 <= fake_prob <= 1.0 and math.isfinite(real_prob) and math.isfinite(fake_prob):
            label = "REAL" if real_prob > fake_prob else "FAKE"
            conf = max(real_prob, fake_prob)
        else:
            label = None
            conf = None
    else:
        label = None
        conf = None

    return FrameInferenceResult.model_construct(
        frame_index=frame_index,
        timestamp_seconds=timestamp_seconds,
        input_source=input_source,
        face_detected=face_detected,
        fake_probability=fake_prob,
        real_probability=real_prob,
        predicted_label=label,
        confidence=conf,
        inference_status=status,
        error=error,
    )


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


class _MockYuNetDetector:
    """Mock detector returning one valid face box for every other frame."""

    def __init__(self) -> None:
        self.call_count = 0

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802
        return None

    def detect(self, frame: np.ndarray) -> tuple[int, object]:
        self.call_count += 1
        if self.call_count % 2 == 1:
            row = [80.0, 40.0, 100.0, 110.0] + [0.0] * 10 + [0.91]
            return 1, np.array([row], dtype=np.float32)
        return 1, None


class _MockLogitsModel(nn.Module):
    """Mock EfficientNet-B0 returning deterministic controlled logits."""

    def __init__(self, logits_sequence: list[list[float]]) -> None:
        super().__init__()
        self._seq = logits_sequence
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self._seq[self.calls % len(self._seq)]
        self.calls += 1
        return torch.tensor([logits], dtype=torch.float32, device=x.device).expand(x.shape[0], -1)


class TestVideoAggregatorPhase5(unittest.TestCase):
    """Test suite covering all 18 Phase 5 requirements."""

    def setUp(self) -> None:
        self.cfg = load_model_config()

    def test_01_and_02_average_real_and_fake_probabilities(self) -> None:
        frames = [
            _make_frame_result(0, 0.0, real_prob=0.80, fake_prob=0.20),
            _make_frame_result(10, 1.0, real_prob=0.60, fake_prob=0.40),
            _make_frame_result(20, 2.0, real_prob=0.70, fake_prob=0.30),
        ]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg, filename="a.avi")
        self.assertIsInstance(result, VideoPredictionResult)
        self.assertEqual(result.aggregation_status, "success")
        self.assertEqual(result.aggregation_method, "average_real_probability")
        self.assertAlmostEqual(result.stats.average_real_probability, 0.70, places=6)
        self.assertAlmostEqual(result.stats.average_fake_probability, 0.30, places=6)

    def test_03_real_classification_above_threshold(self) -> None:
        frames = [
            _make_frame_result(0, 0.0, real_prob=0.90, fake_prob=0.10),
            _make_frame_result(10, 1.0, real_prob=0.80, fake_prob=0.20),
        ]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg)
        self.assertEqual(result.threshold, 0.70)
        self.assertEqual(result.predicted_label, "REAL")
        self.assertAlmostEqual(result.confidence or 0.0, 0.85, places=6)

    def test_04_fake_classification_below_threshold(self) -> None:
        frames = [
            _make_frame_result(0, 0.0, real_prob=0.40, fake_prob=0.60),
            _make_frame_result(10, 1.0, real_prob=0.20, fake_prob=0.80),
        ]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg)
        self.assertEqual(result.predicted_label, "FAKE")
        self.assertAlmostEqual(result.confidence or 0.0, 0.70, places=6)

    def test_05_exact_threshold_boundary_behavior(self) -> None:
        exact = [_make_frame_result(0, 0.0, real_prob=0.70, fake_prob=0.30)]
        res_exact = aggregate_video_predictions(_make_batch(exact), self.cfg)
        self.assertEqual(res_exact.predicted_label, "REAL")

        below = [_make_frame_result(0, 0.0, real_prob=0.6999, fake_prob=0.3001)]
        res_below = aggregate_video_predictions(_make_batch(below), self.cfg)
        self.assertEqual(res_below.predicted_label, "FAKE")

    def test_06_and_07_min_and_max_real_probabilities(self) -> None:
        frames = [
            _make_frame_result(0, 0.0, real_prob=0.15, fake_prob=0.85),
            _make_frame_result(5, 0.5, real_prob=0.92, fake_prob=0.08),
            _make_frame_result(10, 1.0, real_prob=0.48, fake_prob=0.52),
        ]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg)
        self.assertAlmostEqual(result.stats.min_real_probability, 0.15, places=6)
        self.assertAlmostEqual(result.stats.max_real_probability, 0.92, places=6)

    def test_08_mixed_successful_and_failed_frames(self) -> None:
        frames = [
            _make_frame_result(0, 0.0, real_prob=0.80, fake_prob=0.20, input_source="face_crop", face_detected=True),
            _make_frame_result(10, 1.0, input_source="full_frame_fallback", face_detected=False, status="error", error="bad tensor"),
            _make_frame_result(20, 2.0, real_prob=0.60, fake_prob=0.40, input_source="full_frame_fallback", face_detected=False),
        ]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg)
        self.assertEqual(result.aggregation_status, "partial")
        self.assertEqual(result.summary.total_sampled_frames, 3)
        self.assertEqual(result.summary.successful_frames, 2)
        self.assertEqual(result.summary.failed_frames, 1)
        # Only successful frames contribute: (0.80 + 0.60) / 2 = 0.70 -> REAL
        self.assertAlmostEqual(result.stats.average_real_probability, 0.70, places=6)
        self.assertEqual(result.predicted_label, "REAL")

    def test_09_all_frames_failed_no_fabricated_label(self) -> None:
        frames = [
            _make_frame_result(0, 0.0, status="error", error="err-0"),
            _make_frame_result(10, 1.0, status="error", error="err-1"),
        ]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg)
        self.assertEqual(result.aggregation_status, "failed")
        self.assertIsNone(result.predicted_label)
        self.assertIsNone(result.confidence)
        self.assertIsNone(result.stats)
        self.assertEqual(result.summary.successful_frames, 0)
        self.assertEqual(result.summary.failed_frames, 2)
        self.assertEqual(len(result.failed_errors), 2)
        self.assertIsNotNone(result.error)

    def test_10_empty_prediction_list(self) -> None:
        result = aggregate_video_predictions(_make_batch([]), self.cfg)
        self.assertEqual(result.aggregation_status, "insufficient_data")
        self.assertIsNone(result.predicted_label)
        self.assertIsNone(result.stats)
        self.assertEqual(result.summary.total_sampled_frames, 0)
        self.assertIsNotNone(result.error)

    def test_11_single_successful_frame(self) -> None:
        frames = [_make_frame_result(7, 0.7, real_prob=0.55, fake_prob=0.45)]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg)
        self.assertEqual(result.aggregation_status, "success")
        self.assertAlmostEqual(result.stats.average_real_probability, 0.55, places=6)
        self.assertAlmostEqual(result.stats.min_real_probability, 0.55, places=6)
        self.assertAlmostEqual(result.stats.max_real_probability, 0.55, places=6)
        self.assertEqual(result.predicted_label, "FAKE")

    def test_12_invalid_probabilities_rejected(self) -> None:
        bad_cases = [
            _make_frame_result(0, 0.0, real_prob=None, fake_prob=0.5),
            _make_frame_result(0, 0.0, real_prob=math.nan, fake_prob=0.5),
            _make_frame_result(0, 0.0, real_prob=math.inf, fake_prob=0.0),
            _make_frame_result(0, 0.0, real_prob=1.2, fake_prob=-0.2),
            _make_frame_result(0, 0.0, real_prob=0.6, fake_prob=0.6),  # sum != 1.0
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                aggregate_video_predictions(_make_batch([bad]), self.cfg)

    def test_13_probability_normalization_invariant(self) -> None:
        frames = [
            _make_frame_result(0, 0.0, real_prob=0.11, fake_prob=0.89),
            _make_frame_result(1, 0.1, real_prob=0.73, fake_prob=0.27),
            _make_frame_result(2, 0.2, real_prob=0.44, fake_prob=0.56),
        ]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg)
        self.assertAlmostEqual(
            result.stats.average_real_probability + result.stats.average_fake_probability,
            1.0,
            places=6,
        )

    def test_14_15_16_17_order_sources_timestamps_and_errors_preserved(self) -> None:
        frames = [
            _make_frame_result(30, 3.3, real_prob=0.90, fake_prob=0.10, input_source="face_crop", face_detected=True),
            _make_frame_result(5, 0.55, real_prob=0.20, fake_prob=0.80, input_source="full_frame_fallback", face_detected=False),
            _make_frame_result(18, 1.98, input_source="face_crop", face_detected=True, status="error", error="Inference exploded"),
            _make_frame_result(2, 0.22, real_prob=0.85, fake_prob=0.15, input_source="face_crop", face_detected=True),
        ]
        result = aggregate_video_predictions(_make_batch(frames), self.cfg)
        # Order & timestamps preserved identically
        self.assertEqual([f.frame_index for f in result.frames], [30, 5, 18, 2])
        self.assertEqual([f.timestamp_seconds for f in result.frames], [3.3, 0.55, 1.98, 0.22])
        # Counts reflect SUCCESSFUL frames only (frame 18 failed and is excluded from successful crop count)
        self.assertEqual(result.summary.successful_face_crop_frames, 2)
        self.assertEqual(result.summary.successful_fallback_frames, 1)
        # Failed error preserved
        self.assertEqual(len(result.failed_errors), 1)
        self.assertEqual(result.failed_errors[0].frame_index, 18)
        self.assertEqual(result.failed_errors[0].error, "Inference exploded")

        # Invalid timestamp rejected
        bad_ts = [_make_frame_result(0, -1.0, real_prob=0.5, fake_prob=0.5)]
        with self.assertRaises(ValueError):
            aggregate_video_predictions(_make_batch(bad_ts), self.cfg)

    def test_18_full_pipeline_integration_synthetic_and_mocked(self) -> None:
        """Full pipeline check using a synthetic video + mocked YuNet + mocked model."""
        vp = VideoProcessor(self.cfg)
        vp.face_detector = _MockYuNetDetector()
        vp.face_detector_initialized = True

        loader = RealReelModelLoader(self.cfg, device="cpu")
        mock_model = _MockLogitsModel(
            [
                [-2.0, 2.0],   # high REAL (~0.982)
                [2.0, -2.0],   # low REAL (~0.018)
                [-2.0, 2.0],   # high REAL (~0.982)
                [-2.0, 2.0],   # high REAL (~0.982)
            ]
        )
        mock_model.eval()
        loader.model = mock_model
        loader.transform = build_inference_transform(self.cfg.input_size)
        loader.metadata = CheckpointMetadata(
            path="mock/checkpoint.pth",
            size_bytes=1,
            keys=("model_state_dict", "class_mapping"),
            has_model_state_dict=True,
            state_dict_tensor_count=1,
            weights_only_load=True,
            epoch=1,
            validation_loss=0.0,
            validation_accuracy=1.0,
            class_mapping={"FAKE": 0, "REAL": 1},
        )
        loader.class_mapping_verified = True
        loader.is_loaded = True

        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "synthetic_pipeline.avi"
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
            for idx in range(20):
                writer.write(np.full((240, 320, 3), (idx * 10) % 256, dtype=np.uint8))
            writer.release()

            with patch.object(loader, "load_model", side_effect=AssertionError("Must not reload")):
                result = run_video_pipeline(vid, vp, loader, model_config=self.cfg, num_frames=4)

        self.assertEqual(result.filename, "synthetic_pipeline.avi")
        self.assertIsNotNone(result.video_metadata)
        self.assertEqual(result.aggregation_status, "success")
        self.assertEqual(result.summary.total_sampled_frames, 4)
        self.assertEqual(result.summary.successful_frames, 4)
        self.assertEqual(result.summary.successful_face_crop_frames, 2)
        self.assertEqual(result.summary.successful_fallback_frames, 2)
        self.assertEqual(result.predicted_label, "REAL")  # ~0.741 >= 0.70
        self.assertGreaterEqual(result.stats.average_real_probability, 0.70)
        self.assertEqual(mock_model.calls, 4)


if __name__ == "__main__":
    unittest.main()
