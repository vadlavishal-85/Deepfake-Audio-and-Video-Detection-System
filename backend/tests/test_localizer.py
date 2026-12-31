"""Unit tests for Phase 6 heuristic suspicious interval identification.

Uses deterministic synthetic frame-prediction inputs only. These tests verify
grouping logic, boundary expansion/clipping, probability validation, and
metadata preservation — they do NOT claim real-world localization accuracy.
"""

from __future__ import annotations

import math
import unittest

from app.aggregator import aggregate_video_predictions
from app.config import load_model_config
from app.localizer import identify_suspicious_intervals
from app.schemas import (
    BatchFrameInferenceResult,
    EstimatedSuspiciousInterval,
    FrameInferenceResult,
    VideoMetadata,
)


def _frame(
    frame_index: int,
    timestamp_seconds: float,
    fake_prob: float | None = None,
    real_prob: float | None = None,
    status: str = "success",
    error: str | None = None,
    input_source: str = "face_crop",
    face_detected: bool = True,
) -> FrameInferenceResult:
    if fake_prob is not None and real_prob is None:
        real_prob = round(1.0 - fake_prob, 10) if (math.isfinite(fake_prob) and 0.0 <= fake_prob <= 1.0) else None

    label = None
    conf = None
    if (
        status == "success"
        and fake_prob is not None
        and real_prob is not None
        and math.isfinite(fake_prob)
        and math.isfinite(real_prob)
        and 0.0 <= fake_prob <= 1.0
        and 0.0 <= real_prob <= 1.0
    ):
        label = "FAKE" if fake_prob >= real_prob else "REAL"
        conf = max(fake_prob, real_prob)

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


def _raw_frame(
    frame_index: int,
    timestamp_seconds: float,
    fake_prob: float | None,
    real_prob: float | None,
    status: str = "success",
) -> FrameInferenceResult:
    """Construct a frame record without auto-filling missing probabilities."""
    return FrameInferenceResult.model_construct(
        frame_index=frame_index,
        timestamp_seconds=timestamp_seconds,
        input_source="face_crop",
        face_detected=True,
        fake_probability=fake_prob,
        real_probability=real_prob,
        predicted_label=None,
        confidence=None,
        inference_status=status,
        error=None,
    )


class TestSuspiciousIntervalLocalizerPhase6(unittest.TestCase):
    """Comprehensive unit tests for Phase 6 suspicious interval localization."""

    def setUp(self) -> None:
        self.cfg = load_model_config()
        # Confirmed defaults from realreel_config.json:
        # frame_suspiciousness_threshold = 0.70, sampling_interval_seconds = 1.1
        # max gap = 1.5 * 1.1 = 1.65s, half interval = 0.55s

    def test_01_no_suspicious_frames(self) -> None:
        frames = [
            _frame(0, 0.0, fake_prob=0.10),
            _frame(1, 1.1, fake_prob=0.6999),
            _frame(2, 2.2, fake_prob=0.45),
        ]
        intervals = identify_suspicious_intervals(frames, self.cfg)
        self.assertEqual(intervals, [])

    def test_02_single_suspicious_frame(self) -> None:
        frames = [
            _frame(0, 0.0, fake_prob=0.20),
            _frame(1, 3.0, fake_prob=0.82),
            _frame(2, 6.0, fake_prob=0.30),
        ]
        intervals = identify_suspicious_intervals(frames, self.cfg)
        self.assertEqual(len(intervals), 1)
        iv = intervals[0]
        self.assertIsInstance(iv, EstimatedSuspiciousInterval)
        self.assertAlmostEqual(iv.start_time_seconds, 2.45, places=6)
        self.assertAlmostEqual(iv.end_time_seconds, 3.55, places=6)
        self.assertAlmostEqual(iv.duration_seconds, 1.10, places=6)
        self.assertEqual(iv.suspicious_frame_count, 1)
        self.assertEqual(iv.frame_indices, [1])
        self.assertAlmostEqual(iv.mean_fake_probability, 0.82, places=6)
        self.assertAlmostEqual(iv.max_fake_probability, 0.82, places=6)

    def test_03_multiple_consecutive_suspicious_frames_grouped(self) -> None:
        frames = [
            _frame(10, 2.0, fake_prob=0.70),  # exact threshold IS suspicious
            _frame(20, 3.1, fake_prob=0.85),
            _frame(30, 4.2, fake_prob=0.95),
        ]
        intervals = identify_suspicious_intervals(frames, self.cfg)
        self.assertEqual(len(intervals), 1)
        iv = intervals[0]
        self.assertAlmostEqual(iv.start_time_seconds, 1.45, places=6)
        self.assertAlmostEqual(iv.end_time_seconds, 4.75, places=6)
        self.assertAlmostEqual(iv.duration_seconds, 3.30, places=6)
        self.assertEqual(iv.suspicious_frame_count, 3)
        self.assertEqual(iv.frame_indices, [10, 20, 30])
        self.assertAlmostEqual(iv.mean_fake_probability, (0.70 + 0.85 + 0.95) / 3.0, places=6)
        self.assertAlmostEqual(iv.max_fake_probability, 0.95, places=6)

    def test_04_separate_suspicious_groups(self) -> None:
        frames = [
            _frame(0, 1.0, fake_prob=0.80),
            _frame(1, 2.1, fake_prob=0.90),
            _frame(2, 3.2, fake_prob=0.20),
            _frame(3, 5.5, fake_prob=0.75),
            _frame(4, 6.6, fake_prob=0.85),
        ]
        intervals = identify_suspicious_intervals(frames, self.cfg)
        self.assertEqual(len(intervals), 2)
        self.assertEqual(intervals[0].frame_indices, [0, 1])
        self.assertEqual(intervals[1].frame_indices, [3, 4])

    def test_05_gap_exactly_at_grouping_limit(self) -> None:
        # 1.5 * 1.1 = 1.65 seconds exactly -> MUST stay in one interval
        frames = [
            _frame(0, 1.10, fake_prob=0.80),
            _frame(1, 2.75, fake_prob=0.90),
        ]
        intervals = identify_suspicious_intervals(frames, self.cfg)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0].frame_indices, [0, 1])

    def test_06_gap_greater_than_grouping_limit(self) -> None:
        # Gap = 1.66s > 1.65s -> MUST split into two intervals
        frames = [
            _frame(0, 1.10, fake_prob=0.80),
            _frame(1, 2.76, fake_prob=0.90),
        ]
        intervals = identify_suspicious_intervals(frames, self.cfg)
        self.assertEqual(len(intervals), 2)
        self.assertEqual(intervals[0].frame_indices, [0])
        self.assertEqual(intervals[1].frame_indices, [1])

    def test_07_08_09_boundary_expansion_and_clipping(self) -> None:
        frames = [
            _frame(0, 0.20, fake_prob=0.80),  # 0.20 - 0.55 = -0.35 -> clipped to 0.0
            _frame(1, 9.80, fake_prob=0.90),  # 9.80 + 0.55 = 10.35 -> clipped to 10.0
        ]
        intervals = identify_suspicious_intervals(frames, self.cfg, video_duration_seconds=10.0)
        self.assertEqual(len(intervals), 2)
        self.assertEqual(intervals[0].start_time_seconds, 0.0)
        self.assertAlmostEqual(intervals[0].end_time_seconds, 0.75, places=6)
        self.assertAlmostEqual(intervals[0].duration_seconds, 0.75, places=6)

        self.assertAlmostEqual(intervals[1].start_time_seconds, 9.25, places=6)
        self.assertEqual(intervals[1].end_time_seconds, 10.0)
        self.assertAlmostEqual(intervals[1].duration_seconds, 0.75, places=6)

    def test_10_failed_frames_ignored_and_errors_preserved_in_result(self) -> None:
        frames = [
            _frame(0, 1.0, fake_prob=0.85),
            _frame(1, 2.0, status="error", error="Inference failure"),
            _frame(2, 2.1, fake_prob=0.75),
        ]
        # Gap between successful frame 0 (1.0s) and frame 2 (2.1s) is 1.1s <= 1.65s
        intervals = identify_suspicious_intervals(frames, self.cfg)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0].frame_indices, [0, 2])
        self.assertEqual(intervals[0].suspicious_frame_count, 2)

        batch = BatchFrameInferenceResult(
            model_name="EfficientNet-B0",
            device="cpu",
            class_mapping={"FAKE": 0, "REAL": 1},
            total_frames=3,
            succeeded_count=2,
            failed_count=1,
            face_crop_count=3,
            fallback_count=0,
            frames=frames,
        )
        video_meta = VideoMetadata(
            filename="demo.avi",
            duration_seconds=5.0,
            fps=10.0,
            total_frames=50,
            width=320,
            height=240,
            resolution="320x240",
            codec="MJPG",
            can_open=True,
            can_decode=True,
        )
        result = aggregate_video_predictions(batch, self.cfg, filename="demo.avi", video_metadata=video_meta)
        self.assertEqual(result.aggregation_status, "partial")
        self.assertEqual(len(result.failed_errors), 1)
        self.assertEqual(result.failed_errors[0].frame_index, 1)
        self.assertEqual(len(result.estimated_suspicious_intervals), 1)
        self.assertEqual(result.localization_method, "heuristic_frame_score_grouping")
        self.assertIn("not ground-truth-validated", (result.localization_warning or "").lower())

    def test_11_empty_and_all_failed_lists(self) -> None:
        self.assertEqual(identify_suspicious_intervals([], self.cfg), [])
        failed = [
            _frame(0, 0.0, status="error", error="e1"),
            _frame(1, 1.1, status="error", error="e2"),
        ]
        self.assertEqual(identify_suspicious_intervals(failed, self.cfg), [])

    def test_12_fake_probability_fallback_from_real_probability(self) -> None:
        # Only real_probability provided -> fake = 1 - 0.20 = 0.80 (>= 0.70)
        frames = [_raw_frame(0, 2.0, fake_prob=None, real_prob=0.20)]
        intervals = identify_suspicious_intervals(frames, self.cfg)
        self.assertEqual(len(intervals), 1)
        self.assertAlmostEqual(intervals[0].mean_fake_probability, 0.80, places=6)

    def test_13_invalid_and_missing_probabilities_rejected(self) -> None:
        bad_frames = [
            _raw_frame(0, 0.0, fake_prob=None, real_prob=None),
            _raw_frame(0, 0.0, fake_prob=math.nan, real_prob=None),
            _raw_frame(0, 0.0, fake_prob=math.inf, real_prob=None),
            _raw_frame(0, 0.0, fake_prob=-0.1, real_prob=None),
            _raw_frame(0, 0.0, fake_prob=1.2, real_prob=None),
            _raw_frame(0, 0.0, fake_prob=0.8, real_prob=0.8),  # inconsistent sum
        ]
        for bad in bad_frames:
            with self.assertRaises(ValueError):
                identify_suspicious_intervals([bad], self.cfg)

    def test_14_invalid_timestamps_and_duration_rejected(self) -> None:
        with self.assertRaises(ValueError):
            identify_suspicious_intervals([_frame(0, -0.5, fake_prob=0.9)], self.cfg)
        with self.assertRaises(ValueError):
            identify_suspicious_intervals([_frame(0, math.nan, fake_prob=0.9)], self.cfg)
        with self.assertRaises(ValueError):
            identify_suspicious_intervals(
                [_frame(0, 1.0, fake_prob=0.9)], self.cfg, video_duration_seconds=-1.0
            )


if __name__ == "__main__":
    unittest.main()
