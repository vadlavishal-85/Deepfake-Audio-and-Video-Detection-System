"""Heuristic suspicious interval identification from sampled frame predictions.

REALREEL Phase 6 produces **estimated suspicious intervals** by grouping
consecutive suspicious sampled frames based on timestamp proximity.

IMPORTANT:
- These intervals are heuristic estimates derived from sparsely sampled frames.
- They are NOT exact manipulated segments or ground-truth-validated boundaries.
- ``frame_suspiciousness_threshold`` is intentionally kept separate from
  ``video_classification_threshold`` even when both share the same value (0.70).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from app.config import DEFAULT_INTERVAL_GAP_MULTIPLIER, ModelConfig
from app.schemas import EstimatedSuspiciousInterval, FrameInferenceResult

PROBABILITY_SUM_TOLERANCE = 1e-4
GAP_FLOAT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class _SuspiciousFrameRecord:
    """Internal validated record for one suspicious successful frame."""

    frame_index: int
    timestamp_seconds: float
    fake_probability: float


def _validate_timestamp(value: float, frame_index: int) -> float:
    """Validate that a frame timestamp is finite and non-negative."""
    ts = float(value)
    if not math.isfinite(ts) or ts < 0.0:
        raise ValueError(f"Frame {frame_index} has invalid timestamp_seconds: {value}.")
    return ts


def _resolve_fake_probability(frame: FrameInferenceResult) -> float:
    """Extract and validate a frame's FAKE probability.

    Uses ``frame.fake_probability`` when available, otherwise computes
    ``1.0 - frame.real_probability``. Rejects missing, non-finite, out-of-range,
    or mutually inconsistent probability values.
    """
    fake_raw = frame.fake_probability
    real_raw = frame.real_probability

    if fake_raw is None and real_raw is None:
        raise ValueError(
            f"Frame {frame.frame_index} is marked 'success' but lacks both "
            "'fake_probability' and 'real_probability'."
        )

    fake_prob: float | None = None
    real_prob: float | None = None

    if fake_raw is not None:
        fake_prob = float(fake_raw)
        if not math.isfinite(fake_prob) or fake_prob < 0.0 or fake_prob > 1.0:
            raise ValueError(
                f"Frame {frame.frame_index} has invalid fake_probability: {fake_raw}."
            )

    if real_raw is not None:
        real_prob = float(real_raw)
        if not math.isfinite(real_prob) or real_prob < 0.0 or real_prob > 1.0:
            raise ValueError(
                f"Frame {frame.frame_index} has invalid real_probability: {real_raw}."
            )

    if fake_prob is not None and real_prob is not None:
        prob_sum = fake_prob + real_prob
        if not math.isclose(
            prob_sum, 1.0, rel_tol=PROBABILITY_SUM_TOLERANCE, abs_tol=PROBABILITY_SUM_TOLERANCE
        ):
            raise ValueError(
                f"Frame {frame.frame_index} probabilities do not sum to 1.0: "
                f"fake={fake_prob}, real={real_prob}, sum={prob_sum:.6f}."
            )
        return fake_prob

    if fake_prob is not None:
        return fake_prob

    assert real_prob is not None
    return min(1.0, max(0.0, 1.0 - real_prob))


def identify_suspicious_intervals(
    frames: Sequence[FrameInferenceResult],
    model_config: ModelConfig,
    video_duration_seconds: float | None = None,
    gap_multiplier: float = DEFAULT_INTERVAL_GAP_MULTIPLIER,
) -> list[EstimatedSuspiciousInterval]:
    """Identify estimated suspicious intervals by grouping suspicious sampled frames.

    Parameters
    ----------
    frames:
        Per-frame inference records (failed frames are ignored, not treated as
        suspicious).
    model_config:
        Loaded REALREEL configuration supplying ``frame_suspiciousness_threshold``
        and ``sampling_interval_seconds``.
    video_duration_seconds:
        Optional video duration used to clip estimated interval end boundaries.
    gap_multiplier:
        Maximum gap between consecutive suspicious frame timestamps expressed as
        a multiple of ``sampling_interval_seconds`` (default ``1.5``).
    """
    suspicious_threshold = float(model_config.frame_suspiciousness_threshold)
    if not math.isfinite(suspicious_threshold) or suspicious_threshold < 0.0 or suspicious_threshold > 1.0:
        raise ValueError(
            f"Invalid frame_suspiciousness_threshold: {suspicious_threshold} (expected [0.0, 1.0])."
        )

    sampling_interval = float(model_config.sampling_interval_seconds)
    if not math.isfinite(sampling_interval) or sampling_interval <= 0.0:
        raise ValueError(
            f"Invalid sampling_interval_seconds: {sampling_interval} (expected > 0)."
        )

    multiplier = float(gap_multiplier)
    if not math.isfinite(multiplier) or multiplier < 0.0:
        raise ValueError(f"Invalid gap_multiplier: {gap_multiplier} (expected >= 0).")

    max_duration: float | None = None
    if video_duration_seconds is not None:
        dur = float(video_duration_seconds)
        if not math.isfinite(dur) or dur < 0.0:
            raise ValueError(
                f"Invalid video_duration_seconds: {video_duration_seconds} (expected >= 0)."
            )
        max_duration = dur

    if not frames:
        return []

    suspicious_records: list[_SuspiciousFrameRecord] = []
    for frame in frames:
        # Ignore failed frame predictions; never treat failures as suspicious.
        if frame.inference_status != "success":
            continue

        timestamp = _validate_timestamp(frame.timestamp_seconds, frame.frame_index)
        fake_prob = _resolve_fake_probability(frame)

        if fake_prob >= suspicious_threshold:
            suspicious_records.append(
                _SuspiciousFrameRecord(
                    frame_index=frame.frame_index,
                    timestamp_seconds=timestamp,
                    fake_probability=fake_prob,
                )
            )

    if not suspicious_records:
        return []

    suspicious_records.sort(key=lambda rec: (rec.timestamp_seconds, rec.frame_index))

    max_gap = multiplier * sampling_interval
    half_interval = sampling_interval / 2.0

    groups: list[list[_SuspiciousFrameRecord]] = [[suspicious_records[0]]]
    for record in suspicious_records[1:]:
        prev_record = groups[-1][-1]
        gap = record.timestamp_seconds - prev_record.timestamp_seconds
        if gap <= max_gap + GAP_FLOAT_TOLERANCE:
            groups[-1].append(record)
        else:
            groups.append([record])

    intervals: list[EstimatedSuspiciousInterval] = []
    for group in groups:
        start_time = max(0.0, group[0].timestamp_seconds - half_interval)
        end_time = group[-1].timestamp_seconds + half_interval
        if max_duration is not None:
            end_time = min(end_time, max_duration)
        end_time = max(start_time, end_time)
        duration = max(0.0, end_time - start_time)

        fake_scores = [rec.fake_probability for rec in group]
        intervals.append(
            EstimatedSuspiciousInterval(
                start_time_seconds=start_time,
                end_time_seconds=end_time,
                duration_seconds=duration,
                suspicious_frame_count=len(group),
                frame_indices=[rec.frame_index for rec in group],
                mean_fake_probability=sum(fake_scores) / len(fake_scores),
                max_fake_probability=max(fake_scores),
            )
        )

    return intervals
