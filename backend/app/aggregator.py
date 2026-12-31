"""Video-level probability aggregation and reusable pipeline runner (Phase 5).

Established REALREEL aggregation rule (frozen from validation):
- Average ``real_probability`` across **successful** sampled frames only.
- ``average_real_probability >= threshold (0.70)`` -> ``REAL``
- ``average_real_probability <  threshold (0.70)`` -> ``FAKE``

This module intentionally does NOT implement suspicious interval localization
or expose HTTP upload endpoints.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from app.config import ModelConfig
from app.localizer import identify_suspicious_intervals
from app.schemas import (
    BatchFrameInferenceResult,
    FailedFrameError,
    FrameInferenceResult,
    FramePredictionSummary,
    VideoMetadata,
    VideoPredictionResult,
    VideoProbabilityStats,
)

if TYPE_CHECKING:
    from app.model_loader import RealReelModelLoader
    from app.video_processor import VideoProcessor

PROBABILITY_SUM_TOLERANCE = 1e-4


def _validate_probability(value: float | None, name: str, frame_index: int) -> float:
    """Validate that a probability value is present, finite, and within [0.0, 1.0]."""
    if value is None:
        raise ValueError(f"Frame {frame_index} is marked 'success' but '{name}' is None.")
    prob = float(value)
    if not math.isfinite(prob):
        raise ValueError(f"Frame {frame_index} has non-finite '{name}': {value}.")
    if prob < 0.0 or prob > 1.0:
        raise ValueError(
            f"Frame {frame_index} has out-of-range '{name}': {prob} (expected [0.0, 1.0])."
        )
    return prob


def _validate_timestamp(value: float, frame_index: int) -> float:
    """Validate that a frame timestamp is finite and non-negative."""
    ts = float(value)
    if not math.isfinite(ts) or ts < 0.0:
        raise ValueError(f"Frame {frame_index} has invalid timestamp_seconds: {value}.")
    return ts


def aggregate_video_predictions(
    batch_result: BatchFrameInferenceResult,
    model_config: ModelConfig,
    filename: str | None = None,
    video_metadata: VideoMetadata | None = None,
) -> VideoPredictionResult:
    """Aggregate successful frame-level predictions into a video-level verdict.

    - Reads the frozen video classification threshold from ``model_config``.
    - Uses ONLY ``inference_status == "success"`` frames for probability math.
    - Never fabricates a REAL/FAKE label when zero successful predictions exist.
    - Retains all original frame-level prediction records in their original order.
    """
    threshold = float(model_config.video_classification_threshold)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError(
            f"Invalid video_classification_threshold in config: {threshold} (expected [0.0, 1.0])."
        )

    aggregation_method = model_config.video_aggregation
    raw_frames: list[FrameInferenceResult] = list(batch_result.frames)

    if not raw_frames:
        return VideoPredictionResult(
            filename=filename,
            aggregation_status="insufficient_data",
            aggregation_method=aggregation_method,
            threshold=threshold,
            predicted_label=None,
            confidence=None,
            stats=None,
            summary=FramePredictionSummary(
                total_sampled_frames=0,
                successful_frames=0,
                failed_frames=0,
                successful_face_crop_frames=0,
                successful_fallback_frames=0,
            ),
            failed_errors=[],
            frames=[],
            estimated_suspicious_intervals=[],
            localization_method=model_config.localization_method,
            localization_warning=model_config.localization_warning,
            video_metadata=video_metadata,
            error="No frame predictions available for video-level aggregation.",
        )

    real_probs: list[float] = []
    fake_probs: list[float] = []
    failed_errors: list[FailedFrameError] = []
    successful_face_crop_frames = 0
    successful_fallback_frames = 0

    for frame in raw_frames:
        _validate_timestamp(frame.timestamp_seconds, frame.frame_index)

        if frame.inference_status != "success":
            failed_errors.append(
                FailedFrameError(
                    frame_index=frame.frame_index,
                    error=frame.error or "Frame inference failed without an error message.",
                )
            )
            continue

        real_prob = _validate_probability(
            frame.real_probability, "real_probability", frame.frame_index
        )
        fake_prob = _validate_probability(
            frame.fake_probability, "fake_probability", frame.frame_index
        )
        prob_sum = real_prob + fake_prob
        if not math.isclose(
            prob_sum, 1.0, rel_tol=PROBABILITY_SUM_TOLERANCE, abs_tol=PROBABILITY_SUM_TOLERANCE
        ):
            raise ValueError(
                f"Frame {frame.frame_index} probabilities do not sum to 1.0: "
                f"real={real_prob}, fake={fake_prob}, sum={prob_sum:.6f}."
            )

        real_probs.append(real_prob)
        fake_probs.append(fake_prob)
        if frame.input_source == "face_crop":
            successful_face_crop_frames += 1
        else:
            successful_fallback_frames += 1

    total_frames = len(raw_frames)
    successful_count = len(real_probs)
    failed_count = len(failed_errors)

    summary = FramePredictionSummary(
        total_sampled_frames=total_frames,
        successful_frames=successful_count,
        failed_frames=failed_count,
        successful_face_crop_frames=successful_face_crop_frames,
        successful_fallback_frames=successful_fallback_frames,
    )

    if successful_count == 0:
        return VideoPredictionResult(
            filename=filename,
            aggregation_status="failed",
            aggregation_method=aggregation_method,
            threshold=threshold,
            predicted_label=None,
            confidence=None,
            stats=None,
            summary=summary,
            failed_errors=failed_errors,
            frames=raw_frames,
            estimated_suspicious_intervals=[],
            localization_method=model_config.localization_method,
            localization_warning=model_config.localization_warning,
            video_metadata=video_metadata,
            error="All sampled frames failed inference; cannot produce a video-level label.",
        )

    avg_real = sum(real_probs) / successful_count
    avg_fake = sum(fake_probs) / successful_count
    min_real = min(real_probs)
    max_real = max(real_probs)

    avg_sum = avg_real + avg_fake
    if not math.isclose(
        avg_sum, 1.0, rel_tol=PROBABILITY_SUM_TOLERANCE, abs_tol=PROBABILITY_SUM_TOLERANCE
    ):
        raise ValueError(
            f"Aggregated probabilities do not sum to 1.0: "
            f"avg_real={avg_real}, avg_fake={avg_fake}, sum={avg_sum:.6f}."
        )

    if avg_real >= threshold:
        predicted_label = "REAL"
        confidence = avg_real
    else:
        predicted_label = "FAKE"
        confidence = avg_fake

    stats = VideoProbabilityStats(
        average_real_probability=avg_real,
        average_fake_probability=avg_fake,
        min_real_probability=min_real,
        max_real_probability=max_real,
    )
    status = "partial" if failed_count > 0 else "success"
    video_duration = video_metadata.duration_seconds if video_metadata is not None else None
    estimated_intervals = identify_suspicious_intervals(
        frames=raw_frames,
        model_config=model_config,
        video_duration_seconds=video_duration,
    )

    return VideoPredictionResult(
        filename=filename,
        aggregation_status=status,
        aggregation_method=aggregation_method,
        threshold=threshold,
        predicted_label=predicted_label,
        confidence=confidence,
        stats=stats,
        summary=summary,
        failed_errors=failed_errors,
        frames=raw_frames,
        estimated_suspicious_intervals=estimated_intervals,
        localization_method=model_config.localization_method,
        localization_warning=model_config.localization_warning,
        video_metadata=video_metadata,
        error=None,
    )


def run_video_pipeline(
    video_path: str | Path,
    video_processor: "VideoProcessor",
    model_loader: "RealReelModelLoader",
    model_config: ModelConfig | None = None,
    num_frames: int | None = None,
) -> VideoPredictionResult:
    """Execute the full Phase 3A -> Phase 3B -> Phase 4 -> Phase 5 pipeline.

    Reuses already-initialized ``video_processor`` (YuNet) and ``model_loader``
    (EfficientNet-B0) instances without reloading weights per video.
    """
    if not video_processor.face_detector_initialized or video_processor.face_detector is None:
        raise RuntimeError(
            "YuNet face detector is not initialized. Call initialize_face_detector() first."
        )
    if not model_loader.is_loaded or model_loader.model is None:
        raise RuntimeError(
            "EfficientNet-B0 model is not loaded. Call load_model() first."
        )

    resolved_config = model_config or model_loader.model_config
    path = Path(video_path)

    sampling_result, sampled_frames = video_processor.sample_frames(
        video_path=path,
        num_frames=num_frames,
    )
    processed_frames = video_processor.process_sampled_frames(sampled_frames)
    batch_result = model_loader.predict_processed_frames(processed_frames)

    return aggregate_video_predictions(
        batch_result=batch_result,
        model_config=resolved_config,
        filename=path.name,
        video_metadata=sampling_result.metadata,
    )
