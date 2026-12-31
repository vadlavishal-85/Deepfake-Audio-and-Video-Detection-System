"""Video detection service connecting uploaded files to the REALREEL pipeline.

Reuses existing initialized components without reloading models per request:
- ``upload_service`` generated IDs (32-char lowercase hex UUIDs)
- ``aggregator.run_video_pipeline()`` executing:
  ``sample_frames() -> process_sampled_frames() -> predict_processed_frames()
  -> aggregate_video_predictions() -> identify_suspicious_intervals()``

Uses a simple ``threading.Lock`` to serialize concurrent detection calls on the
shared CPU EfficientNet-B0 model and YuNet detector (whose ``setInputSize``
mutates internal detector state).

Note: Estimated suspicious intervals are heuristic approximations derived from
sparsely sampled frames and are NOT ground-truth-validated boundaries.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import status

from app.aggregator import run_video_pipeline
from app.config import ModelConfig, settings
from app.schemas import VideoPredictionResult
from app.video_processor import VideoProcessingError

if TYPE_CHECKING:
    from app.model_loader import RealReelModelLoader
    from app.video_processor import VideoProcessor

logger = logging.getLogger("realreel.detection")

# Matches uuid.uuid4().hex produced by upload_service._generate_safe_filename()
VIDEO_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_default_inference_lock = threading.Lock()


class DetectionServiceError(Exception):
    """Safe HTTP-mapped detection error without exposing internal paths or tracebacks."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        error_type: str = "DetectionError",
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_type = error_type


def validate_video_id(video_id: str) -> str:
    """Validate that ``video_id`` strictly matches a 32-character lowercase hex UUID."""
    if not video_id or not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise DetectionServiceError(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid video ID format.",
            error_type="InvalidVideoId",
        )
    return video_id


def resolve_uploaded_video_path(
    video_id: str,
    uploads_dir: Path | None = None,
    allowed_extensions: tuple[str, ...] | None = None,
) -> Path:
    """Safely resolve a previously uploaded video path inside ``uploads_dir``."""
    safe_id = validate_video_id(video_id)
    resolved_base = (uploads_dir or settings.uploads_dir).resolve()
    extensions = allowed_extensions or settings.allowed_video_extensions

    for ext in extensions:
        candidate = (resolved_base / f"{safe_id}{ext.lower()}").resolve()
        try:
            candidate.relative_to(resolved_base)
        except ValueError as exc:
            raise DetectionServiceError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid video ID.",
                error_type="InvalidVideoId",
            ) from exc
        if candidate.is_file():
            return candidate

    raise DetectionServiceError(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Uploaded video not found.",
        error_type="VideoNotFound",
    )


def _build_result_message(result: VideoPredictionResult) -> str:
    """Build a clear human-readable message distinguishing classification and estimates."""
    if result.aggregation_status == "success":
        return (
            "Detection completed successfully. Video-level classification reflects the "
            "frozen average REAL probability threshold; any suspicious intervals are "
            "heuristic estimates from sampled frames."
        )
    if result.aggregation_status == "partial":
        return (
            "Detection completed with partial frame failures. Only successful frame "
            "predictions were aggregated; failed frames are listed separately. "
            "Any suspicious intervals are heuristic estimates from sampled frames."
        )
    if result.aggregation_status == "insufficient_data":
        return (
            "Video could not be classified because no usable sampled frames were available."
        )
    return (
        "Video could not be classified because all sampled frame predictions failed."
    )


def detect_uploaded_video(
    video_id: str,
    video_processor: "VideoProcessor | None",
    model_loader: "RealReelModelLoader | None",
    model_config: ModelConfig | None,
    uploads_dir: Path | None = None,
    inference_lock: threading.Lock | None = None,
    num_frames: int | None = None,
) -> VideoPredictionResult:
    """Execute the full REALREEL detection pipeline for an already-uploaded video.

    Uploaded videos are never deleted after detection.
    """
    video_path = resolve_uploaded_video_path(video_id=video_id, uploads_dir=uploads_dir)

    if model_config is None:
        raise DetectionServiceError(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model configuration is not initialized.",
            error_type="ConfigurationNotReady",
        )
    if (
        video_processor is None
        or not video_processor.face_detector_initialized
        or video_processor.face_detector is None
    ):
        raise DetectionServiceError(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Face detector is not initialized.",
            error_type="FaceDetectorNotReady",
        )
    if model_loader is None or not model_loader.is_loaded or model_loader.model is None:
        raise DetectionServiceError(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Detection model is not initialized.",
            error_type="ModelNotReady",
        )

    lock = inference_lock if inference_lock is not None else _default_inference_lock
    try:
        # Serialize access to shared CPU EfficientNet-B0 and YuNet (setInputSize).
        with lock:
            result = run_video_pipeline(
                video_path=video_path,
                video_processor=video_processor,
                model_loader=model_loader,
                model_config=model_config,
                num_frames=num_frames,
            )
    except VideoProcessingError as exc:
        logger.warning("Video processing failed for video_id=%s: %s", video_id, exc)
        raise DetectionServiceError(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded video could not be processed or contains no readable frames.",
            error_type="VideoProcessingFailed",
        ) from exc
    except DetectionServiceError:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during detection for video_id=%s", video_id)
        raise DetectionServiceError(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected internal error while analyzing the video.",
            error_type="DetectionInternalError",
        ) from exc

    return result.model_copy(
        update={
            "video_id": video_id,
            "message": _build_result_message(result),
        }
    )
