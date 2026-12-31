"""Pydantic schemas for the REALREEL backend API.

Phase 2 wires ``RootResponse`` and an expanded ``HealthResponse`` (including
runtime package versions, EfficientNet-B0 load state, and YuNet initialization
state) to active endpoints. Detection schemas remain unattached to HTTP routes
until Phase 3+.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    """Response schema for ``GET /``."""

    project: str
    message: str
    modality: str = "video-only"
    phase: str
    version: str
    inference_enabled: bool = False


class ArtifactStatus(BaseModel):
    """Status summary for a required backend file or directory."""

    exists: bool
    path: str
    size_bytes: int | None = None
    is_directory: bool = False
    valid: bool | None = None
    details: str | None = None


class PackageStatus(BaseModel):
    """Runtime availability and version of a critical ML dependency."""

    available: bool
    version: str | None = None
    error: str | None = None


class ModelStatus(BaseModel):
    """Load status and checkpoint metadata for EfficientNet-B0."""

    loaded: bool
    architecture: str = "EfficientNet-B0"
    checkpoint_path: str
    checkpoint_exists: bool
    class_mapping: dict[str, int] | None = None
    class_mapping_verified: bool = False
    weights_only_load: bool | None = None
    epoch: int | None = None
    validation_loss: float | None = None
    validation_accuracy: float | None = None
    device: str
    error: str | None = None


class FaceDetectorStatus(BaseModel):
    """Initialization status for the OpenCV YuNet ONNX face detector."""

    initialized: bool
    detector_name: str = "YuNet"
    onnx_path: str
    onnx_exists: bool
    opencv_version: str | None = None
    error: str | None = None


class ModelConfigSummary(BaseModel):
    """Public summary of values loaded from ``realreel_config.json``."""

    project: str
    model_name: str
    model_type: str
    input_size: tuple[int, int]
    classes: list[str]
    num_classes: int
    class_mapping: dict[str, int]
    video_aggregation: str
    video_classification_threshold: float
    frame_suspiciousness_threshold: float
    sampling_interval_seconds: float
    frames_per_video: int
    face_detector: str
    localization_method: str
    localization_warning: str


class HealthResponse(BaseModel):
    """Response schema for ``GET /health``."""

    status: Literal["ok", "degraded"]
    project: str
    modality: str = "video-only"
    phase: str
    inference_enabled: bool = False
    device: str
    config_loaded: bool
    model_loaded: bool
    face_detector_initialized: bool
    detection_endpoint_registered: bool = True
    packages: dict[str, PackageStatus] = Field(default_factory=dict)
    model_status: ModelStatus
    face_detector_status: FaceDetectorStatus
    artifacts: dict[str, ArtifactStatus]
    model_config_summary: ModelConfigSummary | None = None
    warnings: list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Standard JSON error payload."""

    detail: str
    error_type: str


# ---------------------------------------------------------------------------
# Phase 3A video inspection & frame-sampling schemas
# ---------------------------------------------------------------------------


class VideoMetadata(BaseModel):
    """Metadata extracted from a video file using OpenCV ``VideoCapture``."""

    filename: str
    duration_seconds: float | None = Field(default=None, ge=0.0)
    fps: float | None = Field(default=None, ge=0.0)
    total_frames: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    resolution: str
    codec: str | None = None
    can_open: bool
    can_decode: bool
    error: str | None = None


class SampledFrameInfo(BaseModel):
    """Metadata describing a single deterministically sampled video frame."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    original_width: int = Field(gt=0)
    original_height: int = Field(gt=0)
    preprocessed_width: int | None = Field(default=None, gt=0)
    preprocessed_height: int | None = Field(default=None, gt=0)


class VideoSamplingResult(BaseModel):
    """Structured result of inspecting and uniformly sampling a video."""

    metadata: VideoMetadata
    sampling_strategy: str
    requested_frame_count: int = Field(ge=1)
    sampled_frame_count: int = Field(ge=0)
    frame_indices: list[int] = Field(default_factory=list)
    frames: list[SampledFrameInfo] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 3B face detection & face-cropping schemas
# ---------------------------------------------------------------------------


class FaceBoundingBox(BaseModel):
    """Axis-aligned pixel bounding box validated against frame boundaries."""

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(gt=0)
    y2: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    area: int = Field(gt=0)


class FaceDetection(BaseModel):
    """Single validated face detection produced by YuNet."""

    bbox: FaceBoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    raw_xywh: tuple[float, float, float, float] | None = None


class FaceCropMetadata(BaseModel):
    """Coordinates and dimensions describing a padded/clipped face crop."""

    crop_bbox: FaceBoundingBox
    padding_ratio: float = Field(ge=0.0)
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    output_width: int = Field(gt=0)
    output_height: int = Field(gt=0)
    clipped: bool = False


class FaceDetectionResult(BaseModel):
    """Complete face-detection and selection outcome for a single frame."""

    face_detected: bool
    detector_name: str = "YuNet"
    detections: list[FaceDetection] = Field(default_factory=list)
    valid_face_count: int = Field(ge=0)
    ignored_detection_count: int = Field(default=0, ge=0)
    selected_face: FaceDetection | None = None
    selected_bbox: FaceBoundingBox | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    crop_metadata: FaceCropMetadata | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    input_source: Literal["face_crop", "full_frame_fallback"]


class SampledFrameFaceResult(BaseModel):
    """Per-frame metadata linking Phase 3A sampling with Phase 3B face detection."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    original_width: int = Field(gt=0)
    original_height: int = Field(gt=0)
    face_detected: bool
    detections: list[FaceDetection] = Field(default_factory=list)
    valid_face_count: int = Field(ge=0)
    ignored_detection_count: int = Field(default=0, ge=0)
    selected_bbox: FaceBoundingBox | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    crop_metadata: FaceCropMetadata | None = None
    output_width: int = Field(gt=0)
    output_height: int = Field(gt=0)
    fallback_used: bool
    fallback_reason: str | None = None
    input_source: Literal["face_crop", "full_frame_fallback"]


# ---------------------------------------------------------------------------
# Phase 4 EfficientNet-B0 frame-level inference schemas
# ---------------------------------------------------------------------------


class FrameInferenceResult(BaseModel):
    """Per-frame EfficientNet-B0 inference outcome preserving Phase 3A/3B metadata."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    input_source: Literal["face_crop", "full_frame_fallback"]
    face_detected: bool
    fake_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    real_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    predicted_label: Literal["FAKE", "REAL"] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    inference_status: Literal["success", "error"]
    error: str | None = None


class BatchFrameInferenceResult(BaseModel):
    """Collection of per-frame inference outputs (no video-level aggregation)."""

    model_name: str
    device: str
    class_mapping: dict[str, int]
    total_frames: int = Field(ge=0)
    succeeded_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    face_crop_count: int = Field(ge=0)
    fallback_count: int = Field(ge=0)
    frames: list[FrameInferenceResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 5 video-level score aggregation schemas
# ---------------------------------------------------------------------------


class VideoProbabilityStats(BaseModel):
    """Aggregated probability statistics across successful frame predictions."""

    average_real_probability: float = Field(ge=0.0, le=1.0)
    average_fake_probability: float = Field(ge=0.0, le=1.0)
    min_real_probability: float = Field(ge=0.0, le=1.0)
    max_real_probability: float = Field(ge=0.0, le=1.0)


class FramePredictionSummary(BaseModel):
    """Counts summarizing sampled, successful, failed, and source frame types."""

    total_sampled_frames: int = Field(ge=0)
    successful_frames: int = Field(ge=0)
    failed_frames: int = Field(ge=0)
    successful_face_crop_frames: int = Field(ge=0)
    successful_fallback_frames: int = Field(ge=0)


class FailedFrameError(BaseModel):
    """Error detail retained for a frame whose inference failed."""

    frame_index: int = Field(ge=0)
    error: str


# ---------------------------------------------------------------------------
# Phase 6 estimated suspicious interval schema
# ---------------------------------------------------------------------------


class EstimatedSuspiciousInterval(BaseModel):
    """Estimated suspicious interval produced by heuristic sampled-frame grouping.

    These intervals are heuristic estimates only and are NOT exact manipulated
    segments or ground-truth-validated boundaries.
    """

    start_time_seconds: float = Field(ge=0.0)
    end_time_seconds: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=0.0)
    suspicious_frame_count: int = Field(ge=1)
    frame_indices: list[int] = Field(default_factory=list)
    mean_fake_probability: float = Field(ge=0.0, le=1.0)
    max_fake_probability: float = Field(ge=0.0, le=1.0)


class VideoPredictionResult(BaseModel):
    """Video-level deepfake classification result preserving frame-level records."""

    video_id: str | None = None
    filename: str | None = None
    aggregation_status: Literal["success", "partial", "failed", "insufficient_data"]
    aggregation_method: str
    threshold: float = Field(ge=0.0, le=1.0)
    predicted_label: Literal["FAKE", "REAL"] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    stats: VideoProbabilityStats | None = None
    summary: FramePredictionSummary
    failed_errors: list[FailedFrameError] = Field(default_factory=list)
    frames: list[FrameInferenceResult] = Field(default_factory=list)
    estimated_suspicious_intervals: list[EstimatedSuspiciousInterval] = Field(default_factory=list)
    localization_method: str | None = None
    localization_warning: str | None = None
    video_metadata: VideoMetadata | None = None
    message: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Phase 7 video upload & validation schemas
# ---------------------------------------------------------------------------


class VideoUploadResponse(BaseModel):
    """Structured response returned after a video upload passes validation."""

    status: Literal["uploaded"] = "uploaded"
    video_id: str
    stored_filename: str
    original_filename: str
    content_type: str
    file_size_bytes: int = Field(gt=0)
    metadata: VideoMetadata
    detection_executed: bool = False
    message: str


# ---------------------------------------------------------------------------
# Phase 2+ / Phase 3B+ schemas (not wired to HTTP endpoints yet)
# ---------------------------------------------------------------------------


class ImagePredictionResult(BaseModel):
    """Output schema for single-image/frame EfficientNet-B0 inference."""

    fake_probability: float = Field(ge=0.0, le=1.0)
    real_probability: float = Field(ge=0.0, le=1.0)
    predicted_label: Literal["FAKE", "REAL"]
    confidence: float = Field(ge=0.0, le=1.0)


class FramePrediction(BaseModel):
    """Schema placeholder for a single sampled frame's classification output."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    face_detected: bool
    fake_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    real_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    is_suspicious: bool | None = None


class SuspiciousInterval(BaseModel):
    """Schema placeholder for a heuristically grouped suspicious interval."""

    start_time_seconds: float = Field(ge=0.0)
    end_time_seconds: float = Field(ge=0.0)
    suspicious_frame_count: int = Field(ge=1)
    average_fake_probability: float = Field(ge=0.0, le=1.0)


class VideoAnalysisResponse(BaseModel):
    """Schema placeholder for future video-level detection responses."""

    filename: str
    predicted_label: Literal["FAKE", "REAL"]
    average_real_probability: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    frames_analyzed: int = Field(ge=0)
    frame_predictions: list[FramePrediction] = Field(default_factory=list)
    suspicious_intervals: list[SuspiciousInterval] = Field(default_factory=list)
    localization_warning: str
