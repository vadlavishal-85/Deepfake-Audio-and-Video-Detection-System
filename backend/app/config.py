"""Centralized configuration and artifact paths for the REALREEL backend.

All default paths are resolved relative to the ``backend/`` directory so that
no machine-specific absolute paths are hardcoded.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Base backend directory: backend/app/config.py -> backend/
BACKEND_DIR: Path = Path(__file__).resolve().parent.parent

# ImageNet normalization parameters matching the trained EfficientNet-B0 model
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
EXPECTED_CLASS_MAPPING: dict[str, int] = {"FAKE": 0, "REAL": 1}
DEFAULT_SAMPLING_STRATEGY: str = "uniform"
DEFAULT_FACE_CROP_PADDING_RATIO: float = 0.20
DEFAULT_FACE_SCORE_THRESHOLD: float = 0.6
DEFAULT_FACE_NMS_THRESHOLD: float = 0.3
DEFAULT_FACE_TOP_K: int = 5000
DEFAULT_INTERVAL_GAP_MULTIPLIER: float = 1.5
DEFAULT_MAX_UPLOAD_SIZE_BYTES: int = 100 * 1024 * 1024  # 100 MB
DEFAULT_UPLOAD_CHUNK_SIZE_BYTES: int = 1024 * 1024  # 1 MB streaming chunks
DEFAULT_ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4",)
DEFAULT_ALLOWED_VIDEO_MIME_TYPES: tuple[str, ...] = ("video/mp4",)


def _resolve_path(env_var: str, default_relative: str) -> Path:
    """Resolve a path from an environment variable or relative to BACKEND_DIR."""
    override = os.getenv(env_var)
    if override:
        candidate = Path(override)
        return candidate if candidate.is_absolute() else (BACKEND_DIR / candidate).resolve()
    return (BACKEND_DIR / default_relative).resolve()


def to_relative_posix(path: Path) -> str:
    """Return a clean POSIX path relative to BACKEND_DIR when possible."""
    try:
        return path.resolve().relative_to(BACKEND_DIR).as_posix()
    except ValueError:
        return path.name


@dataclass(frozen=True)
class ModelConfig:
    """Structured representation of ``realreel_config.json``."""

    project: str
    model_name: str
    model_type: str
    input_size: tuple[int, int]
    classes: tuple[str, ...]
    num_classes: int
    video_aggregation: str
    video_classification_threshold: float
    frame_suspiciousness_threshold: float
    sampling_interval_seconds: float
    frames_per_video: int
    face_detector: str
    localization_method: str
    localization_warning: str

    @property
    def class_mapping(self) -> dict[str, int]:
        """Return label-to-index mapping preserving exported class ordering."""
        return {label: idx for idx, label in enumerate(self.classes)}

    @property
    def input_height(self) -> int:
        """Return configured model input height."""
        return self.input_size[0]

    @property
    def input_width(self) -> int:
        """Return configured model input width."""
        return self.input_size[1]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        """Validate and construct ``ModelConfig`` from parsed JSON content."""
        required_keys = (
            "project",
            "model_name",
            "model_type",
            "input_size",
            "classes",
            "num_classes",
            "video_aggregation",
            "video_classification_threshold",
            "frame_suspiciousness_threshold",
            "sampling_interval_seconds",
            "frames_per_video",
            "face_detector",
            "localization_method",
            "localization_warning",
        )
        missing = [key for key in required_keys if key not in data]
        if missing:
            raise ValueError(f"Missing required config keys: {missing}")

        input_size = data["input_size"]
        if not isinstance(input_size, list) or len(input_size) != 2:
            raise ValueError("Config field 'input_size' must be a list of two integers.")

        classes = data["classes"]
        if not isinstance(classes, list) or len(classes) != int(data["num_classes"]):
            raise ValueError("Config field 'classes' length must match 'num_classes'.")

        return cls(
            project=str(data["project"]),
            model_name=str(data["model_name"]),
            model_type=str(data["model_type"]),
            input_size=(int(input_size[0]), int(input_size[1])),
            classes=tuple(str(label) for label in classes),
            num_classes=int(data["num_classes"]),
            video_aggregation=str(data["video_aggregation"]),
            video_classification_threshold=float(data["video_classification_threshold"]),
            frame_suspiciousness_threshold=float(data["frame_suspiciousness_threshold"]),
            sampling_interval_seconds=float(data["sampling_interval_seconds"]),
            frames_per_video=int(data["frames_per_video"]),
            face_detector=str(data["face_detector"]),
            localization_method=str(data["localization_method"]),
            localization_warning=str(data["localization_warning"]),
        )


@dataclass(frozen=True)
class Settings:
    """Application settings and relative artifact locations."""

    app_name: str = "REALREEL"
    app_title: str = "REALREEL API"
    app_description: str = (
        "Video-only deepfake detection and suspicious segment estimation backend "
        "(no audio analysis, audio-video fusion, or lip-sync detection)."
    )
    app_version: str = "0.8.0"
    phase: str = "Phase 7 - Video Upload and Validation API"
    modality: str = "video-only"
    # Detection endpoints are not implemented yet; upload validation runs no inference.
    inference_enabled: bool = False
    sampling_strategy: str = DEFAULT_SAMPLING_STRATEGY
    face_crop_padding_ratio: float = DEFAULT_FACE_CROP_PADDING_RATIO
    face_score_threshold: float = DEFAULT_FACE_SCORE_THRESHOLD
    face_nms_threshold: float = DEFAULT_FACE_NMS_THRESHOLD
    face_top_k: int = DEFAULT_FACE_TOP_K
    interval_gap_multiplier: float = DEFAULT_INTERVAL_GAP_MULTIPLIER
    max_upload_size_bytes: int = field(
        default_factory=lambda: int(
            os.getenv("REALREEL_MAX_UPLOAD_SIZE_BYTES", str(DEFAULT_MAX_UPLOAD_SIZE_BYTES))
        )
    )
    upload_chunk_size_bytes: int = DEFAULT_UPLOAD_CHUNK_SIZE_BYTES
    allowed_video_extensions: tuple[str, ...] = DEFAULT_ALLOWED_VIDEO_EXTENSIONS
    allowed_video_mime_types: tuple[str, ...] = DEFAULT_ALLOWED_VIDEO_MIME_TYPES

    backend_dir: Path = BACKEND_DIR
    config_path: Path = field(
        default_factory=lambda: _resolve_path("REALREEL_CONFIG_PATH", "config/realreel_config.json")
    )
    model_path: Path = field(
        default_factory=lambda: _resolve_path("REALREEL_MODEL_PATH", "models/realreel_efficientnet_b0.pth")
    )
    face_detector_path: Path = field(
        default_factory=lambda: _resolve_path(
            "REALREEL_FACE_DETECTOR_PATH", "models/face_detection_yunet_2023mar.onnx"
        )
    )
    uploads_dir: Path = field(
        default_factory=lambda: _resolve_path("REALREEL_UPLOADS_DIR", "uploads")
    )
    device: str = field(default_factory=lambda: os.getenv("REALREEL_DEVICE", "auto"))
    imagenet_mean: tuple[float, float, float] = IMAGENET_MEAN
    imagenet_std: tuple[float, float, float] = IMAGENET_STD


settings = Settings()


def load_model_config(config_path: Path | None = None) -> ModelConfig:
    """Load and validate ``realreel_config.json`` from disk."""
    path = config_path or settings.config_path
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {to_relative_posix(path)}")

    with path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    if not isinstance(raw_data, dict):
        raise ValueError("Configuration JSON must contain an object at the top level.")

    return ModelConfig.from_dict(raw_data)
