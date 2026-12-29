"""FastAPI entry point for REALREEL (Phase 1 backend foundation).

Only ``GET /`` and ``GET /health`` are implemented in Phase 1.
Upload, prediction, and suspicious-interval endpoints are intentionally omitted
until later phases.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.config import ModelConfig, load_model_config, settings, to_relative_posix
from app.model_loader import resolve_device
from app.schemas import (
    ArtifactStatus,
    ErrorResponse,
    HealthResponse,
    ModelConfigSummary,
    RootResponse,
)

logger = logging.getLogger("realreel.backend")

app = FastAPI(
    title=settings.app_title,
    description=settings.app_description,
    version=settings.app_version,
)


def _check_file_artifact(path: Path, expect_non_empty: bool = True) -> ArtifactStatus:
    """Return existence and size status for a file artifact."""
    exists = path.is_file()
    size = path.stat().st_size if exists else None
    valid: bool | None = None
    details: str | None = None

    if not exists:
        valid = False
        details = "File not found."
    elif expect_non_empty and (size is None or size == 0):
        valid = False
        details = "File is empty."
    else:
        valid = True
        details = "Present and non-empty." if expect_non_empty else "Present."

    return ArtifactStatus(
        exists=exists,
        path=to_relative_posix(path),
        size_bytes=size,
        is_directory=False,
        valid=valid,
        details=details,
    )


def _check_dir_artifact(path: Path) -> ArtifactStatus:
    """Return existence status for a directory artifact."""
    exists = path.is_dir()
    return ArtifactStatus(
        exists=exists,
        path=to_relative_posix(path),
        size_bytes=None,
        is_directory=True,
        valid=exists,
        details="Directory available." if exists else "Directory not found.",
    )


def _check_torchvision_warning() -> str | None:
    """Report if torchvision is unavailable without blocking startup."""
    try:
        import importlib.util

        if importlib.util.find_spec("torchvision") is None:
            return (
                "torchvision is not installed in the current environment; "
                "required before Phase 2 model loading and inference."
            )
    except Exception as exc:
        return f"Could not verify torchvision availability: {exc}"
    return None


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON for unexpected server errors."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    payload = ErrorResponse(detail="Internal server error.", error_type=type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=payload.model_dump(),
    )


@app.get("/", response_model=RootResponse, tags=["General"])
async def root() -> RootResponse:
    """Return project name and basic welcome message."""
    return RootResponse(
        project=settings.app_name,
        message="Welcome to the REALREEL backend API for video-only deepfake detection.",
        modality=settings.modality,
        phase=settings.phase,
        version=settings.app_version,
        inference_enabled=settings.inference_enabled,
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health() -> HealthResponse:
    """Return backend health, artifact availability, and loaded configuration summary."""
    warnings: list[str] = []

    config_artifact = _check_file_artifact(settings.config_path)
    model_artifact = _check_file_artifact(settings.model_path)
    yunet_artifact = _check_file_artifact(settings.face_detector_path)
    uploads_artifact = _check_dir_artifact(settings.uploads_dir)

    artifacts = {
        "model_config": config_artifact,
        "model_checkpoint": model_artifact,
        "face_detector_onnx": yunet_artifact,
        "uploads_dir": uploads_artifact,
    }

    model_config: ModelConfig | None = None
    config_summary: ModelConfigSummary | None = None
    config_loaded = False

    try:
        model_config = load_model_config(settings.config_path)
        config_loaded = True
        config_artifact.valid = True
        config_artifact.details = "JSON parsed and validated."
        config_summary = ModelConfigSummary(
            project=model_config.project,
            model_name=model_config.model_name,
            model_type=model_config.model_type,
            input_size=model_config.input_size,
            classes=list(model_config.classes),
            num_classes=model_config.num_classes,
            class_mapping=model_config.class_mapping,
            video_aggregation=model_config.video_aggregation,
            video_classification_threshold=model_config.video_classification_threshold,
            frame_suspiciousness_threshold=model_config.frame_suspiciousness_threshold,
            sampling_interval_seconds=model_config.sampling_interval_seconds,
            frames_per_video=model_config.frames_per_video,
            face_detector=model_config.face_detector,
            localization_method=model_config.localization_method,
            localization_warning=model_config.localization_warning,
        )
    except Exception as exc:
        config_loaded = False
        config_artifact.valid = False
        config_artifact.details = f"Failed to load configuration: {exc}"
        warnings.append(f"Configuration error: {exc}")

    for name, artifact in artifacts.items():
        if not artifact.exists or artifact.valid is False:
            warnings.append(f"Artifact '{name}' is not ready: {artifact.details}")

    tv_warning = _check_torchvision_warning()
    if tv_warning:
        warnings.append(tv_warning)

    artifacts_ok = all(artifact.exists and artifact.valid is not False for artifact in artifacts.values())
    overall_status = "ok" if (config_loaded and artifacts_ok) else "degraded"

    return HealthResponse(
        status=overall_status,
        project=settings.app_name,
        modality=settings.modality,
        phase=settings.phase,
        inference_enabled=settings.inference_enabled,
        device=resolve_device(),
        config_loaded=config_loaded,
        artifacts=artifacts,
        model_config_summary=config_summary,
        warnings=warnings,
    )
