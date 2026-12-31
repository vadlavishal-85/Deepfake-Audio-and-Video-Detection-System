"""FastAPI entry point for REALREEL (Phase 2 AI model integration).

Only ``GET /`` and ``GET /health`` are implemented.
On startup, the application attempts to genuinely load:
1. ``realreel_config.json``
2. The trained EfficientNet-B0 checkpoint (via ``RealReelModelLoader``)
3. The YuNet ONNX face detector (via ``VideoProcessor``, initialized separately)

Video upload, prediction, and suspicious-interval endpoints are intentionally
omitted until Phase 3+.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.config import ModelConfig, load_model_config, settings, to_relative_posix
from app.detection_service import DetectionServiceError, detect_uploaded_video
from app.model_loader import RealReelModelLoader, resolve_device
from app.schemas import (
    ArtifactStatus,
    ErrorResponse,
    FaceDetectorStatus,
    HealthResponse,
    ModelConfigSummary,
    ModelStatus,
    PackageStatus,
    RootResponse,
    VideoPredictionResult,
    VideoUploadResponse,
)
from app.upload_service import UploadValidationError, save_and_validate_video_upload
from app.video_processor import VideoProcessor

logger = logging.getLogger("realreel.backend")


def _check_package(import_name: str) -> PackageStatus:
    """Safely inspect whether a Python package is importable and read its version."""
    try:
        module = __import__(import_name)
        version = getattr(module, "__version__", None)
        return PackageStatus(available=True, version=str(version) if version else None)
    except Exception as exc:
        return PackageStatus(available=False, version=None, error=f"{type(exc).__name__}: {exc}")


def _check_file_artifact(path: Path, expect_non_empty: bool = True) -> ArtifactStatus:
    """Return existence and size status for a file artifact."""
    exists = path.is_file()
    size = path.stat().st_size if exists else None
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


def _initialize_runtime(target_app: FastAPI) -> None:
    """Load config, EfficientNet-B0 checkpoint, and YuNet separately at startup."""
    target_app.state.model_config = None
    target_app.state.config_error = None
    target_app.state.model_loader = None
    target_app.state.model_load_error = None
    target_app.state.video_processor = None
    target_app.state.face_detector_error = None
    target_app.state.inference_lock = threading.Lock()

    try:
        model_config = load_model_config(settings.config_path)
        target_app.state.model_config = model_config
    except Exception as exc:
        target_app.state.config_error = f"{type(exc).__name__}: {exc}"
        logger.error("Failed to load REALREEL config: %s", exc)
        return

    # 1. Load trained EfficientNet-B0 checkpoint
    loader = RealReelModelLoader(model_config=model_config)
    target_app.state.model_loader = loader
    try:
        loader.load_model()
        logger.info(
            "Loaded EfficientNet-B0 checkpoint (%s) on device=%s",
            to_relative_posix(settings.model_path),
            loader.device,
        )
    except Exception as exc:
        target_app.state.model_load_error = f"{type(exc).__name__}: {exc}"
        logger.error("Failed to load EfficientNet-B0 checkpoint: %s", exc)

    # 2. Initialize YuNet face detector separately from EfficientNet-B0
    processor = VideoProcessor(model_config=model_config)
    target_app.state.video_processor = processor
    try:
        processor.initialize_face_detector()
        logger.info(
            "Initialized YuNet face detector (%s)",
            to_relative_posix(settings.face_detector_path),
        )
    except Exception as exc:
        target_app.state.face_detector_error = f"{type(exc).__name__}: {exc}"
        logger.error("Failed to initialize YuNet face detector: %s", exc)


@asynccontextmanager
async def lifespan(target_app: FastAPI) -> AsyncIterator[None]:
    """Initialize backend model components on startup."""
    _initialize_runtime(target_app)
    yield


app = FastAPI(
    title=settings.app_title,
    description=settings.app_description,
    version=settings.app_version,
    lifespan=lifespan,
)


@app.exception_handler(DetectionServiceError)
async def detection_service_exception_handler(
    request: Request,
    exc: DetectionServiceError,
) -> JSONResponse:
    """Return structured JSON for detection errors without leaking internal paths."""
    payload = ErrorResponse(detail=exc.detail, error_type=exc.error_type)
    return JSONResponse(
        status_code=exc.status_code,
        content=payload.model_dump(),
    )


@app.exception_handler(UploadValidationError)
async def upload_validation_exception_handler(
    request: Request,
    exc: UploadValidationError,
) -> JSONResponse:
    """Return structured JSON for rejected video uploads without leaking internal paths."""
    payload = ErrorResponse(detail=exc.detail, error_type=exc.error_type)
    return JSONResponse(
        status_code=exc.status_code,
        content=payload.model_dump(),
    )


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
async def health(request: Request) -> HealthResponse:
    """Return backend health, ML runtime versions, model load state, and YuNet status."""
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

    packages = {
        "torch": _check_package("torch"),
        "torchvision": _check_package("torchvision"),
        "opencv-python": _check_package("cv2"),
    }

    model_config: ModelConfig | None = getattr(request.app.state, "model_config", None)
    config_error: str | None = getattr(request.app.state, "config_error", None)
    config_loaded = model_config is not None
    config_summary: ModelConfigSummary | None = None

    if model_config is not None:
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
    else:
        config_artifact.valid = False
        details = config_error or "Configuration not loaded."
        config_artifact.details = details
        warnings.append(f"Configuration error: {details}")

    loader: RealReelModelLoader | None = getattr(request.app.state, "model_loader", None)
    model_load_error: str | None = getattr(request.app.state, "model_load_error", None)
    resolved_device = loader.device if loader is not None else resolve_device()
    model_loaded = bool(loader is not None and loader.is_loaded and loader.model is not None)
    meta = loader.metadata if loader is not None else None

    model_status = ModelStatus(
        loaded=model_loaded,
        architecture=model_config.model_name if model_config else "EfficientNet-B0",
        checkpoint_path=to_relative_posix(settings.model_path),
        checkpoint_exists=model_artifact.exists,
        class_mapping=meta.class_mapping if meta else None,
        class_mapping_verified=bool(loader.class_mapping_verified) if loader else False,
        weights_only_load=meta.weights_only_load if meta else None,
        epoch=meta.epoch if meta else None,
        validation_loss=meta.validation_loss if meta else None,
        validation_accuracy=meta.validation_accuracy if meta else None,
        device=resolved_device,
        error=model_load_error or (loader.load_error if loader else None),
    )

    processor: VideoProcessor | None = getattr(request.app.state, "video_processor", None)
    face_detector_error: str | None = getattr(request.app.state, "face_detector_error", None)
    face_detector_initialized = bool(
        processor is not None
        and processor.face_detector_initialized
        and processor.face_detector is not None
    )

    face_detector_status = FaceDetectorStatus(
        initialized=face_detector_initialized,
        detector_name=model_config.face_detector if model_config else "YuNet",
        onnx_path=to_relative_posix(settings.face_detector_path),
        onnx_exists=yunet_artifact.exists,
        opencv_version=(
            processor.opencv_version
            if processor and processor.opencv_version
            else packages["opencv-python"].version
        ),
        error=face_detector_error or (processor.face_detector_error if processor else None),
    )

    for pkg_name, pkg_status in packages.items():
        if not pkg_status.available:
            warnings.append(f"Package '{pkg_name}' is unavailable: {pkg_status.error}")

    if processor is not None:
        warnings.extend(processor.warnings)

    for name, artifact in artifacts.items():
        if not artifact.exists or artifact.valid is False:
            warnings.append(f"Artifact '{name}' is not ready: {artifact.details}")

    if not model_loaded:
        warnings.append(
            f"EfficientNet-B0 model is not loaded: {model_status.error or 'startup load did not run.'}"
        )

    if not face_detector_initialized:
        warnings.append(
            f"YuNet face detector is not initialized: {face_detector_status.error or 'startup init did not run.'}"
        )

    artifacts_ok = all(artifact.exists and artifact.valid is not False for artifact in artifacts.values())
    overall_status = (
        "ok"
        if (config_loaded and artifacts_ok and model_loaded and face_detector_initialized)
        else "degraded"
    )

    detection_endpoint_registered = any(
        getattr(route, "path", None) == "/api/v1/videos/{video_id}/detect"
        for route in request.app.routes
    )
    runtime_inference_ready = bool(
        settings.inference_enabled
        and config_loaded
        and model_loaded
        and face_detector_initialized
        and detection_endpoint_registered
    )

    return HealthResponse(
        status=overall_status,
        project=settings.app_name,
        modality=settings.modality,
        phase=settings.phase,
        inference_enabled=runtime_inference_ready,
        device=resolved_device,
        config_loaded=config_loaded,
        model_loaded=model_loaded,
        face_detector_initialized=face_detector_initialized,
        detection_endpoint_registered=detection_endpoint_registered,
        packages=packages,
        model_status=model_status,
        face_detector_status=face_detector_status,
        artifacts=artifacts,
        model_config_summary=config_summary,
        warnings=warnings,
    )


@app.post(
    "/api/v1/videos/upload",
    response_model=VideoUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Videos"],
    responses={
        400: {"model": ErrorResponse, "description": "Empty, invalid, or unreadable video"},
        413: {"model": ErrorResponse, "description": "Upload exceeds maximum allowed size"},
        415: {"model": ErrorResponse, "description": "Unsupported extension or content type"},
        500: {"model": ErrorResponse, "description": "Unexpected internal server error"},
    },
)
async def upload_video(file: UploadFile = File(...)) -> VideoUploadResponse:
    """Upload and validate an MP4 video without executing deepfake detection."""
    return await save_and_validate_video_upload(file)


@app.post(
    "/api/v1/videos/{video_id}/detect",
    response_model=VideoPredictionResult,
    status_code=status.HTTP_200_OK,
    tags=["Videos"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid video ID format"},
        404: {"model": ErrorResponse, "description": "Uploaded video not found"},
        422: {
            "model": VideoPredictionResult,
            "description": (
                "Video unreadable (ErrorResponse) or all frames failed / insufficient "
                "usable frames (VideoPredictionResult with predicted_label=null)"
            ),
        },
        500: {"model": ErrorResponse, "description": "Unexpected internal server error"},
    },
)
def detect_video(video_id: str, request: Request) -> VideoPredictionResult | JSONResponse:
    """Run the REALREEL video-only detection pipeline on an uploaded video.

    Uses a synchronous handler so FastAPI executes CPU-bound inference in a
    worker threadpool without blocking the asyncio event loop. Concurrency on
    shared EfficientNet-B0/YuNet state is serialized via ``app.state.inference_lock``.
    """
    result = detect_uploaded_video(
        video_id=video_id,
        video_processor=getattr(request.app.state, "video_processor", None),
        model_loader=getattr(request.app.state, "model_loader", None),
        model_config=getattr(request.app.state, "model_config", None),
        uploads_dir=None,
        inference_lock=getattr(request.app.state, "inference_lock", None),
    )
    if result.aggregation_status in ("failed", "insufficient_data"):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=result.model_dump(),
        )
    return result
