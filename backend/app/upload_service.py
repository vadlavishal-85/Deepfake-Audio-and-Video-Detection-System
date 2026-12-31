"""Secure streaming video upload and validation service (Phase 7).

Validates filename extension, MIME type, bounded streaming upload size, and
actual OpenCV video decodability using the existing ``inspect_video_metadata``
function from Phase 3A. Partial or invalid files are cleaned up on every
failure path.

Note: Uploading and validating a video does NOT execute deepfake detection.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path, PurePosixPath, PureWindowsPath

from fastapi import UploadFile, status

from app.config import settings
from app.schemas import VideoUploadResponse
from app.video_processor import inspect_video_metadata

logger = logging.getLogger("realreel.upload")


class UploadValidationError(Exception):
    """Safe, HTTP-mapped upload validation failure with no internal path leakage."""

    def __init__(self, status_code: int, detail: str, error_type: str = "UploadValidationError") -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_type = error_type


def _sanitize_display_filename(raw_filename: str | None) -> str:
    """Strip directory components and control characters for safe display only."""
    if not raw_filename:
        return ""
    cleaned = raw_filename.replace("\x00", "").strip()
    if not cleaned:
        return ""
    # Strip both POSIX and Windows directory prefixes so traversal strings collapse safely.
    posix_name = PurePosixPath(cleaned).name
    windows_name = PureWindowsPath(posix_name).name
    return windows_name.strip()


def _validate_extension(display_filename: str, allowed_extensions: tuple[str, ...]) -> str:
    """Validate that the uploaded filename has an allowed lowercase extension."""
    if not display_filename:
        raise UploadValidationError(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a filename.",
            error_type="MissingFilename",
        )
    extension = Path(display_filename).suffix.lower()
    allowed_normalized = tuple(ext.lower() for ext in allowed_extensions)
    if not extension or extension not in allowed_normalized:
        allowed_str = ", ".join(allowed_normalized)
        raise UploadValidationError(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension. Allowed extensions: {allowed_str}.",
            error_type="UnsupportedFileExtension",
        )
    return extension


def _validate_content_type(
    raw_content_type: str | None,
    allowed_mime_types: tuple[str, ...],
) -> str:
    """Validate the uploaded MIME content type (ignoring optional parameters)."""
    normalized = (raw_content_type or "").split(";", 1)[0].strip().lower()
    allowed_normalized = tuple(mime.lower() for mime in allowed_mime_types)
    if not normalized or normalized not in allowed_normalized:
        allowed_str = ", ".join(allowed_normalized)
        raise UploadValidationError(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type. Allowed content types: {allowed_str}.",
            error_type="UnsupportedContentType",
        )
    return normalized


def _generate_safe_filename(extension: str) -> tuple[str, str]:
    """Generate a collision-resistant server-side video ID and safe filename."""
    video_id = uuid.uuid4().hex
    return video_id, f"{video_id}{extension}"


def _ensure_within_directory(target_path: Path, base_dir: Path) -> Path:
    """Verify ``target_path`` resolves strictly inside ``base_dir``."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise UploadValidationError(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid upload target path.",
            error_type="InvalidUploadPath",
        ) from exc
    return resolved_target


def _safe_unlink(path: Path | None) -> None:
    """Best-effort deletion for partial or invalid uploaded files."""
    if path is None:
        return
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        logger.warning("Failed to remove invalid/partial upload file: %s", type(exc).__name__)


async def save_and_validate_video_upload(
    upload_file: UploadFile,
    uploads_dir: Path | None = None,
    max_size_bytes: int | None = None,
    chunk_size_bytes: int | None = None,
    allowed_extensions: tuple[str, ...] | None = None,
    allowed_mime_types: tuple[str, ...] | None = None,
) -> VideoUploadResponse:
    """Stream an incoming video upload to disk, enforce limits, and validate via OpenCV."""
    resolved_uploads_dir = (uploads_dir or settings.uploads_dir).resolve()
    resolved_max_bytes = (
        settings.max_upload_size_bytes if max_size_bytes is None else int(max_size_bytes)
    )
    resolved_chunk_bytes = (
        settings.upload_chunk_size_bytes if chunk_size_bytes is None else int(chunk_size_bytes)
    )
    resolved_extensions = (
        settings.allowed_video_extensions if allowed_extensions is None else allowed_extensions
    )
    resolved_mime_types = (
        settings.allowed_video_mime_types if allowed_mime_types is None else allowed_mime_types
    )

    target_path: Path | None = None
    try:
        display_filename = _sanitize_display_filename(upload_file.filename)
        extension = _validate_extension(display_filename, resolved_extensions)
        content_type = _validate_content_type(upload_file.content_type, resolved_mime_types)

        resolved_uploads_dir.mkdir(parents=True, exist_ok=True)
        video_id, stored_filename = _generate_safe_filename(extension)
        target_path = _ensure_within_directory(
            resolved_uploads_dir / stored_filename,
            resolved_uploads_dir,
        )

        total_bytes = 0
        # Open exclusively ('xb') so an existing stored file can never be overwritten.
        with target_path.open("xb") as handle:
            while True:
                chunk = await upload_file.read(resolved_chunk_bytes)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > resolved_max_bytes:
                    raise UploadValidationError(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"Uploaded file exceeds the maximum allowed size of "
                            f"{resolved_max_bytes} bytes."
                        ),
                        error_type="FileTooLarge",
                    )
                handle.write(chunk)

        if total_bytes == 0:
            raise UploadValidationError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded video file is empty.",
                error_type="EmptyFile",
            )

        metadata = inspect_video_metadata(target_path)
        if not metadata.can_open or not metadata.can_decode:
            raise UploadValidationError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is not a valid, readable MP4 video.",
                error_type="InvalidVideoFile",
            )
        if metadata.width <= 0 or metadata.height <= 0:
            raise UploadValidationError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded video does not contain usable frame dimensions.",
                error_type="InvalidVideoMetadata",
            )

        return VideoUploadResponse(
            status="uploaded",
            video_id=video_id,
            stored_filename=stored_filename,
            original_filename=display_filename,
            content_type=content_type,
            file_size_bytes=total_bytes,
            metadata=metadata,
            detection_executed=False,
            message=(
                "Video uploaded and validated successfully. "
                "Deepfake detection has not yet been executed."
            ),
        )
    except UploadValidationError:
        _safe_unlink(target_path)
        raise
    except Exception:
        _safe_unlink(target_path)
        raise
    finally:
        await upload_file.close()
