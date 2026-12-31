"""Video metadata inspection, frame sampling, preprocessing, and YuNet face cropping.

REALREEL is strictly video-only (no audio extraction or audio-video fusion).

Implemented in Phase 2:
- Standalone YuNet ONNX initialization via OpenCV ``FaceDetectorYN``.

Implemented in Phase 3A:
- Video metadata inspection (``inspect_video_metadata``).
- Deterministic uniform frame sampling (``compute_uniform_frame_indices``,
  ``sample_video_frames``).
- BGR-to-RGB frame preprocessing and resizing (``preprocess_frame``).

Implemented in Phase 3B:
- YuNet face detection and bounding-box validation (``detect_faces_in_frame``).
- Largest-face selection by bounding-box area (``select_largest_face``).
- Configurable padded/clipped face cropping (``crop_face_region``).
- Explicit full-frame fallback when no valid face is detected
  (``detect_and_crop_face``).
- Batch processing over Phase 3A ``SampledFrame`` objects
  (``process_sampled_frames``).

Deferred to later phases:
- EfficientNet-B0 inference over sampled frames.
- Video-level score aggregation and suspicious interval identification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import (
    DEFAULT_FACE_CROP_PADDING_RATIO,
    DEFAULT_FACE_NMS_THRESHOLD,
    DEFAULT_FACE_SCORE_THRESHOLD,
    DEFAULT_FACE_TOP_K,
    DEFAULT_SAMPLING_STRATEGY,
    ModelConfig,
    settings,
    to_relative_posix,
)
from app.schemas import (
    FaceBoundingBox,
    FaceCropMetadata,
    FaceDetection,
    FaceDetectionResult,
    SampledFrameFaceResult,
    SampledFrameInfo,
    VideoMetadata,
    VideoSamplingResult,
)

# OpenCV FaceDetectorYN outputs rows with 15 values:
# [x, y, w, h, 5 facial landmarks (10 values), confidence_score]
YUNET_MIN_COLUMNS = 15
YUNET_SCORE_INDEX = 14


class VideoProcessingError(ValueError):
    """Raised when a video or frame cannot be inspected, sampled, or preprocessed."""


@dataclass
class SampledFrame:
    """In-memory container preserving original and preprocessed frame arrays."""

    frame_index: int
    timestamp_seconds: float
    original_width: int
    original_height: int
    original_frame: np.ndarray
    preprocessed_frame: np.ndarray | None = None


@dataclass
class FaceCropResult:
    """In-memory result of running face detection and cropping on one BGR frame."""

    detection: FaceDetectionResult
    original_frame: np.ndarray
    processed_image: np.ndarray


@dataclass
class ProcessedSampledFrame:
    """In-memory container combining Phase 3A sampling metadata and Phase 3B crop output."""

    metadata: SampledFrameFaceResult
    original_frame: np.ndarray
    processed_image: np.ndarray


def _validate_bgr_frame(frame: Any) -> tuple[int, int]:
    """Validate an OpenCV BGR image array and return ``(height, width)``."""
    if frame is None:
        raise VideoProcessingError("Input frame is None.")
    if not isinstance(frame, np.ndarray):
        raise VideoProcessingError(
            f"Input frame must be a numpy.ndarray, got {type(frame).__name__}."
        )
    if frame.size == 0:
        raise VideoProcessingError("Input frame is empty.")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise VideoProcessingError(
            f"Expected BGR frame with shape (H, W, 3), got {tuple(frame.shape)}."
        )
    height, width = int(frame.shape[0]), int(frame.shape[1])
    if height <= 0 or width <= 0:
        raise VideoProcessingError(
            f"Input frame has invalid dimensions: {tuple(frame.shape)}."
        )
    return height, width


def _decode_fourcc(fourcc_value: float) -> str | None:
    """Decode an OpenCV ``CAP_PROP_FOURCC`` numeric code into a 4-char string."""
    try:
        code = int(fourcc_value)
    except (TypeError, ValueError):
        return None
    if code <= 0:
        return None
    chars = [chr((code >> (8 * shift)) & 0xFF) for shift in range(4)]
    codec = "".join(chars).strip("\x00 ")
    if not codec or not all(32 <= ord(ch) <= 126 for ch in codec):
        return None
    return codec


def _calculate_timestamp(
    frame_index: int,
    fps: float | None,
    capture_pos_msec: float | None = None,
) -> float:
    """Compute a frame timestamp in seconds safely without dividing by zero."""
    if fps is not None and math.isfinite(fps) and fps > 0.0:
        return float(frame_index / fps)
    if capture_pos_msec is not None and math.isfinite(capture_pos_msec) and capture_pos_msec >= 0.0:
        return float(capture_pos_msec / 1000.0)
    return 0.0


def compute_uniform_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Compute deterministic, duplicate-free, uniformly spaced frame indices.

    Uses ``floor(linspace(0, total_frames - 1, num_frames))`` when
    ``total_frames >= num_frames``. Because the spacing between consecutive
    samples is ``>= 1.0``, flooring guarantees strictly increasing indices
    with zero duplicates for every valid ``total_frames`` and ``num_frames``.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    if total_frames <= 0:
        return []
    if total_frames <= num_frames:
        return list(range(total_frames))
    if num_frames == 1:
        return [0]

    positions = np.linspace(0, total_frames - 1, num=num_frames)
    indices = [int(math.floor(pos)) for pos in positions]
    return indices


def preprocess_frame(
    frame: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Validate, convert BGR to RGB, and resize a decoded OpenCV frame.

    Parameters
    ----------
    frame:
        Decoded OpenCV image array in BGR order with shape ``(H, W, 3)``.
    target_size:
        Target ``(height, width)`` tuple matching ``ModelConfig.input_size``.

    Returns
    -------
    np.ndarray
        Contiguous ``uint8`` RGB image with shape ``(height, width, 3)``.
    """
    _validate_bgr_frame(frame)

    target_height, target_width = int(target_size[0]), int(target_size[1])
    if target_height <= 0 or target_width <= 0:
        raise VideoProcessingError(
            f"target_size dimensions must be positive, got {target_size}."
        )

    import cv2

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    src_h, src_w = rgb_frame.shape[:2]
    interpolation = (
        cv2.INTER_AREA if (src_h > target_height or src_w > target_width) else cv2.INTER_LINEAR
    )
    resized = cv2.resize(rgb_frame, (target_width, target_height), interpolation=interpolation)
    return np.ascontiguousarray(resized)


def inspect_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect a video file using ``cv2.VideoCapture`` and return structured metadata.

    Invalid, missing, empty, or corrupted video files return a ``VideoMetadata``
    object with ``can_open`` / ``can_decode`` set to ``False`` and a clear
    ``error`` message rather than raising an unhandled exception.
    """
    path = Path(video_path)
    filename = path.name

    def _failed(error: str, can_open: bool = False) -> VideoMetadata:
        return VideoMetadata(
            filename=filename,
            duration_seconds=None,
            fps=None,
            total_frames=0,
            width=0,
            height=0,
            resolution="0x0",
            codec=None,
            can_open=can_open,
            can_decode=False,
            error=error,
        )

    if not path.exists():
        return _failed(f"Video file not found: {filename}")
    if not path.is_file():
        return _failed(f"Video path is not a file: {filename}")
    if path.stat().st_size == 0:
        return _failed(f"Video file is empty: {filename}")

    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return _failed(f"Failed to open video file: {filename}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps: float | None = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else None

        raw_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        total_frames = int(raw_frames) if (math.isfinite(raw_frames) and raw_frames > 0.0) else 0

        width = int(max(0, round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0))))
        height = int(max(0, round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0))))
        codec = _decode_fourcc(float(cap.get(cv2.CAP_PROP_FOURCC) or 0.0))

        can_decode, first_frame = cap.read()
        if not can_decode or first_frame is None or first_frame.size == 0:
            return VideoMetadata(
                filename=filename,
                duration_seconds=None,
                fps=fps,
                total_frames=total_frames,
                width=width,
                height=height,
                resolution=f"{width}x{height}",
                codec=codec,
                can_open=True,
                can_decode=False,
                error=f"Video opened but failed to decode frames: {filename}",
            )

        if width <= 0 or height <= 0:
            height, width = int(first_frame.shape[0]), int(first_frame.shape[1])

        duration_seconds: float | None = None
        if fps is not None and fps > 0.0 and total_frames > 0:
            duration_seconds = float(total_frames / fps)

        return VideoMetadata(
            filename=filename,
            duration_seconds=duration_seconds,
            fps=fps,
            total_frames=total_frames,
            width=width,
            height=height,
            resolution=f"{width}x{height}",
            codec=codec,
            can_open=True,
            can_decode=True,
            error=None,
        )
    except Exception as exc:
        return _failed(f"Error inspecting video '{filename}': {type(exc).__name__}: {exc}")
    finally:
        cap.release()


def sample_video_frames(
    video_path: str | Path,
    num_frames: int = 10,
    target_size: tuple[int, int] = (224, 224),
    include_preprocessed: bool = True,
    sampling_strategy: str = DEFAULT_SAMPLING_STRATEGY,
) -> tuple[VideoSamplingResult, list[SampledFrame]]:
    """Deterministically sample frames uniformly across a video file.

    Returns both a Pydantic ``VideoSamplingResult`` (metadata + frame descriptors)
    and a list of ``SampledFrame`` objects holding original BGR frames (and
    optional resized RGB frames) for downstream stages.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    if sampling_strategy != "uniform":
        raise ValueError(
            f"Unsupported sampling_strategy '{sampling_strategy}'. Expected 'uniform'."
        )

    path = Path(video_path)
    metadata = inspect_video_metadata(path)
    if not metadata.can_open or not metadata.can_decode:
        raise VideoProcessingError(metadata.error or f"Cannot decode video: {path.name}")

    import cv2

    cap = cv2.VideoCapture(str(path))
    sampled_frames: list[SampledFrame] = []
    frame_infos: list[SampledFrameInfo] = []
    try:
        if not cap.isOpened():
            raise VideoProcessingError(f"Failed to open video file: {path.name}")

        effective_total_frames = metadata.total_frames
        if effective_total_frames <= 0:
            # Fallback for containers without a valid frame-count header:
            # perform a deterministic sequential count before sampling.
            counted = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                counted += 1
            if counted <= 0:
                raise VideoProcessingError(f"No decodable frames found in video: {path.name}")
            effective_total_frames = counted
            duration = (
                float(effective_total_frames / metadata.fps)
                if (metadata.fps is not None and metadata.fps > 0.0)
                else metadata.duration_seconds
            )
            metadata = metadata.model_copy(
                update={"total_frames": effective_total_frames, "duration_seconds": duration}
            )
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        selected_indices = compute_uniform_frame_indices(effective_total_frames, num_frames)

        for frame_index in selected_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                raise VideoProcessingError(
                    f"Failed to decode sampled frame index {frame_index} in '{path.name}'."
                )

            pos_msec_raw = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            timestamp = _calculate_timestamp(frame_index, metadata.fps, pos_msec_raw)
            orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])

            preprocessed: np.ndarray | None = None
            pre_w: int | None = None
            pre_h: int | None = None
            if include_preprocessed:
                preprocessed = preprocess_frame(frame, target_size=target_size)
                pre_h, pre_w = int(preprocessed.shape[0]), int(preprocessed.shape[1])

            sampled_frames.append(
                SampledFrame(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp,
                    original_width=orig_w,
                    original_height=orig_h,
                    original_frame=frame,
                    preprocessed_frame=preprocessed,
                )
            )
            frame_infos.append(
                SampledFrameInfo(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp,
                    original_width=orig_w,
                    original_height=orig_h,
                    preprocessed_width=pre_w,
                    preprocessed_height=pre_h,
                )
            )

        result = VideoSamplingResult(
            metadata=metadata,
            sampling_strategy=sampling_strategy,
            requested_frame_count=num_frames,
            sampled_frame_count=len(sampled_frames),
            frame_indices=selected_indices,
            frames=frame_infos,
        )
        return result, sampled_frames
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Phase 3B: Face detection, largest-face selection, cropping, and fallback
# ---------------------------------------------------------------------------


def _build_bbox(x1: int, y1: int, x2: int, y2: int) -> FaceBoundingBox:
    """Create a validated ``FaceBoundingBox`` from clipped integer coordinates."""
    width = x2 - x1
    height = y2 - y1
    return FaceBoundingBox(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        width=width,
        height=height,
        area=width * height,
    )


def _parse_yunet_detections(
    raw_faces: Any,
    frame_width: int,
    frame_height: int,
    min_confidence: float = 0.0,
) -> tuple[list[FaceDetection], int]:
    """Validate raw YuNet detection rows against frame boundaries.

    Returns ``(valid_detections, ignored_detection_count)``. Malformed rows,
    non-finite coordinates/scores, non-positive sizes, boxes completely outside
    frame boundaries, or detections below ``min_confidence`` are rejected
    without crashing.
    """
    if raw_faces is None:
        return [], 0

    try:
        arr = np.asarray(raw_faces)
    except Exception:
        return [], 1

    if arr.size == 0:
        return [], 0
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        return [], 1

    valid: list[FaceDetection] = []
    ignored = 0

    for row in arr:
        if row.shape[0] < YUNET_MIN_COLUMNS:
            ignored += 1
            continue

        try:
            x = float(row[0])
            y = float(row[1])
            w = float(row[2])
            h = float(row[3])
            score = float(row[YUNET_SCORE_INDEX])
        except (TypeError, ValueError):
            ignored += 1
            continue

        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(w)
            and math.isfinite(h)
            and math.isfinite(score)
        ):
            ignored += 1
            continue

        if w <= 0.0 or h <= 0.0:
            ignored += 1
            continue

        if score < 0.0 or score < min_confidence:
            ignored += 1
            continue

        confidence = min(1.0, max(0.0, score))

        x1 = max(0, int(math.floor(x)))
        y1 = max(0, int(math.floor(y)))
        x2 = min(frame_width, int(math.ceil(x + w)))
        y2 = min(frame_height, int(math.ceil(y + h)))

        if x2 <= x1 or y2 <= y1:
            ignored += 1
            continue

        valid.append(
            FaceDetection(
                bbox=_build_bbox(x1, y1, x2, y2),
                confidence=confidence,
                raw_xywh=(x, y, w, h),
            )
        )

    return valid, ignored


def detect_faces_in_frame(
    frame: np.ndarray,
    detector: Any,
    score_threshold: float = 0.0,
) -> tuple[list[FaceDetection], int]:
    """Run an initialized YuNet detector on a validated BGR frame.

    Returns ``(valid_detections, ignored_detection_count)``.
    """
    height, width = _validate_bgr_frame(frame)

    if detector is None:
        raise RuntimeError(
            "YuNet face detector is not initialized. Call initialize_face_detector() first."
        )
    if not hasattr(detector, "setInputSize") or not hasattr(detector, "detect"):
        raise VideoProcessingError(
            "Provided face detector does not expose required setInputSize/detect methods."
        )

    try:
        detector.setInputSize((width, height))
        detection_output = detector.detect(frame)
    except Exception as exc:
        raise VideoProcessingError(
            f"YuNet face detection failed: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(detection_output, tuple) or len(detection_output) != 2:
        raise VideoProcessingError(
            "YuNet detector returned an unexpected output format (expected 2-tuple)."
        )

    _, raw_faces = detection_output
    return _parse_yunet_detections(
        raw_faces=raw_faces,
        frame_width=width,
        frame_height=height,
        min_confidence=score_threshold,
    )


def select_largest_face(detections: list[FaceDetection]) -> FaceDetection | None:
    """Select the largest valid detected face by bounding-box area.

    Breaks area ties deterministically using higher detection confidence.
    """
    if not detections:
        return None
    return max(detections, key=lambda det: (det.bbox.area, det.confidence))


def crop_face_region(
    frame: np.ndarray,
    bbox: FaceBoundingBox,
    padding_ratio: float = DEFAULT_FACE_CROP_PADDING_RATIO,
    target_size: tuple[int, int] = (224, 224),
) -> tuple[np.ndarray, FaceCropMetadata]:
    """Apply configurable padding, clip to frame bounds, crop, convert RGB, and resize.

    Does NOT mutate the input BGR frame.
    """
    frame_h, frame_w = _validate_bgr_frame(frame)

    if not math.isfinite(padding_ratio) or padding_ratio < 0.0:
        raise VideoProcessingError(
            f"padding_ratio must be a finite non-negative number, got {padding_ratio}."
        )

    pad_x = bbox.width * padding_ratio
    pad_y = bbox.height * padding_ratio

    raw_x1 = bbox.x1 - pad_x
    raw_y1 = bbox.y1 - pad_y
    raw_x2 = bbox.x2 + pad_x
    raw_y2 = bbox.y2 + pad_y

    clipped = raw_x1 < 0.0 or raw_y1 < 0.0 or raw_x2 > frame_w or raw_y2 > frame_h

    crop_x1 = max(0, int(math.floor(raw_x1)))
    crop_y1 = max(0, int(math.floor(raw_y1)))
    crop_x2 = min(frame_w, int(math.ceil(raw_x2)))
    crop_y2 = min(frame_h, int(math.ceil(raw_y2)))

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        raise VideoProcessingError(
            f"Clipped face crop region is empty: ({crop_x1}, {crop_y1}, {crop_x2}, {crop_y2})."
        )

    crop_bgr = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop_bgr.size == 0:
        raise VideoProcessingError("Extracted face crop array is empty.")

    crop_rgb = preprocess_frame(crop_bgr, target_size=target_size)
    out_h, out_w = int(crop_rgb.shape[0]), int(crop_rgb.shape[1])

    metadata = FaceCropMetadata(
        crop_bbox=_build_bbox(crop_x1, crop_y1, crop_x2, crop_y2),
        padding_ratio=float(padding_ratio),
        source_width=frame_w,
        source_height=frame_h,
        output_width=out_w,
        output_height=out_h,
        clipped=clipped,
    )
    return crop_rgb, metadata


def detect_and_crop_face(
    frame: np.ndarray,
    detector: Any,
    target_size: tuple[int, int] = (224, 224),
    padding_ratio: float = DEFAULT_FACE_CROP_PADDING_RATIO,
    detector_name: str = "YuNet",
    score_threshold: float = 0.0,
) -> FaceCropResult:
    """Detect faces, select the largest valid face, crop to RGB, or fall back cleanly.

    When no valid face is detected, preserves the original frame, sets
    ``face_detected=False``, ``fallback_used=True``, records a clear reason,
    does NOT fabricate a bounding box, and returns the resized full frame as
    the fallback RGB image.
    """
    _validate_bgr_frame(frame)

    detections, ignored_count = detect_faces_in_frame(
        frame=frame,
        detector=detector,
        score_threshold=score_threshold,
    )
    selected_face = select_largest_face(detections)

    if selected_face is not None:
        crop_rgb, crop_metadata = crop_face_region(
            frame=frame,
            bbox=selected_face.bbox,
            padding_ratio=padding_ratio,
            target_size=target_size,
        )
        detection_result = FaceDetectionResult(
            face_detected=True,
            detector_name=detector_name,
            detections=detections,
            valid_face_count=len(detections),
            ignored_detection_count=ignored_count,
            selected_face=selected_face,
            selected_bbox=selected_face.bbox,
            confidence=selected_face.confidence,
            crop_metadata=crop_metadata,
            fallback_used=False,
            fallback_reason=None,
            input_source="face_crop",
        )
        return FaceCropResult(
            detection=detection_result,
            original_frame=frame,
            processed_image=crop_rgb,
        )

    fallback_rgb = preprocess_frame(frame, target_size=target_size)
    if ignored_count > 0:
        reason = (
            f"No valid face detections remained after rejecting {ignored_count} "
            "invalid detection(s); using full frame as fallback."
        )
    else:
        reason = "No face detected in frame; using full frame as fallback."

    detection_result = FaceDetectionResult(
        face_detected=False,
        detector_name=detector_name,
        detections=[],
        valid_face_count=0,
        ignored_detection_count=ignored_count,
        selected_face=None,
        selected_bbox=None,
        confidence=None,
        crop_metadata=None,
        fallback_used=True,
        fallback_reason=reason,
        input_source="full_frame_fallback",
    )
    return FaceCropResult(
        detection=detection_result,
        original_frame=frame,
        processed_image=fallback_rgb,
    )


def process_sampled_frames(
    sampled_frames: list[SampledFrame],
    detector: Any,
    target_size: tuple[int, int] = (224, 224),
    padding_ratio: float = DEFAULT_FACE_CROP_PADDING_RATIO,
    detector_name: str = "YuNet",
    score_threshold: float = 0.0,
) -> list[ProcessedSampledFrame]:
    """Run face detection and cropping across all Phase 3A ``SampledFrame`` objects.

    Preserves every sampled frame (never silently discards frames) and retains
    sampling metadata alongside detection, selection, crop, and fallback info.
    """
    results: list[ProcessedSampledFrame] = []
    for sampled in sampled_frames:
        crop_result = detect_and_crop_face(
            frame=sampled.original_frame,
            detector=detector,
            target_size=target_size,
            padding_ratio=padding_ratio,
            detector_name=detector_name,
            score_threshold=score_threshold,
        )
        det = crop_result.detection
        out_h, out_w = int(crop_result.processed_image.shape[0]), int(
            crop_result.processed_image.shape[1]
        )

        metadata = SampledFrameFaceResult(
            frame_index=sampled.frame_index,
            timestamp_seconds=sampled.timestamp_seconds,
            original_width=sampled.original_width,
            original_height=sampled.original_height,
            face_detected=det.face_detected,
            detections=det.detections,
            valid_face_count=det.valid_face_count,
            ignored_detection_count=det.ignored_detection_count,
            selected_bbox=det.selected_bbox,
            confidence=det.confidence,
            crop_metadata=det.crop_metadata,
            output_width=out_w,
            output_height=out_h,
            fallback_used=det.fallback_used,
            fallback_reason=det.fallback_reason,
            input_source=det.input_source,
        )
        results.append(
            ProcessedSampledFrame(
                metadata=metadata,
                original_frame=sampled.original_frame,
                processed_image=crop_result.processed_image,
            )
        )
    return results


class VideoProcessor:
    """Manages YuNet initialization, video inspection, sampling, and face cropping."""

    def __init__(
        self,
        model_config: ModelConfig,
        face_detector_path: Path | None = None,
        sampling_strategy: str = settings.sampling_strategy,
        face_crop_padding_ratio: float = settings.face_crop_padding_ratio,
        face_score_threshold: float = settings.face_score_threshold,
        face_nms_threshold: float = settings.face_nms_threshold,
        face_top_k: int = settings.face_top_k,
    ) -> None:
        self.model_config = model_config
        self.face_detector_path = face_detector_path or settings.face_detector_path
        self.input_size: tuple[int, int] = model_config.input_size
        self.frames_per_video: int = model_config.frames_per_video
        self.sampling_interval_seconds: float = model_config.sampling_interval_seconds
        self.sampling_strategy: str = sampling_strategy
        self.face_crop_padding_ratio: float = face_crop_padding_ratio
        self.face_score_threshold: float = face_score_threshold
        self.face_nms_threshold: float = face_nms_threshold
        self.face_top_k: int = face_top_k

        self.face_detector: Any | None = None
        self.face_detector_initialized: bool = False
        self.face_detector_error: str | None = None
        self.opencv_version: str | None = None
        self.warnings: list[str] = []

    def check_face_detector_available(self) -> tuple[bool, str]:
        """Verify that the YuNet ONNX file is present and OpenCV exposes FaceDetectorYN."""
        if not self.face_detector_path.is_file():
            return False, f"ONNX file not found: {to_relative_posix(self.face_detector_path)}"
        if self.face_detector_path.stat().st_size == 0:
            return False, f"ONNX file is empty: {to_relative_posix(self.face_detector_path)}"

        try:
            import cv2
        except ImportError:
            return False, "opencv-python is not installed."

        self.opencv_version = getattr(cv2, "__version__", None)
        if not hasattr(cv2, "FaceDetectorYN"):
            return False, "Installed OpenCV build does not expose FaceDetectorYN."

        return True, "YuNet ONNX artifact present and OpenCV FaceDetectorYN available."

    def initialize_face_detector(
        self,
        input_size: tuple[int, int] = (320, 320),
        score_threshold: float | None = None,
        nms_threshold: float | None = None,
        top_k: int | None = None,
    ) -> Any:
        """Initialize OpenCV ``FaceDetectorYN`` with the local YuNet ONNX artifact."""
        self.face_detector = None
        self.face_detector_initialized = False
        self.face_detector_error = None
        self.warnings = []

        available, reason = self.check_face_detector_available()
        if not available:
            self.face_detector_error = reason
            raise RuntimeError(reason)

        resolved_score = (
            self.face_score_threshold if score_threshold is None else score_threshold
        )
        resolved_nms = self.face_nms_threshold if nms_threshold is None else nms_threshold
        resolved_top_k = self.face_top_k if top_k is None else top_k

        try:
            import cv2

            self.opencv_version = getattr(cv2, "__version__", None)
            if self.opencv_version and self.opencv_version.startswith("5."):
                self.warnings.append(
                    f"OpenCV {self.opencv_version} detected: its new DNN graph engine may log "
                    "a warning that setPreferableTarget is unsupported; monitor face detection "
                    "behavior in Phase 3."
                )

            detector = cv2.FaceDetectorYN.create(
                str(self.face_detector_path),
                "",
                input_size,
                resolved_score,
                resolved_nms,
                resolved_top_k,
            )
            if detector is None:
                raise RuntimeError("cv2.FaceDetectorYN.create() returned None.")

            self.face_detector = detector
            self.face_detector_initialized = True
            return detector
        except Exception as exc:
            self.face_detector = None
            self.face_detector_initialized = False
            self.face_detector_error = f"{type(exc).__name__}: {exc}"
            raise

    def inspect_video(self, video_path: str | Path) -> VideoMetadata:
        """Inspect video metadata using the configured video processor."""
        return inspect_video_metadata(video_path)

    def sample_frames(
        self,
        video_path: str | Path,
        num_frames: int | None = None,
        include_preprocessed: bool = True,
    ) -> tuple[VideoSamplingResult, list[SampledFrame]]:
        """Sample frames uniformly and deterministically using configured defaults."""
        target_count = self.frames_per_video if num_frames is None else num_frames
        return sample_video_frames(
            video_path=video_path,
            num_frames=target_count,
            target_size=self.input_size,
            include_preprocessed=include_preprocessed,
            sampling_strategy=self.sampling_strategy,
        )

    def preprocess_frame(
        self,
        frame: np.ndarray,
        target_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Convert BGR frame to RGB and resize to the configured model input size."""
        resolved_size = self.input_size if target_size is None else target_size
        return preprocess_frame(frame, target_size=resolved_size)

    def detect_faces(self, frame: np.ndarray) -> tuple[list[FaceDetection], int]:
        """Detect and validate all faces in a BGR frame using the initialized YuNet detector."""
        if not self.face_detector_initialized or self.face_detector is None:
            raise RuntimeError(
                "YuNet face detector is not initialized. Call initialize_face_detector() first."
            )
        return detect_faces_in_frame(frame=frame, detector=self.face_detector)

    def detect_and_crop_face(
        self,
        frame: np.ndarray,
        target_size: tuple[int, int] | None = None,
        padding_ratio: float | None = None,
    ) -> FaceCropResult:
        """Detect, select largest valid face, crop to RGB, or fall back to full frame."""
        if not self.face_detector_initialized or self.face_detector is None:
            raise RuntimeError(
                "YuNet face detector is not initialized. Call initialize_face_detector() first."
            )
        resolved_size = self.input_size if target_size is None else target_size
        resolved_padding = (
            self.face_crop_padding_ratio if padding_ratio is None else padding_ratio
        )
        return detect_and_crop_face(
            frame=frame,
            detector=self.face_detector,
            target_size=resolved_size,
            padding_ratio=resolved_padding,
            detector_name=self.model_config.face_detector,
        )

    def process_sampled_frames(
        self,
        sampled_frames: list[SampledFrame],
        target_size: tuple[int, int] | None = None,
        padding_ratio: float | None = None,
    ) -> list[ProcessedSampledFrame]:
        """Process a list of Phase 3A ``SampledFrame`` objects with YuNet face cropping."""
        if not self.face_detector_initialized or self.face_detector is None:
            raise RuntimeError(
                "YuNet face detector is not initialized. Call initialize_face_detector() first."
            )
        resolved_size = self.input_size if target_size is None else target_size
        resolved_padding = (
            self.face_crop_padding_ratio if padding_ratio is None else padding_ratio
        )
        return process_sampled_frames(
            sampled_frames=sampled_frames,
            detector=self.face_detector,
            target_size=resolved_size,
            padding_ratio=resolved_padding,
            detector_name=self.model_config.face_detector,
        )

    def process_video(self, video_path: Path) -> list[Any]:
        """Run the full end-to-end video pipeline (deferred to Phase 4+)."""
        raise NotImplementedError(
            "Full video processing pipeline is not implemented in Phase 3B."
        )
