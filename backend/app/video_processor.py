"""Video metadata inspection, deterministic frame sampling, preprocessing, and YuNet init.

REALREEL is strictly video-only (no audio extraction or audio-video fusion).

Implemented in Phase 2:
- Standalone YuNet ONNX initialization via OpenCV ``FaceDetectorYN``.

Implemented in Phase 3A:
- Video metadata inspection (``inspect_video_metadata``).
- Deterministic uniform frame sampling (``compute_uniform_frame_indices``,
  ``sample_video_frames``).
- BGR-to-RGB frame preprocessing and resizing (``preprocess_frame``).

Deferred to later phases:
- Face detection and face cropping (``detect_and_crop_face``).
- EfficientNet-B0 inference over sampled frames.
- Video-level score aggregation and suspicious interval identification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import DEFAULT_SAMPLING_STRATEGY, ModelConfig, settings, to_relative_posix
from app.schemas import SampledFrameInfo, VideoMetadata, VideoSamplingResult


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
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise VideoProcessingError(
            f"Input frame has invalid dimensions: {tuple(frame.shape)}."
        )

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


class VideoProcessor:
    """Manages YuNet initialization, video inspection, frame sampling, and preprocessing."""

    def __init__(
        self,
        model_config: ModelConfig,
        face_detector_path: Path | None = None,
        sampling_strategy: str = settings.sampling_strategy,
    ) -> None:
        self.model_config = model_config
        self.face_detector_path = face_detector_path or settings.face_detector_path
        self.input_size: tuple[int, int] = model_config.input_size
        self.frames_per_video: int = model_config.frames_per_video
        self.sampling_interval_seconds: float = model_config.sampling_interval_seconds
        self.sampling_strategy: str = sampling_strategy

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
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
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
                score_threshold,
                nms_threshold,
                top_k,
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

    def detect_and_crop_face(self, frame: Any) -> Any | None:
        """Detect and crop the primary face using YuNet (deferred to Phase 3B)."""
        raise NotImplementedError(
            "YuNet face detection pipeline is not implemented in Phase 3A."
        )

    def process_video(self, video_path: Path) -> list[Any]:
        """Run the full video preprocessing pipeline (deferred to Phase 3B+)."""
        raise NotImplementedError(
            "Full video processing pipeline is not implemented in Phase 3A."
        )
