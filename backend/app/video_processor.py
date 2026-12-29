"""YuNet face detector initialization and Phase 3+ video processing foundation.

REALREEL is strictly video-only (no audio extraction or audio-video fusion).
Phase 2 implements ONLY YuNet ONNX initialization via OpenCV ``FaceDetectorYN``
(kept separate from EfficientNet-B0 model loading). The full frame-sampling and
face-detection video pipeline remains deferred to Phase 3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import ModelConfig, settings, to_relative_posix


class VideoProcessor:
    """Manages YuNet initialization and future video preprocessing hooks."""

    def __init__(
        self,
        model_config: ModelConfig,
        face_detector_path: Path | None = None,
    ) -> None:
        self.model_config = model_config
        self.face_detector_path = face_detector_path or settings.face_detector_path
        self.input_size: tuple[int, int] = model_config.input_size
        self.frames_per_video: int = model_config.frames_per_video
        self.sampling_interval_seconds: float = model_config.sampling_interval_seconds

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

    def sample_frames(self, video_path: Path) -> list[tuple[int, float, Any]]:
        """Sample frames from a video at the configured interval (Phase 3)."""
        raise NotImplementedError(
            "Frame sampling is not implemented in Phase 2. It will be added in Phase 3."
        )

    def detect_and_crop_face(self, frame: Any) -> Any | None:
        """Detect and crop the primary face using YuNet (Phase 3)."""
        raise NotImplementedError(
            "YuNet face detection pipeline is not implemented in Phase 2. It will be added in Phase 3."
        )

    def preprocess_frame(self, face_image: Any) -> Any:
        """Resize and normalize a cropped face image to model input shape (Phase 3)."""
        raise NotImplementedError(
            "Video frame preprocessing pipeline is not implemented in Phase 2. It will be added in Phase 3."
        )

    def process_video(self, video_path: Path) -> list[Any]:
        """Run the full video preprocessing pipeline (Phase 3)."""
        raise NotImplementedError(
            "Full video processing is not implemented in Phase 2. It will be added in Phase 3."
        )
