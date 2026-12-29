"""Foundation for future video frame sampling and YuNet face preprocessing.

REALREEL is strictly video-only (no audio extraction or audio-video fusion).
Actual frame sampling, face cropping, and tensor preprocessing are intentionally
deferred to Phase 2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import ModelConfig, settings, to_relative_posix


class VideoProcessor:
    """Placeholder preprocessing service configured from ``realreel_config.json``."""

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

        if not hasattr(cv2, "FaceDetectorYN"):
            return False, "Installed OpenCV build does not expose FaceDetectorYN."

        return True, "YuNet ONNX artifact present and OpenCV FaceDetectorYN available."

    def sample_frames(self, video_path: Path) -> list[tuple[int, float, Any]]:
        """Sample frames from a video at the configured interval (Phase 2)."""
        raise NotImplementedError(
            "Frame sampling is not implemented in Phase 1. It will be added in Phase 2."
        )

    def detect_and_crop_face(self, frame: Any) -> Any | None:
        """Detect and crop the primary face using YuNet (Phase 2)."""
        raise NotImplementedError(
            "YuNet face detection is not implemented in Phase 1. It will be added in Phase 2."
        )

    def preprocess_frame(self, face_image: Any) -> Any:
        """Resize and normalize a cropped face image to model input shape (Phase 2)."""
        raise NotImplementedError(
            "Frame preprocessing is not implemented in Phase 1. It will be added in Phase 2."
        )

    def process_video(self, video_path: Path) -> list[Any]:
        """Run the full video preprocessing pipeline (Phase 2)."""
        raise NotImplementedError(
            "Full video processing is not implemented in Phase 1. It will be added in Phase 2."
        )
