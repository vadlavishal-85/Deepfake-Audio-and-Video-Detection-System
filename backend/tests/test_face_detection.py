"""Unit tests for Phase 3B face detection, selection, cropping, and fallback.

Note: No real face video or image exists in the workspace, so these unit tests
use synthetic BGR arrays and mocked YuNet detector outputs to deterministically
test validation, selection, padding, clipping, resizing, fallback, and metadata
preservation. Mocked tests do NOT claim real-world YuNet detection accuracy.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.config import load_model_config
from app.schemas import FaceBoundingBox, FaceDetectionResult, SampledFrameFaceResult
from app.video_processor import (
    SampledFrame,
    VideoProcessingError,
    VideoProcessor,
    crop_face_region,
    detect_and_crop_face,
    detect_faces_in_frame,
    process_sampled_frames,
    select_largest_face,
)


def _yunet_row(x: float, y: float, w: float, h: float, score: float) -> list[float]:
    """Build a synthetic 15-value YuNet detection row with placeholder landmarks."""
    return [x, y, w, h, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, score]


class _MockYuNetDetector:
    """Minimal mock mimicking OpenCV ``FaceDetectorYN``."""

    def __init__(self, responses: list[object] | None = None, raise_exc: Exception | None = None) -> None:
        self.responses = list(responses) if responses is not None else [(1, None)]
        self.raise_exc = raise_exc
        self.input_sizes: list[tuple[int, int]] = []
        self.call_count = 0

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 (matches OpenCV API)
        self.input_sizes.append(size)

    def detect(self, frame: np.ndarray) -> object:
        idx = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.responses[idx]


class TestFaceDetectionPhase3B(unittest.TestCase):
    """Test suite covering all 14 Phase 3B requirements."""

    def setUp(self) -> None:
        self.model_config = load_model_config()
        self.frame_h = 300
        self.frame_w = 400
        # Background BGR = (10, 20, 30)
        self.frame = np.full((self.frame_h, self.frame_w, 3), (10, 20, 30), dtype=np.uint8)

    def test_01_invalid_input_frame(self) -> None:
        detector = _MockYuNetDetector()
        invalid_inputs = [
            None,
            "not-a-frame",
            np.zeros((100, 100), dtype=np.uint8),      # 2D grayscale
            np.zeros((100, 100, 4), dtype=np.uint8),   # 4-channel BGRA
        ]
        for bad in invalid_inputs:
            with self.assertRaises(VideoProcessingError):
                detect_faces_in_frame(bad, detector=detector)  # type: ignore[arg-type]
            with self.assertRaises(VideoProcessingError):
                detect_and_crop_face(bad, detector=detector)  # type: ignore[arg-type]

    def test_02_empty_frame(self) -> None:
        detector = _MockYuNetDetector()
        for empty in (np.array([], dtype=np.uint8), np.zeros((0, 100, 3), dtype=np.uint8)):
            with self.assertRaises(VideoProcessingError):
                detect_faces_in_frame(empty, detector=detector)
            with self.assertRaises(VideoProcessingError):
                detect_and_crop_face(empty, detector=detector)

    def test_03_no_detected_face(self) -> None:
        for raw_output in (None, np.empty((0, 15), dtype=np.float32)):
            detector = _MockYuNetDetector(responses=[(1, raw_output)])
            result = detect_and_crop_face(self.frame, detector=detector)
            self.assertIsInstance(result.detection, FaceDetectionResult)
            self.assertFalse(result.detection.face_detected)
            self.assertEqual(result.detection.valid_face_count, 0)
            self.assertEqual(result.detection.detections, [])
            self.assertIsNone(result.detection.selected_face)
            self.assertIsNone(result.detection.selected_bbox)
            self.assertIsNone(result.detection.confidence)
            self.assertIsNone(result.detection.crop_metadata)
            self.assertTrue(result.detection.fallback_used)
            self.assertEqual(result.detection.input_source, "full_frame_fallback")
            self.assertIsNotNone(result.detection.fallback_reason)
            self.assertEqual(detector.input_sizes, [(self.frame_w, self.frame_h)])

    def test_04_one_detected_face(self) -> None:
        raw = np.array([_yunet_row(100, 60, 80, 100, 0.92)], dtype=np.float32)
        detector = _MockYuNetDetector(responses=[(1, raw)])
        result = detect_and_crop_face(self.frame, detector=detector, padding_ratio=0.0)
        det = result.detection
        self.assertTrue(det.face_detected)
        self.assertEqual(det.valid_face_count, 1)
        self.assertEqual(det.ignored_detection_count, 0)
        self.assertFalse(det.fallback_used)
        self.assertIsNone(det.fallback_reason)
        self.assertEqual(det.input_source, "face_crop")
        self.assertAlmostEqual(det.confidence or 0.0, 0.92, places=4)
        self.assertEqual(det.selected_bbox.x1, 100)
        self.assertEqual(det.selected_bbox.y1, 60)
        self.assertEqual(det.selected_bbox.x2, 180)
        self.assertEqual(det.selected_bbox.y2, 160)
        self.assertEqual(det.crop_metadata.output_width, 224)
        self.assertEqual(det.crop_metadata.output_height, 224)

    def test_05_multiple_detected_faces_preserved(self) -> None:
        raw = np.array(
            [
                _yunet_row(10, 10, 40, 40, 0.98),
                _yunet_row(120, 50, 90, 110, 0.87),
                _yunet_row(260, 80, 60, 70, 0.91),
            ],
            dtype=np.float32,
        )
        detector = _MockYuNetDetector(responses=[(1, raw)])
        result = detect_and_crop_face(self.frame, detector=detector)
        self.assertTrue(result.detection.face_detected)
        self.assertEqual(result.detection.valid_face_count, 3)
        self.assertEqual(len(result.detection.detections), 3)

    def test_06_largest_face_selection(self) -> None:
        raw = np.array(
            [
                _yunet_row(10, 10, 40, 40, 0.99),   # area 1600, highest confidence
                _yunet_row(120, 50, 100, 120, 0.72),  # area 12000, largest -> MUST win
                _yunet_row(260, 80, 60, 60, 0.95),  # area 3600
            ],
            dtype=np.float32,
        )
        detector = _MockYuNetDetector(responses=[(1, raw)])
        result = detect_and_crop_face(self.frame, detector=detector)
        selected = result.detection.selected_face
        self.assertIsNotNone(selected)
        self.assertEqual(selected.bbox.area, 12000)
        self.assertAlmostEqual(selected.confidence, 0.72, places=4)

        # Tie-breaker on equal area picks higher confidence deterministically
        tie_raw = np.array(
            [
                _yunet_row(10, 10, 50, 50, 0.70),
                _yunet_row(100, 10, 50, 50, 0.88),
            ],
            dtype=np.float32,
        )
        tie_dets, _ = detect_faces_in_frame(self.frame, _MockYuNetDetector([(1, tie_raw)]))
        winner = select_largest_face(tie_dets)
        self.assertIsNotNone(winner)
        self.assertAlmostEqual(winner.confidence, 0.88, places=4)

    def test_07_bounding_box_clipping(self) -> None:
        # Partially outside top-left and bottom-right boundaries
        raw = np.array(
            [
                _yunet_row(-20, -15, 100, 90, 0.85),
                _yunet_row(350, 250, 90, 90, 0.80),
            ],
            dtype=np.float32,
        )
        detections, ignored = detect_faces_in_frame(self.frame, _MockYuNetDetector([(1, raw)]))
        self.assertEqual(ignored, 0)
        self.assertEqual(len(detections), 2)
        b0, b1 = detections[0].bbox, detections[1].bbox
        self.assertEqual((b0.x1, b0.y1, b0.x2, b0.y2), (0, 0, 80, 75))
        self.assertEqual((b1.x1, b1.y1, b1.x2, b1.y2), (350, 250, 400, 300))

    def test_08_padding_behavior(self) -> None:
        bbox = FaceBoundingBox(x1=100, y1=100, x2=200, y2=200, width=100, height=100, area=10000)
        _, meta_no_pad = crop_face_region(self.frame, bbox, padding_ratio=0.0)
        self.assertEqual((meta_no_pad.crop_bbox.x1, meta_no_pad.crop_bbox.y1), (100, 100))
        self.assertEqual((meta_no_pad.crop_bbox.x2, meta_no_pad.crop_bbox.y2), (200, 200))
        self.assertFalse(meta_no_pad.clipped)

        _, meta_pad = crop_face_region(self.frame, bbox, padding_ratio=0.25)
        self.assertEqual((meta_pad.crop_bbox.x1, meta_pad.crop_bbox.y1), (75, 75))
        self.assertEqual((meta_pad.crop_bbox.x2, meta_pad.crop_bbox.y2), (225, 225))
        self.assertFalse(meta_pad.clipped)

        # Edge bbox with padding clips cleanly and reports clipped=True
        edge_bbox = FaceBoundingBox(x1=5, y1=5, x2=55, y2=55, width=50, height=50, area=2500)
        _, meta_edge = crop_face_region(self.frame, edge_bbox, padding_ratio=0.30)
        self.assertEqual((meta_edge.crop_bbox.x1, meta_edge.crop_bbox.y1), (0, 0))
        self.assertTrue(meta_edge.clipped)

        with self.assertRaises(VideoProcessingError):
            crop_face_region(self.frame, bbox, padding_ratio=-0.1)

    def test_09_face_crop_resizing_and_rgb_conversion(self) -> None:
        # Paint distinct BGR color inside the face box: (B=15, G=85, R=240)
        frame = self.frame.copy()
        frame[80:180, 120:220] = (15, 85, 240)
        raw = np.array([_yunet_row(120, 80, 100, 100, 0.96)], dtype=np.float32)
        result = detect_and_crop_face(
            frame,
            detector=_MockYuNetDetector([(1, raw)]),
            padding_ratio=0.0,
            target_size=(224, 224),
        )
        crop = result.processed_image
        self.assertEqual(crop.shape, (224, 224, 3))
        self.assertEqual(crop.dtype, np.uint8)
        self.assertTrue(crop.flags["C_CONTIGUOUS"])
        # Converted BGR (15, 85, 240) -> RGB (240, 85, 15)
        self.assertEqual(tuple(crop[112, 112].tolist()), (240, 85, 15))

    def test_10_invalid_bounding_box_and_malformed_detection_handling(self) -> None:
        raw = np.array(
            [
                _yunet_row(math.nan, 10, 50, 50, 0.90),   # NaN coordinate
                _yunet_row(10, 10, -30, 50, 0.90),        # negative width
                _yunet_row(10, 10, 50, 0, 0.90),          # zero height
                _yunet_row(500, 500, 40, 40, 0.90),       # completely outside frame
                _yunet_row(10, 10, 40, 40, -0.5),         # negative confidence
            ],
            dtype=np.float32,
        )
        result = detect_and_crop_face(self.frame, detector=_MockYuNetDetector([(1, raw)]))
        self.assertFalse(result.detection.face_detected)
        self.assertEqual(result.detection.valid_face_count, 0)
        self.assertEqual(result.detection.ignored_detection_count, 5)
        self.assertTrue(result.detection.fallback_used)
        self.assertIn("invalid", (result.detection.fallback_reason or "").lower())

        # Too few columns (malformed row)
        short_row = np.array([[10, 10, 50, 50, 0.9]], dtype=np.float32)
        dets_short, ignored_short = detect_faces_in_frame(
            self.frame, _MockYuNetDetector([(1, short_row)])
        )
        self.assertEqual(dets_short, [])
        self.assertEqual(ignored_short, 1)

        # Malformed detector return (not a 2-tuple)
        with self.assertRaises(VideoProcessingError):
            detect_faces_in_frame(self.frame, _MockYuNetDetector(["bad-output"]))

    def test_11_fallback_behavior_preserves_full_frame_rgb(self) -> None:
        # Distinct BGR frame color (B=40, G=120, R=200) -> RGB (200, 120, 40)
        frame = np.full((240, 320, 3), (40, 120, 200), dtype=np.uint8)
        result = detect_and_crop_face(frame, detector=_MockYuNetDetector([(1, None)]))
        self.assertFalse(result.detection.face_detected)
        self.assertTrue(result.detection.fallback_used)
        self.assertEqual(result.detection.input_source, "full_frame_fallback")
        self.assertIsNone(result.detection.selected_bbox)
        self.assertEqual(result.processed_image.shape, (224, 224, 3))
        self.assertEqual(tuple(result.processed_image[112, 112].tolist()), (200, 120, 40))

    def test_12_detector_initialization_failure_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_onnx = Path(tmpdir) / "missing_yunet.onnx"
            processor = VideoProcessor(self.model_config, face_detector_path=missing_onnx)
            with self.assertRaises(RuntimeError):
                processor.initialize_face_detector()
            self.assertFalse(processor.face_detector_initialized)
            self.assertIsNotNone(processor.face_detector_error)

            with self.assertRaises(RuntimeError):
                processor.detect_faces(self.frame)
            with self.assertRaises(RuntimeError):
                processor.detect_and_crop_face(self.frame)
            with self.assertRaises(RuntimeError):
                processor.process_sampled_frames([])

        # Detector raising during detect() surfaces VideoProcessingError
        failing_detector = _MockYuNetDetector(raise_exc=RuntimeError("boom"))
        with self.assertRaises(VideoProcessingError):
            detect_faces_in_frame(self.frame, detector=failing_detector)

    def test_13_original_frame_preservation(self) -> None:
        frame = self.frame.copy()
        frame[80:180, 120:220] = (5, 50, 250)
        snapshot = frame.copy()

        raw = np.array([_yunet_row(120, 80, 100, 100, 0.90)], dtype=np.float32)
        crop_res = detect_and_crop_face(frame, detector=_MockYuNetDetector([(1, raw)]))
        self.assertIs(crop_res.original_frame, frame)
        np.testing.assert_array_equal(crop_res.original_frame, snapshot)

        fallback_res = detect_and_crop_face(frame, detector=_MockYuNetDetector([(1, None)]))
        self.assertIs(fallback_res.original_frame, frame)
        np.testing.assert_array_equal(fallback_res.original_frame, snapshot)

    def test_14_sampled_frame_metadata_preservation(self) -> None:
        f0 = self.frame.copy()
        f1 = self.frame.copy()
        f2 = self.frame.copy()
        sampled = [
            SampledFrame(0, 0.0, self.frame_w, self.frame_h, f0),
            SampledFrame(15, 1.5, self.frame_w, self.frame_h, f1),
            SampledFrame(30, 3.0, self.frame_w, self.frame_h, f2),
        ]
        detector = _MockYuNetDetector(
            responses=[
                (1, np.array([_yunet_row(100, 60, 80, 90, 0.94)], dtype=np.float32)),
                (1, None),  # fallback frame
                (
                    1,
                    np.array(
                        [
                            _yunet_row(20, 20, 40, 40, 0.80),
                            _yunet_row(150, 60, 90, 100, 0.89),
                        ],
                        dtype=np.float32,
                    ),
                ),
            ]
        )

        processed = process_sampled_frames(sampled, detector=detector, padding_ratio=0.10)
        self.assertEqual(len(processed), 3)

        m0, m1, m2 = (item.metadata for item in processed)
        self.assertIsInstance(m0, SampledFrameFaceResult)
        self.assertEqual((m0.frame_index, m0.timestamp_seconds), (0, 0.0))
        self.assertTrue(m0.face_detected)
        self.assertFalse(m0.fallback_used)
        self.assertEqual(m0.input_source, "face_crop")
        self.assertEqual((m0.output_width, m0.output_height), (224, 224))
        self.assertIsNotNone(m0.crop_metadata)
        self.assertAlmostEqual(m0.confidence or 0.0, 0.94, places=4)

        self.assertEqual((m1.frame_index, m1.timestamp_seconds), (15, 1.5))
        self.assertFalse(m1.face_detected)
        self.assertTrue(m1.fallback_used)
        self.assertEqual(m1.input_source, "full_frame_fallback")
        self.assertIsNone(m1.selected_bbox)
        self.assertIsNone(m1.confidence)
        self.assertIsNone(m1.crop_metadata)

        self.assertEqual((m2.frame_index, m2.timestamp_seconds), (30, 3.0))
        self.assertTrue(m2.face_detected)
        self.assertEqual(m2.valid_face_count, 2)
        self.assertEqual(len(m2.detections), 2)
        self.assertEqual(m2.selected_bbox.area, 9000)
        self.assertAlmostEqual(m2.confidence or 0.0, 0.89, places=4)


if __name__ == "__main__":
    unittest.main()
