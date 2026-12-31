"""Unit tests for Phase 4 EfficientNet-B0 frame-level and batch inference.

Most unit tests use a lightweight mocked PyTorch ``nn.Module`` so behavior
(class selection, error isolation, non-finite rejection, ordering, source
identification) is tested deterministically. A separate smoke test runs one
genuine forward pass through the exported ``realreel_efficientnet_b0.pth``
checkpoint using a synthetic RGB image (NOT real-world deepfake validation).
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

from app.config import load_model_config
from app.model_loader import (
    CheckpointMetadata,
    RealReelModelLoader,
    _probabilities_to_prediction,
    build_inference_transform,
    predict_batch_frames,
    predict_frame,
)
from app.schemas import (
    BatchFrameInferenceResult,
    ImagePredictionResult,
    SampledFrameFaceResult,
)
from app.video_processor import ProcessedSampledFrame


class _ConstantLogitsModel(nn.Module):
    """Lightweight mock model returning deterministic logits and recording mode."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self._logits = torch.tensor([logits], dtype=torch.float32)
        self.seen_devices: list[str] = []
        self.seen_grad_enabled: list[bool] = []
        self.forward_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        self.seen_devices.append(str(x.device))
        self.seen_grad_enabled.append(torch.is_grad_enabled())
        return self._logits.to(x.device).expand(x.shape[0], -1)


def _make_loaded_mock_loader(logits: list[float]) -> tuple[RealReelModelLoader, _ConstantLogitsModel]:
    cfg = load_model_config()
    loader = RealReelModelLoader(model_config=cfg, device="cpu")
    mock_model = _ConstantLogitsModel(logits)
    mock_model.eval()
    loader.model = mock_model
    loader.transform = build_inference_transform(cfg.input_size)
    loader.metadata = CheckpointMetadata(
        path="mock/checkpoint.pth",
        size_bytes=1,
        keys=("model_state_dict", "class_mapping"),
        has_model_state_dict=True,
        state_dict_tensor_count=1,
        weights_only_load=True,
        epoch=1,
        validation_loss=0.0,
        validation_accuracy=1.0,
        class_mapping={"FAKE": 0, "REAL": 1},
    )
    loader.class_mapping_verified = True
    loader.is_loaded = True
    return loader, mock_model


def _make_processed_frame(
    frame_index: int,
    timestamp_seconds: float,
    input_source: str,
    face_detected: bool,
    image: np.ndarray | None = None,
) -> ProcessedSampledFrame:
    rgb = (
        image
        if image is not None
        else np.full((224, 224, 3), (120, 140, 160), dtype=np.uint8)
    )
    orig = np.zeros((240, 320, 3), dtype=np.uint8)
    meta = SampledFrameFaceResult(
        frame_index=frame_index,
        timestamp_seconds=timestamp_seconds,
        original_width=320,
        original_height=240,
        face_detected=face_detected,
        detections=[],
        valid_face_count=1 if face_detected else 0,
        ignored_detection_count=0,
        selected_bbox=None,
        confidence=0.9 if face_detected else None,
        crop_metadata=None,
        output_width=224,
        output_height=224,
        fallback_used=(input_source == "full_frame_fallback"),
        fallback_reason=None if face_detected else "No face detected.",
        input_source=input_source,  # type: ignore[arg-type]
    )
    return ProcessedSampledFrame(metadata=meta, original_frame=orig, processed_image=rgb)


class TestFrameInferencePhase4(unittest.TestCase):
    """Unit tests covering all 15 Phase 4 requirements plus real checkpoint smoke test."""

    def test_01_valid_rgb_input(self) -> None:
        loader, mock_model = _make_loaded_mock_loader([2.0, -1.0])
        rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
        result = predict_frame(rgb, loader)
        self.assertIsInstance(result, ImagePredictionResult)
        self.assertEqual(mock_model.forward_calls, 1)
        self.assertEqual(result.predicted_label, "FAKE")
        self.assertGreater(result.fake_probability, result.real_probability)

    def test_02_incorrect_image_dimensions(self) -> None:
        loader, _ = _make_loaded_mock_loader([0.0, 1.0])
        bad_shapes = [
            np.zeros((100, 100, 3), dtype=np.uint8),  # wrong HxW
            np.zeros((224, 224), dtype=np.uint8),     # 2D grayscale
            np.zeros((224, 224, 4), dtype=np.uint8),  # 4-channel
        ]
        for bad in bad_shapes:
            with self.assertRaises(ValueError):
                predict_frame(bad, loader, require_exact_size=True)

    def test_03_invalid_image_dtype(self) -> None:
        loader, _ = _make_loaded_mock_loader([0.0, 1.0])
        for dtype in (np.float32, np.float64, np.int32, np.bool_):
            bad = np.zeros((224, 224, 3), dtype=dtype)
            with self.assertRaises(ValueError):
                predict_frame(bad, loader)

    def test_04_empty_image(self) -> None:
        loader, _ = _make_loaded_mock_loader([0.0, 1.0])
        for empty in (np.array([], dtype=np.uint8), np.zeros((0, 224, 3), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                predict_frame(empty, loader)

    def test_05_probability_sum_validation(self) -> None:
        loader, _ = _make_loaded_mock_loader([1.2, -0.4])
        rgb = np.full((224, 224, 3), 100, dtype=np.uint8)
        result = predict_frame(rgb, loader)
        self.assertAlmostEqual(result.fake_probability + result.real_probability, 1.0, places=5)

        # Explicitly reject invalid probability sums
        bad_probs = torch.tensor([[0.6, 0.7]], dtype=torch.float32)
        with self.assertRaises(RuntimeError):
            _probabilities_to_prediction(bad_probs, {"FAKE": 0, "REAL": 1})

    def test_06_predicted_class_selection(self) -> None:
        # Class mapping: FAKE = 0, REAL = 1
        fake_loader, _ = _make_loaded_mock_loader([3.0, 0.5])
        real_loader, _ = _make_loaded_mock_loader([0.5, 3.0])
        rgb = np.full((224, 224, 3), 90, dtype=np.uint8)

        fake_pred = predict_frame(rgb, fake_loader)
        self.assertEqual(fake_pred.predicted_label, "FAKE")
        self.assertAlmostEqual(fake_pred.confidence, fake_pred.fake_probability, places=6)

        real_pred = predict_frame(rgb, real_loader)
        self.assertEqual(real_pred.predicted_label, "REAL")
        self.assertAlmostEqual(real_pred.confidence, real_pred.real_probability, places=6)

    def test_07_cpu_inference_no_grad_eval_mode(self) -> None:
        loader, mock_model = _make_loaded_mock_loader([0.1, 0.9])
        mock_model.train()  # Ensure loader switches model back to eval mode
        rgb = np.full((224, 224, 3), 64, dtype=np.uint8)
        predict_frame(rgb, loader)
        self.assertFalse(mock_model.training)
        self.assertEqual(mock_model.seen_devices, ["cpu"])
        self.assertEqual(mock_model.seen_grad_enabled, [False])

    def test_08_batch_frame_inference_no_reload(self) -> None:
        loader, mock_model = _make_loaded_mock_loader([1.5, -0.5])
        frames = [
            _make_processed_frame(0, 0.0, "face_crop", True),
            _make_processed_frame(10, 1.0, "full_frame_fallback", False),
            _make_processed_frame(20, 2.0, "face_crop", True),
        ]
        with patch.object(loader, "load_model", side_effect=AssertionError("Must not reload")):
            batch = predict_batch_frames(frames, loader)
        self.assertIsInstance(batch, BatchFrameInferenceResult)
        self.assertEqual(batch.total_frames, 3)
        self.assertEqual(batch.succeeded_count, 3)
        self.assertEqual(batch.failed_count, 0)
        self.assertEqual(mock_model.forward_calls, 3)
        self.assertEqual(batch.class_mapping, {"FAKE": 0, "REAL": 1})

    def test_09_and_10_timestamp_and_frame_order_preservation(self) -> None:
        loader, _ = _make_loaded_mock_loader([0.2, 0.8])
        # Deliberately non-sorted order to prove ordering is preserved
        frames = [
            _make_processed_frame(30, 3.75, "face_crop", True),
            _make_processed_frame(5, 0.5, "full_frame_fallback", False),
            _make_processed_frame(18, 2.25, "face_crop", True),
        ]
        batch = predict_batch_frames(frames, loader)
        self.assertEqual([f.frame_index for f in batch.frames], [30, 5, 18])
        self.assertEqual([f.timestamp_seconds for f in batch.frames], [3.75, 0.5, 2.25])

    def test_11_and_12_face_crop_and_fallback_source_identification(self) -> None:
        loader, _ = _make_loaded_mock_loader([0.0, 1.0])
        frames = [
            _make_processed_frame(0, 0.0, "face_crop", True),
            _make_processed_frame(1, 0.1, "full_frame_fallback", False),
            _make_processed_frame(2, 0.2, "face_crop", True),
        ]
        batch = predict_batch_frames(frames, loader)
        self.assertEqual(batch.face_crop_count, 2)
        self.assertEqual(batch.fallback_count, 1)
        self.assertEqual(batch.frames[0].input_source, "face_crop")
        self.assertTrue(batch.frames[0].face_detected)
        self.assertEqual(batch.frames[1].input_source, "full_frame_fallback")
        self.assertFalse(batch.frames[1].face_detected)

    def test_13_failed_frame_isolated_in_batch(self) -> None:
        loader, _ = _make_loaded_mock_loader([2.0, 0.0])
        bad_image = np.zeros((100, 100, 3), dtype=np.uint8)  # wrong size
        frames = [
            _make_processed_frame(0, 0.0, "face_crop", True),
            _make_processed_frame(10, 1.0, "full_frame_fallback", False, image=bad_image),
            _make_processed_frame(20, 2.0, "face_crop", True),
        ]
        batch = predict_batch_frames(frames, loader)
        self.assertEqual(batch.total_frames, 3)
        self.assertEqual(batch.succeeded_count, 2)
        self.assertEqual(batch.failed_count, 1)
        self.assertEqual(batch.frames[0].inference_status, "success")
        self.assertEqual(batch.frames[1].inference_status, "error")
        self.assertIsNotNone(batch.frames[1].error)
        self.assertIsNone(batch.frames[1].fake_probability)
        self.assertIsNone(batch.frames[1].real_probability)
        self.assertEqual(batch.frames[2].inference_status, "success")
        self.assertIsNotNone(batch.frames[2].fake_probability)

    def test_14_non_finite_output_handling(self) -> None:
        for bad_logits in ([math.nan, 0.0], [math.inf, 1.0], [-math.inf, 0.0]):
            loader, _ = _make_loaded_mock_loader(bad_logits)
            rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
            with self.assertRaises(RuntimeError):
                predict_frame(rgb, loader)

            batch = predict_batch_frames([_make_processed_frame(0, 0.0, "face_crop", True)], loader)
            self.assertEqual(batch.failed_count, 1)
            self.assertEqual(batch.frames[0].inference_status, "error")
            self.assertIn("non-finite", (batch.frames[0].error or "").lower())

    def test_15_model_initialization_failure(self) -> None:
        cfg = load_model_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_ckpt = Path(tmpdir) / "missing.pth"
            loader = RealReelModelLoader(model_config=cfg, checkpoint_path=missing_ckpt)
            with self.assertRaises(FileNotFoundError):
                loader.load_model()
            self.assertFalse(loader.is_loaded)
            self.assertIsNotNone(loader.load_error)

            rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
            with self.assertRaises(RuntimeError):
                predict_frame(rgb, loader)
            with self.assertRaises(RuntimeError):
                predict_batch_frames([], loader)

    def test_16_real_checkpoint_synthetic_rgb_smoke_test(self) -> None:
        """Genuine forward pass on exported weights using a SYNTHETIC RGB image.

        This validates model loading, tensor preprocessing, and numeric output
        properties only — it does NOT validate real-world deepfake detection.
        """
        cfg = load_model_config()
        loader = RealReelModelLoader(model_config=cfg, device="cpu")
        loader.load_model()
        self.assertTrue(loader.is_loaded)
        self.assertTrue(loader.class_mapping_verified)
        self.assertTrue(loader.metadata.weights_only_load)
        self.assertEqual(loader.metadata.class_mapping, {"FAKE": 0, "REAL": 1})

        # Temporary synthetic RGB gradient image (224x224x3, uint8)
        rng = np.random.default_rng(seed=42)
        synthetic_rgb = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        pred = predict_frame(synthetic_rgb, loader)
        self.assertTrue(math.isfinite(pred.fake_probability))
        self.assertTrue(math.isfinite(pred.real_probability))
        self.assertAlmostEqual(pred.fake_probability + pred.real_probability, 1.0, places=5)
        self.assertIn(pred.predicted_label, ("FAKE", "REAL"))


if __name__ == "__main__":
    unittest.main()
