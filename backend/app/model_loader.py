"""EfficientNet-B0 checkpoint loader, preprocessing, and frame-level inference.

Phase 2 integrates the trained REALREEL EfficientNet-B0 checkpoint:
- Instantiates ``torchvision.models.efficientnet_b0(weights=None)`` with a
  2-class linear classifier head.
- Loads the trained ``model_state_dict`` (prefers ``weights_only=True``).
- Verifies class mapping (``FAKE = 0``, ``REAL = 1``).
- Applies RGB resize (224x224) + ImageNet normalization.

Phase 4 adds strict frame-level and batch inference over processed RGB frames:
- Validates image shape, dtype, and finiteness of model outputs.
- Preserves ``face_crop`` vs ``full_frame_fallback`` source identification,
  frame index, timestamp, and original frame order.
- Isolates per-frame failures so one bad frame never erases other predictions.
- Does NOT aggregate predictions into video-level scores or locate intervals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from app.config import (
    EXPECTED_CLASS_MAPPING,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ModelConfig,
    settings,
    to_relative_posix,
)
from app.schemas import (
    BatchFrameInferenceResult,
    FrameInferenceResult,
    ImagePredictionResult,
)

if TYPE_CHECKING:
    import numpy as np

    from app.video_processor import ProcessedSampledFrame

REQUIRED_CHECKPOINT_KEY = "model_state_dict"


@dataclass(frozen=True)
class CheckpointMetadata:
    """Metadata extracted from the trained REALREEL checkpoint."""

    path: str
    size_bytes: int
    keys: tuple[str, ...]
    has_model_state_dict: bool
    state_dict_tensor_count: int
    weights_only_load: bool
    epoch: int | None
    validation_loss: float | None
    validation_accuracy: float | None
    class_mapping: dict[str, int] | None


def resolve_device(preferred: str | None = None) -> str:
    """Resolve the PyTorch execution device with CPU fallback."""
    requested = (preferred or settings.device or "auto").lower()
    if requested != "auto":
        if requested.startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    return "cpu"
            except Exception:
                return "cpu"
        return requested

    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_checkpoint_raw(checkpoint_path: Path, map_location: str = "cpu") -> tuple[Any, bool]:
    """Load a checkpoint dictionary, preferring ``weights_only=True``.

    Returns a tuple of ``(checkpoint_object, used_weights_only)``.
    """
    import torch

    try:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=True), True
    except Exception:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=False), False


def _extract_metadata(
    path: Path,
    checkpoint: dict[str, Any],
    used_weights_only: bool,
) -> CheckpointMetadata:
    """Build structured ``CheckpointMetadata`` from a loaded checkpoint dict."""
    state_dict = checkpoint.get(REQUIRED_CHECKPOINT_KEY)
    has_state_dict = isinstance(state_dict, dict) and len(state_dict) > 0
    if not has_state_dict:
        raise ValueError(
            f"Checkpoint is missing a non-empty '{REQUIRED_CHECKPOINT_KEY}' entry."
        )

    raw_mapping = checkpoint.get("class_mapping")
    class_mapping = (
        {str(k): int(v) for k, v in raw_mapping.items()}
        if isinstance(raw_mapping, dict)
        else None
    )

    return CheckpointMetadata(
        path=to_relative_posix(path),
        size_bytes=path.stat().st_size,
        keys=tuple(str(k) for k in checkpoint.keys()),
        has_model_state_dict=True,
        state_dict_tensor_count=len(state_dict),
        weights_only_load=used_weights_only,
        epoch=int(checkpoint["epoch"]) if "epoch" in checkpoint else None,
        validation_loss=(
            float(checkpoint["validation_loss"]) if "validation_loss" in checkpoint else None
        ),
        validation_accuracy=(
            float(checkpoint["validation_accuracy"])
            if "validation_accuracy" in checkpoint
            else None
        ),
        class_mapping=class_mapping,
    )


def inspect_checkpoint(checkpoint_path: Path | None = None) -> CheckpointMetadata:
    """Validate that the checkpoint can be opened and contains ``model_state_dict``."""
    path = checkpoint_path or settings.model_path
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {to_relative_posix(path)}")

    checkpoint, used_weights_only = _load_checkpoint_raw(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected checkpoint file to contain a dictionary object.")

    return _extract_metadata(path, checkpoint, used_weights_only)


def build_inference_transform(input_size: tuple[int, int] = (224, 224)) -> Any:
    """Build the RGB resize + tensor + ImageNet normalization transform."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ]
    )


def _validate_rgb_image_array(
    image: Any,
    expected_size: tuple[int, int] | None = None,
) -> "np.ndarray":
    """Strictly validate a processed RGB ``uint8`` image array for frame inference."""
    import numpy as np

    if image is None:
        raise ValueError("Input RGB image is None.")
    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"Expected numpy.ndarray for RGB frame inference, got {type(image).__name__}."
        )
    if image.size == 0:
        raise ValueError("Input RGB image array is empty.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image shape (H, W, 3), got {tuple(image.shape)}."
        )
    if image.dtype != np.uint8:
        raise ValueError(
            f"Expected RGB image dtype uint8, got {image.dtype}."
        )
    if expected_size is not None:
        expected_h, expected_w = int(expected_size[0]), int(expected_size[1])
        if (int(image.shape[0]), int(image.shape[1])) != (expected_h, expected_w):
            raise ValueError(
                f"Expected RGB image dimensions ({expected_h}, {expected_w}), "
                f"got ({int(image.shape[0])}, {int(image.shape[1])})."
            )
    return image


def _to_rgb_pil(image: Any, is_bgr: bool = False) -> Any:
    """Convert a supported image input to an RGB ``PIL.Image.Image``."""
    import numpy as np
    from PIL import Image

    if isinstance(image, (str, Path)):
        img_path = Path(image)
        if not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")
        with Image.open(img_path) as opened:
            return opened.convert("RGB")

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Input image array is empty.")
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(
                f"Expected HxWx3 or HxWx4 image array, got shape {tuple(image.shape)}."
            )
        arr = image[:, :, :3]
        if is_bgr:
            arr = arr[:, :, ::-1]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(arr), mode="RGB")

    raise TypeError(
        f"Unsupported image input type: {type(image).__name__}. "
        "Expected PIL.Image.Image, numpy.ndarray, str, or pathlib.Path."
    )


def _probabilities_to_prediction(
    probabilities: Any,
    class_mapping: dict[str, int],
    prob_sum_tolerance: float = 1e-4,
) -> ImagePredictionResult:
    """Validate a single-sample probability vector and build ``ImagePredictionResult``."""
    fake_idx = class_mapping["FAKE"]
    real_idx = class_mapping["REAL"]

    fake_prob = float(probabilities[0, fake_idx].item())
    real_prob = float(probabilities[0, real_idx].item())

    if not (math.isfinite(fake_prob) and math.isfinite(real_prob)):
        raise RuntimeError("Model produced non-finite probabilities.")
    if fake_prob < 0.0 or real_prob < 0.0:
        raise RuntimeError(
            f"Model produced negative probabilities: fake={fake_prob}, real={real_prob}."
        )
    prob_sum = fake_prob + real_prob
    if not math.isclose(prob_sum, 1.0, rel_tol=prob_sum_tolerance, abs_tol=prob_sum_tolerance):
        raise RuntimeError(
            f"Model probabilities must sum to approximately 1.0, got {prob_sum:.6f}."
        )

    if fake_prob >= real_prob:
        predicted_label = "FAKE"
        confidence = fake_prob
    else:
        predicted_label = "REAL"
        confidence = real_prob

    return ImagePredictionResult(
        fake_probability=fake_prob,
        real_probability=real_prob,
        predicted_label=predicted_label,
        confidence=confidence,
    )


class RealReelModelLoader:
    """Loader and frame-level predictor for the trained EfficientNet-B0 model."""

    def __init__(
        self,
        model_config: ModelConfig,
        checkpoint_path: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.model_config = model_config
        self.checkpoint_path = checkpoint_path or settings.model_path
        self.device = resolve_device(device)
        self.model: Any | None = None
        self.metadata: CheckpointMetadata | None = None
        self.transform: Any | None = None
        self.is_loaded: bool = False
        self.class_mapping_verified: bool = False
        self.load_error: str | None = None

    def _verify_class_mapping(self, checkpoint_mapping: dict[str, int] | None) -> None:
        """Ensure checkpoint class indices match config and expected FAKE=0/REAL=1."""
        expected = EXPECTED_CLASS_MAPPING
        config_mapping = self.model_config.class_mapping
        if config_mapping != expected:
            raise ValueError(
                f"Config class_mapping {config_mapping} does not match expected {expected}."
            )
        if checkpoint_mapping is None:
            raise ValueError("Checkpoint is missing required 'class_mapping' metadata.")
        if checkpoint_mapping != expected:
            raise ValueError(
                f"Checkpoint class_mapping {checkpoint_mapping} does not match expected {expected}."
            )

    def _ensure_loaded(self) -> dict[str, int]:
        """Confirm the model is initialized and return its verified class mapping."""
        if not self.is_loaded or self.model is None or self.metadata is None:
            raise RuntimeError(
                "EfficientNet-B0 model is not loaded. Call load_model() first."
            )
        return self.metadata.class_mapping or self.model_config.class_mapping

    def load_model(self) -> Any:
        """Instantiate EfficientNet-B0, load trained weights, and prepare transforms."""
        self.is_loaded = False
        self.class_mapping_verified = False
        self.load_error = None

        try:
            import torch.nn as nn
            from torchvision import models

            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Model checkpoint not found: {to_relative_posix(self.checkpoint_path)}"
                )

            checkpoint, used_weights_only = _load_checkpoint_raw(
                self.checkpoint_path, map_location=self.device
            )
            if not isinstance(checkpoint, dict):
                raise ValueError("Expected checkpoint file to contain a dictionary object.")

            metadata = _extract_metadata(self.checkpoint_path, checkpoint, used_weights_only)
            self._verify_class_mapping(metadata.class_mapping)

            model = models.efficientnet_b0(weights=None)
            model.classifier[1] = nn.Linear(
                model.classifier[1].in_features,
                self.model_config.num_classes,
            )
            model.load_state_dict(checkpoint[REQUIRED_CHECKPOINT_KEY], strict=True)
            model.to(self.device)
            model.eval()

            self.transform = build_inference_transform(self.model_config.input_size)
            self.model = model
            self.metadata = metadata
            self.class_mapping_verified = True
            self.is_loaded = True
            return self.model
        except Exception as exc:
            self.model = None
            self.is_loaded = False
            self.class_mapping_verified = False
            self.load_error = f"{type(exc).__name__}: {exc}"
            raise

    def preprocess_image(self, image: Any, is_bgr: bool = False) -> Any:
        """Preprocess a single image/frame into shape ``[1, 3, 224, 224]``."""
        if self.transform is None:
            self.transform = build_inference_transform(self.model_config.input_size)
        rgb_image = _to_rgb_pil(image, is_bgr=is_bgr)
        tensor = self.transform(rgb_image)
        return tensor.unsqueeze(0)

    def predict_tensor(self, batch_tensor: Any) -> Any:
        """Run forward pass + softmax on a batch tensor of shape ``[B, 3, H, W]``."""
        import torch

        if not self.is_loaded or self.model is None:
            raise RuntimeError(
                "EfficientNet-B0 model is not loaded. Call load_model() first."
            )
        expected_h, expected_w = self.model_config.input_size
        if batch_tensor.ndim != 4 or tuple(batch_tensor.shape[1:]) != (3, expected_h, expected_w):
            raise ValueError(
                f"Expected input tensor shape [batch_size, 3, {expected_h}, {expected_w}], "
                f"got {tuple(batch_tensor.shape)}."
            )

        self.model.eval()
        with torch.inference_mode():
            logits = self.model(batch_tensor.to(self.device))
            if logits.ndim != 2 or int(logits.shape[1]) != self.model_config.num_classes:
                raise RuntimeError(
                    f"Expected logits shape [batch_size, {self.model_config.num_classes}], "
                    f"got {tuple(logits.shape)}."
                )
            if not bool(torch.isfinite(logits).all().item()):
                raise RuntimeError("Model produced non-finite logits.")
            probabilities = torch.softmax(logits, dim=1)
            if not bool(torch.isfinite(probabilities).all().item()):
                raise RuntimeError("Model produced non-finite probabilities.")
        return probabilities

    def predict_rgb_frame(
        self,
        image: Any,
        require_exact_size: bool = True,
    ) -> ImagePredictionResult:
        """Run validated EfficientNet-B0 inference on one processed RGB ``uint8`` frame."""
        mapping = self._ensure_loaded()
        expected_size = self.model_config.input_size if require_exact_size else None
        rgb_array = _validate_rgb_image_array(image, expected_size=expected_size)
        batch_tensor = self.preprocess_image(rgb_array, is_bgr=False)
        probabilities = self.predict_tensor(batch_tensor)
        return _probabilities_to_prediction(probabilities, mapping)

    def predict_image(self, image: Any, is_bgr: bool = False) -> dict[str, Any]:
        """Run real EfficientNet-B0 prediction on a single RGB (or BGR) image/frame."""
        mapping = self._ensure_loaded()
        batch_tensor = self.preprocess_image(image, is_bgr=is_bgr)
        probabilities = self.predict_tensor(batch_tensor)
        return _probabilities_to_prediction(probabilities, mapping).model_dump()

    def predict_processed_frames(
        self,
        processed_frames: Sequence["ProcessedSampledFrame"],
    ) -> BatchFrameInferenceResult:
        """Run per-frame inference on Phase 3B processed frames without aggregation.

        Preserves original frame ordering, timestamps, ``face_detected``, and
        ``input_source`` (``face_crop`` vs ``full_frame_fallback``). Failures on
        individual frames are isolated and recorded in ``inference_status="error"``
        so valid predictions for other frames are preserved.
        """
        mapping = self._ensure_loaded()

        frame_results: list[FrameInferenceResult] = []
        succeeded_count = 0
        failed_count = 0
        face_crop_count = 0
        fallback_count = 0

        for item in processed_frames:
            meta = item.metadata
            if meta.input_source == "face_crop":
                face_crop_count += 1
            else:
                fallback_count += 1

            try:
                pred = self.predict_rgb_frame(item.processed_image, require_exact_size=True)
                succeeded_count += 1
                frame_results.append(
                    FrameInferenceResult(
                        frame_index=meta.frame_index,
                        timestamp_seconds=meta.timestamp_seconds,
                        input_source=meta.input_source,
                        face_detected=meta.face_detected,
                        fake_probability=pred.fake_probability,
                        real_probability=pred.real_probability,
                        predicted_label=pred.predicted_label,
                        confidence=pred.confidence,
                        inference_status="success",
                        error=None,
                    )
                )
            except Exception as exc:
                failed_count += 1
                frame_results.append(
                    FrameInferenceResult(
                        frame_index=meta.frame_index,
                        timestamp_seconds=meta.timestamp_seconds,
                        input_source=meta.input_source,
                        face_detected=meta.face_detected,
                        fake_probability=None,
                        real_probability=None,
                        predicted_label=None,
                        confidence=None,
                        inference_status="error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

        return BatchFrameInferenceResult(
            model_name=self.model_config.model_name,
            device=self.device,
            class_mapping=dict(mapping),
            total_frames=len(processed_frames),
            succeeded_count=succeeded_count,
            failed_count=failed_count,
            face_crop_count=face_crop_count,
            fallback_count=fallback_count,
            frames=frame_results,
        )


def predict_frame(
    image: Any,
    model_loader: RealReelModelLoader,
    require_exact_size: bool = True,
) -> ImagePredictionResult:
    """Reusable helper to predict a single processed RGB frame via an initialized loader."""
    return model_loader.predict_rgb_frame(image, require_exact_size=require_exact_size)


def predict_batch_frames(
    processed_frames: Sequence["ProcessedSampledFrame"],
    model_loader: RealReelModelLoader,
) -> BatchFrameInferenceResult:
    """Reusable helper to run frame-level inference across Phase 3B processed frames."""
    return model_loader.predict_processed_frames(processed_frames)
