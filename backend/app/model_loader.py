"""Foundation for inspecting and loading the trained EfficientNet-B0 checkpoint.

Inference is intentionally NOT executed in Phase 1. This module provides:
- Device resolution (CPU/CUDA).
- Safe checkpoint inspection (verifies readability and ``model_state_dict``).
- A ``load_model`` foundation using ``torchvision.models.efficientnet_b0`` for
  Phase 2 integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import ModelConfig, settings, to_relative_posix

REQUIRED_CHECKPOINT_KEY = "model_state_dict"


@dataclass(frozen=True)
class CheckpointMetadata:
    """Metadata extracted from the trained REALREEL checkpoint."""

    path: str
    size_bytes: int
    keys: tuple[str, ...]
    has_model_state_dict: bool
    state_dict_tensor_count: int
    epoch: int | None
    validation_loss: float | None
    validation_accuracy: float | None
    class_mapping: dict[str, int] | None


def resolve_device(preferred: str | None = None) -> str:
    """Resolve the PyTorch execution device without forcing model loading."""
    requested = (preferred or settings.device or "auto").lower()
    if requested != "auto":
        return requested

    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_checkpoint_raw(checkpoint_path: Path, map_location: str = "cpu") -> Any:
    """Load a checkpoint dictionary from disk, preferring ``weights_only=True``."""
    import torch

    try:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    except Exception:
        # Fall back to standard deserialization only when the checkpoint
        # contains non-tensor metadata not allowed by the safe unpickler.
        return torch.load(checkpoint_path, map_location=map_location, weights_only=False)


def inspect_checkpoint(checkpoint_path: Path | None = None) -> CheckpointMetadata:
    """Validate that the checkpoint can be opened and contains ``model_state_dict``."""
    path = checkpoint_path or settings.model_path
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {to_relative_posix(path)}")

    checkpoint = _load_checkpoint_raw(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected checkpoint file to contain a dictionary object.")

    keys = tuple(str(k) for k in checkpoint.keys())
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
        keys=keys,
        has_model_state_dict=True,
        state_dict_tensor_count=len(state_dict),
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


class RealReelModelLoader:
    """Foundation loader for the REALREEL EfficientNet-B0 frame classifier."""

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

    def load_model(self) -> Any:
        """Instantiate EfficientNet-B0 and load the trained ``model_state_dict``.

        Note: This method is prepared for Phase 2 inference integration and is
        not invoked by Phase 1 API endpoints.
        """
        try:
            import torch.nn as nn
            from torchvision import models
        except ImportError as exc:
            raise RuntimeError(
                "Loading EfficientNet-B0 requires both 'torch' and 'torchvision'. "
                "Install torchvision compatible with your Python and PyTorch versions."
            ) from exc

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {to_relative_posix(self.checkpoint_path)}"
            )

        checkpoint = _load_checkpoint_raw(self.checkpoint_path, map_location=self.device)
        if not isinstance(checkpoint, dict) or REQUIRED_CHECKPOINT_KEY not in checkpoint:
            raise ValueError(
                f"Checkpoint is missing required key '{REQUIRED_CHECKPOINT_KEY}'."
            )

        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, self.model_config.num_classes)
        model.load_state_dict(checkpoint[REQUIRED_CHECKPOINT_KEY], strict=True)
        model.to(self.device)
        model.eval()

        self.model = model
        self.metadata = CheckpointMetadata(
            path=to_relative_posix(self.checkpoint_path),
            size_bytes=self.checkpoint_path.stat().st_size,
            keys=tuple(str(k) for k in checkpoint.keys()),
            has_model_state_dict=True,
            state_dict_tensor_count=len(checkpoint[REQUIRED_CHECKPOINT_KEY]),
            epoch=int(checkpoint["epoch"]) if "epoch" in checkpoint else None,
            validation_loss=(
                float(checkpoint["validation_loss"]) if "validation_loss" in checkpoint else None
            ),
            validation_accuracy=(
                float(checkpoint["validation_accuracy"])
                if "validation_accuracy" in checkpoint
                else None
            ),
            class_mapping=(
                {str(k): int(v) for k, v in checkpoint["class_mapping"].items()}
                if isinstance(checkpoint.get("class_mapping"), dict)
                else None
            ),
        )
        return self.model
