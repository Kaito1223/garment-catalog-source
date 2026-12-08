"""Audited tensor-only DINOv2 textile inference for local catalog crops."""

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import torch
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn
from torchvision.transforms.functional import normalize, pil_to_tensor

from camou_pipeline.schema import CLASSES
from garment_app.fit_pattern import JSON, STATUS, PatternError
from garment_app.dinov2_policy import DinoPolicy

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import Dinov2Config, Dinov2Model

PREPROCESSING: Final = {
    "input": "native RGB, no EXIF transpose",
    "views": "whole then int(.2*w,.2*h,.8*w,.8*h) center",
    "resize": "ImageOps.pad224 bicubic black centered",
    "normalization": "RGB/255; mean .485,.456,.406; std .229,.224,.225",
    "features": "whole CLS,whole patchmean,center CLS,center patchmean;1536",
    "training_cache": "block9 input FP16; tail FP32; native serving FP32",
}
MODULE_MAPPING: Final = {
    "blocks.0": "encoder.layer.9", "blocks.1": "encoder.layer.10",
    "blocks.2": "encoder.layer.11", "norm": "layernorm", "head": "head",
}


class Metadata(BaseModel):
    """Mirror the producer's version 1 contract, without executing artifact code."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal[1]
    architecture: Literal["dinov2-small-two-view-three-block-refit"]
    labels: list[str]
    epochs: Literal[12]
    rows_per_epoch: Literal[1611]
    seed: Literal[42]
    decision: Literal["five_way_argmax_no_abstention"]
    acceptance_policy: Literal["external_application_policy_not_validated_here"]
    official_revision: str
    official_weights_sha256: str
    dependencies: dict[str, str]
    files: dict[str, str]
    preprocessing: dict[str, str]
    module_mapping: dict[str, str]


def image_tensor(image: Image.Image) -> Tensor:
    """Keep whole crop first, then integer-truncated central 60 percent."""
    with image.convert("RGB") as rgb:
        with rgb.crop((int(rgb.width * .2), int(rgb.height * .2),
                       int(rgb.width * .8), int(rgb.height * .8))) as center:
            tensors = []
            for view in (rgb, center):
                with ImageOps.pad(view, (224, 224), method=Image.Resampling.BICUBIC, color=0) as padded:
                    tensors.append(normalize(pil_to_tensor(padded).float() / 255,
                        [.485, .456, .406], [.229, .224, .225]))
            return torch.stack(tensors)


class TwoViewModel(nn.Module):
    """Full FP32 CPU encoder; tensor loading is its only state mutation."""

    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        self.encoder = Dinov2Model(config)
        self.head = nn.Linear(1536, len(CLASSES))

    def forward(self, views: Tensor) -> Tensor:
        hidden = self.encoder(views.flatten(0, 1)).last_hidden_state
        features = torch.cat((hidden[:, 0], hidden[:, 1:].mean(1)), dim=1)
        return self.head(features.reshape(views.shape[0], 1536))


@dataclass(frozen=True, slots=True)
class DinoClassifier:
    model: TwoViewModel
    metadata: Metadata
    policy: DinoPolicy | None = None

    def predict(self, crop: Image.Image) -> dict[str, JSON]:
        """Apply an explicit serving policy; absent policy preserves artifact argmax."""
        with torch.inference_mode():
            logits = self.model(image_tensor(crop).unsqueeze(0))
            if logits.shape != (1, len(CLASSES)) or not bool(torch.isfinite(logits).all()):
                raise PatternError("Invalid DINOv2 classifier logits")
            probabilities = logits.softmax(dim=1)[0]
        confidence, index = probabilities.max(dim=0)
        score = float(confidence)
        margin = score - sorted(probabilities.tolist(), reverse=True)[1]
        rejected = self.policy is not None and (
            score < self.policy.min_score or margin < self.policy.min_margin)
        return {"label": None if rejected else CLASSES[int(index)], "confidence": score,
                 "probabilities": probabilities.tolist(), "labels": list(CLASSES),
                 "status": STATUS, "margin": margin,
                 "artifact_decision": self.metadata.decision,
                 "decision": "score_margin_abstention" if self.policy else self.metadata.decision}


def load_classifier(directory: Path, policy: DinoPolicy | None = None) -> DinoClassifier:
    """Check every declared hash before parsing config or loading CPU tensor maps."""
    metadata = Metadata.model_validate_json((directory / "metadata.json").read_bytes())
    if (metadata.labels != list(CLASSES) or metadata.preprocessing != PREPROCESSING
            or metadata.module_mapping != MODULE_MAPPING):
        raise PatternError("Unsupported DINOv2 labels, preprocessing or module mapping")
    if set(metadata.files) != {"config.json", "model.pt", "inference.py", "requirements.txt"}:
        raise PatternError("DINOv2 artifact requires audited config, model, inference and requirements")
    for filename, digest in metadata.files.items():
        path = directory / filename
        if path.resolve().parent != directory.resolve():
            raise PatternError("DINOv2 artifact files must remain inside artifact directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise PatternError(f"DINOv2 artifact SHA256 mismatch: {filename}")
    config = Dinov2Config.from_dict(json.loads((directory / "config.json").read_bytes()))
    if not isinstance(config, Dinov2Config):
        raise PatternError("Expected DINOv2 configuration")
    if (config.model_type, config.hidden_size, config.num_hidden_layers,
            config.num_attention_heads, config.patch_size, config.num_channels,
            config.image_size, config.mlp_ratio, config.use_swiglu_ffn) != (
            "dinov2", 384, 12, 6, 14, 3, 518, 4, False):
        raise PatternError("Expected DINOv2-small encoder configuration")
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or set(state) != {"encoder", "head"}:
        raise PatternError("DINOv2 model requires encoder and head tensor maps")
    for tensors in state.values():
        if not isinstance(tensors, Mapping) or not tensors:
            raise PatternError("DINOv2 model requires nonempty tensor maps")
        if not all(isinstance(k, str) and isinstance(v, Tensor) and v.dtype == torch.float32
                   and bool(torch.isfinite(v).all()) for k, v in tensors.items()):
            raise PatternError("DINOv2 weights must be finite FP32 tensors")
    model = TwoViewModel(config)
    model.encoder.load_state_dict(state["encoder"], strict=True)
    model.head.load_state_dict(state["head"], strict=True)
    model.eval().requires_grad_(False)
    return DinoClassifier(model, metadata, policy)
