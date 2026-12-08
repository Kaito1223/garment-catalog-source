# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "torchvision", "transformers==4.44.2", "Pillow", "pydantic"]
# ///
"""Portable CPU inference; all configuration and weights come from this directory."""
import hashlib
import json
from pathlib import Path
from typing import Final, Literal

import torch
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn
from torchvision.transforms.functional import normalize, pil_to_tensor
from transformers import Dinov2Config, Dinov2Model

LABELS: Final = ("berezka", "ttsko", "vsr93", "vsr98", "emr")


class Metadata(BaseModel):
    """Strict versioned portable contract; unknown fields fail parsing."""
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


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_tensor(image: Image.Image) -> Tensor:
    """Transform a native crop using the frozen whole/central recipe."""
    rgb = image.convert("RGB")
    center = rgb.crop((int(rgb.width * .2), int(rgb.height * .2), int(rgb.width * .8), int(rgb.height * .8)))
    return torch.stack([normalize(pil_to_tensor(ImageOps.pad(view, (224, 224), method=Image.Resampling.BICUBIC, color=0)).float() / 255,
        [.485, .456, .406], [.229, .224, .225]) for view in (rgb, center)])


class Classifier(nn.Module):
    """Full encoder and head; mutable state exists for tensor loading only."""
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        self.encoder = Dinov2Model(config)
        self.head = nn.Linear(1536, 5)

    def forward(self, views: Tensor) -> Tensor:
        hidden = self.encoder(views.flatten(0, 1)).last_hidden_state
        features = torch.cat((hidden[:, 0], hidden[:, 1:].mean(1)), dim=1)
        return self.head(features.reshape(views.shape[0], 1536))


def load_model(directory: Path) -> Classifier:
    """Verify portable payload hashes and reconstruct strictly on CPU."""
    metadata = Metadata.model_validate_json((directory / "metadata.json").read_bytes())
    assert metadata.labels == list(LABELS)
    for filename, digest in metadata.files.items():
        assert Path(filename).name == filename and sha(directory / filename) == digest
    config = Dinov2Config.from_dict(json.loads((directory / "config.json").read_text()))
    model = Classifier(config)
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model.encoder.load_state_dict(state["encoder"], strict=True)
    model.head.load_state_dict(state["head"], strict=True)
    assert all(bool(torch.isfinite(value).all()) for value in model.state_dict().values())
    return model.eval().requires_grad_(False)
