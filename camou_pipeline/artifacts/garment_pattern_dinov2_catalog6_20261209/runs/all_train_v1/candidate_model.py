"""Offline portable CPU model. No application, trainer, or external cache imports."""

import json
from pathlib import Path
from typing import Final, Literal

import torch
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn
from torchvision.transforms.functional import normalize, pil_to_tensor
from transformers import Dinov2Config, Dinov2Model

from catalog_export import LEGACY, ContractError, Digest, Label, sha

PAYLOAD: Final = frozenset({"config.json", "model.pt", "candidate_model.py", "catalog_export.py",
                           "requirements.txt", "protocol.json", "epochs.json", "verification.json"})


class Metadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal[1]
    scope: Literal["garment_product_catalog_stills"]
    kind: Literal["all_train_refit", "synthetic_untrained"]
    labels: tuple[Label, Label, Label, Label, Label, Label]
    export_sha256: Digest
    rows_per_epoch: int
    files: dict[str, Digest]


def image_tensor(image: Image.Image) -> Tensor:
    """Preserve native RGB orientation and the exact historic two-view transform."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    center = rgb.crop((int(w * .2), int(h * .2), int(w * .8), int(h * .8)))
    if not center.width or not center.height:
        raise ContractError("Native crop is too small for the central view")
    return torch.stack([normalize(pil_to_tensor(ImageOps.pad(view, (224, 224), method=Image.Resampling.BICUBIC,
                                                            color=0)).float() / 255,
                                  [.485, .456, .406], [.229, .224, .225]) for view in (rgb, center)])


def features(hidden: Tensor) -> Tensor:
    return torch.cat((hidden[:, 0], hidden[:, 1:].mean(1)), dim=1).reshape(-1, 1536)


class Classifier(nn.Module):
    """Full DINOv2-small and six logits in export label order."""

    def __init__(self, encoder: Dinov2Model) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(1536, 6)

    def forward(self, views: Tensor) -> Tensor:
        return self.head(features(self.encoder(views.flatten(0, 1)).last_hidden_state))


def load_model(directory: Path, *, synthetic: bool = False) -> tuple[Classifier, Metadata]:
    """Validate the sealed payload and load strict tensor maps on CPU only."""
    metadata = Metadata.model_validate_json((directory / "metadata.json").read_bytes())
    if (metadata.kind == "synthetic_untrained") != synthetic or metadata.rows_per_epoch < 6:
        raise ContractError("Unexpected artifact kind or row count")
    if len(set(metadata.labels)) != 6 or not set(LEGACY).issubset(metadata.labels):
        raise ContractError("Invalid artifact label order")
    if set(metadata.files) != PAYLOAD:
        raise ContractError("Incomplete or unexpected payload")
    sums = json.loads((directory / "SHA256SUMS.json").read_bytes())
    if sums != metadata.files | {"metadata.json": sha(directory / "metadata.json")}:
        raise ContractError("Unsealed or inconsistent payload manifest")
    for name, digest in metadata.files.items():
        path = directory / name
        if path.resolve().parent != directory.resolve() or sha(path) != digest:
            raise ContractError(f"Payload digest or containment mismatch: {name}")
    return load_payload(directory), metadata


def load_payload(directory: Path) -> Classifier:
    """Reconstruct the payload for parity verification before sealing it."""
    config = Dinov2Config.from_dict(json.loads((directory / "config.json").read_bytes()))
    if not isinstance(config, Dinov2Config) or (
        config.hidden_size, config.num_hidden_layers, config.patch_size, config.num_attention_heads
    ) != (384, 12, 14, 6):
        raise ContractError("Expected official DINOv2-small architecture")
    model = Classifier(Dinov2Model(config))
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if set(state) != {"encoder", "head"} or any(
        value.dtype != torch.float32 or not bool(torch.isfinite(value).all())
        for part in state.values() for value in part.values()
    ):
        raise ContractError("Expected finite FP32 encoder/head tensor maps")
    model.encoder.load_state_dict(state["encoder"], strict=True)
    model.head.load_state_dict(state["head"], strict=True)
    return model.eval().requires_grad_(False)
