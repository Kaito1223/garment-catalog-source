"""Offline catalog crop baseline. Requires package venv with torch and torchvision.

Run from root: python -m garment_app.fit_pattern --help. No downloads.
All metrics are provisional: exported labels await independent semantic review.
"""

import hashlib
import json
from time import perf_counter
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

import torch
from PIL import Image, ImageOps
from pydantic import Field
from torch import Tensor, nn
from torchvision.models import resnet18
from torchvision.transforms.functional import normalize, pil_to_tensor

from camou_pipeline.data import listed_path
from camou_pipeline.schema import CLASSES, Frozen, Split
from garment_app.export_dataset import ExportManifest
from garment_app.pattern_feedback import FeedbackReceipt, FeedbackSettings, training_feedback

STATUS: Final = "provisional; pending independent semantic review; not human ground truth"
type JSON = str | int | float | bool | None | Sequence[JSON] | Mapping[str, JSON]


class PatternError(ValueError):
    """Invalid local classifier input or artifact contract."""


class Settings(Frozen):
    seed: int = 42
    epochs: int = Field(default=30, gt=0)
    learning_rate: float = Field(default=0.01, gt=0)
    batch_size: int = Field(default=16, gt=0)
    limit_per_split: int | None = Field(default=None, gt=0)
    target_precision: float = Field(default=0.8, gt=0, le=1)
    device: Literal["cpu", "cuda:0"] = "cpu"
    precision: Literal["float32"] = "float32"


class Metadata(Frozen):
    schema_version: Literal["garment_pattern_resnet18_v1"] = "garment_pattern_resnet18_v1"
    architecture: Literal["resnet18_linear_512x5"] = "resnet18_linear_512x5"
    labels: tuple[str, ...] = CLASSES
    preprocessing: Literal["native_RGB_XYXY_floor_ceil_letterbox224_bilinear_black_imagenet"] = (
        "native_RGB_XYXY_floor_ceil_letterbox224_bilinear_black_imagenet"
    )
    scope: Literal["local catalog still-image garment props and textile labels"] = (
        "local catalog still-image garment props and textile labels"
    )
    metrics_status: str = STATUS
    threshold: float = Field(ge=0, le=1.01)
    settings: Settings
    export_sha256: str
    pretrained_sha256: str
    model_sha256: str
    torch_version: str
    torchvision_version: str
    feedback: FeedbackReceipt | None = None


@dataclass(frozen=True, slots=True)
class Crop:
    image: Path
    bbox: tuple[float, float, float, float]
    label: int  # -1 means ambiguous; never supplied to cross_entropy.


def select_crops(root: Path, manifest: ExportManifest, split: Split) -> list[Crop]:
    """Use named export targets; unknown labels are validation-only sentinels."""
    return [
        Crop(listed_path(root, row.image), box.bbox,
             CLASSES.index(box.camouflage_label) if box.camouflage_label in CLASSES else -1)
        for row in manifest.images if row.split == split
        and (split != "train" or row.training_allowed)
        for box in row.boxes if box.camouflage_label in CLASSES or split == "validation"
    ]


def native_crop(crop: Crop) -> Image.Image:
    """Keep decoded native orientation; include fractional box edges, no EXIF transpose."""
    import math

    with Image.open(crop.image) as image:
        x1, y1, x2, y2 = crop.bbox
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise PatternError(f"Invalid native crop: {crop}")
        return image.convert("RGB").crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)))


def preprocess(image: Image.Image) -> Tensor:
    """Preserve full crop, aspect ratio and orientation; no geometric augmentation."""
    padded = ImageOps.pad(image.convert("RGB"), (224, 224), method=Image.Resampling.BILINEAR, color=0)
    return normalize(pil_to_tensor(padded).float() / 255,
                     [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def make_model() -> nn.Module:
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, len(CLASSES))
    model.requires_grad_(False)
    model.eval()
    return model


def validation_metrics(probabilities: Tensor, labels: Tensor, threshold: float) -> dict[str, JSON]:
    """Named accuracy uses named labels only; ambiguous acceptance is descriptive."""
    confidence, predicted = probabilities.max(dim=1)
    known, accepted = labels >= 0, confidence >= threshold
    correct = predicted == labels
    count = int(known.sum())
    kept = int((known & accepted).sum())
    ambiguous = int((~known).sum())
    confusion = [[int(((labels == i) & (predicted == j)).sum())
                  for j in range(len(CLASSES))] for i in range(len(CLASSES))]
    return {
        "status": STATUS, "named_count": count, "named_accepted": kept,
        "accuracy": float(correct[known].float().mean()) if count else None,
        "coverage": kept / count if count else None,
        "selective_accuracy": int((correct & known & accepted).sum()) / kept if kept else None,
        "confusion_true_rows_predicted_columns": confusion,
        "per_class_support": [sum(row) for row in confusion],
        "ambiguous_count": ambiguous,
        "ambiguous_accepted": int((~known & accepted).sum()),
        "ambiguous_acceptance_rate": int((~known & accepted).sum()) / ambiguous if ambiguous else None,
    }


def tune_threshold(probabilities: Tensor, labels: Tensor, target: float) -> float:
    """Maximize named validation coverage subject to empirical selective accuracy.

    Ties choose lower threshold. No feasible nonempty selection means abstain all.
    Ambiguous labels never count as unknown ground truth or affect tuning.
    """
    confidence, predicted = probabilities.max(dim=1)
    known = labels >= 0
    best, largest = 1.01, 0
    for threshold in sorted({0.0, *confidence[known].tolist()}):
        selected = known & (confidence >= threshold)
        count = int(selected.sum())
        if count > largest and float((predicted[selected] == labels[selected]).float().mean()) >= target:
            best, largest = threshold, count
    return best


@dataclass(frozen=True, slots=True)
class PatternClassifier:
    model: nn.Module
    metadata: Metadata

    def predict(self, crop: Image.Image) -> dict[str, JSON]:
        """Input is already native garment crop; null result means abstention."""
        with torch.no_grad():
            probabilities = self.model(preprocess(crop).unsqueeze(0)).softmax(dim=1)[0]
        confidence, index = probabilities.max(dim=0)
        return {"label": CLASSES[int(index)] if float(confidence) >= self.metadata.threshold else None,
                "confidence": float(confidence), "probabilities": probabilities.tolist(),
                "labels": list(CLASSES), "status": STATUS}


def load_classifier(artifact: Path) -> PatternClassifier:
    """Self-contained CPU artifact; no dependency on original pretrained cache."""
    metadata = Metadata.model_validate_json((artifact / "metadata.json").read_bytes())
    if metadata.labels != CLASSES or metadata.metrics_status != STATUS:
        raise PatternError("Unsupported label order or metric status")
    weights = artifact / "model.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata.model_sha256:
        raise PatternError("Artifact model SHA256 mismatch")
    model = make_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return PatternClassifier(model, metadata)


def fit(root: Path, paths: tuple[Path, Path, Path], settings: Settings,
        *, feedback: FeedbackSettings | None = None) -> Metadata:
    """paths = (export manifest, cached pretrained weights, new artifact directory)."""
    import torchvision

    manifest_path, weights, output = paths
    started = perf_counter()
    protected = (root / "final_data").resolve()
    if output.resolve().is_relative_to(protected):
        raise PatternError("Classifier output must be outside final_data")
    if output.exists():
        raise PatternError(f"Use new artifact directory, refusing overwrite: {output}")
    if not weights.is_file():
        raise FileNotFoundError(f"Local ResNet18 weights required: {weights}; downloads disabled")
    pretrained_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    if not pretrained_hash.startswith("f37072fd"):
        raise PatternError("Expected cached pretrained resnet18-f37072fd.pth content")
    manifest = ExportManifest.model_validate_json(manifest_path.read_bytes())
    if manifest.schema_version != "garment_catalog_export_v1" or manifest.scope != Metadata.model_fields["scope"].default:
        raise PatternError("Expected garment catalog export v1")
    owners: dict[str, Split] = {}
    for row in manifest.images:
        for identity in (row.id, row.pixel_sha256, row.component):
            if identity in owners and owners[identity] != row.split:
                raise PatternError(f"Cross-split identity: {identity}")
            owners[identity] = row.split
    feedback_crops, receipt = training_feedback(root, manifest, feedback) if feedback is not None else ([], None)
    torch.manual_seed(settings.seed)
    if settings.device == "cuda:0" and not torch.cuda.is_available():
        raise PatternError("Requested cuda:0 unavailable; choose --device cpu explicitly")
    backbone = resnet18(weights=None)
    backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    backbone.requires_grad_(False).eval()
    encoder = nn.Sequential(*list(backbone.children())[:-1], nn.Flatten(1))
    encoder.to(settings.device)
    extraction_started = perf_counter()
    features, targets = [], []
    for split in ("train", "validation"):
        crops = select_crops(root, manifest, split)[:settings.limit_per_split]
        if split == "train":
            crops += feedback_crops
        if not crops or (split == "validation" and not any(c.label >= 0 for c in crops)):
            raise PatternError(f"Named crops required in {split}")
        batches = []
        with torch.no_grad():
            for start in range(0, len(crops), settings.batch_size):
                batches.append(encoder(torch.stack([preprocess(native_crop(c))
                    for c in crops[start:start + settings.batch_size]]).to(settings.device)).cpu())
        features.append(torch.cat(batches))
        targets.append(torch.tensor([c.label for c in crops], dtype=torch.long))
    head = nn.Linear(512, len(CLASSES))
    extraction_seconds = perf_counter() - extraction_started
    optimization_started = perf_counter()
    optimizer = torch.optim.Adam(head.parameters(), lr=settings.learning_rate)
    losses = []
    for _ in range(settings.epochs):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(head(features[0]), targets[0])
        if not bool(torch.isfinite(loss)):
            raise PatternError("Nonfinite head loss")
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        probabilities = head(features[1]).softmax(dim=1)
    threshold = tune_threshold(probabilities, targets[1], settings.target_precision)
    optimization_seconds = perf_counter() - optimization_started
    output.mkdir(parents=True)
    backbone.cpu()
    backbone.fc = head
    backbone.eval()
    torch.save(backbone.state_dict(), output / "model.pt")
    metadata = Metadata(threshold=threshold, settings=settings,
        export_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        pretrained_sha256=pretrained_hash,
        model_sha256=hashlib.sha256((output / "model.pt").read_bytes()).hexdigest(),
        torch_version=str(torch.__version__), torchvision_version=str(torchvision.__version__), feedback=receipt)
    (output / "metadata.json").write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    report = {"status": STATUS, "train_count": len(targets[0]), "train_loss": losses,
              "canonical_train_count": len(targets[0]) - len(feedback_crops),
              "feedback": receipt.model_dump() if receipt is not None else None,
              "labels": list(CLASSES),
              "train_per_class_support": [int((targets[0] == i).sum()) for i in range(len(CLASSES))],
              "validation": validation_metrics(probabilities, targets[1], threshold),
              "threshold": threshold, "test_evaluated": False,
              "tuning": "max named validation coverage at target empirical precision; same validation reports optimistic",
              "optimization": "full-batch CPU Adam linear head; frozen eval ResNet18; no class weighting",
              "performance": {"feature_seconds": extraction_seconds, "optimization_and_tuning_seconds": optimization_seconds,
                  "total_seconds": perf_counter() - started, "feature_batch_size": settings.batch_size,
                  "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if settings.device == "cuda:0" else 0,
                  "device_name": torch.cuda.get_device_name(0) if settings.device == "cuda:0" else "CPU"}}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    from garment_app.fit_pattern_cli import main as run

    run()


if __name__ == "__main__":
    main()
