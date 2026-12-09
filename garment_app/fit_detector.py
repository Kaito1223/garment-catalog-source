"""Local catalog item detector: native-pixel YOLO conversion and bounded fitting."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Final

from PIL import Image

from camou_pipeline.data import SourceIntegrityError, listed_path
from garment_app.catalog_export_contract import CatalogImage, CatalogManifest
from garment_app.export_dataset import ExportImage, ExportManifest

ITEM_NAMES: Final = (
    "backpack", "balaclava", "chest rig", "cover", "hat", "helmet",
    "jacket", "other_military_item", "pouch", "shirt", "trousers", "vest",
)


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    root: Path
    manifest: Path
    output: Path
    train_limit: int | None = None
    validation_limit: int | None = None
    verified_export_sha256: str | None = None


def artifact_path(root: Path, output: Path) -> Path:
    """Resolve output containment before creating any files."""
    output = output.resolve()
    artifacts = (root.resolve() / "camou_pipeline/artifacts").resolve()
    if not output.is_relative_to(artifacts) or output == artifacts:
        raise SourceIntegrityError(output, "output must be below camou_pipeline/artifacts")
    if output.is_relative_to((root.resolve() / "final_data").resolve()):
        raise SourceIntegrityError(output, "output must be outside final_data")
    if output.exists() and any(output.iterdir()):
        raise SourceIntegrityError(output, "output must be new or empty; preserve existing runs")
    return output


def yolo_rows(image: ExportImage | CatalogImage) -> str:
    """Convert valid native XYXY boxes; pattern eligibility never filters items."""
    if image.width <= 0 or image.height <= 0:
        raise SourceIntegrityError(Path(image.image), "non-positive image dimensions")
    rows = []
    for box in image.boxes:
        x1, y1, x2, y2 = box.bbox
        if box.item_name not in ITEM_NAMES:
            raise SourceIntegrityError(Path(image.image), f"unsupported item {box.item_name}")
        if not (all(math.isfinite(v) for v in box.bbox)
                and 0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise SourceIntegrityError(Path(image.image), "invalid native XYXY geometry")
        values = ((x1 + x2) / (2 * image.width), (y1 + y2) / (2 * image.height),
                  (x2 - x1) / image.width, (y2 - y1) / image.height)
        rows.append(f"{ITEM_NAMES.index(box.item_name)} " + " ".join(f"{v:.12g}" for v in values))
    return "\n".join(rows) + ("\n" if rows else "")


def validate_detector_rows(exported: ExportManifest | CatalogManifest, manifest: Path) -> None:
    """Check shared detection geometry and split isolation without reading pixels."""
    identities: set[str] = set()
    pixels: set[str] = set()
    groups: dict[str, str] = {}
    for image in exported.images:
        if image.training_allowed != (image.split == "train"):
            raise SourceIntegrityError(manifest, f"training policy mismatch: {image.id}")
        if (image.id in identities or image.pixel_sha256 in pixels
                or groups.get(image.component, image.split) != image.split):
            raise SourceIntegrityError(manifest, "duplicate identity/pixels or component split leakage")
        identities.add(image.id)
        pixels.add(image.pixel_sha256)
        groups[image.component] = image.split
        if len(image.id) != 64 or any(c not in "0123456789abcdef" for c in image.id):
            raise SourceIntegrityError(manifest, "image ID must be SHA256 hex")
        yolo_rows(image)  # Validate all export geometry before writing; never decode test pixels.


def prepare_dataset(config: DatasetConfig) -> Path:
    """Materialize train/validation only, with native RGB pixels and no EXIF rotation."""
    started = perf_counter()
    root, manifest = config.root.resolve(), config.manifest.resolve()
    output = artifact_path(root, config.output)
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    exported: ExportManifest | CatalogManifest
    if config.verified_export_sha256 is not None:
        if digest != config.verified_export_sha256:
            raise SourceIntegrityError(manifest, "six-label export changed after preflight")
        exported = CatalogManifest.model_validate_json(raw)
    else:
        exported = ExportManifest.model_validate_json(raw)
        if exported.schema_version != "garment_catalog_export_v1":
            raise SourceIntegrityError(manifest, "unsupported export schema")
    validate_detector_rows(exported, manifest)
    counts = {}
    selected: list[ExportImage | CatalogImage] = []
    for split, limit in (("train", config.train_limit), ("validation", config.validation_limit),
                         ("test", 0)):
        if limit is not None and limit < 0:
            raise SourceIntegrityError(manifest, "subset limits must be non-negative")
        rows = sorted((i for i in exported.images if i.split == split), key=lambda i: i.id)
        chosen = rows if limit is None else rows[:limit]
        support = Counter(b.item_name for i in rows for b in i.boxes)
        used = Counter(b.item_name for i in chosen for b in i.boxes)
        counts[split] = {"export_images": len(rows), "prepared_images": len(chosen),
                         "export_boxes": {n: support[n] for n in ITEM_NAMES},
                         "prepared_boxes": {n: used[n] for n in ITEM_NAMES}}
        selected.extend(chosen)
    if not counts["train"]["prepared_images"] or not counts["validation"]["prepared_images"]:
        raise SourceIntegrityError(manifest, "explicit nonempty train and validation required")
    output.mkdir(parents=True, exist_ok=True)
    def materialize(image: ExportImage | CatalogImage) -> int:
        source = listed_path(root, image.image)
        if hashlib.sha256(source.read_bytes()).hexdigest() != image.sha256:
            raise SourceIntegrityError(source, "source SHA256 differs from export")
        destination = output / "images" / image.split / f"{image.id}.png"
        labels = output / "labels" / image.split / f"{image.id}.txt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        labels.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as native, native.convert("RGB") as rgb:
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            if rgb.size != (image.width, image.height) or digest != image.pixel_sha256:
                raise SourceIntegrityError(source, "native dimensions or RGB pixel SHA256 differs")
            rotated = native.getexif().get(274, 1) != 1
            rgb.info.clear()
            rgb.save(destination, format="PNG", compress_level=0)
        labels.write_text(yolo_rows(image), encoding="utf-8")
        return int(rotated)

    with ThreadPoolExecutor(max_workers=2) as pool:
        orientation_count = sum(pool.map(materialize, selected))
    data = {"path": output.as_posix(), "train": "images/train",
            "val": "images/validation", "names": list(ITEM_NAMES)}
    # JSON is a YAML subset; avoids custom quoting of Windows paths and category names.
    (output / "data.yaml").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    metadata = {"export_sha256": digest,
                "canonical_manifest_sha256": exported.manifest_sha256,
                "scope": exported.scope, "reference_status": exported.reference_status,
                "seed": exported.seed, "names": list(ITEM_NAMES), "splits": counts,
                "orientation_tags_removed": orientation_count,
                "preparation": {"seconds": perf_counter() - started, "workers": 2,
                                "png_compress_level": 0,
                                "output_image_bytes": sum(p.stat().st_size for p in output.glob("images/*/*.png"))},
                "coordinates": "native RGB pixels; no EXIF transpose; normalized YOLO XYWH",
                "prepared_ids": {s: [i.id for i in selected if i.split == s]
                                 for s in ("train", "validation")}}
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output / "data.yaml"


def prepared_dataset(config: DatasetConfig) -> Path:
    """Accept only complete converter output tied to the unchanged export."""
    output = config.output.resolve()
    artifacts = (config.root.resolve() / "camou_pipeline/artifacts").resolve()
    if not output.is_relative_to(artifacts):
        raise SourceIntegrityError(output, "prepared dataset must be below package artifacts")
    metadata = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    if metadata["export_sha256"] != hashlib.sha256(config.manifest.read_bytes()).hexdigest():
        raise SourceIntegrityError(output, "prepared export SHA256 mismatch")
    data = output / "data.yaml"
    spec = json.loads(data.read_text(encoding="utf-8"))
    if spec != {"path": output.as_posix(), "train": "images/train",
                "val": "images/validation", "names": list(ITEM_NAMES)}:
        raise SourceIntegrityError(data, "prepared dataset specification mismatch")
    for split in ("train", "validation"):
        expected = set(metadata["prepared_ids"][split])
        support = metadata["splits"][split]
        if not expected or len(expected) != support["export_images"]:
            raise SourceIntegrityError(output, "complete train and validation required")
        for folder, suffix in (("images", ".png"), ("labels", ".txt")):
            if {p.stem for p in (output / folder / split).glob(f"*{suffix}")} != expected:
                raise SourceIntegrityError(output, "prepared files missing or unexpected")
    if (output / "images/test").exists() or metadata["splits"]["test"]["prepared_images"]:
        raise SourceIntegrityError(output, "prepared test images forbidden")
    return data


def fit(args: argparse.Namespace) -> None:
    """Train local weights, validate explicitly, then predict with saved trained weights."""
    weights = args.weights.resolve(strict=True)
    if weights.suffix != ".pt":
        raise SourceIntegrityError(weights, "existing local .pt weights required")
    if args.epochs < 1:
        raise SourceIntegrityError(weights, "epochs must be positive")
    smoke = args.command == "smoke"
    if args.prepared is not None:
        data = prepared_dataset(DatasetConfig(args.root, args.manifest, args.prepared))
        run = artifact_path(args.root, args.output)
        run.mkdir(parents=True, exist_ok=True)
    else:
        data = prepare_dataset(DatasetConfig(args.root, args.manifest, args.output,
                                            4 if smoke else None, 2 if smoke else None))
        run = data.parent
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO
    from ultralytics.engine.results import Results
    import torch
    import ultralytics

    cuda = args.device != "cpu"
    if cuda:
        torch.cuda.set_device(int(args.device))
        torch.cuda.reset_peak_memory_stats()
    training = dict(data=str(data), epochs=1 if smoke else args.epochs,
                    imgsz=320, batch=args.batch, workers=0, device=args.device,
                    project=str(run / "runs"), name="fit", exist_ok=False,
                    seed=42, deterministic=True, amp=False, val=True, plots=False,
                    cache=False, save=True, pretrained=True, optimizer="SGD",
                    mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0)
    record = {"weights": str(weights), "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
              "ultralytics": ultralytics.__version__, "torch": torch.__version__,
              "device_name": torch.cuda.get_device_name() if cuda else "cpu",
              "mode": args.command, "training": training}
    (run / "training_config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    model = YOLO(str(weights), task="detect")
    model.train(**training)
    checkpoint = run / "runs/fit/weights/last.pt"
    trained = YOLO(str(checkpoint), task="detect")
    sample = sorted((data.parent / "images/validation").glob("*.png"))[0]
    predictions = trained.predict(source=str(sample), imgsz=320, device=args.device,
                                  save=True, save_txt=True, save_conf=True,
                                  project=str(run / "runs"), name="prediction",
                                  conf=0.001, verbose=False)
    result = next(result for result in predictions if isinstance(result, Results))
    with (run / "runs/fit/results.csv").open(encoding="utf-8", newline="") as handle:
        metrics = list(csv.DictReader(handle))
    report = {"metrics": metrics, "checkpoint": str(checkpoint),
              "prediction_source": str(sample), "prediction": json.loads(result.to_json()),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
              "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None}
    (run / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    root = Path(__file__).resolve().parents[1]
    for command in ("prepare", "smoke", "train"):
        sub = commands.add_parser(command)
        sub.add_argument("--root", type=Path, default=root)
        sub.add_argument("--manifest", type=Path, default=root / "camou_pipeline/artifacts/garment_export/manifest.json")
        sub.add_argument("--output", type=Path, required=True)
        if command != "prepare":
            sub.add_argument("--prepared", type=Path, default=None,
                             help="Reuse complete prepared dataset without rewriting it")
            sub.add_argument("--weights", type=Path, required=True)
            sub.add_argument("--device", choices=("cpu", "0"), default="0")
            sub.add_argument("--batch", type=int, choices=(1, 2), default=1)
            sub.add_argument("--epochs", type=int, default=1, required=command == "train")
            sub.add_argument("--validation", action="store_true", required=True,
                             help="Explicitly use export validation split; test is never loaded")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare_dataset(DatasetConfig(args.root, args.manifest, args.output)))
    else:
        fit(args)


if __name__ == "__main__":
    main()
