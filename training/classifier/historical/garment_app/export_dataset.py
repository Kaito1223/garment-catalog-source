"""Portable, review-pending catalog dataset export; never copies image pixels."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from camou_pipeline.data import SourceIntegrityError, listed_path, prepare, reference, semantic
from camou_pipeline.schema import (
    CLASSES,
    AnnotatedImage,
    Batch,
    Camo,
    Category,
    Frozen,
    Manifest,
    Source,
    Split,
)
from camou_pipeline.splitting import assign, components
from PIL import Image


class ExportBox(Frozen):
    bbox: tuple[float, float, float, float]
    item_name: Category
    camouflage_label: Camo | None
    camouflage_exclusion: str | None
    evidence: str
    confidence: str
    review_status: str
    annotation_path: str
    record_index: int
    annotation_index: int
    object_id: int


class ExportImage(Frozen):
    id: str
    image: str
    sha256: str
    pixel_sha256: str
    width: int
    height: int
    component: str
    split: Split
    training_allowed: bool
    source_index: int
    boxes: tuple[ExportBox, ...]


class ExportManifest(Frozen):
    schema_version: str = "garment_catalog_export_v1"
    scope: str = "local catalog still-image garment props and textile labels"
    reference_status: str = "pending independent semantic review; not human ground truth"
    manifest_sha256: str
    seed: int
    images: tuple[ExportImage, ...]


def source_records(root: Path, source: Source) -> tuple[tuple[str, int, AnnotatedImage], ...]:
    """Use canonical loader's exact basename membership and record iteration order."""
    names = {listed_path(root, name).name for name in source.images}
    records: list[tuple[str, int, AnnotatedImage]] = []
    for raw in source.annotations:
        path = listed_path(root, raw)
        batch = Batch.model_validate_json(path.read_bytes())
        for index, view in enumerate(batch.images):
            if Path(view.image.replace("\\", "/")).name in names:
                records.append((path.relative_to(root).as_posix(), index, view))
    return tuple(records)


def export_dataset(root: Path, output: Path, seed: int = 42) -> ExportManifest:
    """Reuse canonical selection; join evidence by source/record/annotation indices."""
    root, output = root.resolve(), output.resolve()
    protected = (root / "final_data").resolve()
    for path in (output, output / "manifest.json", output / "audit.json"):
        if path.resolve().is_relative_to(protected):
            raise SourceIntegrityError(path, "export output must be outside final_data")
    manifest = Manifest.model_validate_json((protected / "manifest.json").read_bytes())
    groups = components(manifest.images)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=output) as temporary:
        prepared = prepare(root, Path(temporary), seed)
        audit = json.loads((Path(temporary) / "audit.json").read_text(encoding="utf-8"))
    selected = {sample.image: sample for sample in prepared.samples}
    retained_pixels = {
        source.pixel_sha256
        for source in manifest.images
        if listed_path(root, source.images[0]) in selected
    }
    images: list[ExportImage] = []
    sources = []
    before_review: Counter[str] = Counter()
    emitted_pixels: set[str] = set()
    for source_index, (source, group) in enumerate(zip(manifest.images, groups, strict=True)):
        records = source_records(root, source)
        # Verify the canonical RGB fingerprint, including dimensions, for every copy.
        for raw in source.images:
            path = listed_path(root, raw)
            with Image.open(path) as image:
                with image.convert("RGB") as rgb:
                    pixels = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                if pixels != source.pixel_sha256:
                    raise SourceIntegrityError(path, "pixel SHA256 differs from manifest")
                if any(image.size != (view.width, view.height) for _, _, view in records):
                    raise SourceIntegrityError(path, "annotation dimensions differ from image")
        unique_views = {semantic(view): view for _, _, view in records}
        before_review.update(
            a.review_status for view in unique_views.values() for a in view.annotations
        )
        path = listed_path(root, source.images[0])
        sample = selected.get(path)
        if source.pixel_sha256 in emitted_pixels:
            sample = None
        status = "conflicting_interpretations"
        if source.pixel_sha256 in retained_pixels:
            status = "retained" if sample is not None else "duplicate_pixels"
        sources.append(
            {
                "source_index": source_index,
                "sha256": source.sha256,
                "pixel_sha256": source.pixel_sha256,
                "component": group,
                "split": assign(group, seed),
                "status": status,
                "images": [
                    listed_path(root, p).relative_to(root).as_posix() for p in source.images
                ],
                "annotations": [
                    listed_path(root, p).relative_to(root).as_posix() for p in source.annotations
                ],
                "source_groups": source.source_groups,
                "split_group": source.split_group,
            }
        )
        if sample is None:
            continue
        emitted_pixels.add(source.pixel_sha256)
        annotation_path, record_index, view = records[0]
        boxes: list[ExportBox] = []
        rebuilt = []
        for annotation_index, annotation in enumerate(view.annotations):
            try:
                ref = reference(annotation, (view.width, view.height))
            except SourceIntegrityError:
                continue  # Same invalid-geometry exclusion as canonical preparation.
            rebuilt.append(ref)
            boxes.append(
                ExportBox(
                    bbox=annotation.bbox,
                    item_name=ref.category,
                    camouflage_label=ref.camo if ref.eligible else None,
                    camouflage_exclusion=ref.exclusion,
                    evidence=annotation.evidence,
                    confidence=annotation.confidence,
                    review_status=annotation.review_status,
                    annotation_path=annotation_path,
                    record_index=record_index,
                    annotation_index=annotation_index,
                    object_id=annotation.object_id,
                )
            )
        if tuple(rebuilt) != sample.references:
            raise SourceIntegrityError(path, "canonical reference association changed")
        images.append(
            ExportImage(
                id=str(sample.id),
                image=path.relative_to(root).as_posix(),
                sha256=source.sha256,
                pixel_sha256=source.pixel_sha256,
                width=sample.width,
                height=sample.height,
                component=sample.component,
                split=sample.split,
                training_allowed=sample.split == "train",
                source_index=source_index,
                boxes=tuple(boxes),
            )
        )
    result = ExportManifest(
        manifest_sha256=prepared.manifest_sha256,
        seed=seed,
        images=tuple(sorted(images, key=lambda image: image.id)),
    )
    item_classes = sorted({box.item_name for image in result.images for box in image.boxes})
    support = {}
    for split in ("train", "validation", "test"):
        rows = [image for image in result.images if image.split == split]
        items = Counter(box.item_name for image in rows for box in image.boxes)
        camo = Counter(
            box.camouflage_label for image in rows for box in image.boxes if box.camouflage_label
        )
        support[split] = {
            "images": len(rows),
            "item_detection": {name: items[name] for name in item_classes},
            "pattern_classification": {name: camo[name] for name in CLASSES},
            "pattern_null_boxes": sum(
                box.camouflage_label is None for image in rows for box in image.boxes
            ),
        }
    audit.update(
        {
            "sources": sources,
            "source_status_counts": dict(Counter(row["status"] for row in sources)),
            "review_status_before_conflict_exclusion": dict(sorted(before_review.items())),
            "review_status_exported": dict(
                sorted(
                    Counter(
                        box.review_status for image in result.images for box in image.boxes
                    ).items()
                )
            ),
            "task_split_support": support,
            "training_policy": (
                "Only images with split=train and training_allowed=true may train. "
                "Validation tunes; test is held out. Labels remain review-pending."
            ),
            "coordinates": "native image pixels, absolute XYXY; no resizing or EXIF transpose",
            "evidence_association": (
                "source_index, annotation_path, record_index, annotation_index; "
                "rebuilt references equal canonical sample.references"
            ),
            "pixel_hash": "SHA256(str(RGB.size).encode() + RGB.tobytes())",
        }
    )
    (output / "manifest.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (output / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = export_dataset(args.root, args.output, args.seed)
    print(
        f"Exported {len(result.images)} images, "
        f"{sum(len(image.boxes) for image in result.images)} boxes"
    )


if __name__ == "__main__":
    main()
