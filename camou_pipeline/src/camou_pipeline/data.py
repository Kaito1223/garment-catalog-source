"""Read only manifest-listed files, reconcile interpretations, emit audited splits."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from camou_pipeline.schema import (
    CLASSES,
    AnnotatedImage,
    Annotation,
    Batch,
    Box,
    ImageId,
    Manifest,
    Prepared,
    Reference,
    Sample,
)
from camou_pipeline.splitting import assign, components, freeze


class SourceIntegrityError(ValueError):
    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: {reason}")


def listed_path(root: Path, raw: str) -> Path:
    """Resolve manifest paths on Windows or POSIX, forbidding traversal outside final_data."""
    path = (root / raw.replace("\\", "/")).resolve()
    if not path.is_relative_to((root / "final_data").resolve()):
        raise SourceIntegrityError(path, "outside final_data")
    return path


def semantic(image: AnnotatedImage) -> str:
    """Ignore image path/ID only; preserve all annotation semantics and dimensions."""
    annotations = sorted(
        (a.model_dump(mode="json", exclude={"object_id"}) for a in image.annotations),
        key=lambda x: json.dumps(x, sort_keys=True),
    )
    return json.dumps([image.width, image.height, annotations], sort_keys=True)


def reference(annotation: Annotation, size: tuple[int, int]) -> Reference:
    x1, y1, x2, y2 = annotation.bbox
    width, height = size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise SourceIntegrityError(
            Path("annotation"), f"invalid XYXY {annotation.bbox}, size {size}"
        )
    reason = None
    match annotation.camouflage_label:
        case "plain_clothing" | "unspecified" as label:
            reason = label
        case label:
            if annotation.alternative_label_if_ambiguous == "plain_clothing":
                reason = "plain_clothing_alternative"
            elif annotation.confidence == "low":
                reason = "low_confidence"
            elif annotation.alternative_label_if_ambiguous in CLASSES and (
                annotation.alternative_label_if_ambiguous != label
            ):
                reason = "known_alternative"
    return Reference(
        box=Box(x1=x1, y1=y1, x2=x2, y2=y2),
        category=annotation.item_category,
        camo=annotation.camouflage_label,
        eligible=reason is None,
        exclusion=reason,
    )


def prepare(root: Path, output: Path, seed: int = 42) -> Prepared:
    """Read source data without writes; output owns all generated artifacts."""
    manifest_path = root / "final_data/manifest.json"
    raw = manifest_path.read_bytes()
    manifest = Manifest.model_validate_json(raw)
    groups = components(manifest.images)
    candidates: dict[str, list[Sample]] = {}
    interpretations: dict[str, set[str]] = {}
    unique_annotation_boxes = 0
    exclusions: list[dict[str, str]] = []
    invalid = Counter()
    for source, group in zip(manifest.images, groups, strict=True):
        views: list[AnnotatedImage] = []
        image_paths = tuple(listed_path(root, p) for p in source.images)
        for path in image_paths:
            if hashlib.sha256(path.read_bytes()).hexdigest() != source.sha256:
                raise SourceIntegrityError(path, "SHA256 differs from manifest")
        for annotation_path in source.annotations:
            batch = Batch.model_validate_json(listed_path(root, annotation_path).read_bytes())
            names = {p.name for p in image_paths}
            matched = [im for im in batch.images if Path(im.image.replace("\\", "/")).name in names]
            if not matched:
                raise SourceIntegrityError(
                    Path(annotation_path), "no image record matches listed image"
                )
            views.extend(matched)
        key = source.pixel_sha256
        interpretations.setdefault(key, set()).update(semantic(view) for view in views)
        unique_views = {semantic(view): view for view in views}
        unique_annotation_boxes += sum(len(view.annotations) for view in unique_views.values())
        view = views[0]
        with Image.open(image_paths[0]) as image:
            if image.size != (view.width, view.height):
                raise SourceIntegrityError(
                    image_paths[0], "annotation dimensions differ from image"
                )
        refs: list[Reference] = []
        for annotation in view.annotations:
            try:
                refs.append(reference(annotation, (view.width, view.height)))
            except SourceIntegrityError:
                invalid["invalid_geometry"] += 1
        sample = Sample(
            id=ImageId(min(source.sha256, key)),
            image=image_paths[0],
            width=view.width,
            height=view.height,
            component=group,
            split=assign(group, seed),
            references=tuple(refs),
        )
        candidates.setdefault(key, []).append(sample)
    samples: list[Sample] = []
    for key, copies in sorted(candidates.items()):
        if len(interpretations[key]) > 1:
            exclusions.extend(
                {"id": str(s.id), "reason": "conflicting_interpretations"} for s in copies
            )
        else:
            samples.append(min(copies, key=lambda s: str(s.image)))
    samples.sort(key=lambda s: s.id)
    prepared = Prepared(
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        seed=seed,
        samples=tuple(samples),
        frozen_test_ids=freeze(tuple(s.id for s in samples if s.split == "test")),
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "prepared.json").write_text(prepared.model_dump_json(indent=2), encoding="utf-8")
    split_groups = {
        split: {s.component for s in samples if s.split == split}
        for split in ("train", "validation", "test")
    }
    intersections = {
        f"{a}/{b}": len(split_groups[a] & split_groups[b])
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
    }
    audit = {
        "source_count": len(manifest.images),
        "listed_pairs": sum(len(s.images) for s in manifest.images),
        "unique_pixel_identities": len(candidates),
        "semantic_interpretations": sum(len(v) for v in interpretations.values()),
        "boxes_before_conflict_exclusion": unique_annotation_boxes,
        "duplicate_listed_pairs": sum(len(s.images) - 1 for s in manifest.images),
        "retained_images": len(samples),
        "excluded_sources": exclusions,
        "invalid_annotations": dict(invalid),
        "removed_duplicate_sources": sum(len(v) - 1 for v in candidates.values()),
        "filter_reasons": dict(
            Counter(r.exclusion or "eligible" for s in samples for r in s.references)
        ),
        "split_counts": dict(Counter(s.split for s in samples)),
        "class_support": {
            split: {
                c: sum(
                    r.eligible and r.camo == c
                    for s in samples
                    if s.split == split
                    for r in s.references
                )
                for c in CLASSES
            }
            for split in split_groups
        },
        "component_intersections": intersections,
        "component_count_before_exclusions": len(set(groups)),
        "selection": (
            "first 30 test images ranked by SHA256(benchmark-selection-42:ID), "
            "frozen before inference"
        ),
        "references": "pending independent semantic review; provisional scores",
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return prepared
