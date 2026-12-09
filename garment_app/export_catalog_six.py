"""Export provisional six-label garment/textile catalog metadata without copying images."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from camou_pipeline.data import SourceIntegrityError
from camou_pipeline.schema import CLASSES, Manifest, Source, Split
from camou_pipeline.splitting import assign

from garment_app.catalog_export_contract import (
    CATALOG_CLASSES,
    SPLITS,
    CatalogAudit,
    CatalogBox,
    CatalogImage,
    CatalogLabel,
    CatalogManifest,
    CatalogSource,
    ComponentAudit,
    InvalidGeometry,
    LegacyAudit,
    LegacySource,
    SplitOrigin,
    SplitSupport,
    Support,
)
from garment_app.export_dataset import ExportImage, export_dataset, source_records


def support(images: list[CatalogImage]) -> Support:
    labels: Counter[CatalogLabel] = Counter()
    exclusions: Counter[str] = Counter()
    for image in images:
        for box in image.boxes:
            if box.camouflage_label is not None:
                labels[box.camouflage_label] += 1
            elif box.camouflage_exclusion is not None:
                exclusions[box.camouflage_exclusion] += 1
    return Support(
        images=len(images),
        class_boxes={label: labels[label] for label in CATALOG_CLASSES},
        null_boxes=dict(sorted(exclusions.items())),
    )


def catalog_boxes(
    root: Path, source: Source, image: ExportImage
) -> tuple[tuple[CatalogBox, ...], tuple[InvalidGeometry, ...]]:
    """Apply the plain-primary policy at the same annotation indices as legacy export."""
    path, record_index, view = source_records(root, source)[0]
    legacy_boxes = {box.annotation_index: box for box in image.boxes}
    boxes: list[CatalogBox] = []
    invalid: list[InvalidGeometry] = []
    for index, annotation in enumerate(view.annotations):
        old_box = legacy_boxes.get(index)
        if old_box is None:
            invalid.append(InvalidGeometry(
                source_index=image.source_index, annotation_path=path,
                record_index=record_index, annotation_index=index,
                object_id=annotation.object_id, bbox=annotation.bbox,
            ))
            continue
        primary = annotation.camouflage_label
        alternative = annotation.alternative_label_if_ambiguous
        label = old_box.camouflage_label
        exclusion = old_box.camouflage_exclusion
        if primary == "plain_clothing":
            if annotation.confidence == "low":
                exclusion = "low_confidence"
            elif alternative in CLASSES:
                exclusion = "known_alternative"
            else:
                label, exclusion = "plain_clothing", None
        boxes.append(CatalogBox.model_validate({
            **old_box.model_dump(),
            "camouflage_label": label,
            "camouflage_exclusion": exclusion,
            "primary_label": primary,
            "alternative_label": alternative,
        }))
    return tuple(boxes), tuple(invalid)


def validate_audit(audit: LegacyAudit, path: Path) -> None:
    if (
        not audit.sources
        or {row.source_index for row in audit.sources} != set(range(audit.source_count))
        or len(audit.sources) != audit.source_count
        or sum(len(row.images) for row in audit.sources) != audit.listed_pairs
    ):
        raise SourceIntegrityError(path, "legacy source rows do not reconcile")


def reconcile_splits(
    legacy: LegacyAudit, current: LegacyAudit, seed: int
) -> tuple[tuple[CatalogSource, ...], dict[str, SplitOrigin]]:
    """Inherit splits by pixel across component rehashes; quarantine mixed components."""
    old: defaultdict[str, set[Split]] = defaultdict(set)
    for row in legacy.sources:
        old[row.pixel_sha256].add(row.split)
    by_component: defaultdict[str, list[LegacySource]] = defaultdict(list)
    for row in current.sources:
        by_component[row.component].append(row)
    sources: list[CatalogSource] = []
    origins: dict[str, SplitOrigin] = {}
    for component, members in sorted(by_component.items()):
        anchors: set[Split] = set()
        for row in members:
            anchors.update(old[row.pixel_sha256])
        split: Split | None
        origin: SplitOrigin
        if len(anchors) > 1:
            split, origin = None, "mixed_legacy_splits"
        elif anchors:
            split, origin = next(iter(anchors)), "legacy_pixel"
        else:
            split, origin = assign(component, seed), "new_component_hash"
        origins[component] = origin
        for row in members:
            sources.append(CatalogSource.model_validate({
                **row.model_dump(exclude={"status", "split"}),
                "split": split,
                "legacy_splits": tuple(s for s in SPLITS if s in old[row.pixel_sha256]),
                "canonical_status": row.status,
                "status": "quarantined_mixed_legacy_splits" if split is None else row.status,
            }))
    return tuple(sorted(sources, key=lambda row: row.source_index)), origins


def audit_support(
    rows: tuple[CatalogSource, ...], images: list[CatalogImage], origins: dict[str, SplitOrigin]
) -> tuple[dict[Split, SplitSupport], dict[str, ComponentAudit]]:
    """Report effective box and independent component support, including empty groups."""
    grouped_images: defaultdict[str, list[CatalogImage]] = defaultdict(list)
    for image in images:
        grouped_images[image.component].append(image)
    grouped_sources: defaultdict[str, list[CatalogSource]] = defaultdict(list)
    for row in rows:
        grouped_sources[row.component].append(row)
    groups = {
        key: ComponentAudit(
            **support(grouped_images[key]).model_dump(),
            split=members[0].split,
            origin=origins[key],
            legacy_splits=tuple(s for s in SPLITS if any(s in row.legacy_splits for row in members)),
            source_count=len(members),
        )
        for key, members in sorted(grouped_sources.items())
    }
    splits: dict[Split, SplitSupport] = {
        split: SplitSupport(
            **support([image for image in images if image.split == split]).model_dump(),
            components=sum(group.split == split and group.images > 0 for group in groups.values()),
            class_components={
                label: sum(group.split == split and group.class_boxes[label] > 0 for group in groups.values())
                for label in CATALOG_CLASSES
            },
        )
        for split in SPLITS
    }
    return splits, groups


def export_catalog_six(root: Path, output: Path, legacy_audit: Path, *, seed: int = 42) -> CatalogManifest:
    """Publish a fresh export only after canonical integrity and legacy identity checks."""
    root, output = root.resolve(), output.resolve()
    protected = (root / "final_data").resolve()
    if output.is_relative_to(protected):
        raise SourceIntegrityError(output, "catalog export output must be outside final_data")
    if output.exists():
        raise FileExistsError(output)
    raw_legacy = legacy_audit.read_bytes()
    legacy = LegacyAudit.model_validate_json(raw_legacy)
    validate_audit(legacy, legacy_audit)
    legacy_pixels = {source.pixel_sha256 for source in legacy.sources}
    manifest_path = protected / "manifest.json"
    raw_manifest = manifest_path.read_bytes()
    canonical = Manifest.model_validate_json(raw_manifest)
    missing = legacy_pixels - {source.pixel_sha256 for source in canonical.images}
    if missing:
        raise SourceIntegrityError(legacy_audit, f"{len(missing)} legacy pixel IDs absent from canonical manifest")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".catalog-six-", dir=output.parent) as temp:
        work = Path(temp)
        selection = export_dataset(root, work / "selection", seed)
        if selection.manifest_sha256 != hashlib.sha256(raw_manifest).hexdigest():
            raise SourceIntegrityError(manifest_path, "canonical manifest changed during export")
        current = LegacyAudit.model_validate_json((work / "selection/audit.json").read_bytes())
        sources, origins = reconcile_splits(legacy, current, seed)
        images: list[CatalogImage] = []
        invalid: list[InvalidGeometry] = []
        for image in selection.images:
            split = sources[image.source_index].split
            boxes, skipped = catalog_boxes(root, canonical.images[image.source_index], image)
            invalid.extend(skipped)
            if split is not None:
                images.append(CatalogImage.model_validate({
                    **image.model_dump(exclude={"boxes", "split", "training_allowed"}),
                    "boxes": boxes, "split": split, "training_allowed": split == "train",
                }))
        result = CatalogManifest(
            manifest_sha256=selection.manifest_sha256,
            legacy_audit_sha256=hashlib.sha256(raw_legacy).hexdigest(),
            seed=seed, images=tuple(images),
        )
        splits, groups = audit_support(sources, images, origins)
        audit = CatalogAudit(
            manifest_sha256=result.manifest_sha256, legacy_audit_sha256=result.legacy_audit_sha256,
            seed=seed, source_count=current.source_count, listed_pairs=current.listed_pairs,
            legacy_pixel_count=len(legacy_pixels), source_status_counts=dict(sorted(Counter(
                row.status for row in sources
            ).items())), sources=sources, invalid_geometry=tuple(invalid),
            split_support=splits, components=groups,
        )
        staged = work / "export"
        staged.mkdir()
        (staged / "manifest.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (staged / "audit.json").write_text(audit.model_dump_json(indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-audit", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = export_catalog_six(args.root, args.output, args.legacy_audit, seed=args.seed)
    print(f"Exported {len(result.images)} images, {sum(len(image.boxes) for image in result.images)} boxes")


if __name__ == "__main__":
    main()
