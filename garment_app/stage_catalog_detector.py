"""Preflight and stage the canonical six-label export for local item detection."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import disk_usage
from typing import Final

from camou_pipeline.data import SourceIntegrityError
from camou_pipeline.schema import Manifest, Split
from camou_pipeline.splitting import components
from garment_app.catalog_export_contract import (
    CATALOG_CLASSES, SPLITS, CatalogAudit, CatalogManifest, LegacyAudit, LegacySource,
)
from garment_app.export_catalog_six import audit_support, reconcile_splits, validate_audit
from garment_app.fit_detector import DatasetConfig, artifact_path, prepare_dataset, validate_detector_rows

GIB: Final = 1024**3


@dataclass(frozen=True, slots=True)
class Preflight:
    export_sha256: str
    canonical_manifest_sha256: str
    legacy_audit_sha256: str
    audit_sha256: str
    images: dict[Split, int]
    boxes: dict[Split, int]
    raw_rgb_bytes: int
    required_free_bytes: int


def preflight(root: Path, manifest: Path, legacy_audit: Path) -> Preflight:
    """Verify live provenance and recompute inherited splits from all canonical sources."""
    raw = manifest.read_bytes()
    audited = manifest.with_name("audit.json")
    raw_audit = audited.read_bytes()
    raw_legacy = legacy_audit.read_bytes()
    raw_canonical = (root / "final_data/manifest.json").read_bytes()
    exported = CatalogManifest.model_validate_json(raw)
    audit = CatalogAudit.model_validate_json(raw_audit)
    legacy = LegacyAudit.model_validate_json(raw_legacy)
    canonical = Manifest.model_validate_json(raw_canonical)
    canonical_sha = hashlib.sha256(raw_canonical).hexdigest()
    legacy_sha = hashlib.sha256(raw_legacy).hexdigest()
    if (exported.classes != CATALOG_CLASSES or exported.manifest_sha256 != canonical_sha
            or exported.legacy_audit_sha256 != legacy_sha
            or (audit.manifest_sha256, audit.legacy_audit_sha256, audit.seed)
            != (canonical_sha, legacy_sha, exported.seed)):
        raise SourceIntegrityError(manifest, "stale export, wrong class order, or mismatched audit inputs")
    validate_audit(legacy, legacy_audit)
    validate_source_splits(canonical, audit, legacy)
    validate_detector_rows(exported, manifest)
    retained = {row.source_index: row for row in audit.sources if row.status == "retained"}
    if len(exported.images) != len(retained) or {i.source_index for i in exported.images} != retained.keys():
        raise SourceIntegrityError(manifest, "export rows do not match retained audit identities")
    for image in exported.images:
        row = retained[image.source_index]
        if (image.id != min(row.sha256, row.pixel_sha256)
                or (image.image, image.sha256, image.pixel_sha256, image.component, image.split)
                != (row.images[0], row.sha256, row.pixel_sha256, row.component, row.split)):
            raise SourceIntegrityError(manifest, f"retained source mismatch: {image.id}")
    split_support, component_support = audit_support(
        audit.sources, list(exported.images), {k: v.origin for k, v in audit.components.items()},
    )
    if (split_support, component_support) != (audit.split_support, audit.components):
        raise SourceIntegrityError(audited, "export and audit support differ")
    counts: dict[Split, int] = {split: split_support[split].images for split in SPLITS}
    if not counts["train"] or not counts["validation"]:
        raise SourceIntegrityError(manifest, "explicit nonempty train and validation required")
    raw_bytes = sum(3 * i.width * i.height for i in exported.images if i.split != "test")
    return Preflight(
        hashlib.sha256(raw).hexdigest(), canonical_sha, legacy_sha,
        hashlib.sha256(raw_audit).hexdigest(), counts,
        {split: sum(len(i.boxes) for i in exported.images if i.split == split) for split in SPLITS},
        raw_bytes, (raw_bytes * 105 + 99) // 100 + GIB,
    )


def validate_source_splits(canonical: Manifest, audit: CatalogAudit, legacy: LegacyAudit) -> None:
    """Use the exporter’s split rules, with canonical grouping rather than audited groups as input."""
    path = Path("audit.json")
    if audit.source_count != len(canonical.images) or len(audit.sources) != len(canonical.images):
        raise SourceIntegrityError(path, "source inventory does not reconcile")
    if audit.listed_pairs != sum(len(row.images) for row in canonical.images):
        raise SourceIntegrityError(path, "listed pair count does not reconcile")
    legacy_pixels = {row.pixel_sha256 for row in legacy.sources}
    if audit.legacy_pixel_count != len(legacy_pixels) or not legacy_pixels <= {
        row.pixel_sha256 for row in canonical.images
    }:
        raise SourceIntegrityError(path, "legacy pixel inventory does not reconcile")
    current: list[LegacySource] = []
    for index, (source, group, row) in enumerate(zip(
        canonical.images, components(canonical.images), audit.sources, strict=True,
    )):
        if (row.source_index, row.sha256, row.pixel_sha256, row.component,
                row.images, row.annotations, row.source_groups, row.split_group) != (
                index, source.sha256, source.pixel_sha256, group,
                tuple(p.replace("\\", "/") for p in source.images),
                tuple(p.replace("\\", "/") for p in source.annotations),
                source.source_groups, source.split_group):
            raise SourceIntegrityError(path, f"canonical source mismatch: {index}")
        current.append(LegacySource(
            source_index=index, sha256=source.sha256, pixel_sha256=source.pixel_sha256,
            component=group, split="train", status=row.canonical_status, images=row.images,
            annotations=row.annotations, source_groups=source.source_groups, split_group=source.split_group,
        ))
    expected, origins = reconcile_splits(legacy, LegacyAudit(
        source_count=audit.source_count, listed_pairs=audit.listed_pairs, sources=tuple(current),
    ), audit.seed)
    if (expected != audit.sources or origins != {k: v.origin for k, v in audit.components.items()}
            or Counter(row.status for row in expected) != audit.source_status_counts):
        raise SourceIntegrityError(path, "split provenance mismatch, including legacy holdout quarantine")


def stage(config: DatasetConfig, legacy_audit: Path) -> Path:
    report = preflight(config.root, config.manifest, legacy_audit)
    output = artifact_path(config.root, config.output)
    existing = next(p for p in (output, *output.parents) if p.is_dir())
    if disk_usage(existing).free < report.required_free_bytes:
        raise SourceIntegrityError(output, f"need {report.required_free_bytes} free bytes for staging")
    data = prepare_dataset(DatasetConfig(
        config.root, config.manifest, output, verified_export_sha256=report.export_sha256,
    ))
    (output / "preflight.json").write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--legacy-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Omit to verify metadata and estimate disk without staging")
    args = parser.parse_args()
    if args.output is None:
        print(json.dumps(asdict(preflight(args.root, args.manifest, args.legacy_audit)), indent=2))
    else:
        print(stage(DatasetConfig(args.root, args.manifest, args.output), args.legacy_audit))


if __name__ == "__main__":
    main()
