import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Final

from camou_pipeline.schema import Manifest
from garment_app.catalog_export_contract import CATALOG_CLASSES, CatalogAudit, CatalogManifest, LegacyAudit
from garment_app.export_catalog_six import validate_audit
from garment_app.stage_catalog_detector import validate_source_splits

from catalog_export import SCOPE, ContractError, Crop, Export

COUNTS: Final = {"train": (606, 316, 271, 191, 292, 1241), "val": (74, 12, 15, 14, 21, 165)}


def canonical_input(path: Path, expected: str) -> tuple[Path, Export]:
    root = Path(__file__).resolve().parents[3]
    legacy_path = root / "camou_pipeline/artifacts/garment_export/audit.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ContractError("Unexpected catalog manifest hash")
    canonical_raw = (root / "final_data/manifest.json").read_bytes()
    legacy_raw = legacy_path.read_bytes()
    canonical = Manifest.model_validate_json(canonical_raw)
    legacy = LegacyAudit.model_validate_json(legacy_raw)
    audit = CatalogAudit.model_validate_json(path.with_name("audit.json").read_bytes())
    inputs = (hashlib.sha256(canonical_raw).hexdigest(), hashlib.sha256(legacy_raw).hexdigest(), 42)
    raw_export = json.loads(raw)
    headers = (raw_export["manifest_sha256"], raw_export["legacy_audit_sha256"], raw_export["seed"])
    if inputs != headers or inputs != (audit.manifest_sha256, audit.legacy_audit_sha256, audit.seed):
        raise ContractError("Canonical or legacy audit inputs do not match the catalog export")
    validate_audit(legacy, legacy_path)
    validate_source_splits(canonical, audit, legacy)
    retained = {r.source_index: r for r in audit.sources if r.status == "retained"}
    metadata = raw_export["images"]
    if len(metadata) != len(retained) or {i["source_index"] for i in metadata} != retained.keys():
        raise ContractError("Export and audit retained inventory differ")
    owners: dict[tuple[str, str], str] = {}
    for i in metadata:
        r = retained[i["source_index"]]
        if (i["id"], i["image"], i["sha256"], i["pixel_sha256"], i["component"], i["split"], i["training_allowed"]) != (
            min(r.sha256, r.pixel_sha256), r.images[0], r.sha256, r.pixel_sha256, r.component, r.split, r.split == "train"
        ):
            raise ContractError(f"Retained source identity differs: {r.source_index}")
        for field in ("id", "image", "sha256", "pixel_sha256", "component"):
            if owners.setdefault((field, i[field]), i["split"]) != i["split"]:
                raise ContractError(f"Cross-split catalog source {field}")
    raw_export["images"] = [i for i in metadata if i["split"] in ("train", "validation")]
    catalog = CatalogManifest.model_validate_json(json.dumps(raw_export))
    if catalog.classes != CATALOG_CLASSES:
        raise ContractError("Unexpected six-label ordering")
    rows: list[Crop] = []
    for image in catalog.images:
        split = "train" if image.split == "train" else "val"
        for box in image.boxes:
            if box.camouflage_label is None:
                continue
            x1, y1, x2, y2 = box.bbox
            if not all(map(math.isfinite, box.bbox)) or not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                raise ContractError(f"Invalid native box: {image.id}/{box.annotation_index}")
            rows.append(Crop(id=f"{image.id}/{box.record_index}/{box.annotation_index}/{box.object_id}",
                             split=split, label=box.camouflage_label, path=image.image, sha256=image.sha256,
                             source_id=image.id, source_pixel_sha256=image.pixel_sha256, component=image.component,
                             bbox=box.bbox, size=(image.width, image.height)))
    if len({r.id for r in rows}) != len(rows):
        raise ContractError("Duplicate crop identity")
    counts = Counter((r.split, r.label) for r in rows)
    for split, expected_counts in COUNTS.items():
        audited = audit.split_support["train" if split == "train" else "validation"].class_boxes
        if tuple(counts[split, label] for label in catalog.classes) != expected_counts or tuple(
            audited[label] for label in catalog.classes
        ) != expected_counts:
            raise ContractError(f"Unexpected eligible crop support for {split}")
    return root / "final_data", Export(schema_version=1, scope=SCOPE, labels=CATALOG_CLASSES, rows=tuple(rows))
