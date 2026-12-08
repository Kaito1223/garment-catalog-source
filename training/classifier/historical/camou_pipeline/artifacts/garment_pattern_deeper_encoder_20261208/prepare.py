# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers==4.44.2", "Pillow", "pydantic"]
# ///
# Run from repository root with package Python; PYTHONPATH=camou_pipeline/src;.
"""Audit unchanged training rows and extract official block-nine input tokens."""
import json
import sys
from pathlib import Path
from typing import Final

import torch
from torch import Tensor
from transformers import Dinov2Model

OUT: Final = Path(__file__).resolve().parent
OLD: Final = OUT.parent / "garment_pattern_dinov2_grouped_cv_20261208"
BASE: Final = OUT.parent / "garment_pattern_group_balanced_head_20261208"
ROOT: Final = Path.cwd()
sys.path.insert(0, str(OLD))
from runner import pixels, sha
from garment_app.export_dataset import ExportManifest
from garment_app.fit_pattern import Crop, JSON, native_crop, select_crops


def save(name: str, value: JSON) -> None:
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def audit() -> tuple[list[Crop], Tensor, Tensor]:
    """Check every crop against audited identities and original split ownership."""
    manifest_path = OUT.parent / "garment_export/manifest.json"
    manifest = ExportManifest.model_validate_json(manifest_path.read_bytes())
    assert sha(ROOT / "final_data/manifest.json") == manifest.manifest_sha256
    assert sha(OLD / "model.safetensors") == "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
    receipt = json.loads((BASE / "verification.json").read_text())
    for name in ("folds.json", "oof.pt"):
        assert sha(BASE / name) == receipt["hashes"][name]
    fold_bytes = (BASE / "folds.json").read_bytes()
    assert fold_bytes == (OLD / "folds.json").read_bytes()
    rows = json.loads(fold_bytes)["rows"]
    crops = select_crops(ROOT, manifest, "train")
    sources = {ROOT / r.image: r for r in manifest.images if r.split == "train"}
    assert len(crops) == len(rows) == 1611
    for crop, row in zip(crops, rows, strict=True):
        assert (str(crop.image.relative_to(ROOT)), list(crop.bbox), crop.label, sources[crop.image].component) == (row["image"], row["bbox"], row["label"], row["component"])
    for path in {c.image for c in crops}:
        assert sha(path) == sources[path].sha256
    for field in ("component", "id", "pixel_sha256"):
        owners = {}
        for source in manifest.images:
            value = getattr(source, field)
            assert value not in owners or owners[value] == source.split
            owners[value] = source.split
        for fold in range(3):
            fitting = {getattr(sources[c.image], field) for c, r in zip(crops, rows, strict=True) if r["fold"] != fold}
            held = {getattr(sources[c.image], field) for c, r in zip(crops, rows, strict=True) if r["fold"] == fold}
            assert fitting.isdisjoint(held)
    (OUT / "folds.json").write_bytes(fold_bytes)
    save("provenance.json", {"canonical": manifest.manifest_sha256, "export": sha(manifest_path),
        "official_weights": sha(OLD / "model.safetensors"), "official_revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
        "folds": sha(BASE / "folds.json"), "baseline": sha(BASE / "oof.pt"),
        "train_source_hashes": {str(p): sha(p) for p in {c.image for c in crops}},
        "component_id_pixel_disjoint": True, "validation_test_pixels_used": False})
    return crops, torch.tensor([r["label"] for r in rows]), torch.tensor([r["fold"] for r in rows])


def extract(encoder: Dinov2Model, crops: list[Crop]) -> Tensor:
    """Cache only before the earliest trainable block, never fitted activations."""
    batches = []
    with torch.no_grad():
        for start in range(0, len(crops), 8):
            images = [native_crop(c) for c in crops[start:start + 8]]
            views = [v for im in images for v in (im, im.crop((int(im.width * .2), int(im.height * .2), int(im.width * .8), int(im.height * .8))))]
            output = encoder(torch.stack([pixels(im) for im in views]).cuda(), output_hidden_states=True)
            tokens = output.hidden_states[-4]
            # Verify the exact cache boundary through all three official tail blocks.
            check = tokens
            for block in encoder.encoder.layer[-3:]:
                check = block(check)[0]
            torch.testing.assert_close(encoder.layernorm(check), output.last_hidden_state)
            batches.append(tokens.half().cpu().reshape(len(images), 2, 257, 384))
    prefix = torch.cat(batches)
    assert bool(torch.isfinite(prefix).all())
    torch.save(prefix, OUT / "prefix_before_block9.pt")
    return prefix
