"""Offline local catalog crop review. No inference or taxonomy changes.

Run with package environment: python -m garment_app.review_feedback --help.
Only explicit consent permits review/export. Export contains crop references for
classification, never full-image detection labels. Canonical native crop equality
proves train membership; unknown provenance stays pending. Name/version proposals
remain pending: independent-source support and separate class approval are outside
this tool. Existing exports must be regenerated after withdrawal; external copies
must be removed by their owner. Withdrawal removes managed claims/crops and rows.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import Field

from camou_pipeline.data import listed_path
from camou_pipeline.schema import Camo, Category, Frozen, Manifest
from camou_pipeline.splitting import assign, components


class FeedbackError(ValueError):
    """Feedback violates offline retention or isolation policy."""


class Claim(Frozen):
    # Minimal bridge for current web metadata; unrelated prediction fields survive
    # untouched in metadata.json and are bound by review's metadata hash.
    model_config = {**Frozen.model_config, "extra": "ignore"}
    feedback_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    consent: bool = Field(strict=True)
    status: Literal["pending", "withdrawn"]
    item: Category
    pattern: str | None = Field(default=None, strict=True, min_length=1, max_length=200, pattern=r"\S")
    box: tuple[float, float, float, float]
    crop: Literal["crop.png"]


class Decision(Frozen):
    reviewer: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    status: Literal["accepted", "rejected", "pending", "withdrawn"]
    item: Category = "unknown"
    pattern: Camo | None = None
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    proposal: str | None = Field(default=None, min_length=1, max_length=200)


class Review(Frozen):
    schema_version: Literal["crop_review_v1"] = "crop_review_v1"
    metadata_sha256: str
    crop_sha256: str
    decision: Decision


class Row(Frozen):
    feedback_id: str
    crop: str
    crop_sha256: str
    pixel_sha256: str
    original_claim: Claim
    review: Review
    source_sha256: str
    source_group: str
    split: Literal["train"] = "train"
    training_allowed: Literal[True] = True


class Dataset(Frozen):
    schema_version: Literal["consented_crop_train_v1"] = "consented_crop_train_v1"
    version: str
    canonical_manifest_sha256: str
    seed: int
    scope: Literal["local catalog crop classification only"] = "local catalog crop classification only"
    rows: tuple[Row, ...]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels(image: Image.Image) -> str:
    with image.convert("RGB") as rgb:
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def safe(path: Path) -> Path:
    resolved = path.resolve()
    if "final_data" in (part.lower() for part in resolved.parts) or path.is_symlink():
        raise FeedbackError("Protected or symbolic storage path")
    return resolved


def entry(store: Path, feedback_id: str) -> Path:
    if len(feedback_id) != 32 or any(c not in "0123456789abcdef" for c in feedback_id):
        raise FeedbackError("Invalid feedback ID")
    directory = store / feedback_id
    if directory.is_symlink() or directory.resolve().parent != safe(store):
        raise FeedbackError("Feedback must stay inside storage")
    return directory


def claim_at(directory: Path) -> Claim:
    claim = Claim.model_validate_json(safe(directory / "metadata.json").read_bytes())
    if claim.feedback_id != directory.name or claim.consent is not True or claim.status != "pending":
        raise FeedbackError("Explicit current consent required")
    safe(directory / claim.crop)
    return claim


def withdraw(directory: Path) -> None:
    """Explicit deletion of managed feedback; retain only anonymous tombstone."""
    store = directory.parent
    for path in (store / "exports").glob("*.json"):
        dataset = Dataset.model_validate_json(safe(path).read_bytes())
        rows = tuple(row for row in dataset.rows if row.feedback_id != directory.name)
        safe(path).write_text(dataset.model_copy(update={"rows": rows}).model_dump_json(indent=2), encoding="utf-8")
    for path in [directory / "metadata.json", directory / "crop.png", *directory.glob("review-*.json")]:
        safe(path).unlink(missing_ok=True)
    (directory / "withdrawn.json").open("x", encoding="utf-8").close()


def review(store: Path, feedback_id: str, decision: Decision) -> Path:
    directory = entry(safe(store), feedback_id)
    if (directory / "withdrawn.json").exists():
        raise FeedbackError("Feedback was withdrawn")
    if decision.status == "withdrawn":
        withdraw(directory)
        return directory / "withdrawn.json"
    claim_at(directory)
    result = Review(metadata_sha256=digest(directory / "metadata.json"),
                    crop_sha256=digest(directory / "crop.png"), decision=decision)
    revisions = sorted(directory.glob("review-*.json"))
    path = directory / f"review-{len(revisions) + 1:08d}.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(result.model_dump_json(indent=2))
    return path


def eligible(directory: Path) -> tuple[Claim, Review] | None:
    if (directory / "withdrawn.json").exists():
        return None
    claim = claim_at(directory)
    revisions = sorted(directory.glob("review-*.json"))
    if not revisions:
        return None
    reviewed = Review.model_validate_json(safe(revisions[-1]).read_bytes())
    if (reviewed.metadata_sha256 != digest(directory / "metadata.json")
            or reviewed.crop_sha256 != digest(directory / "crop.png")):
        raise FeedbackError("Feedback changed since review")
    decision = reviewed.decision
    if decision.status != "accepted" or decision.proposal or not decision.source_sha256:
        return None
    return claim, reviewed


def export(store: Path, root: Path, version: str) -> Dataset:
    """Export only exact canonical training crops, seed fixed to canonical default."""
    store = safe(store)
    if not version or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in version):
        raise FeedbackError("Version must use letters, digits, underscore or hyphen")
    manifest_path = root / "final_data/manifest.json"
    manifest = Manifest.model_validate_json(manifest_path.read_bytes())
    groups = components(manifest.images)
    heldout = [s for s, g in zip(manifest.images, groups, strict=True) if assign(g, 42) != "train"]
    held_hashes = {h for s in heldout for h in (s.sha256, s.pixel_sha256)}
    held_groups = {g for s in heldout for g in (*s.source_groups, s.split_group)}
    rows = []
    seen = set()
    for directory in sorted(store.iterdir()):
        if not directory.is_dir() or directory.name == "exports":
            continue
        directory = entry(store, directory.name)
        pair = eligible(directory)
        if pair is None:
            continue
        claim, reviewed = pair
        matches = [(s, g) for s, g in zip(manifest.images, groups, strict=True)
                   if s.sha256 == reviewed.decision.source_sha256]
        if not matches:
            raise FeedbackError("Canonical source identity unproved")
        source, group = matches[0]
        if (any(assign(g, 42) != "train" for _, g in matches)
                or source.sha256 in held_hashes or source.pixel_sha256 in held_hashes
                or held_groups.intersection((*source.source_groups, source.split_group))):
            raise FeedbackError("Held-out source or pixels rejected")
        with Image.open(directory / "crop.png") as crop:
            crop_hash = pixels(crop)
        with Image.open(listed_path(root.resolve(), source.images[0])) as image:
            if digest(listed_path(root.resolve(), source.images[0])) != source.sha256 or pixels(image) != source.pixel_sha256:
                raise FeedbackError("Canonical source hash mismatch")
            x1, y1, x2, y2 = claim.box
            if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                raise FeedbackError("Invalid native crop box")
            with image.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))) as expected:
                if pixels(expected) != crop_hash:
                    raise FeedbackError("Crop cannot prove canonical identity")
        if crop_hash in held_hashes:
            raise FeedbackError("Held-out crop pixels rejected")
        if crop_hash in seen:
            continue
        seen.add(crop_hash)
        rows.append(Row(feedback_id=claim.feedback_id, crop=f"../{directory.name}/crop.png",
                        crop_sha256=reviewed.crop_sha256, pixel_sha256=crop_hash,
                        original_claim=claim, review=reviewed, source_sha256=source.sha256, source_group=group))
    result = Dataset(version=version, canonical_manifest_sha256=digest(manifest_path), seed=42, rows=tuple(rows))
    output = safe(store / "exports")
    output.mkdir(exist_ok=True)
    with (output / f"{version}.json").open("x", encoding="utf-8") as file:
        file.write(result.model_dump_json(indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    moderate = commands.add_parser("review", help="Decision JSON; status=withdrawn removes managed data")
    moderate.add_argument("feedback_id")
    moderate.add_argument("--decision", type=Path, required=True)
    emit = commands.add_parser("export", help="Train-only crop references; proposals never become classes")
    emit.add_argument("--root", type=Path, required=True)
    emit.add_argument("--version", required=True)
    args = parser.parse_args()
    match args.command:
        case "list":
            for path in sorted(safe(args.store).glob("*/metadata.json")):
                print(claim_at(entry(args.store, path.parent.name)).model_dump_json())
        case "review":
            print(review(args.store, args.feedback_id, Decision.model_validate_json(args.decision.read_bytes())))
        case "export":
            print(export(args.store, args.root, args.version).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
