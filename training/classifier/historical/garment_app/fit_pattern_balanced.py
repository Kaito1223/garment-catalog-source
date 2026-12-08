"""Bounded CPU catalog experiment; explicit artifacts only, no live model selection.

Run with package venv from root: python -m garment_app.fit_pattern_balanced --help.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor, nn

from camou_pipeline.schema import CLASSES
from garment_app.export_dataset import ExportManifest
from garment_app.fit_pattern import (
    JSON, STATUS, Metadata, PatternError, Settings, load_classifier, native_crop,
    preprocess, select_crops, tune_threshold, validation_metrics,
)


def class_report(confusion: list[list[int]]) -> dict[str, JSON]:
    """Precision, recall, F1: named validation only; zero prediction gives zero precision."""
    rows = []
    for index, name in enumerate(CLASSES):
        support = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        correct = confusion[index][index]
        precision = correct / predicted if predicted else 0.0
        recall = correct / support if support else 0.0
        rows.append({"label": name, "support": support, "correct": correct,
                     "precision": precision, "recall": recall,
                     "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0})
    return {"per_class": rows,
            "macro_recall": sum(row["recall"] for row in rows) / len(rows),
            "macro_f1": sum(row["f1"] for row in rows) / len(rows)}


def score(probabilities: Tensor, labels: Tensor, threshold: float) -> dict[str, JSON]:
    """Report same named and ambiguous populations using existing threshold semantics."""
    predicted = probabilities.argmax(1)
    confusion = [[int(((labels == i) & (predicted == j)).sum())
                  for j in range(len(CLASSES))] for i in range(len(CLASSES))]
    return {**validation_metrics(probabilities, labels, threshold), **class_report(confusion),
            "named_correct": int(((predicted == labels) & (labels >= 0)).sum()),
            "named_accepted_correct": int(((predicted == labels) & (labels >= 0)
                                           & (probabilities.max(1).values >= threshold)).sum())}


def run(output: Path, smoke: bool) -> None:
    """Extract once, fit train-only weighted head, compare fixed baseline on identical crops."""
    started = perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    root = Path.cwd()
    artifacts = root / "camou_pipeline/artifacts"
    if not output.resolve().is_relative_to(artifacts.resolve()) or output.exists():
        raise PatternError("Use fresh directory under camou_pipeline/artifacts")
    manifest_path = artifacts / "garment_export/manifest.json"
    baseline_path = artifacts / "garment_pattern_full_candidate_20261207"
    manifest = ExportManifest.model_validate_json(manifest_path.read_bytes())
    baseline = load_classifier(baseline_path)
    export_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if export_hash != baseline.metadata.export_sha256:
        raise PatternError("Baseline export differs; same-validation comparison invalid")
    owners: dict[str, str] = {}
    for row in manifest.images:
        for identity in (row.id, row.pixel_sha256, row.component):
            if identity in owners and owners[identity] != row.split:
                raise PatternError(f"Cross-split identity: {identity}")
            owners[identity] = row.split
    train = select_crops(root, manifest, "train")
    validation = select_crops(root, manifest, "validation")
    if len(train) != 1611 or len(validation) != 266:
        raise PatternError("Expected frozen export: 1611 train and 266 validation crops")
    if smoke:
        train = [next(crop for crop in train if crop.label == i) for i in range(len(CLASSES))]
        validation = validation[:16]
    encoder = nn.Sequential(*list(baseline.model.children())[:-1], nn.Flatten(1)).eval()
    features, targets = [], []
    identities = []
    for crops in (train, validation):
        batches = []
        for start in range(0, len(crops), 16):
            if perf_counter() - started > 1100:
                raise PatternError("1100 second CPU experiment budget exceeded")
            batch = crops[start:start + 16]
            for crop in batch:
                row = next(row for row in manifest.images if root / row.image == crop.image)
                if hashlib.sha256(crop.image.read_bytes()).hexdigest() != row.sha256:
                    raise PatternError(f"Image bytes differ from export: {crop.image}")
            with torch.no_grad():
                batches.append(encoder(torch.stack([preprocess(native_crop(crop)) for crop in batch])))
        features.append(torch.cat(batches))
        targets.append(torch.tensor([crop.label for crop in crops], dtype=torch.long))
        identities.append([{"image": str(crop.image.relative_to(root)), "bbox": crop.bbox,
                            "label": crop.label} for crop in crops])
        print(f"Extracted {len(crops)} crops; elapsed={perf_counter() - started:.1f}s", flush=True)
    extraction_seconds = perf_counter() - started
    support = torch.tensor([int((targets[0] == i).sum()) for i in range(len(CLASSES))])
    weights = len(train) / (len(CLASSES) * support.float())
    head = nn.Linear(512, len(CLASSES))
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001, weight_decay=0.01)
    losses = []
    epochs = 3 if smoke else 300
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(head(features[0]), targets[0], weight=weights)
        if not bool(torch.isfinite(loss)):
            raise PatternError("Nonfinite weighted cross entropy")
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        original = baseline.model.fc(features[1]).softmax(1)
        candidate = head(features[1]).softmax(1)
    if not bool(torch.isfinite(candidate).all()):
        raise PatternError("Nonfinite candidate scores")
    threshold = tune_threshold(candidate, targets[1], 0.8)
    baseline_report = score(original, targets[1], baseline.metadata.threshold)
    if not smoke and (baseline_report["named_correct"] != 99
                      or baseline_report["named_accepted_correct"] != 98
                      or baseline_report["ambiguous_accepted"] != 126):
        raise PatternError("Frozen baseline reproduction differs from expected counts")
    output.mkdir(parents=True)
    baseline.model.fc = head
    baseline.model.eval()
    torch.save(baseline.model.state_dict(), output / "model.pt")
    metadata = Metadata(threshold=threshold,
        settings=Settings(epochs=epochs, learning_rate=0.001, device="cpu",
                          limit_per_split=16 if smoke else None),
        export_sha256=export_hash, pretrained_sha256=baseline.metadata.pretrained_sha256,
        model_sha256=hashlib.sha256((output / "model.pt").read_bytes()).hexdigest(),
        torch_version=baseline.metadata.torch_version, torchvision_version=baseline.metadata.torchvision_version)
    (output / "metadata.json").write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    loaded = load_classifier(output)
    with torch.no_grad():
        probe = loaded.model(preprocess(native_crop(validation[0])).unsqueeze(0)).softmax(1)[0]
    torch.testing.assert_close(probe, candidate[0], atol=2e-6, rtol=2e-5)
    loaded.predict(native_crop(validation[0]))
    report = {"status": STATUS, "smoke": smoke, "device": "cpu", "threads": 2,
        "interop_threads": 1, "seed": 42, "train_count": len(train),
        "train_per_class_support": support.tolist(), "class_weights": weights.tolist(),
        "epochs": epochs, "learning_rate": 0.001, "weight_decay": 0.01,
        "optimizer": "full-batch Adam; frozen eval ResNet18; inverse train-frequency weighted cross entropy",
        "selection": "one fixed candidate; no validation hyperparameter search; final step retained",
        "threshold": threshold, "train_loss": losses,
        "baseline": baseline_report, "candidate": score(candidate, targets[1], threshold),
        "candidate_at_baseline_threshold": score(candidate, targets[1], baseline.metadata.threshold),
        "test_evaluated": False, "feedback_used": False,
        "tuning": "max named validation coverage at empirical precision >=0.8; same validation optimistic",
        "ambiguity": "acceptance descriptive only; ambiguous labels are not unknown ground truth",
        "loader_prediction_parity": True, "source_byte_hashes_verified": True,
        "cross_split_id_pixel_component_check": "passed; held-out metadata only, no test pixels loaded",
        "baseline_model_sha256": baseline.metadata.model_sha256,
        "export_sha256": export_hash, "pretrained_sha256": metadata.pretrained_sha256,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_hashes": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                          for name in ("garment_app/fit_pattern.py", "garment_app/export_dataset.py")},
        "feature_seconds": extraction_seconds, "total_seconds": perf_counter() - started}
    (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save({"train_features": features[0], "validation_features": features[1],
                "train_labels": targets[0], "validation_labels": targets[1],
                "baseline_probabilities": original, "candidate_probabilities": candidate}, output / "features.pt")
    (output / "crop_order.json").write_text(json.dumps(identities, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("train_count", "total_seconds", "baseline", "candidate")}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.output, args.smoke)


if __name__ == "__main__":
    main()
