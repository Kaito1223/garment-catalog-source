import importlib
import sys
from collections.abc import Callable, Sequence
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import Final

import torch
from torch import Tensor

from candidate_model import load_model
from catalog_export import LEGACY, ContractError, Label, sha
from run_files import HERE, JSON, Run, iter_views, write_json

BASELINE: Final = HERE.parent / "garment_pattern_dinov2_web_20261208"
BASELINE_HASHES: Final = {
    "inference.py": "35ed68e60937a310339f27e637a20b3555d5d6b1980e540ea5cc6e65a1ebe772",
    "metadata.json": "d60fe637a17e97830e3cf7bec28c6d065798ba65723f132994dad27c8ce47c0a",
    "model.pt": "a54f4efa1909c7bc6cf06dd62d6729402aa293f05f61bb68474e4091192951df",
}
type Pair = tuple[Label, Label]
type Scorer = Callable[[Tensor], Tensor]


def metrics(pairs: Sequence[Pair], labels: Sequence[Label], *, shared: bool = False) -> JSON:
    names = tuple(labels)
    matrix = [[0 for _ in names] for _ in names]
    for truth, prediction in pairs:
        matrix[names.index(truth)][names.index(prediction)] += 1
    classes: dict[str, JSON] = {}
    f1s: list[float] = []
    for i, label in enumerate(names):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        f1 = 2 * tp / (support + predicted) if support + predicted else 0.
        if not shared or label in LEGACY:
            f1s.append(f1)
        classes[label] = {"support": support, "tp": tp, "fp": predicted - tp, "fn": support - tp,
                          "precision": tp / predicted if predicted else 0.,
                          "recall": tp / support if support else 0., "f1": f1}
    return {"labels": list(names), "averaged_labels": list(LEGACY if shared else names),
            "rows": len(pairs), "per_class": classes,
            "macro_f1": sum(f1s) / len(f1s), "min_f1": min(f1s),
            "accuracy": sum(matrix[i][i] for i in range(len(names))) / len(pairs), "confusion": matrix}


def score(run: Run, candidate: Scorer, legacy: Scorer) -> JSON:
    rows = run.export.split("val")
    candidate_pairs: list[Pair] = []
    legacy_pairs: list[Pair] = []
    predictions: list[JSON] = []
    with torch.inference_mode():
        for subset, batch in zip(batched(rows, 8), batched(iter_views(run.root, rows), 8), strict=True):
            views = torch.stack(batch)
            new, old = candidate(views), legacy(views)
            if new.shape != (len(subset), 6) or old.shape != (len(subset), 5) or not (
                bool(torch.isfinite(new).all()) and bool(torch.isfinite(old).all())
            ):
                raise ContractError("Invalid validation logits")
            for row, new_idx, old_idx in zip(subset, new.argmax(1).tolist(), old.argmax(1).tolist(), strict=True):
                new_label, old_label = run.export.labels[new_idx], LEGACY[old_idx]
                candidate_pairs.append((row.label, new_label))
                legacy_pairs.append((row.label, old_label))
                predictions.append({"crop_id": row.id, "component": row.component, "truth": row.label,
                                    "candidate": new_label, "legacy": old_label})
    candidate_shared = [pair for pair in candidate_pairs if pair[0] in LEGACY]
    legacy_shared = [pair for pair in legacy_pairs if pair[0] in LEGACY]
    paired = {"both_correct": 0, "candidate_only_correct": 0, "legacy_only_correct": 0, "neither_correct": 0}
    for (truth, new), (_, old) in zip(candidate_shared, legacy_shared, strict=True):
        key = ("both_correct" if old == truth else "candidate_only_correct") if new == truth else (
            "legacy_only_correct" if old == truth else "neither_correct")
        paired[key] += 1
    return {"candidate_all_val": metrics(candidate_pairs, run.export.labels),
            "legacy_all_val_for_context": metrics(legacy_pairs, run.export.labels),
            "candidate_shared_truth": metrics(candidate_shared, run.export.labels, shared=True),
            "legacy_shared_truth": metrics(legacy_shared, run.export.labels, shared=True),
            "shared_truth_paired_correctness": paired, "predictions": predictions}


def evaluate(run: Run, model_dir: Path) -> None:
    start = perf_counter()
    candidate, metadata = load_model(model_dir)
    if (metadata.export_sha256, metadata.labels, metadata.rows_per_epoch) != (
        run.digest, run.export.labels, len(run.export.split("train"))
    ):
        raise ContractError("Candidate and validation export do not match")
    for name, digest in BASELINE_HASHES.items():
        if sha(BASELINE / name) != digest:
            raise ContractError(f"Pinned legacy artifact mismatch: {name}")
    sys.path.insert(0, str(BASELINE))
    baseline = importlib.import_module("inference").load_model(BASELINE)
    run.output.mkdir()
    report = score(run, candidate.forward, baseline.forward)
    write_json(run.output / "paired_val.json", {"scope": run.export.scope, "split": "val", "seconds": perf_counter() - start,
               "export_sha256": run.digest, "candidate_metadata_sha256": sha(model_dir / "metadata.json"),
               "legacy_hashes": BASELINE_HASHES, "report": report})
