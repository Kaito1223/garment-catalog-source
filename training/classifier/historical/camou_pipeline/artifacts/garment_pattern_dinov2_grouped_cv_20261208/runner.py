# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "torchvision", "transformers==4.44.2", "safetensors", "Pillow", "pydantic"]
# ///
# Run from root with package Python; PYTHONPATH=camou_pipeline/src;.
"""Original-training-only paired grouped DINOv2 experiment; no test/val pixels."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Final

import torch
from PIL import Image, ImageOps
from torch import Tensor
from torchvision.transforms.functional import normalize, pil_to_tensor
from transformers import Dinov2Model

from camou_pipeline.schema import CLASSES
from garment_app.export_dataset import ExportManifest
from garment_app.fit_pattern import JSON, PatternError, native_crop, select_crops
from garment_app.fit_pattern_balanced import score
from tail import Tail, adapt, head_fit, pooled

ROOT: Final = Path.cwd()
OUT: Final = Path(__file__).resolve().parent
PRIOR: Final = OUT.parent / "garment_pattern_grouped_cv_20261208"
START: Final = perf_counter()
REVISION: Final = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name: str, value: JSON) -> None:
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def pixels(image: Image.Image) -> Tensor:
    return normalize(pil_to_tensor(ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC, color=0)).float() / 255,
                     [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def main() -> None:
    if (OUT / "results.json").exists():
        raise PatternError("Preserve existing run")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if sha(OUT / "model.safetensors") != "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1":
        raise PatternError("Official weight hash mismatch")
    manifest_path = OUT.parent / "garment_export/manifest.json"
    manifest = ExportManifest.model_validate_json(manifest_path.read_bytes())
    if sha(ROOT / "final_data/manifest.json") != manifest.manifest_sha256:
        raise PatternError("Canonical provenance mismatch")
    crops = select_crops(ROOT, manifest, "train")
    rows = {ROOT / row.image: row for row in manifest.images if row.split == "train"}
    fold_bytes = (PRIOR / "folds.json").read_bytes()
    fold_data = json.loads(fold_bytes)
    fold_rows = fold_data["rows"]
    if len(crops) != 1611 or fold_data["total_groups"] != 230:
        raise PatternError("Population mismatch")
    for crop, row in zip(crops, fold_rows, strict=True):
        if (str(crop.image.relative_to(ROOT)), list(crop.bbox), crop.label, rows[crop.image].component) != (
                row["image"], row["bbox"], row["label"], row["component"]):
            raise PatternError("Prior fold identity mismatch")
    for path in {c.image for c in crops}:
        if sha(path) != rows[path].sha256:
            raise PatternError("Training source hash mismatch")
    for field in ("component", "id", "pixel_sha256"):
        owners = {}
        for row in manifest.images:
            identity = getattr(row, field)
            if identity in owners and owners[identity] != row.split:
                raise PatternError(f"Original split leakage {field}")
            owners[identity] = row.split
        for fold in range(3):
            fitting = {getattr(rows[c.image], field) for c, r in zip(crops, fold_rows, strict=True) if r["fold"] != fold}
            held = {getattr(rows[c.image], field) for c, r in zip(crops, fold_rows, strict=True) if r["fold"] == fold}
            if not fitting.isdisjoint(held):
                raise PatternError(f"Fold leakage {field}")
    (OUT / "folds.json").write_bytes(fold_bytes)
    targets = torch.tensor([c.label for c in crops])
    folds = torch.tensor([r["fold"] for r in fold_rows])
    if tuple(CLASSES) != ("berezka", "ttsko", "vsr93", "vsr98", "emr") or torch.bincount(targets).tolist() != [598, 311, 264, 156, 282]:
        raise PatternError("Fixed label mismatch")
    save("protocol.json", {"question": "Does DINOv2 frozen representation or supervised last-block adaptation reach 0.8 mean grouped macro F1?",
        "labels": list(CLASSES), "seed": 42, "source": f"https://huggingface.co/facebook/dinov2-small/tree/{REVISION}",
        "data": "1611 original training crops; 230 components; exact prior folds and row order",
        "views": "whole crop and central 60% width/height fabric proxy; RGB bicubic aspect-preserving black pad224; ImageNet normalize",
        "frozen": "concat CLS and mean patch tokens; fresh fold head AdamW lr0.01 decay0.01 200 full-batch steps; inverse training class frequency CE",
        "adaptation": "cache first11 blocks FP16 storage; final block+norm FP32 AdamW lr1e-5/head3e-4 decay0.01 batch16 four epochs; initialize fold head from frozen baseline",
        "selection": "max mean of three fold macro F1; common epoch across folds; earliest on tie; report development selection bias",
        "metric": "argmax no abstention; per-class F1=2TP/(2TP+FP+FN), macro mean five fixed labels, then equal mean three folds; higher better",
        "leakage_audit": "component, image ID, pixel SHA disjoint across folds and original splits; train source hashes verified",
        "test_and_validation": "metadata provenance only; no pixels or scoring; no validation used",
        "hashes": {"folds": sha(OUT / "folds.json"), "export": sha(manifest_path), "canonical": manifest.manifest_sha256,
                   **{n: sha(OUT / n) for n in ("model.safetensors", "config.json", "preprocessor_config.json", "runner.py", "tail.py")}}})
    encoder = Dinov2Model.from_pretrained(OUT, local_files_only=True, use_safetensors=True)
    assert isinstance(encoder, Dinov2Model)
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    encoder.eval().cuda()
    torch.cuda.reset_peak_memory_stats()
    prefix_batches, whole_batches, center_batches = [], [], []
    with torch.no_grad():
        for start in range(0, len(crops), 8):
            images = [native_crop(c) for c in crops[start:start + 8]]
            whole_pixels = torch.stack([pixels(im) for im in images]).cuda()
            output = encoder(whole_pixels, output_hidden_states=True)
            prefix_batches.append(output.hidden_states[-2].half().cpu())
            whole_batches.append(pooled(output.last_hidden_state).cpu())
            centers = [im.crop((int(im.width * .2), int(im.height * .2), int(im.width * .8), int(im.height * .8))) for im in images]
            center_batches.append(pooled(encoder(torch.stack([pixels(im) for im in centers]).cuda()).last_hidden_state).cpu())
            if start % 200 == 0:
                print(f"encoded {min(start + 8, len(crops))}/1611", flush=True)
            if perf_counter() - START > 900:
                raise PatternError("Extraction exceeded bounded 900-second allowance")
    prefix = torch.cat(prefix_batches)
    whole, center = torch.cat(whole_batches), torch.cat(center_batches)
    if not bool(torch.isfinite(prefix).all()) or not bool(torch.isfinite(whole).all()) or not bool(torch.isfinite(center).all()):
        raise PatternError("Nonfinite encoder cache")
    torch.save({"prefix": prefix, "whole": whole, "center": center, "targets": targets, "folds": folds}, OUT / "cache.pt")
    save("extraction.json", {"seconds": perf_counter() - START, "prefix_shape": list(prefix.shape), "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()})
    results = {}
    heads = []
    for name, features in {"frozen_whole": whole, "frozen_whole_center": torch.cat((whole, center), dim=1)}.items():
        oof, records = torch.zeros(len(crops), 5), []
        for fold in range(3):
            fitting, held = torch.where(folds != fold)[0], torch.where(folds == fold)[0]
            head = head_fit(features, targets, fitting)
            if name == "frozen_whole":
                heads.append(head)
            with torch.no_grad():
                oof[held] = head(features[held]).softmax(1)
            torch.save(head.state_dict(), OUT / f"{name}_fold{fold}.pt")
            records.append({"fold": fold, "metric": score(oof[held], targets[held], 0.0)})
        torch.save({"probabilities": oof, "targets": targets, "folds": folds}, OUT / f"oof_{name}.pt")
        results[name] = {"folds": records, "mean_fold_macro_f1": sum(r["metric"]["macro_f1"] for r in records) / 3, "pooled_oof": score(oof, targets, 0.0)}
        save("results.json", results)
        print(name, results[name], flush=True)
    tail_oof = torch.zeros(4, len(crops), 5)
    tail_records = []
    for fold in range(3):
        destination = OUT / f"tail_fold{fold}"
        destination.mkdir()
        tail_model = Tail(encoder, heads[fold])
        held = torch.where(folds == fold)[0]
        with torch.no_grad():
            expected = heads[fold](whole[held[:8]])
            actual = tail_model.cuda()(prefix[held[:8]].float().cuda()).cpu()
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        records, predictions = adapt(tail_model, (prefix, targets), (torch.where(folds != fold)[0], held, destination))
        for epoch, probability in enumerate(predictions):
            tail_oof[epoch, held] = probability
        tail_records.append({"fold": fold, "epochs": records, "encoder_changed": True, "finite_all_gradients": True})
        save(f"tail_fold{fold}.json", tail_records[-1])
        del tail_model
    means = [sum(r["epochs"][e]["metric"]["macro_f1"] for r in tail_records) / 3 for e in range(4)]
    results["tail_whole"] = {"folds": tail_records, "mean_fold_macro_f1": means, "pooled_oof": [score(p, targets, 0.0) for p in tail_oof]}
    torch.save({"probabilities": tail_oof, "targets": targets, "folds": folds}, OUT / "oof_tail_whole.pt")
    save("results.json", results)
    best_epoch = max(range(4), key=lambda e: means[e])
    save("selection.json", {"tail_epoch": best_epoch + 1, "tail_mean": means[best_epoch], "target_met": max(means + [results[n]["mean_fold_macro_f1"] for n in ("frozen_whole", "frozen_whole_center")]) >= .8,
        "refit": False, "reason": "Retain fold checkpoints for honest OOF ensembling; no deployment or validation decision requested"})
    save("runtime.json", {"seconds": perf_counter() - START, "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved(),
        "device": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "test_scored": False, "validation_scored": False,
        "hashes": {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".pt", ".safetensors")}})
    print("DONE", means, flush=True)


if __name__ == "__main__":
    main()
