# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "torchvision", "transformers==4.44.2", "Pillow", "pydantic"]
# ///
# Run from repository root with package Python and PYTHONPATH=camou_pipeline/src;.
"""Exact all-original-TRAIN refit, preserving the frozen deeper recipe."""
import importlib.metadata
import importlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Final

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from PIL import Image
from torch import nn
from transformers import Dinov2Model
from inference import Metadata, image_tensor, sha

OUT: Final = Path(__file__).resolve().parent
PRIOR: Final = OUT.parent / "garment_pattern_deeper_encoder_20261208"
sys.path.insert(0, str(PRIOR))
prepare = importlib.import_module("prepare")
setattr(prepare, "OUT", OUT)
recipe = importlib.import_module("train")


def main() -> None:
    start = perf_counter()
    assert not (OUT / "protocol.json").exists(), "Preserve prior execution"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    crops, targets, _ = prepare.audit()
    manifest = json.loads((OUT.parent / "garment_export/manifest.json").read_text())
    sources = {Path(r["image"]): r for r in manifest["images"] if r["split"] == "train"}
    for path in {c.image for c in crops}:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            import hashlib
            assert hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest() == sources[path.relative_to(Path.cwd())]["pixel_sha256"]
    protocol = json.loads((PRIOR / "protocol.json").read_text())
    protocol.update({"purpose": "all-TRAIN final refit, no scoring or epoch selection", "rows_per_epoch": 1611,
        "time_limit_seconds": 1200, "prior_script_hashes": {p.name: sha(p) for p in PRIOR.glob("*.py")}})
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2))
    shutil.copyfile(prepare.OLD / "config.json", OUT / "config.json")
    encoder = Dinov2Model.from_pretrained(prepare.OLD, local_files_only=True, use_safetensors=True)
    assert isinstance(encoder, Dinov2Model)
    encoder.eval()
    nn.Module.to(encoder, torch.device("cuda"))
    encoder.requires_grad_(False)
    prefix = prepare.extract(encoder, crops)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = recipe.TwoView(encoder).cuda()
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rows = json.loads((OUT / "folds.json").read_text())["rows"]
    counts = Counter((r["component"], r["label"]) for r in rows)
    groups = Counter(label for _, label in counts)
    weights = torch.tensor([1 / (groups[r["label"]] * counts[(r["component"], r["label"])]) for r in rows])
    weights /= weights.mean()
    for label in range(5):
        torch.testing.assert_close(weights[targets == label].sum(), torch.tensor(1611 / 5))
    optimizer = torch.optim.AdamW([{"params": list(model.blocks.parameters()) + list(model.norm.parameters()), "lr": 1e-5},
        {"params": model.head.parameters(), "lr": 3e-4}], weight_decay=.05)
    generator = torch.Generator().manual_seed(42)
    records = []
    for epoch in range(12):
        scale = .1 + .9 * (1 + math.cos(math.pi * epoch / 11)) / 2
        for group, base in zip(optimizer.param_groups, (1e-5, 3e-4), strict=True):
            group["lr"] = base * scale
        model.train()
        losses, norms = [], []
        coverage = torch.zeros(1611, dtype=torch.int64)
        for indices in torch.randperm(1611, generator=generator).split(8):
            optimizer.zero_grad()
            per_row = nn.functional.cross_entropy(model(prefix[indices].float().cuda()), targets[indices].cuda(), reduction="none", label_smoothing=.05)
            loss = (per_row * weights[indices].cuda()).mean()
            norms.append(recipe.finite_backward(model, loss))
            optimizer.step()
            losses.append(float(loss.detach()))
            coverage[indices] += 1
            assert perf_counter() - start < 1200, "20 minute refit bound exhausted"
        assert bool((coverage == 1).all())
        records.append({"epoch": epoch + 1, "rows": 1611, "coverage_once": True, "batches": len(losses),
            "mean_batch_loss": sum(losses) / len(losses), "max_preclip_norm": max(norms), "lr_scale": scale})
        (OUT / "epochs.json").write_text(json.dumps(records, indent=2))
        print(f"epoch {epoch + 1}/12 rows1611 loss{records[-1]['mean_batch_loss']:.6f} seconds{perf_counter()-start:.1f}", flush=True)
    model.eval()
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    changes = {k: int((v != initial[k]).sum()) for k, v in state.items()}
    assert all(changes.values()) and all(bool(torch.isfinite(v).all()) for v in state.values())
    for i, block in enumerate(model.blocks):
        encoder.encoder.layer[i + 9].load_state_dict(block.state_dict(), strict=True)
    encoder.layernorm.load_state_dict(model.norm.state_dict(), strict=True)
    torch.save({"encoder": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
        "head": {k: v.detach().cpu() for k, v in model.head.state_dict().items()}}, OUT / "model.pt")
    with torch.no_grad():
        cached = torch.cat([model(batch.float().cuda()).cpu() for batch in prefix.split(8)])
        native = torch.stack([image_tensor(prepare.native_crop(c)) for c in crops[:8]])
        hidden = encoder(native.flatten(0, 1).cuda()).last_hidden_state
        native_logits = model.head(torch.cat((hidden[:, 0], hidden[:, 1:].mean(1)), 1).reshape(8, 1536)).cpu()
    torch.save({"cached_logits": cached, "native_views": native, "native_logits": native_logits,
        "targets": targets, "row_weights": weights}, OUT / "verification_reference.pt")
    dependencies = {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "transformers", "Pillow", "pydantic", "safetensors", "numpy")}
    (OUT / "requirements.txt").write_text("\n".join(f"{name}=={version}" for name, version in dependencies.items()) + "\n")
    metadata = Metadata(schema_version=1, architecture="dinov2-small-two-view-three-block-refit", labels=list(prepare.json.loads((PRIOR / "results.json").read_text())["labels"]),
        epochs=12, rows_per_epoch=1611, seed=42, decision="five_way_argmax_no_abstention", acceptance_policy="external_application_policy_not_validated_here",
        official_revision="ed25f3a31f01632728cabb09d1542f84ab7b0056", official_weights_sha256=sha(prepare.OLD / "model.safetensors"), dependencies=dependencies,
        files={name: sha(OUT / name) for name in ("config.json", "model.pt", "inference.py", "requirements.txt")},
        preprocessing={"input": "native RGB, no EXIF transpose", "views": "whole then int(.2*w,.2*h,.8*w,.8*h) center",
            "resize": "ImageOps.pad224 bicubic black centered", "normalization": "RGB/255; mean .485,.456,.406; std .229,.224,.225",
            "features": "whole CLS,whole patchmean,center CLS,center patchmean;1536", "training_cache": "block9 input FP16; tail FP32; native serving FP32"},
        module_mapping={"blocks.0": "encoder.layer.9", "blocks.1": "encoder.layer.10", "blocks.2": "encoder.layer.11", "norm": "layernorm", "head": "head"})
    (OUT / "metadata.json").write_text(metadata.model_dump_json(indent=2))
    (OUT / "runtime.json").write_text(json.dumps({"seconds": perf_counter() - start, "changed_elements": changes,
        "peak_cuda_allocated": torch.cuda.max_memory_allocated(), "finite_gradients": True, "native_reference_rows": 8}, indent=2))
    print("FULL REFIT EXPORTED", flush=True)


if __name__ == "__main__":
    main()
