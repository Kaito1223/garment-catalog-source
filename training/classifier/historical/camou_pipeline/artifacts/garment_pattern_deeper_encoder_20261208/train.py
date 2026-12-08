# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers==4.44.2", "Pillow", "pydantic"]
# ///
# Run from repository root with package Python; PYTHONPATH=camou_pipeline/src;.
"""Fixed three-block FP32, source-balanced, two-view DINOv2 adaptation."""
import copy
import json
import math
import os
from collections import Counter
from time import perf_counter
from typing import Final

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from torch import Tensor, nn
from transformers import Dinov2Model
from prepare import BASE, OLD, OUT, audit, extract, save, sha
from tail import pooled

EPOCHS: Final = 12


class TwoView(nn.Module):
    """Mutable fitting state; shared official blocks nine through eleven."""
    def __init__(self, encoder: Dinov2Model) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in encoder.encoder.layer[-3:]])
        self.norm = copy.deepcopy(encoder.layernorm)
        self.dropout = nn.Dropout(.3)
        self.head = nn.Linear(1536, 5)
        self.requires_grad_(True)

    def forward(self, tokens: Tensor) -> Tensor:
        batch = tokens.shape[0]
        hidden = tokens.flatten(0, 1)
        for block in self.blocks:
            hidden = block(hidden)[0]
        return self.head(self.dropout(pooled(self.norm(hidden)).reshape(batch, 1536)))


def finite_backward(model: TwoView, loss: Tensor) -> float:
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    loss.backward()
    assert all(p.dtype == torch.float32 and p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))


def main() -> None:
    start = perf_counter()
    assert not (OUT / "protocol.json").exists(), "Preserve prior execution"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    crops, targets, folds = audit()
    save("protocol.json", {"epochs": EPOCHS, "seed": 42, "decision_epoch": EPOCHS, "batch": 8,
        "trainable": "official pretrained blocks9,10,11 plus final norm and fresh classifier; independent initialization each fold",
        "optimizer": "AdamW encoder/norm1e-5 head3e-4 decay.05; epoch cosine multiplier1 to.1; clip1",
        "regularization": "dropout.3 label_smoothing.05; fitting-only class/component-balanced row loss",
        "weighting": "1/(class group count * group-class row count), normalized to mean1 on fitting rows",
        "views": "fixed whole+central60%, shared encoder, concat CLS+patchmean; unchanged pixels()224 preprocessing",
        "precision": "FP32 trainable path; FP16 frozen prefix storage before block9",
        "gate": "minimum of five pooled original-train OOF class F1 >=.80; argmax, no abstention",
        "metric": "P=TP/(TP+FP),R=TP/(TP+FN),F1=2TP/(2TP+FP+FN); zero empty; higher better",
        "schedule": "one fixed schedule all three folds; no epoch selection; held scoring after final epoch only",
        "fallback": "only if CUDA OOM: preserve failed run; sibling run last2 blocks batch4 same12 epochs; at most one retry",
        "time_limit_seconds": 1800, "original_val_test": "metadata integrity only; no pixels/fitting/scoring",
        "source_hashes": {p.name: sha(p) for p in OUT.glob("*.py")}, "device": torch.cuda.get_device_name(0)})
    encoder = Dinov2Model.from_pretrained(OLD, local_files_only=True, use_safetensors=True).eval().cuda()
    encoder.requires_grad_(False)
    # Actual FP32 backward on fitting rows before full extraction or any fitting schedule.
    probe_indices = torch.where(folds != 0)[0][:8]
    small = extract(encoder, [crops[i] for i in probe_indices.tolist()])
    probe = TwoView(encoder).cuda()
    torch.cuda.reset_peak_memory_stats()
    loss = nn.functional.cross_entropy(probe(small.float().cuda()), targets[probe_indices].cuda(), label_smoothing=.05)
    norm = finite_backward(probe, loss)
    save("preflight.json", {"loss": float(loss.detach()), "preclip_norm": norm, "finite_all_gradients": True,
        "precision": "FP32", "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved(),
        "rows": probe_indices.tolist(), "fitting_fold": 0})
    del probe, loss, small
    torch.cuda.empty_cache()
    prefix = extract(encoder, crops)
    rows = json.loads((OUT / "folds.json").read_text())["rows"]
    oof, coverage = torch.zeros(1611, 5), torch.zeros(1611, dtype=torch.int64)
    for fold in range(3):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = TwoView(encoder).cuda()
        initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        fitting, held = torch.where(folds != fold)[0], torch.where(folds == fold)[0]
        counts = Counter((rows[i]["component"], rows[i]["label"]) for i in fitting.tolist())
        groups = Counter(y for _, y in counts)
        weights = torch.zeros(1611)
        weights[fitting] = torch.tensor([1 / (groups[rows[i]["label"]] * counts[(rows[i]["component"], rows[i]["label"])]) for i in fitting.tolist()])
        weights[fitting] /= weights[fitting].mean()
        for label in range(5):
            torch.testing.assert_close(weights[fitting][targets[fitting] == label].sum(), torch.tensor(len(fitting) / 5))
        optimizer = torch.optim.AdamW([{"params": list(model.blocks.parameters()) + list(model.norm.parameters()), "lr": 1e-5},
            {"params": model.head.parameters(), "lr": 3e-4}], weight_decay=.05)
        generator = torch.Generator().manual_seed(42)
        records = []
        for epoch in range(EPOCHS):
            scale = .1 + .9 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
            for group, base in zip(optimizer.param_groups, (1e-5, 3e-4), strict=True):
                group["lr"] = base * scale
            model.train()
            losses, norms = [], []
            for indices in fitting[torch.randperm(len(fitting), generator=generator)].split(8):
                optimizer.zero_grad()
                per_row = nn.functional.cross_entropy(model(prefix[indices].float().cuda()), targets[indices].cuda(), reduction="none", label_smoothing=.05)
                loss = (per_row * weights[indices].cuda()).mean()
                norms.append(finite_backward(model, loss))
                optimizer.step()
                losses.append(float(loss.detach()))
                assert perf_counter() - start < 1800, "Bounded runtime exhausted"
            records.append({"epoch": epoch + 1, "mean_loss": sum(losses) / len(losses), "max_preclip_norm": max(norms), "lr_scale": scale})
            print(f"fold{fold} epoch{epoch + 1} loss{records[-1]['mean_loss']:.6f} seconds{perf_counter()-start:.1f}", flush=True)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        changes = {k: {"changed_elements": int((v != initial[k]).sum()), "elements": v.numel(),
            "max_abs_delta": float((v - initial[k]).abs().max()), "l2_delta": float((v - initial[k]).norm())} for k, v in state.items()}
        assert all(v["changed_elements"] > 0 for v in changes.values())
        model.eval()
        with torch.no_grad():
            probability = torch.cat([model(prefix[i].float().cuda()).softmax(1).cpu() for i in held.split(8)])
        torch.save({"state": state, "fitting": fitting, "held": held, "weights": weights, "excluded_fold": fold,
            "official_weights_sha256": sha(OLD / "model.safetensors")}, OUT / f"model_fold{fold}.pt")
        oof[held], coverage[held] = probability, coverage[held] + 1
        torch.save({"probabilities": probability, "indices": held}, OUT / f"held_fold{fold}.pt")
        save(f"fold{fold}.json", {"fold": fold, "fit_count": len(fitting), "held_count": len(held), "epochs": records,
            "changes": changes, "finite_all_gradients": True, "fit_support": torch.bincount(targets[fitting], minlength=5).tolist(),
            "held_support": torch.bincount(targets[held], minlength=5).tolist()})
        del model, optimizer
    assert bool((coverage == 1).all()) and bool(torch.isfinite(oof).all())
    torch.testing.assert_close(oof.sum(1), torch.ones(1611))
    torch.save({"probabilities": oof, "targets": targets, "folds": folds, "coverage": coverage}, OUT / "oof.pt")
    save("runtime.json", {"seconds": perf_counter() - start, "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(), "torch": str(torch.__version__), "fallback_used": False})
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
