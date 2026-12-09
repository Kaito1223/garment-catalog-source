"""Fixed all-train recipe; validation pixels and scores are not fit inputs."""

import copy
import math
import shutil
from collections import Counter
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import Final

import torch
from torch import Tensor, nn
from transformers import Dinov2Model

from candidate_model import Classifier, features, load_payload
from catalog_export import ContractError, Crop, sha
from run_files import JSON, Run, iter_views, seal, write_json

OFFICIAL: Final = Path(__file__).resolve().parent.parent / "garment_pattern_dinov2_grouped_cv_20261208"
WEIGHTS_SHA: Final = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
CONFIG_SHA: Final = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"
SEED: Final = 42
BATCH: Final = 8
EPOCHS: Final = 12
TIME_LIMIT: Final = 1600


class Tail(nn.Module):
    def __init__(self, model: Classifier) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([copy.deepcopy(block) for block in model.encoder.encoder.layer[9:]])
        self.norm = copy.deepcopy(model.encoder.layernorm)
        self.head = model.head
        self.dropout = nn.Dropout(.3)
        self.requires_grad_(True)

    def forward(self, tokens: Tensor) -> Tensor:
        hidden = tokens.flatten(0, 1)
        for block in self.blocks:
            hidden = block(hidden)[0]
        return self.head(self.dropout(features(self.norm(hidden))))


@dataclass(frozen=True, slots=True)
class FittingRows:
    prefix: Tensor
    targets: Tensor
    weights: Tensor
    started: float


def row_weights(rows: tuple[Crop, ...]) -> Tensor:
    counts = Counter((row.component, row.label) for row in rows)
    groups = Counter(label for _, label in counts)
    weights = torch.tensor([1 / (groups[row.label] * counts[row.component, row.label]) for row in rows],
                           dtype=torch.float32)
    weights /= weights.mean()
    for label in groups:
        mask = torch.tensor([row.label == label for row in rows], dtype=torch.bool)
        torch.testing.assert_close(weights[mask].sum(), torch.tensor(len(rows) / len(groups)))
    return weights


def prefix_cache(run: Run, encoder: Dinov2Model, started: float) -> Tensor:
    rows = run.export.split("train")
    batches: list[Tensor] = []
    with torch.no_grad():
        for batch in batched(iter_views(run.root, rows), BATCH):
            views = torch.stack(batch)
            output = encoder(views.flatten(0, 1).cuda(), output_hidden_states=True)
            tokens = output.hidden_states[-4]
            check = tokens
            for block in encoder.encoder.layer[9:]:
                check = block(check)[0]
            torch.testing.assert_close(encoder.layernorm(check), output.last_hidden_state)
            storage = tokens.half().cpu().reshape(len(views), 2, 257, 384)
            if not bool(torch.isfinite(storage).all()):
                raise ContractError("Nonfinite frozen prefix")
            batches.append(storage)
            if perf_counter() - started >= TIME_LIMIT:
                raise ContractError("Refit time limit reached during prefix extraction")
    return torch.cat(batches)


def fit_epochs(run: Run, tail: Tail, data: FittingRows) -> None:
    optimizer = torch.optim.AdamW([
        {"params": list(tail.blocks.parameters()) + list(tail.norm.parameters()), "lr": 1e-5},
        {"params": list(tail.head.parameters()), "lr": 3e-4},
    ], weight_decay=.05)
    generator = torch.Generator().manual_seed(SEED)
    records: list[dict[str, JSON]] = []
    n = len(data.targets)
    for epoch in range(EPOCHS):
        scale = .1 + .9 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
        for group, base in zip(optimizer.param_groups, (1e-5, 3e-4), strict=True):
            group["lr"] = base * scale
        tail.train()
        losses: list[float] = []
        norms: list[float] = []
        coverage = torch.zeros(n, dtype=torch.int64)
        for indices in torch.randperm(n, generator=generator).split(BATCH):
            optimizer.zero_grad()
            logits = tail.forward(data.prefix[indices].float().cuda())
            per_row = nn.functional.cross_entropy(logits, data.targets[indices].cuda(), reduction="none",
                                                    label_smoothing=.05)
            loss = (per_row * data.weights[indices].cuda()).mean()
            if loss.ndim != 0 or not bool(torch.isfinite(loss)):
                raise ContractError("Nonfinite or nonscalar fitting loss")
            loss.backward()
            for param in tail.parameters():
                grad = param.grad
                if param.dtype != torch.float32 or grad is None or not bool(torch.isfinite(grad).all()):
                    raise ContractError("Missing or nonfinite FP32 gradient")
            norms.append(float(nn.utils.clip_grad_norm_(tail.parameters(), 1., error_if_nonfinite=True)))
            optimizer.step()
            losses.append(float(loss.detach()))
            coverage[indices] += 1
            if perf_counter() - data.started >= TIME_LIMIT:
                raise ContractError("Refit time limit reached during fitting")
        if not bool((coverage == 1).all()):
            raise ContractError("Incomplete or duplicated train coverage")
        mean_loss = sum(losses) / len(losses)
        records.append({"epoch": epoch + 1, "rows": n, "coverage_once": True, "mean_batch_loss": mean_loss,
                        "max_preclip_norm": max(norms), "lr_scale": scale})
        write_json(run.output / "epochs.json", records)
        print(f"epoch {epoch + 1}/{EPOCHS}: {n} rows, loss {mean_loss:.6f}", flush=True)


def fit(run: Run) -> None:
    started = perf_counter()
    for name, expected in (("config.json", CONFIG_SHA), ("model.safetensors", WEIGHTS_SHA)):
        if sha(OFFICIAL / name) != expected:
            raise ContractError(f"Pinned local pretrained input mismatch: {name}")
    if not torch.cuda.is_available():
        raise ContractError("Authorized CUDA device unavailable; no fallback")
    run.output.mkdir()
    shutil.copyfile(OFFICIAL / "config.json", run.output / "config.json")
    shutil.copyfile(Path(__file__).with_name("protocol.json"), run.output / "protocol.json")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    encoder = Dinov2Model.from_pretrained(OFFICIAL, local_files_only=True, use_safetensors=True)
    if not isinstance(encoder, Dinov2Model):
        raise ContractError("Expected local DINOv2-small encoder")
    encoder.eval().requires_grad_(False)
    nn.Module.cuda(encoder)
    prefix = prefix_cache(run, encoder, started)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = Classifier(encoder)
    tail = Tail(model).cuda()
    initial = {name: v.detach().cpu().clone() for name, v in tail.state_dict().items()}
    train = run.export.split("train")
    targets = torch.tensor([run.export.labels.index(row.label) for row in train])
    fit_epochs(run, tail, FittingRows(prefix, targets, row_weights(train), started))
    changes = {name: int((v.detach().cpu() != initial[name]).sum()) for name, v in tail.state_dict().items()}
    if not all(changes.values()):
        raise ContractError("One or more trainable tensors never changed")
    for index, block in enumerate(tail.blocks, start=9):
        encoder.encoder.layer[index].load_state_dict(block.state_dict(), strict=True)
    encoder.layernorm.load_state_dict(tail.norm.state_dict(), strict=True)
    model.eval()
    tail.eval()
    torch.save({"encoder": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                "head": {k: v.detach().cpu() for k, v in model.head.state_dict().items()}}, run.output / "model.pt")
    reloaded = load_payload(run.output)
    reloaded_tail = Tail(reloaded).eval()
    native = torch.stack(list(iter_views(run.root, train[:BATCH])))
    max_cached_error = 0.
    with torch.inference_mode():
        for tokens in prefix.split(BATCH):
            expected = tail.forward(tokens.float().cuda()).cpu()
            actual = reloaded_tail.forward(tokens.float())
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
            if not torch.equal(actual.argmax(1), expected.argmax(1)):
                raise ContractError("Portable cached argmax mismatch")
            max_cached_error = max(max_cached_error, float((actual - expected).abs().max()))
        expected = model.forward(native.cuda()).cpu()
        actual = reloaded.forward(native)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    write_json(run.output / "verification.json", {
        "passed": True, "cached_train_rows": len(train), "native_train_rows": len(native),
        "max_native_logit_error": float((actual - expected).abs().max()), "max_cached_logit_error": max_cached_error,
        "changed_elements": changes, "seconds": perf_counter() - started, "device": torch.cuda.get_device_name(),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "finite_gradients": True,
    })
    seal(run, "all_train_refit")
