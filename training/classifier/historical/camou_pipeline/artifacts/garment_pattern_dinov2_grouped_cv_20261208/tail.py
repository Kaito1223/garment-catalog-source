# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers==4.44.2"]
# ///
# Run through runner.py with the existing package Python.
"""Supervised heads and cached last-block adaptation, fitting indices only."""
import copy
from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import Dinov2Model

from garment_app.fit_pattern import JSON, PatternError
from garment_app.fit_pattern_balanced import score


def pooled(tokens: Tensor) -> Tensor:
    return torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), dim=1)


def head_fit(features: Tensor, targets: Tensor, indices: Tensor) -> nn.Linear:
    torch.manual_seed(42)
    head = nn.Linear(features.shape[1], 5)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.01)
    weights = len(indices) / (5 * torch.bincount(targets[indices], minlength=5).float())
    for _ in range(200):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(head(features[indices]), targets[indices], weight=weights)
        loss.backward()
        if not bool(torch.isfinite(loss)) or any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in head.parameters()):
            raise PatternError("Nonfinite frozen-head training")
        optimizer.step()
    return head.eval()


class Tail(nn.Module):
    """The actual pretrained final transformer block, final norm and classifier."""
    def __init__(self, encoder: Dinov2Model, head: nn.Linear) -> None:
        super().__init__()
        self.block = copy.deepcopy(encoder.encoder.layer[-1])
        self.norm = copy.deepcopy(encoder.layernorm)
        self.head = copy.deepcopy(head)
        self.requires_grad_(True)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.head(pooled(self.norm(self.block(tokens)[0])))


def adapt(model: Tail, data: tuple[Tensor, Tensor], split: tuple[Tensor, Tensor, Path]) -> tuple[list[JSON], list[Tensor]]:
    """Four fixed epochs; no held labels enter updates or class weights."""
    prefix, targets = data
    train, held, destination = split
    model.to("cuda:0").train()
    optimizer = torch.optim.AdamW([
        {"params": model.block.parameters(), "lr": 1e-5},
        {"params": model.norm.parameters(), "lr": 1e-5},
        {"params": model.head.parameters(), "lr": 3e-4},
    ], weight_decay=0.01)
    weights = (len(train) / (5 * torch.bincount(targets[train], minlength=5).float())).cuda()
    records, predictions = [], []
    before = model.block.attention.attention.query.weight.detach().clone()
    generator = torch.Generator().manual_seed(42)
    for epoch in range(4):
        losses = []
        model.train()
        for indices in train[torch.randperm(len(train), generator=generator)].split(16):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(prefix[indices].float().cuda()), targets[indices].cuda(), weight=weights)
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad]
            if not bool(torch.isfinite(loss)) or any(g is None or not bool(torch.isfinite(g).all()) for g in gradients):
                raise PatternError("Nonfinite or missing last-block gradient")
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            probabilities = torch.cat([model(prefix[i].float().cuda()).softmax(1).cpu() for i in held.split(16)])
        if not bool(torch.isfinite(probabilities).all()):
            raise PatternError("Nonfinite tail probabilities")
        predictions.append(probabilities)
        records.append({"epoch": epoch + 1, "mean_loss": sum(losses) / len(losses), "metric": score(probabilities, targets[held], 0.0)})
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, destination / f"epoch{epoch + 1}.pt")
        print(f"tail {destination.name} epoch {epoch + 1}: {records[-1]}", flush=True)
    if torch.equal(before, model.block.attention.attention.query.weight):
        raise PatternError("Encoder block did not change")
    return records, predictions
