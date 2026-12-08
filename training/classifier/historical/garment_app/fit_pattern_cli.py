"""Offline catalog classifier CLI; feedback requires explicit store and fresh version."""

import argparse
from pathlib import Path

import torch

from garment_app.fit_pattern import Settings, fit
from garment_app.pattern_feedback import FeedbackSettings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("camou_pipeline/artifacts/garment_export/manifest.json"))
    parser.add_argument("--weights", type=Path, default=Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--target-precision", type=float, default=0.8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--feedback-store", type=Path, help="Opt in to freshly reviewed consented train crops")
    parser.add_argument("--feedback-version", help="New export version; existing versions are refused")
    args = parser.parse_args()
    if (args.feedback_store is None) != (args.feedback_version is None):
        parser.error("--feedback-store and --feedback-version must be supplied together")
    feedback = (FeedbackSettings(store=args.feedback_store, version=args.feedback_version)
                if args.feedback_store is not None else None)
    torch.set_num_threads(args.threads)
    fit(args.root, (args.manifest, args.weights, args.output),
        Settings(epochs=args.epochs, limit_per_split=args.limit_per_split, seed=args.seed,
                 learning_rate=args.learning_rate, target_precision=args.target_precision, device=args.device),
        feedback=feedback)
