# /// script
# requires-python = ">=3.12"
# dependencies = ["ultralytics==8.4.211", "torch==2.5.1"]
# ///
# MODIFIED 2026-12-08: explicit environment paths replace workspace-only paths.
# No training, stopping, population, initializer digest, or hardware settings changed.
"""Full-data catalog garment detail experiment; each phase preserves its artifacts."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(os.environ["DETECTOR_DATA_ROOT"]).resolve()
SOURCE = Path(__file__).resolve().parents[2] / "bundle"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / "camou_pipeline/src"))
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer

from garment_app.fit_detector import DatasetConfig, prepared_dataset

HOME = Path(os.environ["DETECTOR_RUN_ROOT"]).resolve()
DATA = Path(os.environ["DETECTOR_PREPARED"]).resolve()
BASE = Path(os.environ["DETECTOR_INITIALIZER"]).resolve()
EXPORT = Path(os.environ["DETECTOR_EXPORT"]).resolve()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("frozen", "probe", "train", "compare"))
    parser.add_argument("--size", type=int, choices=(448, 512), default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--budget", type=int, default=1800)
    args = parser.parse_args()
    output = HOME / f"{args.phase}_{args.size}_b{args.batch}"
    if output.exists():
        raise FileExistsError(f"Preserve existing phase: {output}")
    data = prepared_dataset(DatasetConfig(ROOT, EXPORT, DATA))
    metadata = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    assert len(metadata["prepared_ids"]["train"]) == 768
    assert len(metadata["prepared_ids"]["validation"]) == 78
    assert set(metadata["prepared_ids"]["train"]).isdisjoint(metadata["prepared_ids"]["validation"])
    assert torch.cuda.get_device_name(0) == "NVIDIA GeForce GTX 1650"
    assert sha256(BASE) == "2c57035067b84bd57477f15f9f3a851ba0771f9c74b3d8cce4d5a3e90fdc8477"
    output.mkdir()
    started = perf_counter()
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    samples: list[dict[str, int | float]] = []
    epochs: list[dict[str, int | float]] = []
    batches = [0]
    train_started = [started]
    epoch_started = [started]
    epoch_batches = [0]
    common = dict(data=str(data), batch=args.batch, device="0", workers=0,
                  plots=False, half=False, conf=0.001, iou=0.7, max_det=300,
                  split="val", verbose=False, project=str(output), exist_ok=False)
    config = {"phase": args.phase, "size": args.size, "batch": args.batch,
              "base": str(BASE), "base_sha256": sha256(BASE),
              "dataset_sha256": sha256(DATA / "dataset.json"),
              "data_yaml_sha256": sha256(data), "runner_sha256": sha256(Path(__file__)),
              "torch": torch.__version__, "ultralytics": ultralytics.__version__,
              "python": sys.version, "device": torch.cuda.get_device_name(),
              "validation": common, "argv": sys.argv,
              "quality": "provisional development validation; labels lack independent semantic review"}
    identities = {}
    for split in ("train", "validation"):
        files = sorted((DATA / "images" / split).glob("*.png"))
        files += sorted((DATA / "labels" / split).glob("*.txt"))
        identities[split] = {str(p.relative_to(DATA)): sha256(p) for p in files}
    (output / "input_hashes.json").write_text(json.dumps(identities, indent=2) + "\n", encoding="utf-8")
    config["input_hashes_sha256"] = sha256(output / "input_hashes.json")

    def batch_end(trainer: BaseTrainer) -> None:
        """Synchronize throughput and sample total device memory after every batch."""
        torch.cuda.synchronize()
        batches[0] += 1
        free, total = torch.cuda.mem_get_info(0)
        samples.append({"seconds": perf_counter() - started, "batch": batches[0],
                        "epoch": trainer.epoch + 1, "allocated": torch.cuda.max_memory_allocated(),
                        "reserved": torch.cuda.max_memory_reserved(),
                        "global_used": total - free, "total": total})

    def train_start(trainer: BaseTrainer) -> None:
        """Require the entire training split; exclude setup from the budget."""
        assert len(trainer.train_loader.dataset) == 768
        assert len(trainer.test_loader.dataset) == 78
        assert trainer.train_loader.batch_size == args.batch
        train_started[0] = perf_counter()
        epoch_started[0] = perf_counter()

    def epoch_start(trainer: BaseTrainer) -> None:
        epoch_batches[0] = batches[0]
        epoch_started[0] = perf_counter()

    def epoch_end(trainer: BaseTrainer) -> None:
        """Stop only after a complete train/validation epoch and saved checkpoint."""
        if batches[0] == sum(row["batches"] for row in epochs):
            return  # Final best-checkpoint validation repeats this callback.
        count = batches[0] - epoch_batches[0]
        assert count * args.batch == 768
        elapsed = perf_counter() - train_started[0]
        duration = perf_counter() - epoch_started[0]
        epochs.append({"epoch": trainer.epoch + 1, "batches": count,
                       "train_images": 768, "seconds": duration, "training_elapsed": elapsed})
        (output / "epoch_coverage.json").write_text(json.dumps(epochs, indent=2) + "\n", encoding="utf-8")
        (output / "memory_samples.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
        if elapsed + duration * 1.10 > args.budget:
            trainer.stop = True

    training_phase = args.phase in ("probe", "train")
    if training_phase:
        training = dict(data=str(data), epochs=1 if args.phase == "probe" else 30,
                        imgsz=args.size, batch=args.batch, workers=0, device="0",
                        project=str(output), name="fit", exist_ok=False, seed=42,
                        deterministic=True, amp=False, val=True, plots=False, cache=False,
                        save=True, pretrained=True, optimizer="SGD", lr0=0.002,
                        lrf=0.1, warmup_epochs=0.0, nbs=64, momentum=0.937,
                        weight_decay=0.0005, mosaic=0.0, mixup=0.0,
                        copy_paste=0.0, close_mosaic=0, resume=False, patience=100,
                        fraction=1.0)
        config["training"] = training
        config["budget_seconds"] = args.budget
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        model = YOLO(str(BASE), task="detect")
        model.add_callback("on_train_start", train_start)
        model.add_callback("on_train_epoch_start", epoch_start)
        model.add_callback("on_train_batch_end", batch_end)
        model.add_callback("on_fit_epoch_end", epoch_end)
        model.train(**training)
        config["epochs"] = epochs
        config["samples"] = samples
        config["checkpoints"] = {p.name: sha256(p) for p in (output / "fit/weights").glob("*.pt")}
    else:
        reports = {}
        checkpoints = [("prior", BASE)]
        if args.phase == "compare":
            checkpoints.append(("candidate", HOME / f"train_{args.size}_b{args.batch}/fit/weights/best.pt"))
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for name, weights in checkpoints:
            for size in (320, args.size):
                begin = perf_counter()
                metric = YOLO(str(weights), task="detect").val(**common, imgsz=size, name=f"{name}_{size}")
                reports[f"{name}_{size}"] = {
                    "checkpoint": str(weights), "sha256": sha256(weights), "imgsz": size,
                    "seconds": perf_counter() - begin, "overall": metric.results_dict,
                    "per_class": [{key: value if isinstance(value, str) else float(value)
                                   for key, value in row.items()} for row in metric.summary()],
                    "speed": metric.speed}
                config["comparison"] = reports
                (output / "comparison.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    config["wall_seconds"] = perf_counter() - started
    config["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    config["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    config["nvidia_smi_after"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv"],
        capture_output=True, text=True, timeout=10, check=True).stdout
    (output / "report.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "wall_seconds": config["wall_seconds"]}))


if __name__ == "__main__":
    main()
