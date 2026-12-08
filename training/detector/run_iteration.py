# /// script
# requires-python = ">=3.12"
# dependencies = ["ultralytics==8.4.211", "torch==2.5.1"]
# ///
# MODIFIED 2026-12-08: explicit environment paths replace workspace-only paths.
# No training, stopping, population, or hardware settings changed.
"""Bounded catalog detector experiments; immutable input, fresh output per phase."""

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
    parser.add_argument("phase", choices=("probe", "train", "compare"))
    parser.add_argument("batch", type=int)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    output = HOME / f"{args.phase}_b{args.batch}{args.tag}"
    if output.exists():
        raise FileExistsError(f"Preserve existing phase: {output}")
    data = prepared_dataset(DatasetConfig(ROOT, EXPORT, DATA))
    metadata = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    assert len(metadata["prepared_ids"]["train"]) == 768
    assert len(metadata["prepared_ids"]["validation"]) == 78
    assert set(metadata["prepared_ids"]["train"]).isdisjoint(metadata["prepared_ids"]["validation"])
    assert torch.cuda.get_device_name(0) == "NVIDIA GeForce GTX 1650"
    output.mkdir()
    started = perf_counter()
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    samples: list[dict[str, int | float]] = []
    epoch_started = [started]
    batches = [0]
    train_started = [started]

    def batch_end(trainer: BaseTrainer) -> None:
        """Measure synchronized batch throughput and total device memory."""
        torch.cuda.synchronize()
        batches[0] += 1
        free, total = torch.cuda.mem_get_info(0)
        samples.append({"seconds": perf_counter() - started,
                        "batch": batches[0], "epoch": trainer.epoch + 1,
                        "allocated": torch.cuda.max_memory_allocated(),
                        "reserved": torch.cuda.max_memory_reserved(),
                        "global_used": total - free, "total": total})
        if args.phase == "probe" and batches[0] >= 24:
            trainer.stop = True

    def epoch_end(trainer: BaseTrainer) -> None:
        """Stop only after complete epochs when bounded training budget expires."""
        elapsed = perf_counter() - epoch_started[0]
        epoch_started[0] = perf_counter()
        if args.phase == "train" and perf_counter() - train_started[0] + elapsed > 900:
            trainer.stop = True

    def train_start(trainer: BaseTrainer) -> None:
        """Exclude setup from training budget."""
        train_started[0] = perf_counter()
        epoch_started[0] = perf_counter()

    common = dict(data=str(data), imgsz=320, batch=args.batch, device="0", workers=0,
                  plots=False, half=False, conf=0.001, iou=0.7, max_det=300,
                  split="val", verbose=False, project=str(output), exist_ok=False)
    config = {"phase": args.phase, "batch": args.batch, "base": str(BASE),
              "base_sha256": sha256(BASE), "dataset_sha256": sha256(DATA / "dataset.json"),
              "torch": torch.__version__, "ultralytics": ultralytics.__version__,
              "device": torch.cuda.get_device_name(), "validation": common,
              "argv": sys.argv, "quality": "provisional; no independent semantic review"}
    if args.phase == "compare":
        reports = {}
        for name, weights in (("baseline", BASE), ("candidate", HOME / "train_b8/fit/weights/best.pt")):
            begin = perf_counter()
            metric = YOLO(str(weights), task="detect").val(**common, name=name)
            reports[name] = {"checkpoint": str(weights), "sha256": sha256(weights),
                             "seconds": perf_counter() - begin, "overall": metric.results_dict,
                             "per_class": [{key: value if isinstance(value, str) else float(value)
                                            for key, value in row.items()} for row in metric.summary()],
                             "speed": metric.speed}
        config["comparison"] = reports
    else:
        training = dict(data=str(data), epochs=1 if args.phase == "probe" else 12,
                        imgsz=320, batch=args.batch, workers=0, device="0",
                        project=str(output), name="fit", exist_ok=False, seed=42,
                        deterministic=True, amp=False, val=True, plots=False, cache=False,
                        save=True, pretrained=True, optimizer="SGD", lr0=0.002,
                        lrf=0.1, warmup_epochs=0.0, nbs=64, momentum=0.937,
                        weight_decay=0.0005, mosaic=0.0, mixup=0.0,
                        copy_paste=0.0, close_mosaic=0, resume=False, patience=100)
        config["training"] = training
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        model = YOLO(str(BASE), task="detect")
        model.add_callback("on_train_start", train_start)
        model.add_callback("on_train_batch_end", batch_end)
        model.add_callback("on_train_epoch_end", epoch_end)
        model.train(**training)
        config["samples"] = samples
        config["measured_images_per_second"] = (
            (len(samples) - 4) * args.batch / (samples[-1]["seconds"] - samples[3]["seconds"]))
    config["wall_seconds"] = perf_counter() - started
    config["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    config["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    config["nvidia_smi_after"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv"],
        capture_output=True, text=True, timeout=10, check=True).stdout
    (output / "report.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "wall_seconds": config["wall_seconds"],
                      "allocated": config["peak_allocated_bytes"],
                      "reserved": config["peak_reserved_bytes"]}))


if __name__ == "__main__":
    main()
