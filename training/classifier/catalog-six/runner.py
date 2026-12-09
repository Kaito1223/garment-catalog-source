# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "torchvision", "transformers==4.44.2", "Pillow", "pydantic"]
# ///
import os
import sys
from pathlib import Path

from catalog_export import ContractError, Export, read_export


def main(args: list[str]) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    canonical = bool(args and args[0].startswith("canonical-"))
    if canonical:
        args = [args[0].removeprefix("canonical-"), *args[1:]]
    match args:
        case ["audit", manifest, digest]:
            _, export = open_export(Path(manifest), digest, canonical=canonical)
            print(f"Metadata audit passed: {len(export.split('train'))} train, {len(export.split('val'))} val, {export.labels}")
            return
        case ["fit", manifest, digest, name, "--gpu-handover"]:
            pass
        case ["paired-val", manifest, digest, name, _]:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        case _:
            raise ContractError("Usage: audit EXPORT SHA256 | fit EXPORT SHA256 RUN --gpu-handover | "
                                "paired-val EXPORT SHA256 EVAL_RUN FIT_RUN")
    path = Path(manifest).resolve(strict=True)
    root, export = open_export(path, digest, canonical=canonical)
    import torch
    from run_files import RUNS, Run, fresh_output

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run = Run(root, export, digest, fresh_output(name))
    if args[0] == "fit":
        from refit import fit

        fit(run)
    else:
        from paired_val import evaluate

        model_dir = (RUNS / args[4]).resolve(strict=True)
        if model_dir.parent != RUNS or not model_dir.is_dir():
            raise ContractError("Fit run must be a direct child of the candidate runs directory")
        evaluate(run, model_dir)


def open_export(path: Path, digest: str, *, canonical: bool) -> tuple[Path, Export]:
    if canonical:
        from canonical_input import canonical_input

        return canonical_input(path, digest)
    return path.parent, read_export(path, digest)


if __name__ == "__main__":
    main(sys.argv[1:])
