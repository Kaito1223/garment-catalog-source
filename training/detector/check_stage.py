# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Added 2026-12-08: run with python check_stage.py; never imports training code."""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path)
    args = parser.parse_args()
    home = Path(__file__).resolve().parent
    expected = {
        "README.md", "check_stage.py", "run_iteration.py", "run_detail.py",
        "initial.selected.json", "iteration.selected.json", "detail.selected.json",
    }
    files = tuple(home.rglob("*"))
    assert all(p.is_file() and not p.is_symlink() for p in files), "Unexpected directory or link"
    assert {p.name for p in files} == expected, "Unexpected or missing staged file"
    allowed_digests = {"2c57035067b84bd57477f15f9f3a851ba0771f9c74b3d8cce4d5a3e90fdc8477"}
    host_pattern = r"[A-Za-z]:[\\/]" + "|/" + "home/|/" + "Users/"
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not re.search(host_pattern, text), path.name
        assert set(re.findall(r"\b[0-9a-f]{64}\b", text)) <= allowed_digests, path.name
        if path.suffix == ".py":
            compile(text, path.name, "exec")
        if path.suffix == ".json":
            json.loads(text)
        lines = sum(bool(line.strip()) and not line.lstrip().startswith("#") for line in text.splitlines())
        print(f"{path.name}: syntax/text OK; {lines} nonblank noncomment lines; sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    bundle = home.parents[1] / "bundle"
    inherited = (
        "garment_app/fit_detector.py", "garment_app/export_dataset.py",
        "camou_pipeline/src/camou_pipeline/data.py",
        "camou_pipeline/src/camou_pipeline/schema.py",
        "camou_pipeline/src/camou_pipeline/splitting.py",
        "camou_pipeline/src/camou_pipeline/__init__.py",
    )
    for relative in inherited:
        path = bundle / relative
        text = path.read_text(encoding="utf-8")
        compile(text, relative, "exec")
        assert not re.search(host_pattern, text), relative
    print("Inherited preparation closure: present, syntax OK, no host paths")
    if args.workspace is not None:
        artifacts = args.workspace / "camou_pipeline/artifacts"
        for stage in ("iteration", "detail"):
            source = artifacts / f"garment_detector_{stage}_20261208" / f"run_{stage}.py"
            original = ast.parse(source.read_text(encoding="utf-8"))
            staged = ast.parse((home / f"run_{stage}.py").read_text(encoding="utf-8"))
            for tree in (original, staged):
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "DatasetConfig":
                        node.args = [ast.Name(id="ROOT"), ast.Name(id="EXPORT"), ast.Name(id="DATA")]
            original_functions = [ast.dump(n) for n in original.body if isinstance(n, ast.FunctionDef)]
            staged_functions = [ast.dump(n) for n in staged.body if isinstance(n, ast.FunctionDef)]
            assert original_functions == staged_functions, f"Historical function mismatch: {stage}"
        sources = {
            "initial": ("garment_detector_full_candidate", "training_config.json", "runs/fit/args.yaml"),
            "iteration": ("garment_detector_iteration_20261208", "train_b8/config.json", "train_b8/fit/args.yaml"),
            "detail": ("garment_detector_detail_20261208", "train_512_b8/config.json", "train_512_b8/fit/args.yaml"),
        }
        for stage, (folder, config, resolved) in sources.items():
            selected = json.loads((home / f"{stage}.selected.json").read_text(encoding="utf-8"))
            recorded = json.loads((artifacts / folder / config).read_text(encoding="utf-8"))
            assert all(recorded["training"][k] == v for k, v in selected["training"].items()), stage
            yaml_values = dict(line.split(": ", 1) for line in (artifacts / folder / resolved).read_text(encoding="utf-8").splitlines())
            for key, value in selected["resolved_training_selection"].items():
                assert json.loads(yaml_values[key]) == value, f"Resolved setting mismatch: {stage}/{key}"
        for relative in inherited:
            assert (bundle / relative).read_bytes() == (args.workspace / relative).read_bytes(), relative
        print("Historical runner function ASTs, selected settings and inherited bytes match")
    print("PASS: detector source staging checks; no training or inference executed")


if __name__ == "__main__":
    main()
