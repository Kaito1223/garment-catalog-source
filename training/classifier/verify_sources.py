# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""2026-12-08: verify source staging without importing or executing a recipe.

Run with existing Python from the original workspace root. Reads staged sources
and original allowlisted sources to compare their bytes.
"""

import ast
import hashlib
import json
import re
from pathlib import Path


def main() -> None:
    base = Path(__file__).resolve().parent
    manifest = json.loads((base / "source-manifest.json").read_text())
    files = [p for p in base.rglob("*") if p.is_file()]
    expected = {r["path"] for r in manifest["files"]} | {
        "README.md", "selected-settings.json", "source-manifest.json",
        "stage_sources.py", "verify_sources.py",
    }
    assert {p.relative_to(base).as_posix() for p in files} == expected
    trees = {p: ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
             for p in files if p.suffix == ".py"}
    for path, tree in trees.items():
        compile(tree, str(path), "exec")
    for path in files:
        assert path.suffix in {".py", ".json", ".md", ".txt"}
        text = path.read_text(encoding="utf-8-sig")
        if path != Path(__file__).resolve():
            assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]|/Users/|/home/|BEGIN .*PRIVATE KEY", text), path
        if path.suffix == ".json":
            json.loads(text)
    for record in manifest["files"]:
        content = (base / record["path"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == record["sha256"]
        original = Path.cwd() / record["path"].removeprefix("historical/")
        assert original.read_bytes() == content
    historical = base / "historical"
    modules = set()
    for path in trees:
        if not path.is_relative_to(historical):
            continue
        relative = path.relative_to(historical).as_posix()
        if relative.startswith("garment_app/"):
            modules.add(relative[:-3].replace("/", "."))
        elif relative.startswith("camou_pipeline/src/"):
            module = relative.removeprefix("camou_pipeline/src/")[:-3].replace("/", ".")
            modules.add(module.removesuffix(".__init__"))
        else:
            modules.add(path.stem)
        hashes = set(re.findall(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", path.read_text()))
        assert hashes <= {"ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"}
    local = {"garment_app", "camou_pipeline", "prepare", "train", "runner", "tail", "inference"}
    imports = [node.module for tree in trees.values() for node in ast.walk(tree)
               if isinstance(node, ast.ImportFrom) and node.module
               and node.module.split(".")[0] in local]
    assert all(module in modules for module in imports)
    assert {"prepare", "train", "runner", "tail", "inference"} <= modules
    assert all(v["matches_recorded_prior"] for v in manifest["final_refit_prior_source_evidence"].values())
    sizes = {p.relative_to(base).as_posix(): sum(bool(s.strip()) and not s.lstrip().startswith("#")
             for s in p.read_text(encoding="utf-8-sig").splitlines()) for p in trees}
    print(json.dumps({"files": len(files), "python_sources_compiled_without_import": len(trees),
        "json_parsed": sum(p.suffix == ".json" for p in files),
        "local_from_imports_resolved": len(imports), "source_hashes_match_originals": True,
        "payload_check": "explicit source/config allowlist only; no binary or populated data files",
        "historical_python_literal_hashes": "official initializer only",
        "machine_absolute_paths": False, "largest_python_pure_lines": max(sizes.values()),
        "fit_or_model_import_executed": False}, indent=2))


if __name__ == "__main__":
    main()
