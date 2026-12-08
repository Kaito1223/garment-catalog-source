# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""2026-12-08: stage an explicit source allowlist; never import recipe modules.

Run with the existing package Python from the original workspace root.
This local staging utility requires that workspace; it is not a fitting command.
"""

import hashlib
import json
from pathlib import Path


def main() -> None:
    root = Path.cwd()
    output = Path(__file__).resolve().parent
    artifacts = "camou_pipeline/artifacts/"
    paths = [
        *(artifacts + "garment_pattern_dinov2_web_20261208/" + name
          for name in ("refit.py", "inference.py", "config.json", "requirements.txt")),
        *(artifacts + "garment_pattern_deeper_encoder_20261208/" + name
          for name in ("prepare.py", "train.py")),
        *(artifacts + "garment_pattern_dinov2_grouped_cv_20261208/" + name
          for name in ("runner.py", "tail.py")),
        *("garment_app/" + name for name in (
            "fit_pattern.py", "fit_pattern_balanced.py", "fit_pattern_cli.py",
            "export_dataset.py", "pattern_feedback.py", "review_feedback.py")),
        *("camou_pipeline/src/camou_pipeline/" + name for name in (
            "__init__.py", "data.py", "schema.py", "splitting.py")),
    ]
    records = []
    for relative in paths:
        source = root / relative
        content = source.read_bytes()
        target = output / "historical" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
        records.append({"path": "historical/" + relative,
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "modifications": "none; byte-for-byte retained source"})
    protocol = json.loads((root / artifacts / "garment_pattern_dinov2_web_20261208/protocol.json").read_text())
    matches = {}
    for name in ("prepare.py", "train.py"):
        path = root / artifacts / "garment_pattern_deeper_encoder_20261208" / name
        current = hashlib.sha256(path.read_bytes()).hexdigest()
        recorded = protocol["prior_script_hashes"][name]
        matches[name] = {"retained_sha256": current, "recorded_prior_sha256": recorded,
                         "matches_recorded_prior": current == recorded}
    result = {"staged_date": "2026-12-08", "scope": "textile catalog stills only",
              "files": records, "final_refit_prior_source_evidence": matches,
              "executed_refit_source": "unavailable; retained refit.py is post-run",
              "private_receipts_copied": False}
    with (output / "source-manifest.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(f"Staged {len(records)} explicitly selected source/config files.")


if __name__ == "__main__":
    main()
