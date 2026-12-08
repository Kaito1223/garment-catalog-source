# Detector generation source additions

Staged 2026-12-08, only for textile catalog still images and garment props.
This directory is outside the runtime bundle. It accompanies the existing source
closure; it does not assert legal completeness or bitwise reproduction.
No training, inference, model loading, downloads, or publication was performed.

## Exact staged files and inherited source

- `run_iteration.py`: inherited 320-pixel continuation runner.
- `run_detail.py`: direct 512-pixel generation runner.
- `initial.selected.json`, `iteration.selected.json`, `detail.selected.json`:
  clean selections from the corresponding saved training configs and resolved
  `fit/args.yaml`. These are documentation, not new runner config interfaces.
- `check_stage.py`: standard-library-only syntax, scope and source comparison check.
- `README.md`: this input contract and limitations.

The already staged preparation closure is reused, without duplicate or edited app
code. Relative to this directory its exact paths are:

- `../../bundle/garment_app/fit_detector.py`
- `../../bundle/garment_app/export_dataset.py`
- `../../bundle/camou_pipeline/src/camou_pipeline/data.py`
- `../../bundle/camou_pipeline/src/camou_pipeline/schema.py`
- `../../bundle/camou_pipeline/src/camou_pipeline/splitting.py`
- `../../bundle/camou_pipeline/src/camou_pipeline/__init__.py`

`garment_app` is a namespace package in the existing bundle. No package initializer
is needed there. Keep this directory and that bundle together at these relative
locations. The initial stage is implemented by `fit_detector.py`, not root
`train.py`. It fits the local upstream `yolo26n.pt` for five planned epochs,
320 pixels, batch 1, then passes its validation-selected best to iteration.
Iteration plans 12 epochs, 320 pixels, batch 8, with a 900-second stopping estimate.
Detail plans 30 epochs, 512 pixels, batch 8, with a 1800-second stopping estimate;
the inventory reports 15 completed epochs. Each continuation creates a fresh
optimizer, with `resume=False`. Detail's callback checks full-epoch coverage.
The initial helper's separate prediction verification uses `last.pt`; that does
not change the warm-start chain's use of `best.pt`.

## Modifications and execution contract

Both runner headers mark modifications on 2026-12-08. Only source-import locations,
data root/export/prepared locations, initializer location and run root changed.
The functions retain historical behavior apart from the `DatasetConfig` path
expression. Constants, phases, assertions, callbacks, budgets and outputs remain.
Historical style, mutable callback state and typing are retained for source fidelity.

The following environment inputs are mandatory, resolved relative to the caller's
working directory if relative. Nothing defaults to the private workspace:

| Variable | User-owned local input |
| --- | --- |
| `DETECTOR_DATA_ROOT` | Root containing the user's `final_data/` |
| `DETECTOR_EXPORT` | User-created `garment_catalog_export_v1` manifest |
| `DETECTOR_PREPARED` | Complete converter output below that root's `camou_pipeline/artifacts/` |
| `DETECTOR_INITIALIZER` | Existing local preceding stage `.pt` file |
| `DETECTOR_RUN_ROOT` | Existing dedicated directory for fresh per-phase outputs |

Run the continuations using `python run_iteration.py train 8` and
`python run_detail.py train` only when their historical input requirements hold.
Those commands perform training; they were not run during staging. They still
force visible CUDA device 0, require NVIDIA GeForce GTX 1650, and require exactly
768 training and 78 validation images. Detail also requires the historical
initializer SHA-256 encoded in its assertion. That digest identifies a model,
not an image. Arbitrary new-data training requires a separately reviewed change
to those assertions, including detail's coverage arithmetic. No new-data mode
or hardware-portable training behavior is claimed here.

For new catalog data, use the existing `garment_app.fit_detector` prepare/train
CLI with explicit `--root`, `--manifest`, `--output`, local `--weights`, `--device`,
`--prepared`, `--epochs 5`, `--batch 1` and `--validation` as appropriate. Invoke
from the bundle with `camou_pipeline/src` on `PYTHONPATH`. Its preparation path
supports user populations; it does not implement either continuation budget.
Use the module's `--help` to select prepare versus train arguments. All generated
outputs, labels, receipts and checkpoints must stay in the user's private work
area, outside this source staging directory.

## Published input scope

This implements the detector portion of `../../source-release-inputs.md`.
Supply permitted textile catalog stills; no original dataset is provided.
`ExportManifest`, `ExportImage` and `ExportBox` in the inherited export source are
the exact schema, including required annotation association fields. Image paths
must be root-relative under `final_data/`; the loader rejects traversal outside it.
Use native width/height and absolute XYXY boxes, original-file SHA-256 and decoded
RGB SHA-256 (`str(rgb.size).encode() + rgb.tobytes()`). Do not EXIF-transpose pixels.
Provide user-derived IDs, component/group memberships, splits and provenance.
Related views must share a component and split. Train permission equals the train
split; validation selects checkpoints; preparation never materializes test pixels.
The converter rejects duplicated IDs/pixels, component leakage and invalid boxes.

Keep item detection and camouflage namespaces separate. The exact detector class
order is `ITEM_NAMES` in `fit_detector.py`; retain valid item boxes even when
camouflage is null. Supported textile labels are `berezka`, `ttsko`, `vsr93`,
`vsr98`, `emr`; null is not a sixth label. Generate new counts, hashes, memberships
and audit records from the user's data. Canonical export additionally requires
the canonical manifest/annotations schema in `schema.py` and uses the inherited
connected-component and deterministic split implementation. A direct user-created
export can instead satisfy `ExportManifest` without recreating private receipts.

## Actual environment and reproduction limits

Recorded direct run: Python 3.12.1, torch 2.5.1+cu118, ultralytics 8.4.211,
NVIDIA GeForce GTX 1650 / CUDA device 0. The runners' original inline dependency
metadata says torch 2.5.1; it does not specify the recorded CUDA wheel build.
Preparation imports Pillow and pydantic. Their exact detector-run versions are
not established by the reviewed detector configs; classifier pins are not proof
of detector versions. No environment lock, CUDA driver version or wheel retrieval
instructions were reconstructed or tested. All initializers must be acquired
separately as local files; upstream provenance/distribution review remains open.

The selected configs preserve explicit training settings plus relevant resolved
learning-rate, loss and augmentation settings. They are intentionally not complete
copies of all task-irrelevant library defaults. Remaining HSV, translation, scale
and horizontal-flip augmentation is active; this recipe is not unaugmented.
The two continuation validation calls use conf=0.001, iou=0.7, max_det=300,
split=val, half=False, plots=False, workers=0 and verbose=False.

Private historical images, labels, split records, export/prepared manifests,
input hashes, logs, metrics, predictions, audit receipts and intermediate weights
are excluded. The initial upstream weights and both custom warm starts are absent.
Exact final weights cannot be recreated from this staging set: private inputs are
unavailable, stop decisions depend on measured epoch duration, and new data does
not satisfy detail's pinned initializer digest. Runtime weight sanitation source
and distribution clearance remain separate unresolved inventory items. The
existing runtime detector verification is not a new verification of this recipe.

## Non-executing checks

Run `python check_stage.py` here. It compiles Python in memory without imports or
bytecode output, parses selected JSON, checks the exact file allowlist and scans
for host paths, payloads and unapproved 64-hex identities. It also checks inherited
source presence and syntax. Optional `--workspace` accepts a local workspace root
for AST comparison of historical runner functions and selected settings against
the original configs/args. It never writes original files or prints private input
contents. This is a bounded exclusion check, not a proof that every possible
secret is absent. No training or inference check is part of this source-only gate.
