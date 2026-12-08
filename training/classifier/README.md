# DINOv2 classifier generation source candidate

Created 2026-12-08. Scope: textile catalog stills only. This is local source
staging, not a publication, completed portable training mode, or claim of exact
reproduction. No fit was performed. No weights or dataset records are included.

Selection follows `../../source-release-inventory.md` (classifier generation and
payload boundaries) and `../../source-release-inputs.md` (user-owned inputs).
Those sibling documents remain local review evidence and were not modified.

`historical/` preserves the workspace layout and the selected files byte for
byte. `source-manifest.json` records their source SHA-256 values and the hash
comparison described below. `selected-settings.json` is a clean, descriptive
transcription of the final refit settings, not a config consumed by the retained
scripts. Historical constants and assertions remain in those scripts. Newly
authored staging/configuration/documentation files are dated 2026-12-08; no
historical Python file was modified. Do not infer the executed refit version
from a copy date.

The direct generator is
`historical/camou_pipeline/artifacts/garment_pattern_dinov2_web_20261208/refit.py`.
It imports its `inference.py`, dynamically imports deeper `prepare.py` and
`train.py`, and changes `prepare.OUT`. Preparation imports grouped-DINO `runner`
for `pixels` and `sha`; training imports grouped-DINO `tail.pooled`. Full runner
and tail files are retained to preserve their import semantics. They import
`garment_app.fit_pattern_balanced`, which is included here in addition to the
earlier serving closure. The crop/export/feedback sources and package
data/schema/splitting modules complete their local import closure, including
the deferred `fit_pattern_cli` import. `garment_app` is a namespace package.
Feedback and earlier ResNet fitting implementations are import dependencies;
their presence does not establish that the final refit used feedback or a
ResNet initializer. Earlier CV, fusion, and group-balanced experiment runners
are not called to fit the final model and are not staged.

The historical layout expects a root working directory with `garment_app` and
`camou_pipeline/src` on the Python import path. It expects relative artifact
directories as coded. It has no portable initializer/data/output/device CLI.
Do not run it in this candidate directory: it would write training artifacts
beside these sources. No fitting command is offered as a verified portable
entry point. `stage_sources.py` is an allowlisted local source-copy utility;
it imports no training module and refuses to overwrite staged files.

The retained `prepare.py` and `train.py` hashes match both `source_hashes` and
`prior_script_hashes` recorded in the final refit protocol. The comparison uses
only source files and selected protocol fields; the protocol is not copied.
The retained `refit.py` SHA-256 is
`53280cd7e859e1461a5204aac7da96040d628cf3da8be96fb4a38cebc0340c8c`.
The historical `REPORT.md:7` explicitly records post-run dynamic-import and
type-narrowing edits. The final protocol has no digest of executed `refit.py`.
No pre-edit snapshot is established by this staging. Matches for inherited
sources do not prove byte-identical executed refit source or successful replay.

The final refit starts from the official DINOv2-small encoder and a fresh head.
The whole encoder initializer is a separate user-supplied binary input; no
earlier fitted fold, group-balanced, fusion, or ResNet checkpoint is needed as
a warm start. Supply an authorized local snapshot at the revision and expected
weight identity recorded in the selected settings, together with `config.json`.
No download, availability check, or redistribution permission check occurred.

`historical/.../requirements.txt` records the generation versions verbatim:
torch 2.5.1+cu118, torchvision 0.20.1+cu118, transformers 4.44.2, Pillow 13.0.0,
pydantic 2.11.7, safetensors 0.4.5, numpy 2.0.0. Python 3.12 or later is required
by the retained sources. These are historical pins, not a verified installation
recipe on another machine. CUDA is hardcoded; a CPU/device adaptation has not
been implemented or verified. No new library API or network lookup was needed.

## Input contracts and unresolved portability gaps

Supply your own permitted still images and annotations. The executable schema
definitions are `garment_app/export_dataset.py:ExportManifest`, `ExportImage`,
and `ExportBox`, and `camou_pipeline/src/camou_pipeline/schema.py`. Paths below
refer to the corresponding copies under `historical/`. No populated example
manifest, dummy receipt, or substitute historical result is provided.

- Export header: schema version `garment_catalog_export_v1`, catalog scope,
  review status, canonical manifest SHA-256, seed, and ordered image records.
- Image fields: id, root-relative image path, file SHA-256, decoded RGB SHA-256,
  native width/height, component, train/validation/test split, training permission,
  source index, and ordered boxes. `listed_path` confines paths to the supplied
  root's `final_data/`. RGB identity includes dimensions:
  `SHA256(str(RGB.size).encode() + RGB.tobytes())`.
- Box fields: native absolute XYXY, item vocabulary, camouflage label or null,
  exclusion reason, evidence, confidence, review status, annotation path,
  record/annotation indices, and object id. Only eligible TRAIN named boxes
  enter this refit. Five-class order is fixed in the selected settings; null is
  not a sixth class. Whole/center views are derived from the native floor/ceil
  crop without EXIF transpose.
- If using the canonical exporter, supply its own `Manifest`/`Source` and
  `Batch`/`AnnotatedImage`/`Annotation` records as defined in the package schema.
  Preserve related source groups and duplicate pixels across split assignment;
  generate identities and hashes from your own data, never historical rows.

The retained historical audit additionally requires the following excluded
inputs. These are exact execution dependencies, not release assets:

- `garment_export/manifest.json` and the matching `final_data/manifest.json`;
  TRAIN image bytes and decoded RGB fingerprints must match that export.
- Group-balanced `verification.json` with `hashes["folds.json"]` and
  `hashes["oof.pt"]`; the corresponding `folds.json` and `oof.pt`; and
  grouped-DINO `folds.json` with byte-identical content. Fold records contain
  ordered `rows` with image, bbox, integer label, component and fold 0..2.
  The audit checks exact crop equality and component/id/pixel split and fold
  disjointness. Do not fabricate an OOF receipt to satisfy these assertions.
- Deeper `protocol.json` read and copied/updated by the final refit; deeper
  `results.json["labels"]` supplies metadata label order. Neither raw file is
  included. The selected settings explicitly omit inherited OOF gates and CV
  fallback text that do not describe the final-refit loop.
- Historical population assertions require exactly 1611 rows. Metadata also
  uses `Literal[1611]`. Merely changing paths cannot enable another population.

A portable new-data mode is not completed here. It must take explicit root,
export, local initializer, new output and device inputs; validate the supplied
schema, geometry, byte/RGB identity and component/id/pixel separation; derive
population and group/class weights from eligible TRAIN rows; replace historical
fold/OOF prerequisites with independently generated user-data audits; take label
order from schema/config; and version metadata to represent the actual row count.
That is a distinct audited implementation, not permission to disable historical
assertions. No claim is made that arbitrary user-owned receipts can satisfy the
unchanged historical mode.

Caches, fold assignments, OOF predictions, provenance rows, per-image hashes,
verification tensors, model binaries, raw results, uploads and feedback payloads
are excluded. The code names these files and would generate some of them in a
future fit; filenames and schema fields are not supplied payloads. Treat future
`prefix_before_block9.pt`, `verification_reference.pt`, folds and provenance as
private outputs. Only source/configuration SHA-256 identities and the public
initializer identity appear in this source selection.

Verification is static: parse/compile source in memory without importing it,
parse settings JSON, check the selected local import closure, compare copied
bytes to the explicit allowlist, and reject binary/data payloads and local
absolute paths. This establishes source staging hygiene, not execution parity,
successful installation, model quality, or exact reproduction. Historical
implementation style and assertions are intentionally preserved rather than
refactored during source archival. `verify_sources.py` repeats these checks with
the existing Python when run from the original workspace root; it requires the
allowlisted originals for byte comparison. It is local staging verification,
not an installed-package test or a model parity test.
