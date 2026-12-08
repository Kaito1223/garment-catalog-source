# Model generation inputs for the textile catalog release

This is a local release-preparation document, not a runnable recipe. No original
photos, annotations, split membership, private checkpoints, or training outputs
are included. A separate public source release must not link to this workspace.

## User-supplied data

Use catalog stills you have permission to use. The preparation interface is the
`garment_catalog_export_v1` manifest consumed by `garment_app/fit_detector.py`
and the classifier crop preparation. The schema and field semantics are in
`garment_app/export_dataset.py` and `garment_app/README.md` in the workspace.

- Record root-relative image paths, file and decoded RGB SHA-256 values, native
  width and height, source group, split, and that image's native absolute
  XYXY boxes. Keep all related views in the same source group and split.
- Give boxes their canonical item label and, when supported, one of `berezka`,
  `ttsko`, `vsr93`, `vsr98`, or `emr`. A null camouflage label is not a sixth
  class. Keep valid item boxes for the detector even when pattern supervision is
  excluded. Preserve annotation identities needed by the export schema.
- Derive the new dataset's counts, split provenance, hashes, class supports,
  and group weights from that manifest. Use only permitted training rows for
  fitting and use validation for selection where the historical detector recipe
  selects a checkpoint. Do not copy private fold membership or audit receipts.

## Initializers and execution

| Model | Initializer and progression |
| --- | --- |
| YOLO detector | Start from the upstream `yolo26n.pt`. The observed detector used an initial fit, then a 320-pixel continuation and a 512-pixel continuation. The latter stages warm-start the preceding model with fresh optimizers. The two intermediate custom checkpoints are not release assets. Their generation stages and explicit settings need a portable recipe. |
| DINOv2 classifier | Start from the official DINOv2-small snapshot, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. The final refit starts from the upstream encoder and a fresh five-class head, not an earlier fitted classifier. Retain the whole/center views and use the trainable tail blocks, final norm, class order, and weighting of the historical recipe. |

The portable entry points still need explicit data root, initializer, output,
and device inputs. For the classifier, the historical audit relies on private
fold and out-of-fold evidence; a new-data mode must validate its own inputs,
not silently bypass the historical checks. Report exact replay as unverified:
private input records are excluded, historical detector stopping was time-based,
and the saved classifier refit script was edited after the recorded run.
