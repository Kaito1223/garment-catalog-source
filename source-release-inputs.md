# Model generation inputs for the textile catalog release

This describes the generation inputs for v1.3.0. No original photos, annotations,
split membership or private checkpoints are included. The ten-file DINOv2 seal
is retained intact, including its aggregate training and verification metadata.

## User-supplied data

Use catalog stills you have permission to use. The preparation interface is the
catalog manifest defined in `garment_app/catalog_export_contract.py` and
consumed by `garment_app/fit_detector.py`; the classifier also accepts the
explicit crop schema defined in `training/classifier/catalog-six/catalog_export.py`.

- Record root-relative image paths, file and decoded RGB SHA-256 values, native
  width and height, source group, split, and that image's native absolute
  XYXY boxes. Keep all related views in the same source group and split.
- Give boxes their canonical item label and, when supported, one of `berezka`,
  `ttsko`, `vsr93`, `vsr98`, `emr`, or `plain_clothing`. Null excludes a box
  from classifier supervision; it is not Plain clothing. Keep valid item boxes
  for detector training. Decode native RGB without EXIF transposition, and crop
  by floor-left/top and ceil-right/bottom. Preserve annotation identities.
- Derive the new dataset's counts, split provenance, hashes, class supports,
  and group weights from that manifest. Use only permitted training rows for
  fitting and use validation for selection where the historical detector recipe
  selects a checkpoint. Do not copy private fold membership or audit receipts.

## Initializers and execution

| Model | Initializer and progression |
| --- | --- |
| YOLO detector | Start from upstream `yolo26n.pt`, then follow the inherited initial, 320-pixel and 512-pixel detail stages. Use the resulting **unsanitized detail best** for the [v1.3.0 continuation](training/detector/catalog-six.md), with a fresh optimizer. The prior sanitized serving checkpoint is not a verified substitute for that initializer. |
| DINOv2 classifier | Start from the official DINOv2-small snapshot, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. The [six-label refit](training/classifier/catalog-six/README.md) starts from that encoder and a fresh head, not an earlier fitted classifier. |

Use separate, user-owned data and output locations; the recipes specify their
initializer and device inputs. Exact training replay was not verified: private
input records are excluded, and detector stopping depends on measured time.
The serving loader recognizes the released seal, not arbitrary future refits.
