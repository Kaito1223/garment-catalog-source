# Six-label DINOv2 generation source

This directory records the refit and paired validation code; it does not
include private historical inputs or promise exact replay. See `protocol.json`
for the frozen recipe. The old five-label recipe remains documented separately.

- **Data:** Provide a catalog export you are authorized to use. The standalone
  runner accepts `catalog_export.py`'s `Export` schema and an explicit SHA-256
  of your manifest. Keep every connected group, repeated image and related view
  in one split. Use native RGB and original XYXY boxes. Exclude null targets;
  `plain_clothing` is the sixth supervised class, not an abstention.
- **Initializer:** Obtain `config.json` and `model.safetensors` from the official
  [DINOv2-small revision](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056).
  Verify the SHA-256 pins in `protocol.json`. The historical `refit.py` expects
  those local files at its `OFFICIAL` path; it runs offline and does not fetch.
- **Output and device:** In a separate writable recipe copy, make only the
  intended CUDA device visible. Use `python runner.py audit EXPORT SHA256`
  before `python runner.py fit EXPORT SHA256 RUN --gpu-handover`. The historical
  runner uses a fresh `runs/RUN` beside its scripts and does not train on CPU.
  Keep that directory private. `paired-val` is an optional historical CPU
  comparison requiring the separately acquired prior classifier.

For `canonical-*`, the historical adapter expects its original relative source
layout, a generated canonical manifest and matching audit records, and pinned
support counts. Those inputs were not published; use the explicit export mode
for new data. The refit uses whole and central 60% views, a frozen prefix,
trainable tail blocks and final norm, and a new six-way head. Sealing verifies
reload and CPU parity. This generation recipe was not run as part of release QA.
