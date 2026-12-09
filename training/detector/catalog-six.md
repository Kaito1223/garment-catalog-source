# v1.3.0 detector continuation

The 12 item classes are unchanged. The six-label export affects the selected
training population, not the detector head. For a six-label export, use
`python -m garment_app.stage_catalog_detector --root ROOT --manifest EXPORT
--legacy-audit LEGACY_AUDIT --output PREPARED` with `camou_pipeline/src` on
`PYTHONPATH`. The audit must match your export; do not bypass the preflight.
Keep prepared files, audits and outputs private.
The preceding stages in [README.md](README.md) describe how the unsanitized
detail `fit/weights/best.pt` was produced; use the raw output, not the sanitized
serving copy. Load it as a local YOLO detector with a fresh optimizer.

Selected arguments from the executed continuation, not the earlier preflight:

```text
epochs=12 patience=0 imgsz=512 batch=4 nbs=64 workers=0 device=0
resume=False pretrained=True fraction=1.0 single_cls=False rect=False
compile=False amp=False seed=42 deterministic=True cache=False
val=True save=True save_period=-1 plots=False optimizer=SGD
lr0=.001 lrf=.1 cos_lr=False warmup_epochs=0 momentum=.937 weight_decay=.0005
hsv_h=0 hsv_s=.1 hsv_v=.1 translate=.05 scale=.15 fliplr=.5 flipud=0
degrees=0 shear=0 perspective=0 bgr=0 mosaic=0 mixup=0 cutmix=0
copy_paste=0 close_mosaic=0 multi_scale=0 conf=.001 iou=.7 max_det=300
```

The recorded environment was torch 2.5.1+cu118 and Ultralytics 8.4.211.
Provide a local trusted initializer, a prepared dataset YAML, an explicit CUDA
device, and a fresh output directory (`name=fit`, `exist_ok=False`). Verify
that each split's loader contains exactly the prepared items, the training
loader retains its final partial batch, and every epoch covers every batch.
Abort on batch reduction, NaN recovery, nonfinite loss or sampled free CUDA
memory below 768 MiB. After a saved complete epoch, stop if elapsed seconds
plus 1.15 times mean seconds per completed epoch would exceed 2,370 seconds;
otherwise continue up to 12 epochs. Exact replay was not verified.

The distributed checkpoint removes trainer, optimizer and provenance state and
machine-local model attributes; it retains the inference model and its tensors.
The released file is a serving checkpoint, not a raw continuation checkpoint.
