# Garment Catalog Preview — source release

University coursework demo for classifying camouflage patterns on visible
garments in catalog product photos. Predictions are provisional. The running
demo is invite-only; this repository contains its source and serving weights.

The app is licensed under GNU AGPL version 3 ([LICENSE](LICENSE)). See
[NOTICE.md](NOTICE.md) for Ultralytics YOLO and Meta DINOv2 attribution.

Use Python 3.12. On Linux, install the system packages in `packages.txt`,
then run these commands from the repository root in an isolated environment:

```text
python -m pip install -r garment_app/requirements.txt
python -m streamlit run garment_app/streamlit_app.py --server.address 127.0.0.1
```

The default model paths contain the sanitized serving detector and the
intact, sealed six-label DINOv2 classifier, including Plain clothing. The [training](training/) material records the
retained generation sources, settings, and upstream initializers. Original
dataset files, historical audit records, and intermediate checkpoints are
not distributed. Exact training replay was not verified. See the
[input contract](source-release-inputs.md) for details.

The app's [source offer](https://github.com/Kaito1223/garment-catalog-source/archive/refs/tags/v1.3.0.zip)
points to the versioned `v1.3.0` archive. Set **Minimum
pattern score** before selecting **Analyze photo**. Higher values allow more
results to show **Unsure**; this does not prove a pattern is outside the database.

Uploads up to 24 megapixels and 12,288 pixels per side are accepted within the 8 MiB file limit. Large photos are resized for analysis; their coordinates refer to the resized photo.
