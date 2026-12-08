"""Fresh, consent-checked feedback handoff to offline pattern training.

Fit opts in with FeedbackSettings. Call select_feedback_crops immediately before
training, then append results ONLY to train crops. Never cache returned paths
across consent changes. Export is regenerated with canonical split seed 42.
"""

from pathlib import Path
from typing import TYPE_CHECKING
import hashlib

from PIL import Image

from camou_pipeline.schema import CLASSES, Frozen
from garment_app.export_dataset import ExportManifest
from garment_app.review_feedback import Dataset, FeedbackError, export

if TYPE_CHECKING:
    from garment_app.fit_pattern import Crop


class FeedbackSettings(Frozen):
    store: Path
    version: str


class FeedbackReceipt(Frozen):
    version: str
    export_sha256: str
    exported_count: int
    train_count: int


def training_feedback(
    root: Path, manifest: ExportManifest, settings: FeedbackSettings,
) -> tuple[list["Crop"], FeedbackReceipt]:
    """Bind fresh reviewed train crops to the same canonical export and split seed."""
    canonical_hash = hashlib.sha256((root / "final_data/manifest.json").read_bytes()).hexdigest()
    if manifest.seed != 42 or manifest.manifest_sha256 != canonical_hash:
        raise FeedbackError("Feedback requires matching canonical manifest and split seed 42")
    crops = select_feedback_crops(settings.store, root, settings.version)
    payload = (settings.store / "exports" / f"{settings.version}.json").read_bytes()
    dataset = Dataset.model_validate_json(payload)
    return crops, FeedbackReceipt(
        version=settings.version, export_sha256=hashlib.sha256(payload).hexdigest(),
        exported_count=len(dataset.rows), train_count=len(crops),
    )


def select_feedback_crops(store: Path, root: Path, version: str) -> list["Crop"]:
    """Return fit_pattern.Crop values only after fresh canonical/consent checks."""
    from garment_app.fit_pattern import Crop

    dataset = export(store, root, version)
    crops = []
    for row in dataset.rows:
        label = row.review.decision.pattern
        if label not in CLASSES:
            continue
        path = (store / "exports" / row.crop).resolve()
        with Image.open(path) as image:
            width, height = image.size
        crops.append(Crop(image=path, bbox=(0, 0, width, height), label=CLASSES.index(label)))
    return crops
