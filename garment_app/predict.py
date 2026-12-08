"""Offline, CPU-only catalog prediction from explicit local candidate artifacts."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from collections.abc import Iterable
from pathlib import Path
from typing import Final, Protocol, TYPE_CHECKING

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

from PIL import Image
from torch import Tensor

if TYPE_CHECKING:
    from ultralytics.engine.predictor import BasePredictor
    from ultralytics.engine.results import Results

from garment_app.fit_detector import ITEM_NAMES
from garment_app.fit_pattern import PatternError
from garment_app.dinov2_policy import DinoPolicy
from garment_app.pattern_runtime import Classifier, load_classifier
from garment_app.web import Detection

NOTICE: Final = (
    "Provisional catalog candidate; pending independent semantic review. "
    "Pattern scores are not calibrated probabilities. Crop-grounded explanation "
    "unavailable; no verified visual cues established."
)


def validate_min_pattern_score(min_pattern_score: float) -> None:
    if not math.isfinite(min_pattern_score) or not 0 <= min_pattern_score <= 1:
        raise PatternError("min_pattern_score must be finite and in [0, 1]")


class Detector(Protocol):
    predictor: BasePredictor | None

    def predict(self, *, source: Image.Image, device: str, imgsz: int,
                conf: float, max_det: int, save: bool,
                verbose: bool) -> Iterable[Results | Tensor]: ...


@dataclass(frozen=True, slots=True)
class Predictor:
    detector: Detector
    classifier: Classifier

    def __call__(self, image: Image.Image, *, min_pattern_score: float = 0.0) -> tuple[Detection, ...]:
        """Apply an additional confidence floor for both ResNet and DINOv2.

        Existing classifier abstentions remain final; scores are not calibrated.
        Preserve native metadata-free RGB and detector XYXY for crop and display.
        """
        validate_min_pattern_score(min_pattern_score)
        from ultralytics.engine.results import Results

        if image.mode != "RGB" or image.getexif():
            raise PatternError("Predictor requires metadata-free native RGB")
        try:
            result = next(iter(self.detector.predict(source=image, device="cpu", imgsz=320,
                                           conf=0.25, max_det=100, save=False,
                                           verbose=False)))
        finally:
            self.detector.predictor = None
        if not isinstance(result, Results):
            raise PatternError("Detector must return detection Results")
        if result.orig_shape != (image.height, image.width):
            raise PatternError("Detector native image shape mismatch")
        detections = []
        if result.boxes is None:
            return ()
        for coordinates, category in zip(result.boxes.xyxy.tolist(),
                                         result.boxes.cls.tolist(), strict=True):
            x1, y1, x2, y2 = coordinates
            if not (all(math.isfinite(v) for v in coordinates)
                    and 0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height
                    and category.is_integer() and 0 <= category < len(ITEM_NAMES)):
                raise PatternError("Detector returned invalid native XYXY or category")
            with image.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))) as crop:
                prediction = self.classifier.predict(crop)
                pattern = prediction["label"]
                if min_pattern_score > 0 and pattern is not None:
                    confidence = prediction["confidence"]
                    if not isinstance(confidence, (int, float)):
                        raise PatternError("Classifier confidence must be numeric")
                    if confidence < min_pattern_score:
                        pattern = None
            explanation = NOTICE
            if pattern is None:
                explanation += (" Pattern unsure: acceptance policy not met; low evidence "
                                "does not prove the pattern is outside the database.")
            detections.append(Detection.model_validate({
                "item": ITEM_NAMES[int(category)], "pattern": pattern,
                "box": coordinates, "explanation": explanation,
            }))
        return tuple(detections)


def load_predictor(detector: Path, pattern_artifact: Path,
                   policy: DinoPolicy | None = None) -> Predictor:
    """Reject absent local weights before invoking model loaders; never download."""
    checkpoint = detector.resolve(strict=True)
    if not checkpoint.is_file() or checkpoint.suffix != ".pt":
        raise PatternError("Existing local detector .pt checkpoint required")
    artifact = pattern_artifact.resolve(strict=True)
    classifier = load_classifier(artifact, policy)
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO

    model = YOLO(str(checkpoint), task="detect")
    model.to("cpu")
    if model.names != dict(enumerate(ITEM_NAMES)):
        raise PatternError("Unsupported detector label order")
    return Predictor(model, classifier)
