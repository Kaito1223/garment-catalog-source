"""Frozen file and inference boundary contracts; coordinates are absolute XYXY."""

from pathlib import Path
from typing import Final, Literal, NewType

from pydantic import BaseModel, ConfigDict, Field, model_validator

ImageId = NewType("ImageId", str)
PatternLabel = Literal["berezka", "ttsko", "vsr93", "vsr98", "emr"]
Camo = Literal[PatternLabel, "unspecified"]
AnnotationLabel = Literal[Camo, "plain_clothing"]
Split = Literal["train", "validation", "test"]
Category = Literal[
    "helmet",
    "hat",
    "balaclava",
    "vest",
    "chest rig",
    "jacket",
    "shirt",
    "trousers",
    "backpack",
    "pouch",
    "cover",
    "other_military_item",
    "unknown",
]
CLASSES: Final = ("berezka", "ttsko", "vsr93", "vsr98", "emr")


class Frozen(BaseModel):
    """Common immutable boundary model."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Box(Frozen):
    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def positive_area(self) -> "Box":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise InvalidBox(self)
        return self


class InvalidBox(ValueError):
    def __init__(self, box: Box) -> None:
        super().__init__(f"Non-positive box: {box}")


class Annotation(Frozen):
    object_id: int
    bbox: tuple[float, float, float, float]
    item_category: Category
    camouflage_label: AnnotationLabel
    confidence: Literal["low", "medium", "high"]
    evidence: str = ""
    alternative_label_if_ambiguous: AnnotationLabel = "unspecified"
    review_status: str = ""


class AnnotatedImage(Frozen):
    image_id: str
    image: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    annotations: tuple[Annotation, ...]


class Batch(Frozen):
    model_config = ConfigDict(frozen=True, extra="ignore")
    images: tuple[AnnotatedImage, ...]


class Source(Frozen):
    model_config = ConfigDict(frozen=True, extra="ignore")
    sha256: str
    pixel_sha256: str
    source_groups: tuple[str, ...] = ()
    split_group: str
    images: tuple[str, ...]
    annotations: tuple[str, ...]


class Manifest(Frozen):
    model_config = ConfigDict(frozen=True, extra="ignore")
    images: tuple[Source, ...]


class Reference(Frozen):
    box: Box
    category: Category
    camo: AnnotationLabel
    eligible: bool
    exclusion: str | None

    @property
    def pattern_target(self) -> PatternLabel | None:
        match self.camo:
            case "plain_clothing" | "unspecified":
                return None
            case label:
                return label if self.eligible else None


class Sample(Frozen):
    id: ImageId
    image: Path
    width: int
    height: int
    component: str
    split: Split
    references: tuple[Reference, ...]


class Prepared(Frozen):
    manifest_sha256: str
    seed: int
    samples: tuple[Sample, ...]
    frozen_test_ids: tuple[ImageId, ...]


class ImageInput(Frozen):
    """Only information passed to detection: no labels or provenance."""

    id: ImageId
    image: Path


class Classification(Frozen):
    camo: Camo
    scores: tuple[float, float, float, float, float]
    top_score: float
    margin: float
    rejection_reason: str | None


class Detection(Frozen):
    box: Box
    category: Category
    phrase: str
    score: float
    classification: Classification | None = None


class Prediction(Frozen):
    id: ImageId
    detections: tuple[Detection, ...]


class OraclePrediction(Frozen):
    id: ImageId
    reference_index: int
    classification: Classification
