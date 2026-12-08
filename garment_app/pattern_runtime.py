"""Select an explicit local classifier contract without model fallback."""

import json
from enum import StrEnum
from pathlib import Path
from typing import Protocol, assert_never

from PIL import Image

from garment_app.fit_pattern import JSON, PatternError
from garment_app.dinov2_policy import DinoPolicy


class Classifier(Protocol):
    def predict(self, crop: Image.Image) -> dict[str, JSON]: ...


class Schema(StrEnum):
    RESNET = "garment_pattern_resnet18_v1"
    DINOV2 = "1"


def load_classifier(artifact: Path, policy: DinoPolicy | None = None) -> Classifier:
    """Dispatch by metadata schema; missing or unsupported artifacts fail closed."""
    schema = json.loads((artifact / "metadata.json").read_bytes()).get("schema_version")
    try:
        version = Schema(str(schema))
    except ValueError as error:
        raise PatternError(f"Unsupported classifier schema: {schema!r}") from error
    match version:
        case Schema.RESNET:
            from garment_app.fit_pattern import load_classifier as load_resnet

            return load_resnet(artifact)
        case Schema.DINOV2:
            from garment_app.dinov2_runtime import load_classifier as load_dinov2

            return load_dinov2(artifact, policy)
        case unreachable:
            assert_never(unreachable)
