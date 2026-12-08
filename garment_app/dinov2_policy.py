"""Optional operator policy, independent of the audited DINOv2 checkpoint."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from garment_app.fit_pattern import PatternError


@dataclass(frozen=True, slots=True)
class DinoPolicy:
    """Accept only when both top softmax score and top-two margin meet minima."""

    min_score: float
    min_margin: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) and 0 <= value <= 1
                   for value in (self.min_score, self.min_margin)):
            raise PatternError("DINOv2 score and margin minima must be finite values in [0, 1]")

    @classmethod
    def configured(cls) -> DinoPolicy | None:
        """Unset means argmax; partial, empty or invalid configuration is an error."""
        score = os.environ.get("GARMENT_DINOV2_MIN_SCORE")
        margin = os.environ.get("GARMENT_DINOV2_MIN_MARGIN")
        if score is None and margin is None:
            return None
        if score is None or margin is None:
            raise PatternError("Set both GARMENT_DINOV2_MIN_SCORE and GARMENT_DINOV2_MIN_MARGIN")
        try:
            return cls(float(score), float(margin))
        except ValueError as error:
            raise PatternError("Invalid DINOv2 score/margin policy configuration") from error
