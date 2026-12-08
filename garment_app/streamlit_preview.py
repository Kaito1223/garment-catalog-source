"""Transient catalog upload boundary and serialized shared CPU inference."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Final, Protocol

from PIL import Image, ImageDraw

from garment_app.web import APIError, Detection, WebConfig, native_image_open
from garment_app.dinov2_policy import DinoPolicy
from garment_app.predict import validate_min_pattern_score

ROOT: Final = Path(__file__).resolve().parents[1]
LIMITS: Final = WebConfig()
OVERLAY_INK: Final = "black"
OVERLAY_PAPER: Final = "white"
OVERLAY_STROKE: Final = 3
OVERLAY_FONT: Final = 18
OVERLAY_PAD: Final = 4


@dataclass(frozen=True, slots=True)
class Artifacts:
    detector: Path
    pattern: Path
    policy: DinoPolicy | None = None

    @classmethod
    def configured(cls) -> Artifacts:
        """Resolve operator paths against the bundle root, never the upload."""
        return cls(
            (ROOT / os.environ.get("GARMENT_DETECTOR_PATH", "camou_pipeline/artifacts/"
             "garment_detector_detail_20261208/train_512_b8/fit/weights/best.pt")).resolve(),
            (ROOT / os.environ.get("GARMENT_PATTERN_ARTIFACT", "camou_pipeline/artifacts/"
              "garment_pattern_dinov2_web_20261208")).resolve(),
            DinoPolicy.configured(),
        )


def decode_upload(raw: bytes) -> Image.Image:
    """Mirror web.py native decode without creating its retained feedback state."""
    if not 0 < len(raw) <= LIMITS.max_upload:
        raise APIError(413, "Choose a nonempty image no larger than 8 MiB.")
    try:
        # Keep Pillow's decoder: Ultralytics later patches Image.open globally.
        with native_image_open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as source:
            width, height = source.size
            if max(width, height) > LIMITS.max_dimension or width * height > LIMITS.max_pixels:
                raise APIError(413, "Image exceeds 8 million pixels or 8192 pixels per side.")
            if getattr(source, "n_frames", 1) != 1:
                raise APIError(400, "Choose a still image; animated images are unsupported.")
            with source.convert("RGB") as rgb:
                return Image.frombytes("RGB", source.size, rgb.tobytes())
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise APIError(400, "Cannot decode this image. Choose a valid JPEG, PNG or still WebP.") from error


class ScorePredictor(Protocol):
    def __call__(self, image: Image.Image, *, min_pattern_score: float = 0.0) -> Sequence[Detection]: ...


@dataclass(frozen=True, slots=True)
class SharedPredictor:
    """Own the mutable model lock; never store inputs or outputs on this resource."""

    predict: ScorePredictor
    lock: Lock = field(default_factory=Lock)

    def __call__(self, image: Image.Image, *, min_pattern_score: float = 0.0) -> tuple[Detection, ...]:
        validate_min_pattern_score(min_pattern_score)
        if not self.lock.acquire(blocking=False):
            raise APIError(503, "Another photo is being analyzed. Retry when it finishes.")
        try:
            if min_pattern_score > 0:
                return tuple(self.predict(image, min_pattern_score=min_pattern_score))
            return tuple(self.predict(image))
        finally:
            self.lock.release()


@dataclass(frozen=True, slots=True)
class Inspection:
    """Current session's native RGB pixels and immutable inference result."""

    pixels: bytes
    size: tuple[int, int]
    detections: tuple[Detection, ...]


def native_crop(image: Image.Image, detection: Detection) -> Image.Image:
    """Match the predictor's outward-rounded native crop, without overlay marks."""
    x1, y1, x2, y2 = detection.box
    return image.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)))


def annotated_preview(image: Image.Image, detections: Sequence[Detection]) -> Image.Image:
    """Draw native boxes with numbers; the accessible table carries full labels."""
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for number, detection in enumerate(detections, 1):
        x1, y1, x2, y2 = detection.box
        if not (all(math.isfinite(v) for v in detection.box)
                and 0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            preview.close()
            raise APIError(500, "Prediction returned invalid image coordinates. Retry or contact the operator.")
        draw.rectangle(detection.box, outline=OVERLAY_PAPER, width=OVERLAY_STROKE * 2)
        draw.rectangle(detection.box, outline=OVERLAY_INK, width=OVERLAY_STROKE)
        text = str(number)
        left, top, right, bottom = draw.textbbox((0, 0), text, font_size=OVERLAY_FONT)
        width, height = right - left + 2 * OVERLAY_PAD, bottom - top + 2 * OVERLAY_PAD
        x = max(0, min(int(x1), image.width - width))
        y = max(0, min(int(y1), image.height - height))
        draw.rectangle((x, y, x + width, y + height), fill=OVERLAY_INK)
        draw.text((x + OVERLAY_PAD - left, y + OVERLAY_PAD - top), text,
                  fill=OVERLAY_PAPER, font_size=OVERLAY_FONT)
    return preview
