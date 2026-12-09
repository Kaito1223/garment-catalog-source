"""Transient catalog upload boundary and serialized shared CPU inference."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Final, Protocol

from PIL import Image, ImageDraw

from garment_app.catalog_image import open_catalog_image
from garment_app.web import APIError, Detection, WebConfig
from garment_app.dinov2_policy import DinoPolicy
from garment_app.predict import validate_min_pattern_score

ROOT: Final = Path(__file__).resolve().parents[1]
LIMITS: Final = WebConfig()
MAX_SOURCE_PIXELS: Final = 24_000_000
MAX_SOURCE_DIMENSION: Final = 12288
UPLOAD_DECODE_LOCK: Final = Lock()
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
             "garment_detector_six_retrain_20261209/fit/weights/best.pt")).resolve(),
            (ROOT / os.environ.get("GARMENT_PATTERN_ARTIFACT", "camou_pipeline/artifacts/"
              "garment_pattern_dinov2_catalog6_20261209/runs/all_train_v1")).resolve(),
            DinoPolicy.configured(),
        )


def decode_upload(raw: bytes) -> Image.Image:
    """Return bounded native-orientation RGB pixels without upload metadata."""
    image, _ = decode_upload_with_size(raw)
    return image


def decode_upload_with_size(raw: bytes) -> tuple[Image.Image, tuple[int, int]]:
    """Bound source dimensions before decoding, then shrink before RGB conversion."""
    if not 0 < len(raw) <= LIMITS.max_upload:
        raise APIError(413, "Choose a nonempty image no larger than 8 MiB.")
    if not UPLOAD_DECODE_LOCK.acquire(blocking=False):
        raise APIError(503, "Another photo is being decoded. Retry when it finishes.")
    try:
        with open_catalog_image(raw) as source:
            width, height = source_size = source.size
            if max(width, height) > MAX_SOURCE_DIMENSION or width * height > MAX_SOURCE_PIXELS:
                raise APIError(413, "Image exceeds 24 million pixels or 12288 pixels per side.")
            if getattr(source, "n_frames", 1) != 1:
                raise APIError(400, "Choose a still image; animated images are unsupported.")
            scale = min(1.0, math.sqrt(LIMITS.max_pixels / (width * height)),
                        LIMITS.max_dimension / max(width, height))
            if scale < 1:
                target = (max(1, int(width * scale)), max(1, int(height * scale)))
                source.thumbnail(target, Image.Resampling.LANCZOS)
            with source.convert("RGB") as rgb:
                return Image.frombytes("RGB", source.size, rgb.tobytes()), source_size
    except (OSError, EOFError, ValueError, Image.DecompressionBombError) as error:
        raise APIError(400, "Cannot decode this image. Choose a valid JPEG, PNG or still WebP.") from error
    finally:
        UPLOAD_DECODE_LOCK.release()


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
    source_size: tuple[int, int] | None = None
    raw_sha256: str | None = None


def native_crop(image: Image.Image, detection: Detection) -> Image.Image:
    """Match the predictor's outward-rounded native crop, without overlay marks."""
    return image.crop(native_box(detection))


def native_box(detection: Detection) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = detection.box
    return math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)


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
