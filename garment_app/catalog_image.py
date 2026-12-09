"""Open catalog uploads with Pillow's JPEG, PNG and WebP decoders only."""

from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from struct import error as StructError
from typing import Final

from PIL import Image, ImageFile, JpegImagePlugin, PngImagePlugin, UnidentifiedImageError, WebPImagePlugin

CATALOG_DECODERS: Final = (
    (JpegImagePlugin._accept, JpegImagePlugin.jpeg_factory),
    (PngImagePlugin._accept, PngImagePlugin.PngImageFile),
    (WebPImagePlugin._accept, WebPImagePlugin.WebPImageFile),
)


@contextmanager
def open_catalog_image(raw: bytes) -> Iterator[ImageFile.ImageFile]:
    """Identify and open a bounded stream without Ultralytics' patched Image.open."""
    prefix = raw[:16]
    for accepts, decoder in CATALOG_DECODERS:
        if accepts(prefix) is not True:
            continue
        with BytesIO(raw) as stream:
            try:
                source = decoder(stream)
            except (SyntaxError, IndexError, TypeError, StructError) as error:
                # Match Pillow's header-parser error handling without its global opener.
                raise UnidentifiedImageError("Invalid catalog image header") from error
            with source:
                Image._decompression_bomb_check(source.size)
                yield source
        return
    raise UnidentifiedImageError("Expected JPEG, PNG or WebP content")
