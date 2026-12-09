"""Validate small metadata-free native RGB crops without an image dependency."""

import struct
import zlib
from typing import Final

from garment_app.catalog_review_types import SHA256, Box, ReviewError, Size, SourceImage

MAX_CROP_BYTES: Final = 8 * 1024 * 1024
PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"


def validate_source(source: SourceImage, box: Box) -> Size:
    if not isinstance(source, SourceImage):
        raise ReviewError("Expected server-supplied source image identity")
    for digest in (source.raw_sha256, source.rgb_sha256):
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ReviewError("Expected lowercase SHA-256 source digests")
    if (not isinstance(source.size, tuple) or not isinstance(box, tuple)
            or len(source.size) != 2 or len(box) != 4
            or any(type(value) is not int for value in (*source.size, *box))):
        raise ReviewError("Expected integer image dimensions and native XYXY box")
    width, height = source.size
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width <= 8192 and 0 <= y1 < y2 <= height <= 8192
            and width * height <= 8_000_000):
        raise ReviewError("Image or crop geometry outside limits")
    return x2 - x1, y2 - y1


def validate_crop(data: bytes, size: Size) -> None:
    if (type(data) is not bytes or len(data) > MAX_CROP_BYTES
            or not data.startswith(PNG_SIGNATURE)):
        raise ReviewError("Expected bounded RGB PNG crop bytes")
    offset = len(PNG_SIGNATURE)
    expected_header = struct.pack(">IIBBBBB", *size, 8, 2, 0, 0, 0)
    compressed = bytearray()
    for index in range(1024):
        if offset + 12 > len(data):
            break
        length, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 12 + length
        if end > len(data) or zlib.crc32(data[offset + 4:end - 4]) != struct.unpack_from(">I", data, end - 4)[0]:
            raise ReviewError("Invalid PNG chunk")
        payload = data[offset + 8:end - 4]
        if index == 0:
            if kind != b"IHDR" or payload != expected_header:
                raise ReviewError("PNG must be non-interlaced RGB8 and match the box dimensions")
        elif kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"IEND" and not payload and end == len(data) and compressed:
            _validate_scanlines(compressed, size)
            return
        else:
            raise ReviewError("PNG metadata, animation and extra chunks are not accepted")
        offset = end
    raise ReviewError("Incomplete PNG or too many chunks")


def _validate_scanlines(compressed: bytearray, size: Size) -> None:
    stride = 3 * size[0] + 1
    expected = stride * size[1]
    stream = zlib.decompressobj()
    try:
        scanlines = stream.decompress(compressed, expected + 1)
    except zlib.error as error:
        raise ReviewError("Invalid PNG image data") from error
    if (len(scanlines) != expected or not stream.eof or stream.unused_data
            or any(value > 4 for value in scanlines[::stride])):
        raise ReviewError("Invalid PNG scanlines")
