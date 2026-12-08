"""Loopback catalog API. Run from root: python -m garment_app.web.

Predictor contract: Callable[[PIL.Image.Image], Sequence[Detection]]. Input is
metadata-free native RGB, without EXIF rotation; boxes use those absolute pixels.
Predictors must not retain input or perform network calls. CLI requires explicit
local detector and pattern artifacts; injected servers may omit prediction.
"""

import base64
import hashlib
import json
import math
import shutil
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import Final, Literal
from uuid import uuid4

from PIL import Image, UnidentifiedImageError
from PIL.Image import open as native_image_open
from pydantic import BaseModel, ConfigDict, Field, ValidationError

Category = Literal["backpack", "balaclava", "chest rig", "cover", "hat", "helmet",
                   "jacket", "other_military_item", "pouch", "shirt", "trousers", "vest", "unknown"]
Camo = Literal["berezka", "ttsko", "vsr93", "vsr98", "emr", "unspecified"]

STATIC: Final = {"/": "index.html", "/index.html": "index.html",
                 "/app.js": "app.js", "/styles.css": "styles.css",
                 "/static/app.js": "app.js", "/static/styles.css": "styles.css"}


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Detection(Frozen):
    item: Category
    pattern: Camo | None
    box: tuple[float, float, float, float]
    explanation: str = Field(max_length=2000)


class Feedback(Frozen):
    prediction_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    detection_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    item: Category
    pattern: str | None = Field(max_length=200)
    consent: bool = Field(strict=True)


@dataclass(frozen=True, slots=True)
class WebConfig:
    port: int = 8765
    storage: Path = Path(__file__).resolve().parents[1] / "camou_pipeline/artifacts/garment_feedback"
    static: Path = Path(__file__).resolve().parent / "static"
    max_upload: int = 8 * 1024 * 1024
    max_pixels: int = 8_000_000
    max_dimension: int = 8192
    max_pending: int = 8
    max_pending_bytes: int = 48 * 1024 * 1024
    ttl: float = 300
    clock: Callable[[], float] = monotonic


@dataclass(frozen=True, slots=True)
class Pending:
    expires: float
    size: tuple[int, int]
    pixels: bytes
    detections: dict[str, Detection]
    source_sha256: str
    source_pixel_sha256: str


class APIError(Exception):
    def __init__(self, status: int, message: str) -> None:
        self.status, self.message = status, message
        super().__init__(message)


class LocalServer(HTTPServer):
    """Single-request server; mutable bounded pending images expire on idle ticks."""

    def __init__(self, predictor: Callable[[Image.Image], Sequence[Detection]] | None,
                 config: WebConfig) -> None:
        self.config, self.predictor = config, predictor
        self.pending: OrderedDict[str, Pending] = OrderedDict()
        if ("final_data" in config.storage.resolve().parts
                or config.storage.resolve().is_relative_to(config.static.resolve())
                or min(config.max_upload, config.max_pixels, config.max_dimension,
                       config.max_pending, config.max_pending_bytes, config.ttl) <= 0):
            raise APIError(400, "Invalid storage location or resource limits")
        super().__init__(("127.0.0.1", config.port), Handler)

    def service_actions(self) -> None:
        for key in list(self.pending):
            if self.pending[key].expires <= self.config.clock():
                del self.pending[key]

    def predict(self, raw: bytes) -> bytes:
        if self.predictor is None:
            raise APIError(503, "Local model unavailable; inject predictor from garment_app.predict")
        config = self.config
        try:
            # Retain Pillow's decoder before Ultralytics patches Image.open.
            with native_image_open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as source:
                width, height = source.size
                if (max(width, height) > config.max_dimension
                        or width * height > config.max_pixels):
                    raise APIError(413, "Decoded image exceeds dimension limits")
                if getattr(source, "n_frames", 1) != 1:
                    raise APIError(400, "Only still images are accepted")
                with source.convert("RGB") as rgb:
                    pixels = rgb.tobytes()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
            raise APIError(400, "Invalid image") from error
        if len(pixels) > config.max_pending_bytes:
            raise APIError(413, "Image exceeds pending memory budget")
        with Image.frombytes("RGB", (width, height), pixels) as image:
            detections = tuple(self.predictor(image))
            preview = BytesIO()
            # Rebuild from original pixels so predictor mutation cannot change preview/crops.
            with Image.frombytes("RGB", (width, height), pixels) as clean:
                clean.save(preview, format="PNG")
        if len(detections) > 256:
            raise APIError(500, "Predictor returned too many detections")
        selected: dict[str, Detection] = {}
        for detection in detections:
            x1, y1, x2, y2 = detection.box
            if not (all(math.isfinite(v) for v in detection.box)
                    and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise APIError(500, "Predictor returned invalid native XYXY box")
            selected[uuid4().hex] = detection
        prediction_id = uuid4().hex
        self.service_actions()
        while (len(self.pending) >= config.max_pending
               or sum(len(p.pixels) for p in self.pending.values()) + len(pixels)
               > config.max_pending_bytes):
            self.pending.popitem(last=False)
        self.pending[prediction_id] = Pending(config.clock() + config.ttl,
                                             (width, height), pixels, selected,
                                             hashlib.sha256(raw).hexdigest(),
                                             hashlib.sha256(str((width, height)).encode() + pixels).hexdigest())
        return json.dumps({"prediction_id": prediction_id, "width": width, "height": height,
                           "preview": "data:image/png;base64," + base64.b64encode(preview.getvalue()).decode("ascii"),
                           "detections": [{"id": key, **d.model_dump()} for key, d in selected.items()]}).encode()

    def feedback(self, raw: bytes) -> bytes:
        try:
            feedback = Feedback.model_validate_json(raw, strict=True)
        except ValidationError as error:
            raise APIError(400, "Invalid feedback fields") from error
        if feedback.consent is not True:
            raise APIError(400, "Explicit consent required")
        self.service_actions()
        pending = self.pending.get(feedback.prediction_id)
        if pending is None or feedback.detection_id not in pending.detections:
            raise APIError(410, "Prediction or detection unavailable; upload again")
        detection = pending.detections[feedback.detection_id]
        feedback_id = uuid4().hex
        directory = self.config.storage.resolve() / feedback_id
        if "final_data" in directory.resolve().parts:
            raise APIError(500, "Protected storage location")
        directory.mkdir(parents=True, exist_ok=False)
        try:
            with Image.frombytes("RGB", pending.size, pending.pixels) as image:
                x1, y1, x2, y2 = detection.box
                with image.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))) as crop:
                    crop.save(directory / "crop.png")
            metadata = {**feedback.model_dump(), "feedback_id": feedback_id, "status": "pending",
                         "scope": "local catalog still-image garment props",
                         "source_sha256": pending.source_sha256,
                         "source_pixel_sha256": pending.source_pixel_sha256,
                        "box": detection.box, "prediction": detection.model_dump(), "crop": "crop.png"}
            (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        except OSError:
            shutil.rmtree(directory)
            raise
        del pending.detections[feedback.detection_id]
        if not pending.detections:
            del self.pending[feedback.prediction_id]
        return json.dumps({"feedback_id": feedback_id, "status": "pending"}).encode()


class Handler(BaseHTTPRequestHandler):
    @property
    def app(self) -> LocalServer:
        assert isinstance(self.server, LocalServer)
        return self.server

    def setup(self) -> None:
        self.request.settimeout(10)
        super().setup()

    def log_message(self, format: str, *args: str | int) -> None:
        """Do not log photos, feedback, or request paths."""

    def respond(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        for key, value in {"Content-Type": content_type, "Content-Length": str(len(body)),
                           "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                           "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
                           "Connection": "close"}.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def local_request(self) -> None:
        hosts = {f"127.0.0.1:{self.app.server_port}", f"localhost:{self.app.server_port}"}
        host = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if (len(host) != 1 or host[0] not in hosts or len(origins) > 1
                or (origins and origins[0] != f"http://{host[0]}")
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            raise APIError(403, "Local same-origin requests only")

    def dispatch(self) -> None:
        try:
            self.local_request()
            if self.command == "GET" and self.path in STATIC:
                file = (self.app.config.static / STATIC[self.path]).resolve()
                if not file.is_relative_to(self.app.config.static.resolve()) or not file.is_file():
                    raise APIError(404, "Static asset unavailable")
                types = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}
                self.respond(200, file.read_bytes(), types[file.suffix])
                return
            if self.command != "POST" or self.path not in {"/api/predict", "/api/feedback"}:
                raise APIError(404, "Route unavailable")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal() or self.headers.get("Transfer-Encoding"):
                raise APIError(400, "Single Content-Length required; chunked bodies unsupported")
            length = int(lengths[0])
            limit = self.app.config.max_upload if self.path == "/api/predict" else 4096
            if not 0 < length <= limit:
                raise APIError(413, "Request body exceeds size limit")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise APIError(400, "Incomplete request body")
            result = self.app.predict(raw) if self.path == "/api/predict" else self.app.feedback(raw)
            self.respond(200, result)
        except APIError as error:
            self.respond(error.status, json.dumps({"error": error.message}).encode())
        except (OSError, TimeoutError):
            self.respond(500, b'{"error":"Local I/O failed"}')

    do_GET = dispatch
    do_POST = dispatch


def create_server(predictor: Callable[[Image.Image], Sequence[Detection]] | None = None,
                  config: WebConfig = WebConfig()) -> LocalServer:
    """Construct loopback-only server; caller owns server_close/serve_forever."""
    return LocalServer(predictor, config)


def main() -> None:
    """Serve explicit local candidate models on loopback; inference stays on CPU."""
    import argparse
    from garment_app.predict import load_predictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, required=True, help="Existing local detector .pt")
    parser.add_argument("--pattern-artifact", type=Path, required=True, help="Local pattern artifact directory")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--storage", type=Path, default=WebConfig().storage)
    args = parser.parse_args()
    predictor = load_predictor(args.detector, args.pattern_artifact)
    with create_server(predictor, WebConfig(port=args.port, storage=args.storage)) as server:
        print(f"Local catalog app: http://127.0.0.1:{server.server_port}")
        print("Provisional catalog candidates; CPU inference; explanations unavailable.")
        server.serve_forever()


if __name__ == "__main__":
    main()
