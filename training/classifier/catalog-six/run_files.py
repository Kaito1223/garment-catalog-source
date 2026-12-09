import json
import hashlib
import math
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from typing import Final, Literal

from PIL import Image
from torch import Tensor

from candidate_model import PAYLOAD, Metadata, image_tensor
from catalog_export import SCOPE, ContractError, Crop, Export, crop_path, sha

HERE: Final = Path(__file__).resolve().parent
RUNS: Final = HERE / "runs"
type JSON = str | int | float | bool | None | Sequence[JSON] | Mapping[str, JSON]


@dataclass(frozen=True, slots=True)
class Run:
    root: Path
    export: Export
    digest: str
    output: Path


def fresh_output(name: str) -> Path:
    if not name or not name.isascii() or not name.replace("-", "").replace("_", "").isalnum():
        raise ContractError("Run name must contain only ASCII letters, digits, hyphens or underscores")
    if RUNS.resolve() != RUNS:
        raise ContractError("Run root must not redirect outside the candidate directory")
    RUNS.mkdir(exist_ok=True)
    output = RUNS / name
    if output.exists() or output.is_symlink():
        raise ContractError("Run output must be new and contained in the candidate runs directory")
    return output


def write_json(path: Path, value: JSON) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def crop_views(root: Path, row: Crop) -> Tensor:
    return next(iter_views(root, (row,)))


def iter_views(root: Path, rows: Sequence[Crop]) -> Iterator[Tensor]:
    for _, group in groupby(rows, key=lambda row: row.source_id):
        members = tuple(group)
        source = members[0]
        with Image.open(crop_path(root, source)) as image:
            rgb = image.convert("RGB")
        if source.bbox is not None:
            digest = hashlib.sha256(str(rgb.size).encode())
            digest.update(rgb.tobytes())
            if rgb.size != source.size or digest.hexdigest() != source.source_pixel_sha256:
                raise ContractError(f"Native RGB identity mismatch: {source.id}")
        for row in members:
            if row.bbox is None:
                if row is source:
                    yield image_tensor(rgb)
                else:
                    with Image.open(crop_path(root, row)) as image:
                        yield image_tensor(image)
            else:
                x1, y1, x2, y2 = row.bbox
                yield image_tensor(rgb.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))))


def seal(run: Run, kind: Literal["all_train_refit", "synthetic_untrained"]) -> None:
    for name in ("candidate_model.py", "catalog_export.py"):
        shutil.copyfile(HERE / name, run.output / name)
    deps = ("torch", "torchvision", "transformers", "Pillow", "pydantic", "safetensors", "numpy")
    (run.output / "requirements.txt").write_text("".join(f"{dep}=={version(dep)}\n" for dep in deps), encoding="utf-8")
    metadata = Metadata(schema_version=1, scope=SCOPE, kind=kind, labels=run.export.labels,
                        export_sha256=run.digest, rows_per_epoch=len(run.export.split("train")),
                        files={name: sha(run.output / name) for name in sorted(PAYLOAD)})
    waiting = run.output / "metadata.pending"
    waiting.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    sums = metadata.files | {"metadata.json": sha(waiting)}
    write_json(run.output / "SHA256SUMS.json", sums)
    waiting.rename(run.output / "metadata.json")
