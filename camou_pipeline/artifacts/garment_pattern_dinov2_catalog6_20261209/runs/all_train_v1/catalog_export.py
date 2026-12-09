"""Read-only boundary for an independently reviewed catalog crop export."""

import hashlib
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Label = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
SCOPE: Final = "garment_product_catalog_stills"
LEGACY: Final = ("berezka", "ttsko", "vsr93", "vsr98", "emr")


class ContractError(RuntimeError):
    """Export or artifact evidence did not match its contract."""


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Crop(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    id: str
    split: Literal["train", "val"]
    label: Label
    path: str
    sha256: Digest
    source_id: str
    source_pixel_sha256: Digest
    component: str
    bbox: tuple[float, float, float, float] | None = None
    size: tuple[int, int] | None = None


class Export(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal[1]
    scope: Literal["garment_product_catalog_stills"]
    labels: tuple[Label, Label, Label, Label, Label, Label]
    rows: tuple[Crop, ...]

    def split(self, name: Literal["train", "val"]) -> tuple[Crop, ...]:
        return tuple(row for row in self.rows if row.split == name)


def read_export(path: Path, expected: str) -> Export:
    """Audit metadata only; never resolve or open a crop in this function."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ContractError("Export SHA256 does not match the independently verified handover")
    export = Export.model_validate_json(raw)
    if len(set(export.labels)) != 6 or not set(LEGACY).issubset(export.labels):
        raise ContractError("Expected the five legacy labels and one distinct new label")
    if len({r.id for r in export.rows}) != len(export.rows):
        raise ContractError("Duplicate crop IDs")
    owners: dict[tuple[str, str], str] = {}
    source_identity: dict[str, tuple[str, str]] = {}
    for row in export.rows:
        if not all(value and value == value.strip() for value in (row.id, row.source_id, row.component)):
            raise ContractError(f"Empty or untrimmed identity: {row.id!r}")
        identity = (row.component, row.source_pixel_sha256)
        if source_identity.setdefault(row.source_id, identity) != identity:
            raise ContractError(f"Inconsistent source identity: {row.source_id}")
        relative = Path(row.path)
        if not relative.parts or relative.anchor or ".." in relative.parts or "\\" in row.path:
            raise ContractError(f"Crop path must be relative POSIX: {row.path}")
        for field in ("component", "source_id", "source_pixel_sha256", "sha256", "path"):
            key = field, getattr(row, field)
            if owners.setdefault(key, row.split) != row.split:
                raise ContractError(f"Cross-split {field}: {key[1]}")
    for name in ("train", "val"):
        if {row.label for row in export.split(name)} != set(export.labels):
            raise ContractError(f"{name} must contain all six declared labels, and no others")
    return export


def crop_path(root: Path, row: Crop) -> Path:
    path = (root / (row.path if row.bbox is None else Path(row.path).relative_to("final_data"))).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or sha(path) != row.sha256:
        raise ContractError(f"Crop containment or digest mismatch: {row.id}")
    return path
