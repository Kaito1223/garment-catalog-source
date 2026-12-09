"""Export only current, conflict-free crops verified against a pinned canonical manifest."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from typing import Final

from garment_app.catalog_review_source import identity
from garment_app.catalog_review_sql import ReviewStore, Transaction, cell
from garment_app.catalog_review_types import (
    SHA256, TOKEN, CropExport, CropIdentity, ExportCrop, ExportError, ExportRequest, Provenance, ProvenanceVerifier,
)

MAX_EXPORT_BYTES: Final = 64 * 1024 * 1024
MAX_EXPORT_ROWS: Final = 1000


@dataclass(frozen=True, slots=True)
class Approval:
    case_id: int
    case_revision: int
    approval_revision: int | None
    suggestion_id: int
    catalog_id: str
    identity: CropIdentity


@dataclass(frozen=True, slots=True)
class ApprovedCrop:
    approval: Approval
    crop_png: bytes


RowVerifier = Callable[[Iterator[ApprovedCrop]], Iterator[ExportCrop]]


def export_crops(store: ReviewStore, actor: str, request: ExportRequest,
                 catalog_ids: frozenset[str], verify: ProvenanceVerifier | None) -> CropExport:
    if verify is None:
        raise ExportError("Trusted crop and split provenance verifier required")
    return export_verified(store, actor, request, catalog_ids, lambda rows: _verified_rows(rows, request, verify))


def export_verified(store: ReviewStore, actor: str, request: ExportRequest,
                    catalog_ids: frozenset[str], verify: RowVerifier) -> CropExport:
    if (not isinstance(request.version, str) or not TOKEN.fullmatch(request.version)
            or not isinstance(request.manifest_sha256, str) or not SHA256.fullmatch(request.manifest_sha256)):
        raise ExportError("Invalid export version or canonical manifest digest")
    with store.transaction(write=True) as db:
        if db.execute("SELECT 1 FROM export_version WHERE lower(version) = lower(?)", (request.version,)).fetchone():
            raise ExportError("Export version already exists")
        rows: list[ExportCrop] = []
        size = 0
        for row in verify(approved_crops(db, catalog_ids)):
            size += len(row.crop_png)
            if size > MAX_EXPORT_BYTES or len(rows) >= MAX_EXPORT_ROWS:
                raise ExportError("Export exceeds local bundle limits")
            rows.append(row)
        if not rows:
            raise ExportError("No eligible catalog crops")
        db.execute("INSERT INTO export_version(version, manifest, actor) VALUES (?, ?, ?)",
                   (request.version, request.manifest_sha256, actor))
        db.executemany("INSERT INTO export_row VALUES (?, ?, ?, ?, ?)", (
            (request.version, row.case_id, row.revision, row.suggestion_id, row.provenance.source_group)
            for row in rows
        ))
        return CropExport(request, tuple(rows))


def approved_crops(db: Transaction, catalog_ids: frozenset[str], case_id: int | None = None) -> Iterator[ApprovedCrop]:
    candidates = db.execute("""
        SELECT s.id, s.case_id, c.revision, s.catalog_id, s.raw, s.x1, s.y1, s.x2, s.y2, s.digest,
               src.rgb, src.width, src.height,
               (SELECT MAX(e.revision) FROM event e WHERE e.case_id = s.case_id
                AND e.suggestion_id = s.id AND e.action = 'approved') AS approval_revision
        FROM suggestion s JOIN review_case c ON c.id = s.case_id JOIN source src ON src.id = c.source_id
        WHERE s.status = 'approved' AND s.consent = 1 AND c.merged_into IS NULL AND c.closed_at IS NULL
          AND NOT EXISTS (SELECT 1 FROM suggestion p WHERE p.case_id = c.id AND p.status = 'pending')
           AND c.id = COALESCE(?, c.id)
        ORDER BY s.case_id
    """, (case_id,))
    for row in candidates:
        catalog_id = cell(row, "catalog_id", str)
        if catalog_id not in catalog_ids:
            continue
        suggestion_id = cell(row, "id", int)
        stored = db.execute("SELECT crop FROM suggestion WHERE id = ?", (suggestion_id,)).fetchone()
        if stored is None:
            raise ExportError("Approved crop unavailable")
        crop = cell(stored, 0, bytes)
        expected = identity(row)
        if sha256(crop).hexdigest() != expected.crop_sha256:
            raise ExportError("Stored crop digest mismatch")
        revision = None if row["approval_revision"] is None else cell(row, "approval_revision", int)
        yield ApprovedCrop(Approval(cell(row, "case_id", int), cell(row, "revision", int), revision,
                                    suggestion_id, catalog_id, expected), crop)


def require_publishable(db: Transaction, version: str) -> None:
    if not db.execute("SELECT 1 FROM export_version WHERE lower(version) = lower(?)", (version,)).fetchone():
        raise ExportError("Unknown export version")
    if db.execute(
        "SELECT 1 FROM export_row r JOIN suggestion s ON s.id = r.suggestion_id "
        "JOIN review_case c ON c.id = s.case_id WHERE lower(r.version) = lower(?) AND c.closed_at IS NOT NULL",
        (version,),
    ).fetchone():
        raise ExportError("Export contains closed catalog review data; publication refused")


def _verified_rows(rows: Iterator[ApprovedCrop], request: ExportRequest,
                   verify: ProvenanceVerifier) -> Iterator[ExportCrop]:
    for candidate in rows:
        approval = candidate.approval
        expected = approval.identity
        proof = verify(request, expected, candidate.crop_png)
        if (not isinstance(proof, Provenance) or proof.identity != expected
                or proof.manifest_sha256 != request.manifest_sha256 or proof.split != "train"
                or proof.training_allowed is not True or not isinstance(proof.source_group, str)
                or not TOKEN.fullmatch(proof.source_group)):
            continue
        yield ExportCrop(approval.case_id, approval.case_revision, approval.suggestion_id,
                         approval.catalog_id, proof, candidate.crop_png)
