"""Transactional review for catalog garment products only."""

from collections.abc import Collection
from hashlib import sha256
from pathlib import Path

from garment_app.catalog_review_export import export_crops
from garment_app.catalog_review_png import validate_crop, validate_source
from garment_app.catalog_review_source import advance, identity, overlapping_case, source_id
from garment_app.catalog_review_sql import ReviewStore, Row, cell, returned_id
from garment_app.catalog_review_store import Store
from garment_app.catalog_review_types import (
    TOKEN, CropExport, Decision, ExportRequest, LabelCount, ModeratorPrincipal, ProvenanceVerifier,
    PROPOSAL_NAME_LIMIT, ProposalSubmission, Receipt, ReviewCase, ReviewError, ReviewEvent, RevisionConflict,
    Submission, Suggestion,
    explanation_text, moderator,
)


class CatalogReview:
    """Use a private store and a server-maintained allowlist of canonical catalog IDs."""

    def __init__(self, path: Path | ReviewStore, catalog_ids: Collection[str]) -> None:
        if (isinstance(catalog_ids, str) or not 1 <= len(catalog_ids) <= 10_000
                or any(not isinstance(key, str) or not TOKEN.fullmatch(key) for key in catalog_ids)):
            raise ReviewError("Expected a nonempty allowlist of canonical catalog IDs")
        self._catalog_ids = frozenset(catalog_ids)
        self._store: ReviewStore = Store(path) if isinstance(path, Path) else path

    def submit(self, claim: Submission | ProposalSubmission) -> Receipt:
        """Store a consented suggestion. Never send source files or client-supplied source digests."""
        if claim.consent is not True:
            raise ReviewError("Explicit consent required")
        proposed_name = None
        if isinstance(claim, ProposalSubmission):
            proposed_name = _proposal_name(claim.proposed_name)
            normalized = " ".join(proposed_name.casefold().split())
            # The prefix cannot match TOKEN, even if the catalog changes later.
            catalog_id = ":proposal:" + sha256(normalized.encode()).hexdigest()
        else:
            catalog_id = claim.catalog_id
            if not isinstance(catalog_id, str) or catalog_id not in self._catalog_ids:
                raise ReviewError("Unknown canonical catalog ID")
        explanation = explanation_text(claim.explanation)
        validate_crop(claim.crop_png, validate_source(claim.source, claim.box))
        digest = sha256(claim.crop_png).hexdigest()
        with self._store.transaction(write=True) as db:
            source = source_id(db, claim.source)
            case = overlapping_case(db, source, claim.box)
            existing = db.execute("""
                SELECT s.id, c.revision FROM suggestion s JOIN review_case c ON c.id = s.case_id
                WHERE s.case_id = ? AND s.x1 = ? AND s.y1 = ? AND s.x2 = ? AND s.y2 = ? AND s.catalog_id = ?
            """, (case, *claim.box, catalog_id)).fetchone()
            if existing is not None:
                return Receipt(case, cell(existing, 0, int), cell(existing, 1, int), True)
            suggestion = returned_id(db.execute("""
                INSERT INTO suggestion (case_id, raw, x1, y1, x2, y2, crop, digest,
                                        catalog_id, explanation, consent, proposed_name)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?) RETURNING id
            """, (case, claim.source.raw_sha256, *claim.box, claim.crop_png, digest, catalog_id,
                  explanation, proposed_name)))
            revision = advance(db, case)
            db.execute("""
                INSERT INTO event(case_id, revision, action, suggestion_id, explanation)
                VALUES (?, ?, 'submitted', ?, ?)
            """, (case, revision, suggestion, explanation))
            return Receipt(case, suggestion, revision, False)

    def decide(self, principal: ModeratorPrincipal, decision: Decision) -> int:
        """Approve pending or reject pending/active; replacing an approval requires explicit rejection."""
        actor = moderator(principal)
        explanation = explanation_text(decision.explanation)
        case, suggestion, expected = decision.target.case_id, decision.target.suggestion_id, decision.target.revision
        _positive_ids(case, suggestion, expected)
        if decision.action not in ("approve", "reject"):
            raise ReviewError("Unknown review action")
        with self._store.transaction(write=True) as db:
            stored = db.execute("SELECT revision FROM review_case WHERE id = ? AND merged_into IS NULL "
                                "AND closed_at IS NULL", (case,)).fetchone()
            if stored is None or stored[0] != expected:
                raise RevisionConflict("Case changed; reload current review")
            current = db.execute("SELECT status, catalog_id, proposed_name FROM suggestion WHERE id = ? AND case_id = ?",
                                 (suggestion, case)).fetchone()
            if current is None or current[0] == "rejected":
                raise ReviewError("Suggestion is not reviewable in this case")
            status = "rejected"
            if decision.action == "approve":
                if current[2] is not None:
                    raise ReviewError("Unlisted proposals cannot be approved")
                if current[1] not in self._catalog_ids:
                    raise ReviewError("Catalog ID is no longer allowed")
                if db.execute("SELECT 1 FROM suggestion WHERE case_id = ? AND status = 'approved'", (case,)).fetchone():
                    raise ReviewError("Reject the active approval before approving a replacement")
                status = "approved"
            db.execute("UPDATE suggestion SET status = ? WHERE id = ?", (status, suggestion))
            revision = advance(db, case)
            db.execute("""
                INSERT INTO event(case_id, revision, action, suggestion_id, actor, explanation)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (case, revision, status, suggestion, actor, explanation))
            return revision

    def get_case(self, principal: ModeratorPrincipal, case_id: int) -> ReviewCase:
        moderator(principal)
        _positive_ids(case_id)
        with self._store.transaction() as db:
            case = db.execute("SELECT revision, merged_into FROM review_case WHERE id = ?", (case_id,)).fetchone()
            if case is None:
                raise ReviewError("Unknown review case")
            suggestions = db.execute("""
                SELECT s.id, s.raw, s.x1, s.y1, s.x2, s.y2, s.digest, s.catalog_id, s.explanation,
                       s.status, src.rgb, src.width, src.height, s.proposed_name
                FROM suggestion s JOIN review_case c ON c.id = s.case_id JOIN source src ON src.id = c.source_id
                WHERE c.id = ? AND c.closed_at IS NULL ORDER BY s.id
            """, (case_id,))
            events = db.execute("""
                SELECT revision, action, suggestion_id, related_case_id, actor, explanation, at_utc
                FROM event WHERE case_id = ? ORDER BY id
            """, (case_id,))
            return ReviewCase(case_id, cell(case, 0, int), _optional_id(case, 1),
                              tuple(map(_suggestion, suggestions)), tuple(map(_event, events)))

    def list_cases(self, principal: ModeratorPrincipal) -> tuple[int, ...]:
        moderator(principal)
        with self._store.transaction() as db:
            rows = db.execute("""
                SELECT c.id FROM review_case c
                WHERE c.merged_into IS NULL AND c.closed_at IS NULL
                ORDER BY EXISTS (SELECT 1 FROM suggestion s WHERE s.case_id = c.id
                                 AND s.status = 'pending') DESC, c.id DESC
            """)
            return tuple(cell(row, 0, int) for row in rows)

    def counts(self, principal: ModeratorPrincipal) -> tuple[LabelCount, ...]:
        """Count stored submissions and exact RGB identities per label or proposed name."""
        moderator(principal)
        with self._store.transaction() as db:
            rows = db.execute("""
                WITH conflicts AS (
                    SELECT case_id FROM suggestion WHERE status <> 'rejected'
                    GROUP BY case_id HAVING COUNT(DISTINCT catalog_id) > 1
                )
                 SELECT CASE WHEN MIN(proposed_name) IS NULL THEN catalog_id END,
                       COUNT(DISTINCT CASE WHEN status = 'pending' THEN source_id END),
                       COUNT(DISTINCT CASE WHEN status = 'approved' THEN source_id END),
                       COUNT(DISTINCT CASE WHEN conflicts.case_id IS NOT NULL AND status <> 'rejected'
                                            THEN source_id END),
                        COUNT(*), COUNT(CASE WHEN status = 'approved' THEN 1 END),
                        COUNT(DISTINCT source_id), MIN(proposed_name)
                FROM suggestion s JOIN review_case c ON c.id = s.case_id
                LEFT JOIN conflicts ON conflicts.case_id = c.id
                WHERE c.closed_at IS NULL
                GROUP BY catalog_id ORDER BY catalog_id
            """)
            return tuple(LabelCount(_optional_text(row, 0), cell(row, 1, int), cell(row, 2, int),
                                    cell(row, 3, int), cell(row, 4, int), cell(row, 5, int),
                                    cell(row, 6, int), _optional_text(row, 7)) for row in rows)

    def get_crop(self, principal: ModeratorPrincipal, suggestion_id: int) -> bytes:
        moderator(principal)
        _positive_ids(suggestion_id)
        with self._store.transaction() as db:
            row = db.execute(
                "SELECT s.crop, s.digest FROM suggestion s JOIN review_case c ON c.id = s.case_id "
                "WHERE s.id = ? AND c.closed_at IS NULL", (suggestion_id,),
            ).fetchone()
            if row is None:
                raise ReviewError("Unknown suggestion")
            crop = cell(row, 0, bytes)
            if sha256(crop).hexdigest() != row[1]:
                raise ReviewError("Stored crop digest mismatch")
            return crop

    def export(self, principal: ModeratorPrincipal, request: ExportRequest,
               *, verify: ProvenanceVerifier | None = None) -> CropExport:
        """Produce a one-shot versioned training-crop bundle; input paths are never used as output."""
        return export_crops(self._store, moderator(principal), request, self._catalog_ids, verify)


def _positive_ids(*values: int) -> None:
    if any(type(value) is not int or not 0 < value < 2**63 for value in values):
        raise ReviewError("Expected positive review IDs and revision")


def _suggestion(row: Row) -> Suggestion:
    name = _optional_text(row, "proposed_name")
    status = cell(row, "status", str)
    if status != "pending" and status != "approved" and status != "rejected":
        raise ReviewError("Unexpected catalog review status")
    return Suggestion(cell(row, "id", int), cell(row, "catalog_id", str) if name is None else None, identity(row),
                      cell(row, "explanation", str), status, name)


def _event(row: Row) -> ReviewEvent:
    return ReviewEvent(cell(row, 0, int), cell(row, 1, str), _optional_id(row, 2), _optional_id(row, 3),
                       _optional_text(row, 4), cell(row, 5, str), cell(row, 6, str))


def _optional_id(row: Row, key: int) -> int | None:
    return None if row[key] is None else cell(row, key, int)


def _optional_text(row: Row, key: int | str) -> str | None:
    return None if row[key] is None else cell(row, key, str)


def _proposal_name(value: str) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > PROPOSAL_NAME_LIMIT
            or not value.isprintable()):
        raise ReviewError(f"Proposed name must contain 1–{PROPOSAL_NAME_LIMIT} printable characters")
    name = value.strip()
    if " ".join(name.casefold().split()) in {"unknown", "unsure", "not listed", "pattern not listed"}:
        raise ReviewError("Enter a textile pattern name, not an uncertainty or selection label")
    return name
