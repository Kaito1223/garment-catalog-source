"""Offline lifecycle control for private catalog textile feedback."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Final

from garment_app.catalog_review_export import require_publishable
from garment_app.catalog_review_sql import Transaction, cell
from garment_app.catalog_review_store import Store, migrate, private_path, schema_version
from garment_app.catalog_review_types import SHA256, TOKEN, ReviewError, RevisionConflict

MAX_CASES: Final = 100


@dataclass(frozen=True, slots=True)
class Withdraw:
    case_id: int


@dataclass(frozen=True, slots=True)
class Purge:
    before: date
    limit: int


@dataclass(frozen=True, slots=True)
class CaseRevision:
    case_id: int
    revision: int


@dataclass(frozen=True, slots=True)
class Plan:
    cases: tuple[CaseRevision, ...]
    affected_versions: tuple[str, ...]
    confirmation: str
    applied: bool


@dataclass(frozen=True, slots=True)
class Operation:
    operator: str
    selection: Withdraw | Purge
    apply: str | None = None


def offline_store(path: Path) -> Store:
    resolved = private_path(path, Path(__file__).resolve().parents[1])
    if not resolved.is_file():
        raise ReviewError("Expected an existing private review database file")
    return Store(resolved, existing=True)


def check_version(path: Path, version: str) -> None:
    if not TOKEN.fullmatch(version):
        raise ReviewError("Invalid export version")
    with offline_store(path).transaction() as db:
        schema = schema_version(db)
        if schema == 0:
            raise ReviewError("Expected an existing catalog review database")
        if schema == 3:
            require_publishable(db, version)
        elif not db.execute("SELECT 1 FROM export_version WHERE version = ?", (version,)).fetchone():
            raise ReviewError("Unknown export version")


def maintain(path: Path, operation: Operation) -> Plan:
    """Plan read-only, or recheck and scrub under a single writer lock."""
    store = offline_store(path)
    file = store.path.stat()
    with store.transaction(write=operation.apply is not None, scrub=operation.apply is not None) as db:
        schema = schema_version(db)
        if schema == 0:
            raise ReviewError("Expected an existing catalog review database")
        return retention_plan(db, (str(store.path), file.st_dev, file.st_ino), operation, schema=schema)


def retention_plan(db: Transaction, store_identity: tuple[str, ...] | tuple[str, int, int],
                   operation: Operation, *, schema: int = 3) -> Plan:
    """Run within a trusted operator transaction; apply requires the store's writer lock."""
    if not TOKEN.fullmatch(operation.operator):
        raise ReviewError("Invalid operator audit identifier")
    if operation.apply is not None and not SHA256.fullmatch(operation.apply):
        raise ReviewError("Apply requires a dry-run confirmation digest")
    applying = operation.apply is not None
    selection = operation.selection
    cases = _select(db, schema, selection)
    versions = _versions(db, cases)
    action = "withdrawn" if isinstance(selection, Withdraw) else "retention_purged"
    confirmation = sha256(json.dumps(
        (*store_identity, operation.operator, action, asdict(selection),
         [(row.case_id, row.revision) for row in cases], versions), sort_keys=True, default=str,
    ).encode()).hexdigest()
    if applying:
        if not cases or operation.apply != confirmation:
            raise RevisionConflict("Retention plan is empty or stale; run a new dry-run")
        if schema != 3:
            migrate(db, schema)
        for case in cases:
            _close(db, case, operation.operator, action)
    return Plan(cases, versions, confirmation, applying)


def _select(db: Transaction, schema: int, selection: Withdraw | Purge) -> tuple[CaseRevision, ...]:
    current = " AND c.closed_at IS NULL" if schema == 3 else ""
    if isinstance(selection, Withdraw):
        if not 0 < selection.case_id < 2**63:
            raise ReviewError("Expected a positive review case ID")
        row = db.execute(
            "SELECT c.id, c.revision FROM review_case c WHERE c.id = ? AND c.merged_into IS NULL" + current,
            (selection.case_id,),
        ).fetchone()
        if row is None:
            raise RevisionConflict("Case is unknown, merged, or already closed; use the current case ID")
        return (CaseRevision(cell(row, 0, int), cell(row, 1, int)),)
    if not 1 <= selection.limit <= MAX_CASES or selection.before > datetime.now(UTC).date():
        raise ReviewError(f"Purge requires a non-future UTC date and a limit of 1–{MAX_CASES} cases")
    return tuple(CaseRevision(cell(row, 0, int), cell(row, 1, int)) for row in db.execute(
        "SELECT c.id, c.revision FROM review_case c WHERE c.merged_into IS NULL" + current + " "
        "AND EXISTS (SELECT 1 FROM event e WHERE e.case_id = c.id) "
        "AND NOT EXISTS (SELECT 1 FROM event e WHERE e.case_id = c.id AND e.at_utc >= ?) "
        "ORDER BY c.id LIMIT ?",
        (f"{selection.before.isoformat()}T00:00:00.000Z", selection.limit),
    ))


def _versions(db: Transaction, cases: tuple[CaseRevision, ...]) -> tuple[str, ...]:
    if not cases:
        return ()
    slots = ",".join("?" for _ in cases)
    versions = db.execute(
        "SELECT DISTINCT r.version FROM export_row r JOIN suggestion s ON s.id = r.suggestion_id "
        f"WHERE s.case_id IN ({slots})",
        tuple(row.case_id for row in cases),
    )
    return tuple(sorted((cell(row, 0, str) for row in versions), key=str.lower))


def _close(db: Transaction, case: CaseRevision, operator: str, action: str) -> None:
    target = (case.case_id,)
    db.execute("UPDATE event SET explanation = '' WHERE suggestion_id IN "
               "(SELECT id FROM suggestion WHERE case_id = ?)", target)
    db.execute("UPDATE export_row SET source_group = '' WHERE suggestion_id IN "
               "(SELECT id FROM suggestion WHERE case_id = ?)", target)
    db.execute("UPDATE suggestion SET crop = ?, digest = '', explanation = '', proposed_name = NULL, "
               "catalog_id = ':closed:' || CAST(id AS TEXT), status = 'rejected' WHERE case_id = ?", (b"", *target))
    now = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    db.execute("UPDATE review_case SET revision = revision + 1, closed_at = ? WHERE id = ?", (now, *target))
    db.execute("INSERT INTO event(case_id, revision, action, actor, explanation, at_utc) VALUES (?, ?, ?, ?, '', ?)",
               (case.case_id, case.revision + 1, action, operator, now))
