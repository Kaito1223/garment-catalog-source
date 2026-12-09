"""SQLite schema and local transaction boundary for catalog reviews."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Final

from garment_app.catalog_review_sql import Transaction
from garment_app.catalog_review_types import ExportError, ReviewError

PROTECTED: Final = frozenset({"final_data", "data", "static", "deploy", "public", "wwwroot"})

SCHEMA: Final = """
CREATE TABLE source (
    id INTEGER PRIMARY KEY, rgb TEXT NOT NULL UNIQUE, width INTEGER NOT NULL, height INTEGER NOT NULL
);
CREATE TABLE source_raw (
    raw TEXT PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES source(id)
);
CREATE TABLE review_case (
    id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES source(id),
    revision INTEGER NOT NULL DEFAULT 0, merged_into INTEGER REFERENCES review_case(id)
);
CREATE INDEX case_source ON review_case(source_id);
CREATE TABLE suggestion (
    id INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES review_case(id),
    raw TEXT NOT NULL REFERENCES source_raw(raw),
    x1 INTEGER NOT NULL, y1 INTEGER NOT NULL, x2 INTEGER NOT NULL, y2 INTEGER NOT NULL,
    crop BLOB NOT NULL, digest TEXT NOT NULL, catalog_id TEXT NOT NULL, explanation TEXT NOT NULL,
    consent INTEGER NOT NULL CHECK (consent = 1),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    UNIQUE (case_id, x1, y1, x2, y2, catalog_id)
);
CREATE UNIQUE INDEX one_approval ON suggestion(case_id) WHERE status = 'approved';
CREATE TABLE event (
    id INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES review_case(id),
    revision INTEGER NOT NULL, action TEXT NOT NULL, suggestion_id INTEGER REFERENCES suggestion(id),
    related_case_id INTEGER REFERENCES review_case(id), actor TEXT, explanation TEXT NOT NULL,
    at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX case_events ON event(case_id, id);
CREATE TABLE export_version (
    version TEXT PRIMARY KEY COLLATE NOCASE, manifest TEXT NOT NULL, actor TEXT NOT NULL,
    at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE TABLE export_row (
    version TEXT NOT NULL REFERENCES export_version(version), case_id INTEGER NOT NULL REFERENCES review_case(id),
    revision INTEGER NOT NULL, suggestion_id INTEGER NOT NULL REFERENCES suggestion(id),
    source_group TEXT NOT NULL, PRIMARY KEY (version, case_id)
);
PRAGMA user_version = 1;
"""


class Store:
    def __init__(self, path: Path, *, existing: bool = False) -> None:
        resolved = path.resolve()
        if (path.is_symlink() or resolved.suffix.lower() not in {".sqlite", ".sqlite3"}
                or any(part.lower() in {"final_data", "data", "static", "deploy"} for part in resolved.parts)
                or not resolved.parent.is_dir()):
            raise ReviewError("Use a private local .sqlite or .sqlite3 path outside dataset and served directories")
        self.path = resolved
        self.existing = existing
        if existing:
            return
        with self.transaction(write=True) as db:
            version = schema_version(db)
            if version == 0:
                if db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                    raise ReviewError("Refusing a non-review database")
                for statement in SCHEMA.strip().rstrip(";").split(";"):
                    db.execute(statement)
                version = 1
            migrate(db, version)

    @contextmanager
    def transaction(self, *, write: bool = False, scrub: bool = False) -> Iterator[sqlite3.Connection]:
        mode = ("rw" if write else "ro") if self.existing else "rwc"
        with closing(sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True,
                                     isolation_level=None, timeout=5.0)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            if scrub:
                db.execute("PRAGMA secure_delete = ON")
                if db.execute("PRAGMA journal_mode").fetchone()[0] in {"off", "memory"}:
                    raise ReviewError("Retention requires a durable SQLite journal")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db


def schema_version(db: sqlite3.Connection) -> int:
    version: int = db.execute("PRAGMA user_version").fetchone()[0]
    if version != 0 and (version not in {1, 2, 3} or not db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'index' AND name = 'one_approval'"
    ).fetchone()):
        raise ReviewError("Unsupported catalog review database")
    return version


def migrate(db: Transaction, version: int) -> None:
    if version == 1:
        db.execute("""
            ALTER TABLE suggestion ADD COLUMN proposed_name TEXT CHECK (
                (proposed_name IS NULL AND substr(catalog_id, 1, 10) <> ':proposal:') OR
                (proposed_name IS NOT NULL AND substr(catalog_id, 1, 10) = ':proposal:'
                 AND status <> 'approved')
            )
        """)
        db.execute("PRAGMA user_version = 2")
    if version in {1, 2}:
        db.execute("ALTER TABLE review_case ADD COLUMN closed_at TEXT")
        db.execute("CREATE INDEX export_suggestion ON export_row(suggestion_id)")
        db.execute("CREATE INDEX event_suggestion ON event(suggestion_id)")
        db.execute("PRAGMA user_version = 3")


def private_path(path: Path, root: Path) -> Path:
    resolved = path.resolve(strict=True)
    if (path.absolute() != resolved or resolved.drive.startswith("\\\\") or resolved.is_relative_to(root)
            or resolved.is_relative_to((root / "final_data").resolve())
            or any(part.lower() in PROTECTED for part in resolved.parts)):
        raise ExportError("Use existing private store and output paths outside the repository and public directories")
    return resolved
