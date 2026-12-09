from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from typing import Final, Literal

import psycopg
from psycopg.conninfo import conninfo_to_dict

from garment_app.catalog_review_export import require_publishable
from garment_app.catalog_review_retention import Operation, Plan, retention_plan
from garment_app.catalog_review_sql import Parameters, Transaction, Value, cell
from garment_app.catalog_review_types import TOKEN, ReviewError

type Role = Literal["catalog_review_app", "catalog_review_operator"]
_LOCK: Final = 714936843089941527
_DSN_KEYS: Final = frozenset({"host", "port", "dbname", "user", "password", "passfile", "sslrootcert"})


class PostgresReviewError(ReviewError):
    """Redacted backend error, safe to report without driver diagnostics."""


@dataclass(frozen=True, slots=True)
class _Row:
    names: tuple[str, ...]
    values: tuple[Value, ...]

    def __getitem__(self, key: int | str, /) -> Value:
        return self.values[self.names.index(key) if isinstance(key, str) else key]

    def __iter__(self) -> Iterator[Value]:
        return iter(self.values)


def _row(cursor: psycopg.Cursor[_Row]) -> Callable[[tuple[Value, ...]], _Row]:
    names = tuple(col.name for col in cursor.description or ())
    return lambda values: _Row(names, values)


@dataclass(frozen=True, slots=True)
class _Transaction:
    db: psycopg.Connection[_Row]
    deadline: float

    def check_deadline(self) -> None:
        if monotonic() >= self.deadline:
            raise PostgresReviewError("Catalog review transaction expired")

    def execute(self, sql: str, parameters: Parameters = (), /) -> psycopg.Cursor[_Row]:
        self.check_deadline()
        return self.db.execute(sql.replace("?", "%s"), parameters)

    def executemany(self, sql: str, parameters: Iterable[Parameters], /) -> None:
        self.check_deadline()
        with self.db.cursor() as cursor:
            cursor.executemany(sql.replace("?", "%s"), parameters)


class PostgresStore:
    """Trusted server-only backend. Local unencrypted mode accepts numeric loopback only."""

    def __init__(self, dsn: str, *, role: Role = "catalog_review_app", local_test: bool = False) -> None:
        try:
            settings = conninfo_to_dict(dsn)
        except psycopg.Error:
            raise PostgresReviewError("Invalid catalog review connection settings") from None
        host = settings.get("host", "")
        if (settings.keys() - _DSN_KEYS or not {"host", "dbname", "user"} <= settings.keys()
                or not host or "," in host or "/" in host or "," in settings.get("port", "")
                or not settings["dbname"] or not settings["user"]
                or (local_test and host not in {"127.0.0.1", "::1"})
                or role not in {"catalog_review_app", "catalog_review_operator"}):
            raise PostgresReviewError("Invalid catalog review connection settings")
        self._settings = settings
        self._role: Role = role
        self._local_test = local_test

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[tuple[_Transaction, str]]:
        try:
            with psycopg.connect(
                **self._settings, connect_timeout=5, gssencmode="disable", options="", prepare_threshold=None,
                hostaddr=self._settings["host"] if self._local_test else "",
                sslmode="disable" if self._local_test else "verify-full", row_factory=_row,
            ) as db:
                if write:
                    db.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED READ WRITE")
                else:
                    db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                db.execute("SET LOCAL statement_timeout = '15s'")
                db.execute("SET LOCAL idle_in_transaction_session_timeout = '20s'")
                db.execute("SET LOCAL lock_timeout = '5s'")
                db.execute("SET LOCAL synchronous_commit = on")
                db.execute("SET LOCAL search_path = pg_catalog, catalog_review_private, pg_temp")
                if self._role == "catalog_review_app":
                    db.execute("SET LOCAL ROLE catalog_review_app")
                else:
                    db.execute("SET LOCAL ROLE catalog_review_operator")
                state = db.execute("SELECT store_id::text FROM schema_state WHERE version = 1").fetchone()
                if state is None:
                    raise PostgresReviewError("Unsupported catalog review database")
                tx = _Transaction(db, monotonic() + 30)
                if write:
                    db.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK,))
                yield tx, cell(state, 0, str)
                tx.check_deadline()
        except psycopg.errors.SequenceGeneratorLimitExceeded:
            raise PostgresReviewError("Catalog review storage capacity reached") from None
        except psycopg.Error:
            raise PostgresReviewError("Catalog review database operation failed") from None

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[Transaction]:
        with self._transaction(write=write) as (db, _):
            yield db

    def maintain(self, operation: Operation) -> Plan:
        if self._role != "catalog_review_operator":
            raise PostgresReviewError("Catalog review operator access required")
        with self._transaction(write=operation.apply is not None) as (db, store_id):
            return retention_plan(db, ("postgres", store_id), operation)

    def check_version(self, version: str) -> None:
        """Check closure in a read snapshot; this is not a publication lease."""
        if self._role != "catalog_review_operator":
            raise PostgresReviewError("Catalog review operator access required")
        if not TOKEN.fullmatch(version):
            raise ReviewError("Invalid export version")
        with self.transaction() as db:
            require_publishable(db, version)

    @contextmanager
    def publication_guard(self, version: str) -> Iterator[None]:
        """Hold the closure lock for the final atomic publication of a pre-staged bundle."""
        if self._role != "catalog_review_operator":
            raise PostgresReviewError("Catalog review operator access required")
        if not TOKEN.fullmatch(version):
            raise ReviewError("Invalid export version")
        with self.transaction(write=True) as db:
            require_publishable(db, version)
            yield
