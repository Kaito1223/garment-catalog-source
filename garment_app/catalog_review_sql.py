from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager
from typing import LiteralString, Protocol

from garment_app.catalog_review_types import ReviewError

type Value = int | str | bytes | None
type Parameters = tuple[Value, ...]


class Row(Protocol):
    def __getitem__(self, key: int | str, /) -> Value: ...
    def __iter__(self) -> Iterator[Value]: ...


class Result(Protocol):
    def fetchone(self) -> Row | None: ...
    def __iter__(self) -> Iterator[Row]: ...


class Transaction(Protocol):
    def execute(self, sql: LiteralString, parameters: Parameters = (), /) -> Result: ...
    def executemany(self, sql: LiteralString, parameters: Iterable[Parameters], /) -> Result | None: ...


class ReviewStore(Protocol):
    def transaction(self, *, write: bool = False) -> AbstractContextManager[Transaction]: ...


def cell[T: (int, str, bytes)](row: Row, key: int | str, kind: type[T]) -> T:
    value = row[key]
    if not isinstance(value, kind):
        raise ReviewError("Unexpected catalog review data")
    return value


def returned_id(result: Result) -> int:
    row = result.fetchone()
    if row is None:
        raise ReviewError("Review record was not written")
    return cell(row, 0, int)
