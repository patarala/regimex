"""Short PostgreSQL reads with restore checks and isolation between borrowers."""

from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import cast

import psycopg
from psycopg.rows import RowFactory
from psycopg_pool import ConnectionPool

from regimex.service_contracts import ServiceError

Row = tuple[object, ...]
Connection = psycopg.Connection[Row]
Pool = ConnectionPool[Connection]


@dataclass(frozen=True, slots=True)
class Statement:
    """A single SELECT and the values bound to its placeholders."""

    query: str
    parameters: Sequence[object]


@dataclass(frozen=True, slots=True)
class ReadQuery[T](Statement):
    """Use the same decoder for individual and batched reads."""

    decode: Callable[[list[Row]], T]

    def fetch(self, connection: Connection) -> T:
        return self.decode(connection.execute(self.query, self.parameters).fetchall())


@contextmanager
def stream_rows[T](
    connection: Connection,
    query: str,
    parameters: Sequence[object],
    *,
    row_factory: RowFactory[T],
) -> Iterator[Iterator[T]]:
    with connection.cursor(row_factory=row_factory) as cursor:
        # A partial stream holds the connection lock until its generator is closed.
        rows = cast(Generator[T], cursor.stream(query, parameters))
        with closing(rows):
            yield rows


@contextmanager
def read_snapshot(
    connection: Connection, *statements: Statement
) -> Iterator[tuple[list[Row], ...]]:
    """Read panels in one exchange and hold their snapshot for any follow-up details."""
    if (
        not connection.autocommit
        or connection.info.transaction_status != psycopg.pq.TransactionStatus.IDLE
    ):
        raise psycopg.ProgrammingError("A workspace snapshot requires an idle autocommit session")
    # Send BEGIN with the reads. Only application SQL is joined, and ClientCursor
    # binds all values, including search terms and owners, before sending the batch.
    begin = "BEGIN ISOLATION LEVEL REPEATABLE READ, READ ONLY"
    sql = ";\n".join([begin, *(statement.query for statement in statements)])
    parameters = [value for statement in statements for value in statement.parameters]
    try:
        with psycopg.ClientCursor(connection) as cursor:
            cursor.execute(sql, parameters)
            results = cursor.results()
            next(results)  # BEGIN has no rows.
            rows = tuple(result.fetchall() for result in results)
        yield rows
    finally:
        if not connection.closed:
            connection.rollback()


@dataclass(frozen=True, slots=True)
class Lookup(Statement):
    """A single-row SELECT with bound parameters, suitable for an idle-socket retry."""

    binary: bool = False


def require_ready(connection: Connection, lookup: Lookup | None = None) -> Row | None:
    # Check before the caller's transaction so maintenance can pick its own isolation.
    connection.autocommit = True
    # A repeated local hour makes a zone-aware lease compare unequal to its
    # fixed-offset JSON copy. libpq's PGTZ can override startup options.
    if connection.info.parameter_status("TimeZone") != "UTC":
        connection.execute("SET TIME ZONE 'UTC'")
    try:
        if lookup is None:
            row = connection.execute(
                "SELECT ready FROM regimex_restore_state WHERE singleton"
            ).fetchone()
        else:
            # One snapshot and round trip for the guard and lookup. The marker
            # distinguishes no match from a row in which every column is NULL.
            row = connection.execute(
                f"""
                SELECT gate.ready, hit.*
                FROM regimex_restore_state gate
                LEFT JOIN (SELECT true, data.* FROM ({lookup.query}) data) hit ON gate.ready
                WHERE gate.singleton
                """,
                lookup.parameters,
                binary=lookup.binary,
            ).fetchone()
    except psycopg.errors.UndefinedTable as exc:
        raise ServiceError(
            "schema_unavailable", "Apply service migrations before serving requests.", 503
        ) from exc
    if row is None or row[0] is not True:
        raise ServiceError("restore_incomplete", "Offline restoration has not completed.", 503)
    return row[2:] if lookup is not None and row[1] is True else None


def _discard(connection: Connection) -> None:
    if connection.closed:
        return
    try:
        connection.autocommit = True
        connection.execute("DISCARD ALL")
    except psycopg.Error:
        connection.close()


@contextmanager
def _borrow(pool: Pool, lookup: Lookup | None = None) -> Iterator[tuple[Connection, Row | None]]:
    for attempt in range(2):
        with pool.connection() as connection:
            try:
                try:
                    row = require_ready(connection, lookup)
                except psycopg.OperationalError:
                    # Only reconnect before passing a session to a caller.
                    if attempt == 0 and connection.closed:
                        continue
                    raise
                yield connection, row
                return
            finally:
                # Finish the reset before another owner receives the session.
                _discard(connection)


def read_record(pool: Pool, lookup: Lookup) -> Row | None:
    with _borrow(pool, lookup) as (_, row):
        return row


@contextmanager
def read_connection(pool: Pool, *, autocommit: bool) -> Iterator[Connection]:
    with _borrow(pool) as (connection, _):
        if autocommit:
            yield connection
        else:
            connection.autocommit = False
            with connection.transaction():
                yield connection
