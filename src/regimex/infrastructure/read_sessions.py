"""Short PostgreSQL reads with restore checks and isolation between borrowers."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import psycopg
from psycopg_pool import ConnectionPool

from regimex.service_contracts import ServiceError

Row = tuple[object, ...]
Connection = psycopg.Connection[Row]
Pool = ConnectionPool[Connection]


class Lookup(NamedTuple):
    """A single-row SELECT with bound parameters, suitable for an idle-socket retry."""

    query: str
    parameters: Sequence[object]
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
                "SELECT gate.ready, hit.* FROM regimex_restore_state gate "
                "LEFT JOIN (SELECT true, data.* FROM (" + lookup.query + ") data) hit "
                "ON gate.ready WHERE gate.singleton",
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
def read_connection(pool: Pool, *, single_statement: bool) -> Iterator[Connection]:
    with _borrow(pool) as (connection, _):
        if single_statement:
            yield connection
        else:
            connection.autocommit = False
            with connection.transaction():
                yield connection
