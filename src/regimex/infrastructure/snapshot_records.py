"""Filter snapshot rows by account, integration source and run before decoding metadata."""

from typing import TYPE_CHECKING, cast
from uuid import UUID

from pydantic import ValidationError

from regimex.service_contracts import Conflict, NotFound, Principal, SnapshotRecord

if TYPE_CHECKING:
    from regimex.infrastructure.read_sessions import Connection, Row

SNAPSHOT_COLUMNS = """
    s.document::text, s.snapshot_id, s.owner_id, s.source_id, s.run_id,
    s.source_snapshot_id, s.content_sha256, s.object_key
"""


def decode_snapshot(row: Row) -> SnapshotRecord:
    try:
        snapshot = SnapshotRecord.model_validate_json(cast(str, row[0]))
    except ValidationError as exc:
        raise Conflict("The stored snapshot metadata is malformed.") from exc
    identity = (
        snapshot.snapshot_id,
        snapshot.owner_id,
        snapshot.source_id,
        snapshot.run_id,
        snapshot.source_snapshot_id,
        snapshot.content_sha256,
        snapshot.object.key,
    )
    if identity != row[1:]:
        raise Conflict("Stored metadata differs from the requested snapshot identity.")
    return snapshot


def snapshot_scope(principal: Principal) -> tuple[str, list[object]]:
    clauses = ["s.owner_id = %s"]
    parameters: list[object] = [principal.owner_id]
    if principal.role == "integration":
        clauses.append("s.source_id = %s")
        parameters.append(principal.source_namespace)
        if principal.run_scope is not None:
            clauses.append("s.run_id = %s")
            parameters.append(principal.run_scope)
    return " AND ".join(clauses), parameters


def get_snapshot(
    connection: Connection,
    snapshot_id: UUID,
    *,
    principal: Principal | None,
    lock: bool = False,
) -> SnapshotRecord:
    # Only a worker operating on an already pinned job reads without a principal.
    scope, values = snapshot_scope(principal) if principal is not None else ("TRUE", [])
    lock_clause = "FOR UPDATE OF s" if lock else ""
    row = connection.execute(
        f"""
        SELECT {SNAPSHOT_COLUMNS}
        FROM regimex_snapshots s
        WHERE s.snapshot_id = %s AND {scope}
        {lock_clause}
        """,
        [snapshot_id, *values],
    ).fetchone()
    if row is None:
        raise NotFound()
    return decode_snapshot(row)


def get_snapshots(
    connection: Connection, principal: Principal, snapshot_ids: tuple[UUID, ...]
) -> tuple[SnapshotRecord, ...]:
    scope, values = snapshot_scope(principal)
    rows = connection.execute(
        f"""
        SELECT {SNAPSHOT_COLUMNS}
        FROM unnest(%s::uuid[]) WITH ORDINALITY AS requested(id, pos)
        JOIN regimex_snapshots s ON s.snapshot_id = requested.id
        WHERE {scope}
        ORDER BY requested.pos
        """,
        [list(snapshot_ids), *values],
    ).fetchall()
    if len(rows) != len(snapshot_ids):
        raise NotFound()
    return tuple(map(decode_snapshot, rows))


def list_snapshots(
    connection: Connection, principal: Principal, *, limit: int, offset: int
) -> tuple[SnapshotRecord, ...]:
    scope, values = snapshot_scope(principal)
    rows = connection.execute(
        f"""
        SELECT {SNAPSHOT_COLUMNS}
        FROM regimex_snapshots s
        WHERE {scope}
        ORDER BY s.snapshot_id
        LIMIT %s OFFSET %s
        """,
        [*values, limit, offset],
    ).fetchall()
    return tuple(map(decode_snapshot, rows))
