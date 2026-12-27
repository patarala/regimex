"""Keep local accounts, integration accounts and delegated owners disjoint."""

from dataclasses import dataclass
from uuid import uuid4

import psycopg
from psycopg.rows import class_row

from regimex.service_contracts import CapacityExceeded, Conflict

Connection = psycopg.Connection[tuple[object, ...]]


@dataclass(frozen=True, slots=True)
class _OwnerClaims:
    local: bool
    integration: bool
    delegated: bool


def _lock_owner(connection: Connection, owner_id: str) -> _OwnerClaims:
    connection.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
        ("identity-owner:" + owner_id,),
    )
    # Take the read snapshot after the previous writer releases its lock.
    with connection.cursor(row_factory=class_row(_OwnerClaims)) as cursor:
        claims = cursor.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM regimex_tokens WHERE owner_id = %(owner)s AND role <> 'integration'
            ) AS local, EXISTS (
                SELECT 1 FROM regimex_integrations WHERE owner_id = %(owner)s
            ) AS integration, EXISTS (
                SELECT 1 FROM regimex_integration_subjects WHERE effective_owner_id = %(owner)s
            ) AS delegated
            """,
            {"owner": owner_id},
        ).fetchone()
    assert claims is not None
    return claims


def _has_resources(connection: Connection, owner_id: str) -> bool:
    # Old terminal receipts survive backup and restore, even without an active token.
    retained = connection.execute(
        """
        SELECT 1 FROM regimex_snapshots WHERE owner_id = %(owner)s
        UNION ALL SELECT 1 FROM regimex_operations WHERE owner_id = %(owner)s
        UNION ALL SELECT 1 FROM regimex_datasets WHERE owner_id = %(owner)s
        UNION ALL SELECT 1 FROM regimex_reference_sets WHERE owner_id = %(owner)s
        UNION ALL SELECT 1 FROM regimex_publication_audit WHERE owner_id = %(owner)s
        UNION ALL SELECT 1 FROM regimex_orphan_plans WHERE owner_id = %(owner)s
        UNION ALL SELECT 1 FROM regimex_deletion_plans WHERE owner_id = %(owner)s
        UNION ALL SELECT 1 FROM regimex_storage_reservations WHERE owner_id = %(owner)s
        UNION ALL SELECT 1 FROM regimex_terminal_activities WHERE owner_id = %(owner)s
        LIMIT 1
        """,
        {"owner": owner_id},
    ).fetchone()
    return retained is not None


def reserve_integration_owner(connection: Connection, owner_id: str) -> None:
    """Existing integration accounts may serve several explicitly scoped sources."""
    claims = _lock_owner(connection, owner_id)
    if claims.local or claims.delegated:
        raise Conflict("This account identity is already reserved for a local or delegated user.")
    if not claims.integration and _has_resources(connection, owner_id):
        raise Conflict("This account identity already owns retained resources.")


def reserve_local_owner(connection: Connection, owner_id: str) -> None:
    claims = _lock_owner(connection, owner_id)
    if claims.integration or claims.delegated:
        raise Conflict("This account identity is reserved for an integration or delegated user.")


def new_subject_owner(connection: Connection) -> str:
    """Reserve a fresh opaque owner before persisting its immutable subject binding."""
    for _attempt in range(8):
        owner_id = "external_" + uuid4().hex
        claims = _lock_owner(connection, owner_id)
        if claims.local or claims.integration or claims.delegated:
            continue
        if not _has_resources(connection, owner_id):
            return owner_id
    raise CapacityExceeded("A distinct delegated account identity could not be allocated.")
