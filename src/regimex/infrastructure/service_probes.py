"""PostgreSQL checks for readiness, service login permissions and worker capacity."""

from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, cast

import psycopg
from procrastinate.connector import BaseConnector
from pydantic import SecretStr

from regimex.diagnostic_contracts import QueueName
from regimex.infrastructure.maintenance import Connection
from regimex.infrastructure.postgres_schema import SCHEMA_REVISION

if TYPE_CHECKING:
    from regimex.infrastructure.database import DatabaseRepository

# Relations on the sign-in, analysis and worker paths. A migration stamp alone
# cannot tell whether a partial restore left the service usable.
_REQUIRED_TABLES = (
    "regimex_tokens",
    "regimex_sessions",
    "regimex_access_events",
    "regimex_models",
    "regimex_model_members",
    "regimex_deployment",
    "regimex_objects",
    "regimex_object_version_claims",
    "regimex_storage_reservations",
    "regimex_snapshots",
    "regimex_analyses",
    "regimex_analysis_reports",
    "regimex_operations",
    "regimex_deliveries",
    "regimex_worker_queues",
    "procrastinate_jobs",
    "procrastinate_events",
    "procrastinate_workers",
)


@dataclass(frozen=True, slots=True)
class LoginStatus:
    connected: bool
    writable: bool | None = None
    intake_permissions: bool | None = None


def inspect_login(dsn: SecretStr, schema: str) -> LoginStatus:
    """Check the operator's login even before the schema or restore guard exists."""
    connected = False
    try:
        with psycopg.connect(dsn.get_secret_value(), connect_timeout=5) as connection:
            connected = True
            connection.execute("SET LOCAL statement_timeout = '10s'")
            connection.execute("SET LOCAL lock_timeout = '5s'")
            writable = connection.execute("SHOW transaction_read_only").fetchone() == ("off",)
            grants = None
            if writable:
                with suppress(psycopg.Error):
                    grants = accepts_writes(connection, schema)
        return LoginStatus(connected, writable, grants)
    except psycopg.Error, OSError:
        return LoginStatus(connected)


def accepts_writes(connection: Connection, schema: str) -> bool:
    # A primary can accept writable transactions while this service login is read-only.
    return connection.execute(
        """SELECT current_setting('transaction_read_only')='off' AND NOT EXISTS (
            SELECT 1 FROM (VALUES
                ('regimex_objects','INSERT'), ('regimex_snapshots','INSERT'),
                ('regimex_analyses','INSERT'), ('regimex_analyses','UPDATE'),
                ('regimex_operations','INSERT'), ('regimex_operations','UPDATE'),
                ('regimex_deliveries','INSERT'),
                ('regimex_storage_reservations','INSERT'),
                ('regimex_storage_reservations','UPDATE'),
                ('regimex_object_version_claims','INSERT'),
                ('regimex_object_version_claims','UPDATE'),
                ('procrastinate_jobs','INSERT'),
                ('procrastinate_events','INSERT')
            ) AS intake(relation, privilege)
            WHERE has_table_privilege(to_regclass(format('%%I.%%I', %s::text, relation)),
                                      privilege) IS NOT TRUE
        ) AND NOT EXISTS (
            SELECT 1 FROM (VALUES ('procrastinate_jobs'), ('procrastinate_events')) AS q(name)
            CROSS JOIN LATERAL (
                SELECT to_regclass(format('%%I.%%I', %s::text, name)) AS relation
            ) AS target
            WHERE relation IS NOT NULL AND has_sequence_privilege(
                pg_get_serial_sequence(relation::text, 'id'), 'USAGE,UPDATE') IS NOT TRUE
        )""",
        (schema, schema),
    ).fetchone() == (True,)


def schema_ready(
    connection: Connection,
    schema: str,
    queue_schema_sha256: str,
    *,
    require_writable: bool,
) -> bool:
    # A second row means Alembic has multiple heads. No arbitrary head is current.
    rows = connection.execute(
        """
        SELECT version_num, schema_sha256
        FROM alembic_version CROSS JOIN regimex_queue_schema
        WHERE singleton AND NOT EXISTS (
            SELECT 1
            FROM unnest(%s::text[]) AS required(name)
            WHERE to_regclass(required.name) IS NULL
        )
        LIMIT 2
        """,
        (list(_REQUIRED_TABLES),),
    ).fetchall()
    return rows == [(SCHEMA_REVISION, queue_schema_sha256)] and (
        not require_writable or accepts_writes(connection, schema)
    )


async def register_queue(
    connector: BaseConnector, worker_id: int, queue: QueueName, slots: int
) -> None:
    await connector.execute_query_async(
        """
        INSERT INTO regimex_worker_queues (worker_id, queue_name, slots)
        VALUES (%(worker_id)s, %(queue)s, %(slots)s)
        """,
        worker_id=worker_id,
        queue=queue,
        slots=slots,
    )


def recent_worker(
    connection: Connection, queue: QueueName, worker_id: int, *, stale_seconds: int
) -> bool:
    return connection.execute(
        """
        SELECT w.last_heartbeat BETWEEN now() - %s * interval '1 second' AND now()
        FROM procrastinate_workers w
        JOIN regimex_worker_queues q ON q.worker_id = w.id
        WHERE w.id = %s AND q.queue_name = %s
        """,
        (stale_seconds, worker_id, queue),
    ).fetchone() == (True,)


@dataclass(frozen=True, slots=True)
class Capacity:
    workers: int
    available: int
    checked_at: datetime


def queue_capacity(
    repository: DatabaseRepository, queue: QueueName, *, stale_seconds: int
) -> Capacity:
    row = repository.read_record(
        """
        SELECT count(*), count(*) FILTER (WHERE q.slots > (
            SELECT count(*) FROM procrastinate_jobs j
            WHERE j.worker_id = w.id AND j.status = 'doing'
        )), now()
        FROM regimex_worker_queues q
        JOIN procrastinate_workers w ON w.id = q.worker_id
        WHERE q.queue_name = %s
          AND w.last_heartbeat BETWEEN now() - %s * interval '1 second' AND now()
        """,
        (queue, stale_seconds),
    )
    assert row is not None
    return Capacity(*cast(tuple[int, int, datetime], row))
