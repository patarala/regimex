"""PostgreSQL authority for access, publication and transactional queue effects.

Each method opens a short transaction. Computation and object transfers occur
outside these transactions; only the attempt holding the locked current token
can make their result visible. The repository never deletes stored objects.
"""

import hashlib
import logging
import re
import secrets
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import Literal, cast
from uuid import UUID, uuid4

import procrastinate
import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import JsonValue, TypeAdapter, ValidationError

from regimex.contracts import MAX_INPUT_BYTES
from regimex.infrastructure import read_sessions
from regimex.infrastructure.attempt_history import retire_progress
from regimex.infrastructure.computed_result import ComputedResultDocument
from regimex.infrastructure.heartbeat_connection import HeartbeatConnection
from regimex.infrastructure.history_repository import analysis_filters, analysis_scope, search_text
from regimex.infrastructure.maintenance import guard_migration, service_application_name
from regimex.infrastructure.object_store import ObjectInfo
from regimex.json_input import decode_json
from regimex.operations import (
    OPERATION_VERSION,
    LaunchSource,
    Operation,
    OperationFailure,
    OperationKind,
    ResolvedModel,
    acknowledge_cancel,
    fail,
    heartbeat,
    recover_stale,
    request_cancel,
    start_attempt,
    succeed,
)
from regimex.report_contracts import MAX_REPORT_BYTES, SAVED_REPORT_RENDERERS, AnalysisReportRecord
from regimex.service_contracts import (
    AnalysisHistoryFilter,
    AnalysisRecord,
    AnalysisSummary,
    CapacityExceeded,
    Conflict,
    Forbidden,
    HistoryState,
    ModelRecord,
    NotFound,
    Principal,
    Role,
    ServiceError,
    SnapshotRecord,
    StaleAttempt,
    UnsupportedContract,
)
from regimex.storage import json_bytes

_RESULT = TypeAdapter(dict[str, JsonValue])
_REVISION = "0020_benchmark_checkpoint"


@contextmanager
def stream_rows(
    connection: psycopg.Connection[tuple[object, ...]], query: str, parameters: Sequence[object]
) -> Iterator[Iterator[tuple[object, ...]]]:
    with connection.cursor() as cursor:
        # Psycopg holds its connection lock until the stream is exhausted or closed.
        # Release it before transaction cleanup if decoding a row raises.
        rows = cast(Generator[tuple[object, ...]], cursor.stream(query, parameters))
        with closing(rows):
            yield rows


def _read_operation(document: object) -> Operation:
    if isinstance(document, dict) and document.get("version") != OPERATION_VERSION:
        raise UnsupportedContract()
    return Operation.model_validate_json(json_bytes(document))


def _checked_operation(row: tuple[object, ...]) -> Operation:
    operation = _read_operation(row[0])
    if (
        operation.operation_id,
        operation.owner_id,
        operation.kind,
        operation.state,
        operation.heartbeat_at,
    ) != row[1:]:
        raise Conflict("The operation document differs from its stored identity or lease.")
    return operation


_HAS_LIVE_DELIVERY = (
    "EXISTS (SELECT 1 FROM regimex_deliveries d "
    "JOIN procrastinate_jobs j ON j.id=d.job_id "
    "WHERE d.operation_id=o.operation_id AND j.status IN ('todo','doing') "
    "AND j.queue_name=CASE WHEN o.kind='analysis' THEN 'analysis' ELSE 'admin' END "
    "AND j.task_name='regimex.' || j.queue_name "
    "AND j.args->>'operation_id'=o.operation_id::text)"
)


def _log_invalid_operation(operation_id: UUID) -> None:
    # Validation errors may include private data from the operation document.
    logging.getLogger("regimex.recovery").error(
        "Skipped an inconsistent operation during recovery",
        extra={"action": "invalid_operation", "operation_id": str(operation_id)},
    )


def _recovery_batch(
    connection: psycopg.Connection[tuple[object, ...]],
    query: str,
    parameters: Sequence[object],
    limit: int,
    *,
    recheck_deliveries: bool = False,
) -> list[Operation]:
    # A bad row at the front of a SQL LIMIT would stall every subsequent pass.
    # Fetch only as many locked rows as can still fit in the repair batch.
    operations: list[Operation] = []
    with connection.cursor(name="regimex_recovery") as cursor:
        cursor.execute(query, parameters)
        while len(operations) < limit and (rows := cursor.fetchmany(limit - len(operations))):
            if recheck_deliveries:
                # Another recovery can enqueue a replacement after DECLARE but before
                # FETCH locks the still-queued operation. Check a fresh snapshot under
                # those locks before spending any of the remaining attempts.
                live = {
                    row[0]
                    for row in connection.execute(
                        "SELECT o.operation_id FROM regimex_operations o "
                        f"WHERE o.operation_id=ANY(%s) AND {_HAS_LIVE_DELIVERY}",
                        ([row[1] for row in rows],),
                    )
                }
                rows = [row for row in rows if row[1] not in live]
            for row in rows:
                try:
                    operations.append(_checked_operation(row))
                except Conflict, ValidationError:
                    _log_invalid_operation(cast(UUID, row[1]))
    return operations


_ANALYSIS_COLUMNS = (
    "a.analysis_id,a.snapshot_id,o.document,a.result,a.model_version_id,"
    "s.owner_id,o.operation_id,o.owner_id,o.kind,o.state,o.heartbeat_at"
)


_SNAPSHOT_COLUMNS = (
    "s.document,s.snapshot_id,s.owner_id,s.source_id,s.run_id,s.source_snapshot_id,"
    "s.content_sha256,s.object_key"
)


def _snapshot_record(row: tuple[object, ...]) -> SnapshotRecord:
    snapshot = SnapshotRecord.model_validate_json(json_bytes(row[0]))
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


def _model_record(row: tuple[object, ...]) -> ModelRecord:
    model = ModelRecord.model_validate_json(json_bytes(row[0]))
    if (
        model.model_version_id,
        model.architecture_id,
        model.bundle_sha256,
        model.manifest.key,
    ) != row[1:]:
        raise Conflict("The model document differs from its registered identity.")
    if model.inference_runtime.policy_sha256 != model.inference_policy_sha256:
        raise Conflict("The stored inference runtime differs from its policy digest.")
    return model


_OBJECT_COLUMNS = "o.document,o.object_key,o.sha256,o.size_bytes,o.version_id"


def _object_record(row: tuple[object, ...]) -> ObjectInfo:
    info = ObjectInfo.model_validate(row[0])
    if (info.key, info.sha256, info.size_bytes, info.version_id) != row[1:]:
        raise Conflict("The immutable object ledger differs from its stored generation.")
    return info


_MODEL_SELECT = (
    "SELECT m.document,m.model_version_id,m.architecture_id,m.bundle_sha256,m.manifest_key "
    "FROM regimex_models m "
)


def _visible_models(*, published_only: bool, active_only: bool = False) -> str:
    query = _MODEL_SELECT
    if active_only:
        query += (
            "JOIN regimex_deployment d ON d.singleton AND d.model_version_id=m.model_version_id "
        )
    query += "WHERE m.weights_deletion_id IS NULL"
    if published_only:
        query += (
            " AND EXISTS (SELECT 1 FROM regimex_publication_audit p "
            "WHERE p.model_version_id=m.model_version_id)"
        )
    return query


def _schema_name(schema: str) -> str:
    if re.fullmatch(r"[a-z][a-z0-9_]{0,62}", schema) is None:
        raise ValueError("database schema must be a lowercase PostgreSQL identifier")
    return schema


def create_queue_app(dsn: str, *, schema: str = "public") -> procrastinate.App:
    return procrastinate.App(
        connector=procrastinate.SyncPsycopgConnector(
            conninfo=dsn,
            kwargs={"options": _connection_options(_schema_name(schema)), "connect_timeout": 5},
        )
    )


def _connection_options(schema: str, *, idle_transaction_seconds: int = 10) -> str:
    return (
        f"-csearch_path={schema} -cstatement_timeout=10000 -ctimezone=UTC "
        f"-cidle_in_transaction_session_timeout={idle_transaction_seconds}s -clock_timeout=5000"
    )


class DatabaseRepository:
    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "public",
        queue_app: procrastinate.App | None = None,
    ) -> None:
        self._dsn = dsn
        self.schema = _schema_name(schema)
        self.queue_app = queue_app or create_queue_app(dsn, schema=schema)
        self._read_pool: read_sessions.Pool | None = None

    @contextmanager
    def serve_reads(self, *, max_size: int) -> Iterator[None]:
        """Keep read sessions within the lifetime of one serving API process."""
        pool: read_sessions.Pool = ConnectionPool(
            self._dsn,
            kwargs={
                "options": _connection_options(self.schema) + " -cdefault_transaction_read_only=on",
                "application_name": service_application_name(self.schema),
                "connect_timeout": 5,
                # Resetting a session also drops server-side prepared statements.
                "prepare_threshold": None,
            },
            min_size=1,
            max_size=max_size,
            timeout=5,
            open=False,
        )
        with pool:
            self._read_pool = pool
            try:
                yield
            finally:
                self._read_pool = None

    def read_record(
        self, query: str, parameters: Sequence[object], *, binary: bool = False
    ) -> tuple[object, ...] | None:
        """Run a parameterized single-row SELECT without exposing a pooled connection."""
        if self._read_pool is None:
            with self.connection() as connection:
                return connection.execute(query, parameters, binary=binary).fetchone()
        return read_sessions.read_record(
            self._read_pool, read_sessions.Lookup(query, parameters, binary)
        )

    @contextmanager
    def read_connection(
        self, *, single_statement: bool = False
    ) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
        """Borrow a session for a short read. Writers and lock owners use connection()."""
        if self._read_pool is None:
            with self.connection() as connection:
                yield connection
            return
        with read_sessions.read_connection(
            self._read_pool, single_statement=single_statement
        ) as connection:
            yield connection

    def _connect[Session: psycopg.Connection[tuple[object, ...]]](
        self, connect: Callable[..., Session]
    ) -> Session:
        return connect(
            self._dsn,
            options=_connection_options(self.schema),
            application_name=service_application_name(self.schema),
            connect_timeout=5,
        )

    @contextmanager
    def connection(
        self, *, heartbeat: bool = False
    ) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
        connect: Callable[..., psycopg.Connection[tuple[object, ...]]] = (
            HeartbeatConnection.connect if heartbeat else psycopg.connect
        )
        with self._connect(connect) as connection:
            read_sessions.require_ready(connection)
            connection.autocommit = False
            yield connection

    def migrate(self) -> None:
        """Explicit operator action; API startup never creates or changes schema."""
        from alembic import command
        from alembic.config import Config
        from sqlalchemy import create_engine

        engine = create_engine(
            "postgresql+psycopg://",
            creator=lambda: psycopg.connect(
                self._dsn,
                # Alembic loads and runs Python revisions between statements while
                # the transaction holds the schema's migration lock.
                options=_connection_options(self.schema, idle_transaction_seconds=120),
                connect_timeout=5,
            ),
        )
        try:
            with engine.begin() as connection:
                guard_migration(
                    cast(
                        psycopg.Connection[tuple[object, ...]],
                        connection.connection.driver_connection,
                    ),
                    self.schema,
                )
                connection.exec_driver_sql(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"regimex-migration:{self.schema}",),
                )
                connection.exec_driver_sql(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
                config = Config()
                config.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
                config.attributes["connection"] = connection
                config.attributes["schema"] = self.schema
                if (
                    connection.exec_driver_sql("SELECT to_regclass('alembic_version')").scalar_one()
                    is None
                ):
                    # Later application migrations may reference queue tables.
                    command.upgrade(config, "0001_initial")
                exists: object = connection.exec_driver_sql(
                    "SELECT to_regclass('procrastinate_jobs')"
                ).scalar_one()
                if exists is None:
                    # Execute the exact pinned queue library's schema on this same
                    # connection, including its own schema version metadata.
                    connection.exec_driver_sql(
                        self.queue_app.schema_manager.get_schema().replace("%", "%%")
                    )
                    connection.exec_driver_sql(
                        "INSERT INTO regimex_queue_schema (singleton,schema_sha256) "
                        "VALUES (true,%s)",
                        (self._queue_schema_sha256,),
                    )
                else:
                    recorded = connection.exec_driver_sql(
                        "SELECT schema_sha256 FROM regimex_queue_schema WHERE singleton"
                    ).scalar_one_or_none()
                    if recorded != self._queue_schema_sha256:
                        raise RuntimeError("Queue schema differs from the pinned reviewed schema.")
                command.upgrade(config, "head")
        finally:
            engine.dispose()

    def accepts_writes(self, connection: psycopg.Connection[tuple[object, ...]]) -> bool:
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
            (self.schema, self.schema),
        ).fetchone() == (True,)

    def readiness(self, *, require_model: bool = False, require_writable: bool = True) -> bool:
        try:
            with self.connection() as connection:
                row = connection.execute(
                    "SELECT to_regclass('alembic_version'), to_regclass('regimex_objects'), "
                    "to_regclass('regimex_snapshots'), to_regclass('regimex_analyses'), "
                    "to_regclass('regimex_operations'), to_regclass('regimex_deliveries'), "
                    "to_regclass('procrastinate_jobs'), to_regclass('procrastinate_events')"
                ).fetchone()
                if row is None or any(value is None for value in row):
                    return False
                if require_writable and not self.accepts_writes(connection):
                    return False
                revision = connection.execute("SELECT version_num FROM alembic_version").fetchone()
                queue_schema = connection.execute(
                    "SELECT schema_sha256 FROM regimex_queue_schema WHERE singleton"
                ).fetchone()
                if revision != (_REVISION,) or queue_schema != (self._queue_schema_sha256,):
                    return False
                if require_model:
                    self._model(connection, "active")
                return True
        except psycopg.Error, ServiceError, ValidationError:
            return False

    @cached_property
    def _queue_schema_sha256(self) -> str:
        return hashlib.sha256(self.queue_app.schema_manager.get_schema().encode()).hexdigest()

    @staticmethod
    def _admin(principal: Principal) -> None:
        if principal.role != "admin":
            raise Forbidden()

    def create_token(
        self, owner_id: str, role: Role, *, source_namespace: str | None = None
    ) -> str:
        """Provision locally; the raw credential is returned once and never persisted."""
        with self.connection() as connection:
            return self._create_token(connection, owner_id, role, source_namespace)

    def _create_token(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        owner_id: str,
        role: Role,
        source_namespace: str | None,
    ) -> str:
        token_id = uuid4()
        principal = Principal(
            owner_id=owner_id,
            role=role,
            token_id=token_id,
            source_namespace=source_namespace,
        )
        if (role == "integration") != (source_namespace is not None):
            raise ValueError("only integration credentials require a bound source namespace")
        if role == "integration":
            from regimex.infrastructure.integration_repository import provision_integration_token

            assert source_namespace is not None
            return provision_integration_token(self, connection, owner_id, source_namespace)
        token = "rgx_" + secrets.token_urlsafe(32)
        from regimex.infrastructure.identity_namespaces import reserve_local_owner

        reserve_local_owner(connection, owner_id)
        connection.execute(
            "INSERT INTO regimex_tokens "
            "(token_id,token_sha256,owner_id,role,source_namespace,created_at) "
            "VALUES (%s,%s,%s,%s,%s,%s)",
            (
                token_id,
                hashlib.sha256(token.encode()).hexdigest(),
                principal.owner_id,
                role,
                source_namespace,
                datetime.now(UTC),
            ),
        )
        return token

    def authenticate(self, token: str) -> Principal:
        from regimex.infrastructure.integration_repository import authenticate_token

        with self.connection() as connection:
            return authenticate_token(connection, token)

    def revoke_token(self, token_id: UUID) -> None:
        from regimex.infrastructure.integration_repository import revoke_token

        revoke_token(self, token_id)

    def issue_token(
        self,
        owner_id: str,
        role: Role,
        *,
        source_namespace: str | None = None,
        save: Callable[[str], None] | None = None,
    ) -> tuple[Principal, str]:
        from regimex.infrastructure.integration_repository import authenticate_token

        with self.connection() as connection:
            token = self._create_token(connection, owner_id, role, source_namespace)
            principal = authenticate_token(connection, token, touch=False)
            # A local write failure must roll back both the token and its audit records.
            if save is not None:
                save(token)
        return principal, token

    @staticmethod
    def _object(connection: psycopg.Connection[tuple[object, ...]], value: ObjectInfo) -> None:
        from regimex.infrastructure.resource_lifecycle import require_object_key

        require_object_key(connection, value.key)
        connection.execute(
            "INSERT INTO regimex_objects (object_key,sha256,size_bytes,version_id,document) "
            "VALUES (%s,%s,%s,%s,%s) ON CONFLICT (object_key) DO NOTHING",
            (
                value.key,
                value.sha256,
                value.size_bytes,
                value.version_id,
                Jsonb(value.model_dump()),
            ),
        )
        row = connection.execute(
            f"SELECT {_OBJECT_COLUMNS} FROM regimex_objects o WHERE o.object_key=%s", (value.key,)
        ).fetchone()
        if row is None or _object_record(row) != value:
            raise Conflict(
                "The immutable object key already identifies different bytes or a version."
            )

    def add_snapshot(self, record: SnapshotRecord) -> SnapshotRecord:
        with self.connection() as connection:
            return self._add_snapshot(connection, record)

    @staticmethod
    def existing_snapshot(
        connection: psycopg.Connection[tuple[object, ...]],
        owner_id: str,
        source_id: str,
        run_id: str,
        source_snapshot_id: str,
        content_sha256: str,
    ) -> SnapshotRecord | None:
        from regimex.infrastructure.resource_lifecycle import require_snapshot_identity

        require_snapshot_identity(connection, owner_id, source_id, run_id, source_snapshot_id)
        row = connection.execute(
            f"SELECT {_SNAPSHOT_COLUMNS} FROM regimex_snapshots s WHERE "
            "owner_id=%s AND source_id=%s AND run_id=%s AND source_snapshot_id=%s",
            (owner_id, source_id, run_id, source_snapshot_id),
        ).fetchone()
        if row is None:
            return None
        existing = _snapshot_record(row)
        if existing.content_sha256 != content_sha256:
            raise Conflict("The source snapshot identity already has different content.")
        return existing

    def _add_snapshot(
        self, connection: psycopg.Connection[tuple[object, ...]], record: SnapshotRecord
    ) -> SnapshotRecord:
        from regimex.infrastructure.storage_quotas import record_owned_object

        self._lock(connection, f"owner-payload:{record.owner_id}")
        self._lock(connection, f"owner:{record.owner_id}")
        existing = self.existing_snapshot(
            connection,
            record.owner_id,
            record.source_id,
            record.run_id,
            record.source_snapshot_id,
            record.content_sha256,
        )
        if existing is not None:
            if existing.object.key == record.object.key and existing.object != record.object:
                raise Conflict("The immutable object key already identifies another generation.")
            return existing
        record_owned_object(connection, record.owner_id, record.source_id, record.object)
        self._object(connection, record.object)
        connection.execute(
            "INSERT INTO regimex_snapshots "
            "(snapshot_id,owner_id,source_id,run_id,source_snapshot_id,content_sha256,"
            "object_key,document,identifiers_search) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                record.snapshot_id,
                record.owner_id,
                record.source_id,
                record.run_id,
                record.source_snapshot_id,
                record.content_sha256,
                record.object.key,
                Jsonb(record.model_dump(mode="json")),
                search_text(
                    record.source_id,
                    record.run_id,
                    record.source_snapshot_id,
                    *record.instrument_ids,
                ),
            ),
        )
        return record

    def get_snapshot_internal(self, snapshot_id: UUID) -> SnapshotRecord:
        with self.read_connection(single_statement=True) as connection:
            return self._snapshot(connection, snapshot_id)

    @staticmethod
    def _snapshot(
        connection: psycopg.Connection[tuple[object, ...]], snapshot_id: UUID, *, lock: bool = False
    ) -> SnapshotRecord:
        row = connection.execute(
            f"SELECT {_SNAPSHOT_COLUMNS} FROM regimex_snapshots s WHERE snapshot_id=%s"
            + (" FOR UPDATE" if lock else ""),
            (snapshot_id,),
        ).fetchone()
        if row is None:
            raise NotFound()
        return _snapshot_record(row)

    def get_snapshot(self, principal: Principal, snapshot_id: UUID) -> SnapshotRecord:
        result = self.get_snapshot_internal(snapshot_id)
        self._authorize_snapshot(principal, result)
        return result

    def get_snapshots(
        self, principal: Principal, snapshot_ids: tuple[UUID, ...]
    ) -> tuple[SnapshotRecord, ...]:
        if not snapshot_ids:
            return ()
        with self.read_connection(single_statement=True) as connection:
            rows = connection.execute(
                f"SELECT {_SNAPSHOT_COLUMNS} FROM unnest(%s::uuid[]) "
                "WITH ORDINALITY AS requested(id, pos) "
                "JOIN regimex_snapshots s ON s.snapshot_id=requested.id AND s.owner_id=%s "
                "ORDER BY requested.pos",
                (list(snapshot_ids), principal.owner_id),
            ).fetchall()
        if len(rows) != len(snapshot_ids):
            raise NotFound()
        records = tuple(_snapshot_record(row) for row in rows)
        for record in records:
            self._authorize_snapshot(principal, record)
        return records

    @staticmethod
    def _authorize_snapshot(principal: Principal, snapshot: SnapshotRecord) -> None:
        if (
            snapshot.owner_id != principal.owner_id
            or (
                principal.role == "integration" and snapshot.source_id != principal.source_namespace
            )
            or (principal.run_scope is not None and snapshot.run_id != principal.run_scope)
        ):
            raise NotFound()

    def list_snapshots(
        self, principal: Principal, *, limit: int = 100, offset: int = 0
    ) -> tuple[SnapshotRecord, ...]:
        self._page(limit, offset)
        with self.read_connection(single_statement=True) as connection:
            query = f"SELECT {_SNAPSHOT_COLUMNS} FROM regimex_snapshots s WHERE owner_id=%s"
            parameters: list[object] = [principal.owner_id]
            if principal.role == "integration":
                query += " AND source_id=%s"
                parameters.append(principal.source_namespace)
                if principal.run_scope is not None:
                    query += " AND run_id=%s"
                    parameters.append(principal.run_scope)
            rows = connection.execute(
                query + " ORDER BY snapshot_id LIMIT %s OFFSET %s", [*parameters, limit, offset]
            ).fetchall()
        return tuple(_snapshot_record(row) for row in rows)

    def register_model(self, principal: Principal, record: ModelRecord) -> ModelRecord:
        self._admin(principal)
        with self.connection() as connection:
            self.lock_catalog_identity(connection, "model", record.model_version_id)
            self._require_unreserved_version(connection, record.model_version_id)
            return self._register_model(connection, record)

    @staticmethod
    def _require_unreserved_version(
        connection: psycopg.Connection[tuple[object, ...]], model_version_id: str
    ) -> None:
        # A completed fit still owns its version after weight deletion. A stale
        # reservation alongside an independent import can replay that exact import.
        reserved = connection.execute(
            "SELECT 1 FROM regimex_training_runs t WHERE t.model_version_id=%s "
            "AND (t.committed_model_version_id IS NOT NULL OR NOT EXISTS "
            "(SELECT 1 FROM regimex_models m WHERE m.model_version_id=t.model_version_id))",
            (model_version_id,),
        ).fetchone()
        if reserved is not None:
            raise Conflict("This model version is reserved by an administrative training run.")

    def existing_registration(
        self, principal: Principal, model_version_id: str
    ) -> ModelRecord | None:
        self._admin(principal)
        with self.connection() as connection:
            try:
                return self._model(connection, model_version_id)
            except NotFound:
                # A pending or discarded candidate still owns its version ID.
                # Reject it before an import uploads another copy of the bundle.
                self._require_unreserved_version(connection, model_version_id)
                return None

    def _register_model(
        self, connection: psycopg.Connection[tuple[object, ...]], record: ModelRecord
    ) -> ModelRecord:
        if record.model_version_id == "active":
            raise Conflict("The active alias cannot be used as an immutable model version.")
        self._object(connection, record.manifest)
        for member in record.members.values():
            self._object(connection, member)
        connection.execute(
            "INSERT INTO regimex_models "
            "(model_version_id,architecture_id,bundle_sha256,manifest_key,document) "
            "VALUES (%s,%s,%s,%s,%s) ON CONFLICT (model_version_id) DO NOTHING",
            (
                record.model_version_id,
                record.architecture_id,
                record.bundle_sha256,
                record.manifest.key,
                Jsonb(record.model_dump(mode="json")),
            ),
        )
        existing = self._model(connection, record.model_version_id)
        if existing.model_dump(exclude={"created_at"}) != record.model_dump(exclude={"created_at"}):
            raise Conflict("The model version is immutable and already has other metadata.")
        for path, member in record.members.items():
            connection.execute(
                "INSERT INTO regimex_model_members (model_version_id,member_path,object_key) "
                "VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                (record.model_version_id, path, member.key),
            )
        return existing

    @staticmethod
    def _model(
        connection: psycopg.Connection[tuple[object, ...]],
        model_version_id: str,
        *,
        lock: bool = False,
    ) -> ModelRecord:
        if model_version_id == "active":
            row = connection.execute(
                _MODEL_SELECT + "JOIN regimex_deployment d "
                "ON m.model_version_id=d.model_version_id WHERE d.singleton "
                "AND m.weights_deletion_id IS NULL" + (" FOR SHARE OF m" if lock else "")
            ).fetchone()
        else:
            row = connection.execute(
                _MODEL_SELECT + "WHERE model_version_id=%s "
                "AND weights_deletion_id IS NULL" + (" FOR SHARE" if lock else ""),
                (model_version_id,),
            ).fetchone()
        if row is None:
            raise NotFound(
                "No registered model matches the requested version or active deployment."
            )
        return _model_record(row)

    def get_model(self, model_version_id: str) -> ModelRecord:
        with self.read_connection(single_statement=True) as connection:
            return self._model(connection, model_version_id)

    def get_active_model(self) -> ModelRecord | None:
        try:
            return self.get_model("active")
        except NotFound:
            return None

    def list_models(
        self,
        principal: Principal,
        *,
        limit: int = 100,
        offset: int = 0,
        published_only: bool = False,
    ) -> tuple[ModelRecord, ...]:
        self._page(limit, offset)
        query = _visible_models(published_only=published_only or principal.role != "admin")
        with self.read_connection(single_statement=True) as connection:
            rows = connection.execute(
                query + " ORDER BY model_version_id LIMIT %s OFFSET %s", (limit, offset)
            ).fetchall()
        return tuple(_model_record(row) for row in rows)

    def model_catalog(
        self, principal: Principal, *, limit: int, offset: int, published_only: bool
    ) -> tuple[tuple[ModelRecord, ...], str | None]:
        with self.read_connection(single_statement=True) as connection:
            return self.model_catalog_query(
                principal, limit=limit, offset=offset, published_only=published_only
            ).fetch(connection)

    def model_catalog_query(
        self,
        principal: Principal,
        *,
        limit: int,
        offset: int,
        published_only: bool,
    ) -> read_sessions.ReadQuery[tuple[tuple[ModelRecord, ...], str | None]]:
        self._page(limit, offset)
        page = _visible_models(published_only=published_only or principal.role != "admin")
        active = _visible_models(published_only=principal.role != "admin", active_only=True)
        return read_sessions.ReadQuery(
            f"SELECT false AS active, page.* FROM ({page} ORDER BY model_version_id "
            f"LIMIT %s OFFSET %s) page UNION ALL "
            f"SELECT true, current.* FROM ({active}) current "
            "ORDER BY active, model_version_id",
            (limit, offset),
            self._catalog,
        )

    @staticmethod
    def _catalog(rows: list[read_sessions.Row]) -> tuple[tuple[ModelRecord, ...], str | None]:
        items = []
        active_version = None
        for row in rows:
            model = _model_record(row[1:])
            if row[0]:
                active_version = model.model_version_id
            else:
                items.append(model)
        return tuple(items), active_version

    @staticmethod
    def _published(
        connection: psycopg.Connection[tuple[object, ...]], model_version_id: str
    ) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM regimex_publication_audit WHERE model_version_id=%s LIMIT 1",
                (model_version_id,),
            ).fetchone()
            is not None
        )

    def get_model_for_principal(self, principal: Principal, model_version_id: str) -> ModelRecord:
        with self.read_connection() as connection:
            model = self._model(connection, model_version_id)
            if principal.role != "admin" and not self._published(
                connection, model.model_version_id
            ):
                raise NotFound()
            return model

    def get_visible_model(self, principal: Principal, model_version_id: str) -> ModelRecord:
        return self.get_model_for_principal(principal, model_version_id)

    def activate_model(
        self, principal: Principal, model_version_id: str, *, expected_previous: str | None
    ) -> ModelRecord:
        self._admin(principal)
        if model_version_id == "active":
            raise Conflict("Activation requires an immutable model version.")
        with self.connection() as connection:
            candidate = connection.execute(
                "SELECT 1 FROM regimex_training_runs WHERE model_version_id=%s AND NOT external",
                (model_version_id,),
            ).fetchone()
            if candidate is not None:
                raise Conflict("Training candidates require evaluated administrative publication.")
            return self._activate_model(
                connection,
                principal.owner_id,
                model_version_id,
                expected_previous=expected_previous,
            )

    def _activate_model(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        owner_id: str,
        model_version_id: str,
        *,
        expected_previous: str | None,
        evaluation_run_id: UUID | None = None,
        operation_id: UUID | None = None,
    ) -> ModelRecord:
        self._lock(connection, "publication")
        model = self._model(connection, model_version_id, lock=True)
        row = connection.execute(
            "SELECT model_version_id FROM regimex_deployment WHERE singleton FOR UPDATE"
        ).fetchone()
        previous = None if row is None else cast(str, row[0])
        if previous != expected_previous:
            raise Conflict("The active deployment changed; reload before publishing.")
        connection.execute(
            "INSERT INTO regimex_deployment (singleton,model_version_id) VALUES (true,%s) "
            "ON CONFLICT (singleton) DO UPDATE SET model_version_id=EXCLUDED.model_version_id",
            (model.model_version_id,),
        )
        connection.execute(
            "INSERT INTO regimex_publication_audit "
            "(publication_id,owner_id,previous_model_version_id,model_version_id,published_at,"
            "evaluation_run_id,operation_id) VALUES (%s,%s,%s,%s,clock_timestamp(),%s,%s)",
            (uuid4(), owner_id, previous, model.model_version_id, evaluation_run_id, operation_id),
        )
        return model

    def _lock(self, connection: psycopg.Connection[tuple[object, ...]], scope: str) -> None:
        connection.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (f"regimex:{self.schema}:{scope}",),
        )

    def lock_catalog_identity(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        kind: Literal["dataset", "reference", "model"],
        identifier: str,
    ) -> None:
        # Job reservations and imported resources occupy separate tables. Both
        # writers must lock their common identity before checking the other table.
        self._lock(connection, f"catalog:{kind}:{identifier}")

    def _enqueue(
        self, connection: psycopg.Connection[tuple[object, ...]], operation: Operation
    ) -> None:
        scheduled_at = None
        if operation.attempt:
            # PostgreSQL decides when deliveries become due, including across worker hosts.
            delay = timedelta(seconds=min(2**operation.attempt, 60))
            scheduled_at = self._now(connection) + delay
        job_id = self.queue_app.configure_task(
            name="regimex.analysis" if operation.kind == "analysis" else "regimex.admin",
            queue="analysis" if operation.kind == "analysis" else "admin",
            connection=connection,
            schedule_at=scheduled_at,
        ).defer(operation_id=str(operation.operation_id))
        connection.execute(
            "INSERT INTO regimex_deliveries (operation_id,job_id) VALUES (%s,%s)",
            (operation.operation_id, job_id),
        )

    def _retry_predecessor(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        principal: Principal,
        snapshot_id: UUID,
        retry_of: UUID,
    ) -> Operation:
        previous = self._summary(connection, principal, retry_of)
        if previous.snapshot_id != snapshot_id:
            raise NotFound()
        if previous.operation.state not in {"failed", "cancelled"}:
            raise ServiceError(
                "retry_not_available", "Only a failed or cancelled analysis can be retried.", 409
            )
        return previous.operation

    def submit_analysis(
        self,
        principal: Principal,
        snapshot_id: UUID,
        *,
        model_version_id: str = "active",
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str,
        max_pending: int = 8,
        integration_max_pending: int = 32,
        retry_of: UUID | None = None,
    ) -> AnalysisRecord:
        receipt = self.accept_analysis(
            principal,
            snapshot_id,
            model_version_id=model_version_id,
            idempotency_key=idempotency_key,
            request_sha256=request_sha256,
            launch_source=launch_source,
            max_pending=max_pending,
            integration_max_pending=integration_max_pending,
            retry_of=retry_of,
        )
        return self.record_for_receipt(principal, receipt)

    def record_for_receipt(self, principal: Principal, receipt: AnalysisSummary) -> AnalysisRecord:
        if receipt.result_available:
            return self.get_analysis(principal, receipt.analysis_id)
        return AnalysisRecord(
            analysis_id=receipt.analysis_id,
            snapshot_id=receipt.snapshot_id,
            operation=receipt.operation,
        )

    def accept_analysis(
        self,
        principal: Principal,
        snapshot_id: UUID,
        *,
        model_version_id: str = "active",
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str,
        max_pending: int = 8,
        integration_max_pending: int = 32,
        retry_of: UUID | None = None,
    ) -> AnalysisSummary:
        if max_pending < 1 or not 1 <= integration_max_pending <= 1000:
            raise ValueError("pending quotas must be positive and integration quota at most 1000")
        with self.connection() as connection:
            if principal.role == "integration":
                from regimex.infrastructure.integration_limits import lock_integration
                from regimex.infrastructure.integration_repository import require_integration

                lock_integration(self, connection, principal)
                require_integration(connection, principal, scopes=("analyze",))
            # One owner lock protects the shared quota across keys. Check for a
            # replay before resolving "active" so it returns the original model.
            self._lock(connection, f"owner:{principal.owner_id}")
            row = connection.execute(
                "SELECT a.analysis_id,o.request_sha256,a.retry_of FROM regimex_operations o "
                "LEFT JOIN regimex_analyses a ON a.operation_id=o.operation_id "
                "WHERE o.owner_id=%s AND o.kind='analysis' AND o.idempotency_key=%s",
                (principal.owner_id, idempotency_key),
            ).fetchone()
            if row is not None:
                # Deleted analyses leave their operation and idempotency key behind.
                if row[0] is None:
                    raise NotFound()
                replay = self._summary(connection, principal, cast(UUID, row[0]))
                if row[1] == request_sha256:
                    return replay
                # A stored request can predate recording the retry's predecessor.
                # Preserve its digest and bind an eligible predecessor once under the owner lock.
                intake = {"snapshot_id": str(snapshot_id), "model_version_id": model_version_id}
                if (
                    replay.snapshot_id == snapshot_id
                    and hashlib.sha256(json_bytes(intake)).hexdigest() == row[1]
                ):
                    if retry_of is None or retry_of == row[2]:
                        return replay
                    if row[2] is None:
                        previous = self._retry_predecessor(
                            connection, principal, snapshot_id, retry_of
                        )
                        if (
                            previous.operation_id != replay.operation.operation_id
                            and previous.updated_at <= replay.operation.created_at
                        ):
                            connection.execute(
                                "UPDATE regimex_analyses SET retry_of=%s WHERE analysis_id=%s",
                                (retry_of, replay.analysis_id),
                            )
                            return replay
                raise Conflict("The idempotency key was already used for a different request.")
            snapshot = self._snapshot(connection, snapshot_id)
            self._authorize_snapshot(principal, snapshot)
            if retry_of is not None:
                self._retry_predecessor(connection, principal, snapshot_id, retry_of)
            count = connection.execute(
                "SELECT count(*) FROM regimex_operations WHERE owner_id=%s "
                "AND state IN ('queued','running','cancel_requested')",
                (principal.owner_id,),
            ).fetchone()
            assert count is not None
            if cast(int, count[0]) >= max_pending:
                raise CapacityExceeded()
            if principal.role == "integration":
                from regimex.infrastructure.integration_limits import check_pending

                check_pending(connection, principal, integration_max_pending)
            try:
                model = self._model(connection, model_version_id)
            except NotFound:
                if model_version_id != "active":
                    raise
                raise ServiceError(
                    "model_unavailable",
                    "Ask an administrator to activate a published model.",
                    409,
                ) from None
            if not self._published(connection, model.model_version_id):
                raise NotFound("Analysis requires an explicitly published model version.")
            operation_id = uuid4()
            now = self._now(connection)
            operation = Operation(
                operation_id=operation_id,
                owner_id=principal.owner_id,
                kind="analysis",
                launch_source=launch_source,
                resource_id=str(operation_id),
                request_sha256=request_sha256,
                idempotency_key=idempotency_key,
                model=ResolvedModel(
                    model_version_id=model.model_version_id,
                    bundle_sha256=model.bundle_sha256,
                    inference_policy_sha256=model.inference_policy_sha256,
                ),
                created_at=now,
                updated_at=now,
            )
            connection.execute(
                "INSERT INTO regimex_operations "
                "(operation_id,owner_id,kind,idempotency_key,request_sha256,state,document) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (
                    operation_id,
                    operation.owner_id,
                    operation.kind,
                    idempotency_key,
                    request_sha256,
                    operation.state,
                    Jsonb(operation.model_dump(mode="json")),
                ),
            )
            connection.execute(
                "INSERT INTO regimex_analyses "
                "(analysis_id,operation_id,snapshot_id,model_version_id,"
                "model_version_search,retry_of) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                (
                    operation_id,
                    operation_id,
                    snapshot_id,
                    model.model_version_id,
                    search_text(model.model_version_id),
                    retry_of,
                ),
            )
            self._enqueue(connection, operation)
            return self._summary(connection, principal, operation_id)

    @staticmethod
    def _analysis(
        connection: psycopg.Connection[tuple[object, ...]], operation_id: UUID
    ) -> AnalysisRecord:
        row = connection.execute(
            f"SELECT {_ANALYSIS_COLUMNS} "
            "FROM regimex_analyses a JOIN regimex_snapshots s ON s.snapshot_id=a.snapshot_id "
            "JOIN regimex_operations o ON a.operation_id=o.operation_id WHERE o.operation_id=%s",
            (operation_id,),
        ).fetchone()
        if row is None:
            raise NotFound()
        return DatabaseRepository._analysis_record(row)

    @staticmethod
    def _analysis_record(row: tuple[object, ...]) -> AnalysisRecord:
        record = AnalysisRecord(
            analysis_id=cast(UUID, row[0]),
            snapshot_id=cast(UUID, row[1]),
            operation=_checked_operation((row[2], *row[6:])),
            result=None if row[3] is None else _RESULT.validate_python(row[3], strict=True),
        )
        if (
            record.operation.kind != "analysis"
            or record.operation.resource_id != str(record.analysis_id)
            or record.operation.owner_id != row[5]
            or record.operation.model is None
            or record.operation.model.model_version_id != row[4]
        ):
            raise Conflict("The analysis differs from its owned snapshot, model or job.")
        if (record.operation.state == "succeeded") != (record.result is not None) or (
            record.result is not None
            and hashlib.sha256(json_bytes(record.result)).hexdigest()
            != record.operation.result_sha256
        ):
            raise Conflict("The persisted analysis result does not match its committed digest.")
        return record

    def get_analysis_internal(self, operation_id: UUID) -> AnalysisRecord:
        with self.connection() as connection:
            return self._analysis(connection, operation_id)

    def analysis_inputs(
        self, operation_id: UUID
    ) -> tuple[AnalysisRecord, SnapshotRecord, ModelRecord]:
        """Read a worker's input records before it starts accessing object storage."""
        with self.connection() as connection:
            analysis = self._analysis(connection, operation_id)
            snapshot = self._snapshot(connection, analysis.snapshot_id)
            # _analysis checks the resolved model against the intake row.
            assert analysis.operation.model is not None
            model = self._model(connection, analysis.operation.model.model_version_id)
        return analysis, snapshot, model

    def get_analysis(self, principal: Principal, analysis_id: UUID) -> AnalysisRecord:
        return self.analysis_with_summary(principal, analysis_id)[0]

    def analysis_with_summary(
        self, principal: Principal, analysis_id: UUID
    ) -> tuple[AnalysisRecord, AnalysisSummary]:
        with self.connection() as connection:
            summary = self._summary(connection, principal, analysis_id)
            record = self._analysis(connection, summary.operation.operation_id)
            if record.analysis_id != analysis_id or record.snapshot_id != summary.snapshot_id:
                raise Conflict("The stored job does not belong to the requested analysis.")
            return record, summary

    def result_document(
        self, principal: Principal, analysis_id: UUID
    ) -> tuple[AnalysisSummary, bytes]:
        scope, parameters = analysis_scope(principal)
        row = self.read_record(
            f"SELECT {self.summary_columns()},"
            f"convert_to(a.result::text,'UTF8') {scope} AND a.analysis_id=%s",
            [*parameters, analysis_id],
            binary=True,
        )
        if row is None:
            raise NotFound()
        summary = self._summary_row(row[:-1])
        if not summary.result_available:
            raise Conflict("The analysis has no committed successful result.")
        payload = cast(bytes, row[-1])
        digest = summary.operation.result_sha256
        if hashlib.sha256(payload).hexdigest() != digest:
            # Earlier writes used the driver's JSON spacing and key order. Their
            # committed digest covers the same canonical bytes as current writes.
            try:
                payload = json_bytes(decode_json(payload))
            except ValueError as exc:
                raise Conflict("The persisted analysis result is invalid.") from exc
            if hashlib.sha256(payload).hexdigest() != digest:
                raise Conflict("The persisted analysis result does not match its committed digest.")
        if len(payload) > MAX_INPUT_BYTES:
            raise Conflict("The persisted analysis result exceeds its download limit.")
        return summary, payload

    @staticmethod
    def snapshot_and_latest_analysis(
        row: tuple[object, ...],
    ) -> tuple[SnapshotRecord, AnalysisSummary | None]:
        (
            analysis_id,
            has_result,
            has_report,
            job,
            job_id,
            owner,
            kind,
            state,
            heartbeat,
            model_version_id,
            *metadata,
        ) = row
        snapshot = _snapshot_record(tuple(metadata))
        if analysis_id is None:
            return snapshot, None
        summary = AnalysisSummary(
            analysis_id=cast(UUID, analysis_id),
            snapshot_id=snapshot.snapshot_id,
            snapshot_sha256=snapshot.content_sha256,
            source_id=snapshot.source_id,
            run_id=snapshot.run_id,
            source_snapshot_id=snapshot.source_snapshot_id,
            instrument_ids=snapshot.instrument_ids,
            step_count=snapshot.step_count,
            operation=_checked_operation((job, job_id, owner, kind, state, heartbeat)),
            result_available=cast(bool, has_result),
            report_available=cast(bool, has_report),
        )
        if (
            summary.operation.kind != "analysis"
            or summary.operation.resource_id != str(summary.analysis_id)
            or summary.operation.owner_id != snapshot.owner_id
            or summary.operation.model is None
            or summary.operation.model.model_version_id != model_version_id
        ):
            raise Conflict("The stored job does not belong to this analysis and snapshot.")
        if summary.report_available and not summary.result_available:
            raise Conflict("The report is visible without a committed result.")
        if (summary.operation.state == "succeeded") != summary.result_available:
            raise Conflict("The analysis result visibility differs from its committed state.")
        return snapshot, summary

    @classmethod
    def _summary_row(cls, row: tuple[object, ...] | None) -> AnalysisSummary:
        if row is None:
            raise NotFound()
        _, summary = cls.snapshot_and_latest_analysis(row)
        assert summary is not None
        return summary

    @staticmethod
    def summary_columns(*, include_report: bool = False) -> str:
        reports = "FROM regimex_analysis_reports r WHERE r.analysis_id=a.analysis_id"
        report = (
            f"(SELECT r.document {reports})" if include_report else f"EXISTS(SELECT 1 {reports})"
        )
        return (
            f"a.analysis_id,a.result IS NOT NULL,{report},o.document,o.operation_id,"
            f"o.owner_id,o.kind,o.state,o.heartbeat_at,a.model_version_id,{_SNAPSHOT_COLUMNS}"
        )

    @classmethod
    def _summary_query(
        cls, principal: Principal, analysis_id: UUID | None = None, *, include_report: bool = False
    ) -> tuple[str, list[object]]:
        scope, parameters = analysis_scope(principal)
        if analysis_id is not None:
            scope += " AND a.analysis_id=%s"
            parameters.append(analysis_id)
        return f"SELECT {cls.summary_columns(include_report=include_report)} {scope}", parameters

    @classmethod
    def _summary(
        cls,
        connection: psycopg.Connection[tuple[object, ...]],
        principal: Principal,
        analysis_id: UUID,
    ) -> AnalysisSummary:
        query, parameters = cls._summary_query(principal, analysis_id)
        return cls._summary_row(connection.execute(query, parameters).fetchone())

    def get_analysis_summary(self, principal: Principal, analysis_id: UUID) -> AnalysisSummary:
        return self._summary_row(self.read_record(*self._summary_query(principal, analysis_id)))

    def list_analysis_summaries(
        self,
        principal: Principal,
        *,
        limit: int = 100,
        offset: int = 0,
        q: str = "",
        state: HistoryState | None = None,
        snapshot_id: UUID | None = None,
    ) -> tuple[AnalysisSummary, ...]:
        self._page(limit, offset)
        predicate, filter_parameters = analysis_filters(AnalysisHistoryFilter(q=q, state=state))
        with self.read_connection(single_statement=True) as connection:
            query, parameters = self._summary_query(principal)
            if snapshot_id is not None:
                query += " AND a.snapshot_id=%s"
                parameters.append(snapshot_id)
            query += " AND " + predicate
            parameters.extend(filter_parameters)
            rows = connection.execute(
                query + " ORDER BY (o.document->>'created_at')::timestamptz DESC,"
                "a.analysis_id DESC LIMIT %s OFFSET %s",
                [*parameters, limit, offset],
            ).fetchall()
        return tuple(self._summary_row(row) for row in rows)

    def list_analyses(
        self, principal: Principal, *, limit: int = 100, offset: int = 0
    ) -> tuple[AnalysisRecord, ...]:
        self._page(limit, offset)
        with self.connection() as connection:
            scope, parameters = analysis_scope(principal)
            # A result can occupy 16 MiB. Keep only one raw document beside the decoded page.
            with stream_rows(
                connection,
                f"SELECT {_ANALYSIS_COLUMNS} {scope} "
                "ORDER BY (o.document->>'created_at')::timestamptz DESC,"
                "a.analysis_id DESC LIMIT %s OFFSET %s",
                [*parameters, limit, offset],
            ) as rows:
                return tuple(self._analysis_record(row) for row in rows)

    @staticmethod
    def _page(limit: int, offset: int) -> None:
        if (
            type(limit) is not int
            or type(offset) is not int
            or not 1 <= limit <= 100
            or not 0 <= offset <= 1_000_000
        ):
            raise ValueError("pagination requires limit 1..100 and offset 0..1000000")

    @staticmethod
    def _operation(
        connection: psycopg.Connection[tuple[object, ...]],
        operation_id: UUID,
        *,
        lock: bool = False,
        principal: Principal | None = None,
    ) -> Operation:
        query = (
            "SELECT o.document,o.operation_id,o.owner_id,o.kind,o.state,o.heartbeat_at "
            "FROM regimex_operations o WHERE o.operation_id=%s"
        )
        parameters: list[object] = [operation_id]
        if principal is not None:
            # Establish ownership before reporting an unsupported stored version.
            query += " AND o.owner_id=%s"
            parameters.append(principal.owner_id)
            if principal.role != "admin":
                query += " AND o.kind='analysis'"
            # A terminal job can outlive a deleted analysis for worker cleanup.
            # Public reads and cancellations require the original owned resource.
            query += (
                " AND (o.kind<>'analysis' OR EXISTS(SELECT 1 FROM regimex_analyses a "
                "JOIN regimex_snapshots s ON a.snapshot_id=s.snapshot_id "
                "WHERE a.operation_id=o.operation_id AND s.owner_id=o.owner_id "
                "AND a.analysis_id::text=o.document->>'resource_id' "
                "AND a.model_version_id=o.document#>>'{model,model_version_id}'"
            )
            if principal.role == "integration":
                query += " AND s.source_id=%s"
                parameters.append(principal.source_namespace)
                if principal.run_scope is not None:
                    query += " AND s.run_id=%s"
                    parameters.append(principal.run_scope)
            query += "))"
        if lock:
            query += " FOR UPDATE OF o"
        row = connection.execute(query, parameters).fetchone()
        if row is None:
            raise NotFound()
        operation = _checked_operation(row)
        if principal is not None and (
            operation.owner_id != principal.owner_id
            or (operation.kind != "analysis" and principal.role != "admin")
        ):
            raise NotFound()
        return operation

    @staticmethod
    def _save(
        connection: psycopg.Connection[tuple[object, ...]],
        operation: Operation,
        attempt_failure: OperationFailure | None = None,
    ) -> None:
        connection.execute(
            "UPDATE regimex_operations SET state=%s,heartbeat_at=%s,document=%s "
            "WHERE operation_id=%s",
            (
                operation.state,
                operation.heartbeat_at,
                Jsonb(operation.model_dump(mode="json")),
                operation.operation_id,
            ),
        )
        retire_progress(connection, operation, attempt_failure)

    @staticmethod
    def _now(
        connection: psycopg.Connection[tuple[object, ...]], operation: Operation | None = None
    ) -> datetime:
        # Read the database clock after taking the row lock. An older operation
        # may have been stamped by a host whose clock was ahead of PostgreSQL.
        row = connection.execute("SELECT clock_timestamp()").fetchone()
        assert row is not None
        now = cast(datetime, row[0])
        return max(now, operation.updated_at) if operation is not None else now

    def delivery_failure_time(self) -> datetime:
        """Read the database clock on a bounded connection after a delivery failure."""
        with self.connection(heartbeat=True) as connection:
            return self._now(connection)

    def get_operation(self, principal: Principal, operation_id: UUID) -> Operation:
        with self.read_connection() as connection:
            return self._operation(connection, operation_id, principal=principal)

    def get_operation_internal(self, operation_id: UUID) -> Operation:
        """Workers may still unwind after an owner removed a terminal analysis."""
        with self.connection() as connection:
            return self._operation(connection, operation_id)

    def cancel_operation(self, principal: Principal, operation_id: UUID) -> Operation:
        with self.connection() as connection:
            operation = self._operation(connection, operation_id, lock=True, principal=principal)
            cancelled = request_cancel(operation, self._now(connection, operation))
            if cancelled is not operation:
                self._save(connection, cancelled)
            return cancelled

    def claim_operation(
        self, operation_id: UUID, *, queue: Literal["analysis", "admin"] | None = None
    ) -> Operation | None:
        with self.connection() as connection:
            operation = self._operation(connection, operation_id, lock=True)
            intended_queue = "analysis" if operation.kind == "analysis" else "admin"
            if operation.state != "queued" or (queue is not None and queue != intended_queue):
                return None
            operation = start_attempt(operation, uuid4(), self._now(connection, operation))
            self._save(connection, operation)
            return operation

    @contextmanager
    def attempt_heartbeat(
        self, operation_id: UUID, token: UUID
    ) -> Iterator[Callable[[str], Operation]]:
        """Reuse one session for serialized renewals, with no locks between stages."""
        connection: HeartbeatConnection | None = None
        active = True

        def ready() -> HeartbeatConnection:
            nonlocal connection
            if not active:
                raise RuntimeError("The heartbeat session has ended.")
            if connection is not None:
                try:
                    connection.start_renewal()
                    read_sessions.require_ready(connection)
                    return connection
                except psycopg.OperationalError:
                    # Replace a disconnected idle socket only before any writes.
                    if not connection.closed or connection.timed_out:
                        raise
            # Connect inside the supervisor's wall-time budget.
            connection = self._connect(HeartbeatConnection.connect)
            read_sessions.require_ready(connection)
            return connection

        def renew(stage: str) -> Operation:
            session = ready()
            with session.transaction():
                operation = self._operation(session, operation_id, lock=True)
                try:
                    operation = heartbeat(operation, token, stage, self._now(session, operation))
                except ValueError as exc:
                    raise StaleAttempt() from exc
                self._save(session, operation)
                return operation

        try:
            yield renew
        finally:
            active = False
            if connection is not None:
                connection.close()

    def heartbeat_operation(self, operation_id: UUID, token: UUID, stage: str) -> Operation:
        with self.attempt_heartbeat(operation_id, token) as renew:
            return renew(stage)

    def get_analysis_report(
        self, principal: Principal, analysis_id: UUID
    ) -> AnalysisReportRecord | None:
        return self.report_with_summary(principal, analysis_id)[1]

    def report_with_summary(
        self, principal: Principal, analysis_id: UUID
    ) -> tuple[AnalysisSummary, AnalysisReportRecord | None]:
        query, parameters = self._summary_query(principal, analysis_id, include_report=True)
        row = self.read_record(query, parameters)
        if row is None:
            raise NotFound()
        document = row[2]
        summary = self._summary_row((*row[:2], document is not None, *row[3:]))
        if document is None:
            return summary, None
        if (
            isinstance(document, dict)
            and document.get("renderer_version") not in SAVED_REPORT_RENDERERS
        ):
            raise UnsupportedContract()
        return summary, AnalysisReportRecord.model_validate_json(json_bytes(document))

    @contextmanager
    def completion_transaction(
        self, operation_id: UUID, token: UUID, kind: OperationKind
    ) -> Iterator[tuple[psycopg.Connection[tuple[object, ...]], Operation]]:
        """Lock the attempt and settle a pending cancellation before publication."""
        with self.connection() as connection:
            operation = self._operation(connection, operation_id, lock=True)
            if operation.kind != kind or operation.attempt_token != token:
                raise StaleAttempt()
            if operation.state == "running":
                yield connection, operation
                return
            if operation.state != "cancel_requested":
                raise StaleAttempt()
            self._save(
                connection, acknowledge_cancel(operation, token, self._now(connection, operation))
            )
        # Commit cancellation before telling the worker to discard its output.
        raise StaleAttempt()

    def complete_analysis(
        self,
        operation_id: UUID,
        token: UUID,
        result: dict[str, JsonValue] | ComputedResultDocument,
        *,
        report: AnalysisReportRecord,
    ) -> Operation:
        if type(report) is not AnalysisReportRecord:
            raise ValueError("Analysis completion requires current report metadata.")
        if type(result) is ComputedResultDocument:
            checked = _RESULT.validate_json(result.resource_identity, strict=True)
            payload = result.payload
        else:
            checked = _RESULT.validate_python(result, strict=True)
            payload = json_bytes(checked)
        if len(payload) > MAX_INPUT_BYTES:
            raise ValueError("analysis result exceeds the 16 MiB result limit")
        digest = hashlib.sha256(payload).hexdigest()
        with self.completion_transaction(operation_id, token, "analysis") as (
            connection,
            operation,
        ):
            completed = succeed(operation, token, digest, self._now(connection, operation))
            report = AnalysisReportRecord.model_validate_json(report.model_dump_json())
            analysis = self._analysis(connection, operation_id)
            snapshot = self._snapshot(connection, analysis.snapshot_id)
            if (
                report.analysis_id != analysis.analysis_id
                or report.owner_id != operation.owner_id
                or report.snapshot_id != snapshot.snapshot_id
                or report.snapshot_sha256 != snapshot.content_sha256
                or report.result_sha256 != digest
                or report.model != operation.model
                or (report.source.source_id, report.source.run_id, report.source.snapshot_id)
                != (snapshot.source_id, snapshot.run_id, snapshot.source_snapshot_id)
                or checked.get("analysis_id") != str(report.analysis_id)
                or checked.get("snapshot_id") != str(report.snapshot_id)
                or checked.get("snapshot_sha256") != report.snapshot_sha256
                or checked.get("source") != report.source.model_dump(mode="json")
                or checked.get("model") != report.model.model_dump(mode="json")
                or report.object.size_bytes > MAX_REPORT_BYTES
            ):
                raise Conflict("The report identity differs from the fenced analysis result.")
            from regimex.infrastructure.storage_quotas import record_owned_object

            record_owned_object(connection, report.owner_id, snapshot.source_id, report.object)
            self._object(connection, report.object)
            connection.execute(
                "INSERT INTO regimex_analysis_reports "
                "(analysis_id,snapshot_id,owner_id,model_version_id,"
                "result_sha256,object_key,document) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (
                    report.analysis_id,
                    report.snapshot_id,
                    report.owner_id,
                    report.model.model_version_id,
                    report.result_sha256,
                    report.object.key,
                    Jsonb(report.model_dump(mode="json")),
                ),
            )
            connection.execute(
                "UPDATE regimex_analyses SET result=%s::json WHERE operation_id=%s",
                (payload.decode("utf-8"), operation_id),
            )
            self._save(connection, completed)
            return completed

    def fail_operation(
        self, operation_id: UUID, token: UUID, failure: OperationFailure
    ) -> Operation:
        with self.connection() as connection:
            operation = self._operation(connection, operation_id, lock=True)
            try:
                operation = fail(operation, token, failure, self._now(connection, operation))
            except ValueError as exc:
                raise StaleAttempt() from exc
            self._save(connection, operation, failure)
            if operation.state == "queued":
                self._enqueue(connection, operation)
            return operation

    def recover_operations(
        self,
        stale_before: datetime | None = None,
        *,
        stale_after: timedelta | None = None,
        limit: int = 100,
    ) -> tuple[Operation, ...]:
        """Recover through a known cutoff, or measure lease age against the database clock."""
        if (stale_before is None) == (stale_after is None):
            raise ValueError("supply a recovery cutoff or lease age")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("recovery limit must be 1..1000")
        if stale_after is not None and stale_after < timedelta(0):
            raise ValueError("stale age must not be negative")
        if stale_before is not None and stale_before.utcoffset() is None:
            raise ValueError("stale cutoff must be timezone aware")
        with self.connection() as connection:
            now = self._now(connection)
            if stale_after is not None:
                stale_before = now - stale_after
            assert stale_before is not None
            if stale_before > now:
                raise ValueError("stale cutoff must not be in the future")
            batch = _recovery_batch(
                connection,
                "SELECT document,operation_id,owner_id,kind,state,heartbeat_at "
                "FROM regimex_operations WHERE "
                "state IN ('running','cancel_requested') AND heartbeat_at<=%s "
                "AND document->'version'=%s "
                "ORDER BY heartbeat_at,operation_id FOR UPDATE SKIP LOCKED",
                (stale_before, Jsonb(OPERATION_VERSION)),
                limit,
            )
            recovered: list[Operation] = []
            for operation in batch:
                operation = recover_stale(operation, stale_before, max(now, operation.updated_at))
                self._save(
                    connection,
                    operation,
                    OperationFailure(
                        code="infrastructure_failure",
                        message="The worker stopped renewing its lease.",
                        retryable=True,
                    ),
                )
                if operation.state == "queued":
                    self._enqueue(connection, operation)
                recovered.append(operation)
            return tuple(recovered)

    def prune_successful_recovery_deliveries(self) -> None:
        """Expire successful maintenance ticks, including any backlog from earlier runs."""
        with self.connection() as connection:
            # The queue removes the associated events and keeps its periodic
            # deduplication marker when the completed job is deleted.
            connection.execute(
                "WITH finished AS (SELECT id FROM procrastinate_jobs "
                "WHERE queue_name='maintenance' AND task_name='regimex.recover' "
                "AND status='succeeded' ORDER BY id LIMIT 1000 FOR UPDATE SKIP LOCKED) "
                "DELETE FROM procrastinate_jobs j USING finished WHERE j.id=finished.id"
            )

    def recover_queued_deliveries(
        self, *, limit: int = 100, stalled_worker_seconds: int | None = None
    ) -> tuple[Operation, ...]:
        """Bound recovery when delivery dies before the application can claim it.

        Scheduled retries count as live deliveries. A lost delivery consumes an
        application attempt before requeue, preventing unlimited repair loops.
        Delivery IDs remain when queue retention removes their corresponding jobs.
        """
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("recovery limit must be 1..1000")
        if stalled_worker_seconds is not None and stalled_worker_seconds < 1:
            raise ValueError("worker timeout must be positive")
        with self.connection() as connection:
            if stalled_worker_seconds is not None:
                # A lost application delivery consumes an attempt below. A lost
                # periodic maintenance job is superseded by this recovery pass.
                connection.execute(
                    "WITH stalled AS MATERIALIZED (SELECT j.id FROM procrastinate_jobs j "
                    "LEFT JOIN procrastinate_workers w ON w.id=j.worker_id "
                    "WHERE j.status='doing' AND (w.id IS NULL OR "
                    "w.last_heartbeat < now()-make_interval(secs => %s)) AND "
                    "((j.task_name='regimex.recover' AND j.queue_name='maintenance') OR "
                    "EXISTS (SELECT 1 FROM regimex_deliveries d WHERE d.job_id=j.id)) "
                    "ORDER BY j.id LIMIT %s FOR UPDATE OF j SKIP LOCKED) "
                    "SELECT procrastinate_finish_job_v1(id,'failed',false) FROM stalled",
                    (stalled_worker_seconds, limit),
                )
            batch = _recovery_batch(
                connection,
                "SELECT o.document,o.operation_id,o.owner_id,o.kind,o.state,o.heartbeat_at "
                "FROM regimex_operations o WHERE o.state='queued' "
                "AND o.document->'version'=%s "
                f"AND NOT {_HAS_LIVE_DELIVERY} "
                "ORDER BY o.operation_id FOR UPDATE OF o SKIP LOCKED",
                (Jsonb(OPERATION_VERSION),),
                limit,
                recheck_deliveries=True,
            )
            recovered: list[Operation] = []
            for operation in batch:
                token = uuid4()
                # A lost delivery consumes an attempt without any time in a worker.
                recovered_at = self._now(connection, operation)
                operation = start_attempt(operation, token, recovered_at)
                failure = OperationFailure(
                    code="infrastructure_failure",
                    message="The queue delivery ended before the operation could be claimed.",
                    retryable=True,
                )
                operation = fail(operation, token, failure, recovered_at)
                self._save(connection, operation, failure)
                if operation.state == "queued":
                    self._enqueue(connection, operation)
                recovered.append(operation)
            return tuple(recovered)
