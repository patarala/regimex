"""Real PostgreSQL checks for service authority and at-least-once effects."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

import pytest
from pydantic import JsonValue, SecretStr
from support.postgres import Postgres

from regimex.exports import SourceIdentity
from regimex.infrastructure.object_store import ObjectInfo
from regimex.model_registry import InferenceRuntime
from regimex.operations import Operation, OperationFailure
from regimex.report_contracts import SAVED_REPORT_RENDERERS, AnalysisReportRecord
from regimex.service_contracts import (
    CapacityExceeded,
    Conflict,
    Forbidden,
    ModelRecord,
    NotFound,
    Principal,
    ServiceError,
    SnapshotRecord,
    StaleAttempt,
    Unauthorized,
    UnsupportedContract,
)
from regimex.service_settings import ServiceSettings
from regimex.storage import content_hash, json_bytes

if TYPE_CHECKING:
    import psycopg

    from regimex.infrastructure.database import DatabaseRepository


@pytest.fixture
def repository(postgres: Postgres) -> Iterator[DatabaseRepository]:
    with postgres.database("regimex_service_test_") as repository:
        yield repository


def _object(key: str, digest: str = "a" * 64) -> ObjectInfo:
    return ObjectInfo(key=key, sha256=digest, size_bytes=1, version_id="fixture-1")


def _snapshot(repository: DatabaseRepository, owner: str = "alice") -> SnapshotRecord:
    return repository.add_snapshot(
        SnapshotRecord(
            snapshot_id=uuid4(),
            owner_id=owner,
            source_id="local-upload",
            run_id="run-1",
            source_snapshot_id="source-snapshot-1",
            content_sha256="b" * 64,
            object=_object(f"snapshots/{owner}"),
            created_at=datetime.now(UTC),
        )
    )


def _model(repository: DatabaseRepository, version: str = "baseline-1") -> ModelRecord:
    runtime = InferenceRuntime()
    model = ModelRecord(
        model_version_id=version,
        architecture_id="baseline",
        bundle_sha256="a" * 64,
        manifest=_object(f"models/{version}/manifest.json"),
        members={"weights.npz": _object(f"models/{version}/weights.npz")},
        inference_runtime=runtime,
        inference_policy_sha256=content_hash(runtime.model_dump(mode="json")),
        created_at=datetime.now(UTC),
    )
    return repository.register_model(_principal("admin", "admin"), model)


def _principal(owner: str = "alice", role: str = "user") -> Principal:
    return Principal.model_validate({"owner_id": owner, "role": role, "token_id": uuid4()})


def _ready(repository: DatabaseRepository) -> tuple[Principal, SnapshotRecord]:
    model = _model(repository)
    repository.activate_model(
        _principal("admin", "admin"), model.model_version_id, expected_previous=None
    )
    return _principal(), _snapshot(repository)


def _submit(repository: DatabaseRepository, key: str = "request-1") -> UUID:
    principal, snapshot = _ready(repository)
    return repository.submit_analysis(
        principal, snapshot.snapshot_id, idempotency_key=key, request_sha256="d" * 64
    ).analysis_id


def _result(
    repository: DatabaseRepository, operation_id: UUID, values: dict[str, JsonValue]
) -> tuple[dict[str, JsonValue], AnalysisReportRecord]:
    """Align result/report metadata; actual HTML rendering has workflow tests."""
    analysis = repository.get_analysis_internal(operation_id)
    operation = analysis.operation
    assert operation.model is not None
    snapshot = repository.get_snapshot(_principal(operation.owner_id), analysis.snapshot_id)
    source = SourceIdentity(
        source_id=snapshot.source_id,
        source_version="fixture",
        configuration_id="fixture",
        run_id=snapshot.run_id,
        snapshot_id=snapshot.source_snapshot_id,
        state_revision="completed",
        run_status="completed",
        consistency="atomic_completed_snapshot",
    )
    payload: dict[str, JsonValue] = {
        "result_version": "2.0",
        "analysis_id": str(operation_id),
        "snapshot_id": str(snapshot.snapshot_id),
        "snapshot_sha256": snapshot.content_sha256,
        "source": source.model_dump(mode="json"),
        "model": operation.model.model_dump(mode="json"),
        **values,
    }
    report = AnalysisReportRecord(
        analysis_id=operation_id,
        owner_id=operation.owner_id,
        snapshot_id=snapshot.snapshot_id,
        snapshot_sha256=snapshot.content_sha256,
        source=source,
        model=operation.model,
        result_sha256=hashlib.sha256(json_bytes(payload)).hexdigest(),
        plotly_version="transaction-fixture",
        object=_object(f"reports/{operation_id}.html"),
        created_at=datetime.now(UTC),
    )
    return payload, report


def _counts(repository: DatabaseRepository) -> tuple[int, int]:
    with repository.connection() as connection:
        operations = connection.execute("SELECT count(*) FROM regimex_operations").fetchone()
        jobs = connection.execute("SELECT count(*) FROM procrastinate_jobs").fetchone()
        assert operations is not None and jobs is not None
        return int(str(operations[0])), int(str(jobs[0]))


def test_disposable_databases_isolate_installations_and_clean_up_on_failure(
    postgres: Postgres,
) -> None:
    identity = "SELECT installation_id FROM regimex_maintenance_identity WHERE singleton"
    with postgres.database("regimex_isolation_") as first:
        token = first.create_token("first-owner", "user")
        with first.connection() as connection:
            original = connection.info.dbname
            installation = connection.execute(identity).fetchone()
            can_clone = connection.execute(
                "SELECT rolcreatedb OR rolsuper FROM pg_roles WHERE rolname=current_user"
            ).fetchone() == (True,)
        with (
            pytest.raises(RuntimeError, match="deliberate fixture failure"),
            postgres.database("regimex_isolation_") as second,
        ):
            assert second.schema != first.schema
            with pytest.raises(Unauthorized):
                second.authenticate(token)
            with second.connection() as connection:
                disposable = connection.info.dbname
                assert (disposable != original) == (
                    can_clone and os.environ.get("REGIMEX_TEST_DATABASE_CLONES") == "1"
                )
                assert connection.execute("SELECT current_schema()").fetchone() == (second.schema,)
                other = connection.execute(identity).fetchone()
                assert installation is not None and other is not None and installation != other
            raise RuntimeError("deliberate fixture failure")
        assert first.authenticate(token).owner_id == "first-owner"
        with first.connection() as connection:
            assert connection.execute(
                "SELECT to_regnamespace(%s)", (second.schema,)
            ).fetchone() == (None,)
            if disposable != original:
                assert (
                    connection.execute(
                        "SELECT 1 FROM pg_database WHERE datname=%s", (disposable,)
                    ).fetchone()
                    is None
                )


def test_restore_fixture_keeps_targets_empty_and_drops_them_on_exit(postgres: Postgres) -> None:
    import psycopg

    with postgres.isolated_database("recovery_scope", migrated=True) as source:
        assert source.readiness()
        with postgres.isolated_database(source.schema) as target:
            with psycopg.connect(target._dsn) as connection:
                target_name = connection.info.dbname
                assert connection.execute(
                    "SELECT to_regnamespace(%s)", (source.schema,)
                ).fetchone() == (None,)
            with source.connection() as connection:
                assert connection.info.dbname != target_name
        with source.connection() as connection:
            assert (
                connection.execute(
                    "SELECT 1 FROM pg_database WHERE datname=%s", (target_name,)
                ).fetchone()
                is None
            )


def test_migrations_are_packaged_explicit_and_idempotent(repository: DatabaseRepository) -> None:
    from regimex.infrastructure.postgres_schema import SCHEMA_TABLES

    assert repository.readiness()
    repository.migrate()
    assert repository.readiness()
    with repository.connection() as connection:
        tables = connection.execute(
            "SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = %s",
            (repository.schema,),
        )
        assert sorted(str(row[0]) for row in tables) == list(SCHEMA_TABLES)
        connection.execute("CREATE TABLE unrelated (id integer)")
        assert repository.schema_ready(connection)
        connection.execute("UPDATE regimex_queue_schema SET schema_sha256=%s", ("0" * 64,))
    assert not repository.readiness()
    with pytest.raises(RuntimeError, match="Queue schema"):
        repository.migrate()


@pytest.mark.parametrize("channel", ("dsn", "environment"))
def test_service_preserves_the_requested_read_only_mode(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch, channel: str
) -> None:
    from psycopg.conninfo import make_conninfo

    from regimex.infrastructure.database import DatabaseRepository

    dsn = repository._dsn
    options = "-cdefault_transaction_read_only=on"
    with monkeypatch.context() as environment:
        if channel == "environment":
            environment.setenv("PGOPTIONS", options)
        else:
            dsn = make_conninfo(dsn, options=options)
        reader = DatabaseRepository(dsn, schema=repository.schema)
        assert reader.readiness(require_writable=False)
        assert not reader.readiness()
        with reader.connection() as connection:
            assert connection.execute("SHOW transaction_read_only").fetchone() == ("on",)


def test_service_and_queue_connections_keep_the_same_session_options(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from psycopg.conninfo import make_conninfo

    from regimex.infrastructure.database import DatabaseRepository
    from regimex.service_worker import _queue_app

    # libpq uses a DSN's options in preference to PGOPTIONS. The service owns
    # the schema, time zone and timeout even when the operator sets them too.
    dsn = make_conninfo(
        repository._dsn,
        options=(
            "-cregimex.marker=from-dsn -csearch_path=pg_catalog "
            "-cstatement_timeout=0 -ctimezone=Europe/Berlin"
        ),
    )
    monkeypatch.setenv("PGOPTIONS", "-cregimex.marker=from-environment")
    database = DatabaseRepository(dsn, schema=repository.schema)
    settings = ServiceSettings(database_dsn=SecretStr(dsn), database_schema=repository.schema)
    query = """
        SELECT current_setting('regimex.marker', true) AS marker, current_schema() AS schema,
               current_setting('statement_timeout') AS timeout, current_setting('TimeZone') AS zone
    """
    expected = {"marker": "from-dsn", "schema": repository.schema, "timeout": "10s", "zone": "UTC"}
    with database.connection() as connection:
        assert connection.execute(query).fetchone() == tuple(expected.values())
    with database.serve_reads(max_size=1):
        for _ in range(2):
            with database.read_connection() as connection:
                assert connection.execute(query).fetchone() == tuple(expected.values())
                assert connection.execute("SHOW transaction_read_only").fetchone() == ("on",)
    with database.queue_app.open():
        assert database.queue_app.connector.execute_query_one(query) == expected

    async def check_worker() -> None:
        app = _queue_app(settings, database, "analysis")
        async with app.open_async():
            assert await app.connector.execute_query_one_async(query) == expected

    asyncio.run(check_worker())


def test_migration_has_a_separate_bounded_idle_timeout(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alembic import command
    from alembic.config import Config

    query = (
        "SELECT name,setting::int FROM pg_settings WHERE name IN "
        "('idle_in_transaction_session_timeout','statement_timeout','lock_timeout')"
    )
    with repository.connection() as connection:
        request_limits = {name: value for name, value in connection.execute(query)}
    assert request_limits == {
        "idle_in_transaction_session_timeout": 10_000,
        "statement_timeout": 10_000,
        "lock_timeout": 5_000,
    }

    upgrade = command.upgrade
    migration_limits: dict[str, int] = {}

    def checked_upgrade(config: Config, revision: str) -> None:
        rows = config.attributes["connection"].exec_driver_sql(query)
        migration_limits.update({name: value for name, value in rows})
        upgrade(config, revision)

    monkeypatch.setattr(command, "upgrade", checked_upgrade)
    repository.migrate()
    assert migration_limits == {**request_limits, "idle_in_transaction_session_timeout": 120_000}


def test_exact_numeric_results_survive_storage_and_normalization_is_rejected(
    repository: DatabaseRepository,
) -> None:
    import psycopg

    analysis_id = _submit(repository)
    claimed = repository.claim_operation(analysis_id)
    assert claimed is not None and claimed.attempt_token is not None
    payload, report = _result(
        repository,
        analysis_id,
        {"values": [-0.0, 0.0, 1.0, 1e20, 100000000000000000000, 1e-7, 5e-324, 1e308]},
    )
    expected = json_bytes(payload)
    repository.complete_analysis(analysis_id, claimed.attempt_token, payload, report=report)
    saved = repository.get_analysis(_principal(), analysis_id)
    assert json_bytes(saved.result) == expected
    assert saved.operation.result_sha256 == hashlib.sha256(expected).hexdigest()
    assert repository.result_document(_principal(), analysis_id)[1] == expected
    with repository.serve_reads(max_size=1):
        for read in (
            repository.get_analysis_summary,
            repository.result_document,
            repository.report_with_summary,
        ):
            with pytest.raises(NotFound):
                read(_principal("bob"), analysis_id)
        summary = repository.get_analysis_summary(_principal(), analysis_id)
        assert repository.result_document(_principal(), analysis_id) == (summary, expected)
        assert repository.report_with_summary(_principal(), analysis_id) == (summary, report)
    with repository.connection() as connection:
        stored = connection.execute(
            "SELECT result::text FROM regimex_analyses WHERE analysis_id=%s", (analysis_id,)
        ).fetchone()
        assert stored == (expected.decode(),)
        connection.execute(
            "UPDATE regimex_analyses SET result=%s WHERE analysis_id=%s",
            (psycopg.types.json.Json(payload), analysis_id),
        )
    assert repository.result_document(_principal(), analysis_id)[1] == expected
    with repository.connection() as connection:
        types = {
            str(row[0]): str(row[1])
            for row in connection.execute(
                "SELECT table_name || '.' || column_name,data_type FROM information_schema.columns "
                "WHERE table_schema=%s AND (table_name,column_name) IN "
                "(('regimex_analyses','result'),('regimex_admin_runs','request'),"
                "('regimex_admin_runs','output'),('regimex_datasets','document'),"
                "('regimex_reference_sets','document'),('regimex_evaluation_records','document'),"
                "('regimex_objects','document'),('regimex_analysis_reports','document'))",
                (repository.schema,),
            )
        }
        assert len(types) == 8
        assert types.pop("regimex_objects.document") == "jsonb"
        assert types.pop("regimex_analysis_reports.document") == "jsonb"
        assert set(types.values()) == {"json"}
        # A write through the wrong JSON codec must fail the committed digest
        # check; the reader cannot reconstruct the original number representation.
        connection.execute(
            "UPDATE regimex_analyses SET result=%s WHERE analysis_id=%s",
            (psycopg.types.json.Jsonb(payload), analysis_id),
        )
    with pytest.raises(Conflict, match="committed digest"):
        repository.get_analysis(_principal(), analysis_id)
    with pytest.raises(Conflict, match="committed digest"):
        repository.result_document(_principal(), analysis_id)


def test_missing_restore_guard_reports_schema_unavailable(repository: DatabaseRepository) -> None:
    with repository.connection() as connection:
        connection.execute("DROP TABLE regimex_restore_state")
    with pytest.raises(ServiceError) as failure, repository.connection():
        pytest.fail("A connection without the restore guard was admitted")
    assert (failure.value.status_code, failure.value.code) == (503, "schema_unavailable")


def test_incomplete_restore_is_unready_and_cannot_admit_resources_or_be_reset_by_migrate(
    repository: DatabaseRepository,
) -> None:
    import psycopg

    with psycopg.connect(
        repository._dsn, options=f"-csearch_path={repository.schema}"
    ) as connection:
        connection.execute("DELETE FROM regimex_restore_state")
    assert not repository.readiness()
    with pytest.raises(ServiceError) as failure:
        repository.create_token("must-not-be-created", "user")
    assert failure.value.code == "restore_incomplete" and failure.value.status_code == 503
    repository.migrate()
    assert not repository.readiness()
    with psycopg.connect(
        repository._dsn, options=f"-csearch_path={repository.schema}"
    ) as connection:
        assert connection.execute("SELECT count(*) FROM regimex_tokens").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM regimex_restore_state").fetchone() == (0,)


def test_credentials_are_hashed_revocable_and_source_bound(repository: DatabaseRepository) -> None:
    principal, token = repository.issue_token("simulator", "integration", source_namespace="sim-v1")
    assert principal.source_namespace == "sim-v1"
    assert repository.authenticate(token) == principal
    with repository.connection() as connection:
        row = connection.execute("SELECT token_sha256 FROM regimex_tokens").fetchone()
        assert row == (hashlib.sha256(token.encode()).hexdigest(),)
    repository.revoke_token(principal.token_id)
    with pytest.raises(Unauthorized):
        repository.authenticate(token)
    with pytest.raises(Unauthorized):
        repository.authenticate("bad-token")
    with pytest.raises(ValueError, match="source namespace"):
        repository.create_token("user", "user", source_namespace="untrusted")


@pytest.mark.parametrize("role", ["user", "admin", "integration"])
def test_token_file_failure_rolls_back_issuance(
    repository: DatabaseRepository, role: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from regimex.cli import app

    def fail_write(_descriptor: int) -> None:
        raise OSError("token file write failed")

    output = tmp_path / "operator-token"
    monkeypatch.setattr(os, "fsync", fail_write)
    result = CliRunner().invoke(
        app,
        [
            "service",
            "token-create",
            "--owner",
            "issuer",
            "--role",
            role,
            "--output",
            str(output),
            *(["--source", "test-source"] if role == "integration" else []),
        ],
        env={"REGIMEX_DATABASE_DSN": repository._dsn, "REGIMEX_DATABASE_SCHEMA": repository.schema},
    )
    assert result.exit_code != 0 and "token file write failed" in result.output
    assert not output.exists()
    with repository.connection() as connection:
        assert connection.execute("SELECT count(*) FROM regimex_tokens").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM regimex_integrations").fetchone() == (0,)


def test_bulk_snapshots_preserve_requested_order_and_access_scope(
    repository: DatabaseRepository,
) -> None:
    first = _snapshot(repository)
    second = repository.add_snapshot(
        first.model_copy(
            update={"snapshot_id": uuid4(), "run_id": "run-2", "object": _object("snapshots/run-2")}
        )
    )
    foreign = _snapshot(repository, "bob")
    ids = (second.snapshot_id, first.snapshot_id, second.snapshot_id)
    assert repository.get_snapshots(_principal(), ids) == (second, first, second)
    assert repository.get_snapshots(_principal(), ()) == ()
    for missing in (foreign.snapshot_id, uuid4()):
        with pytest.raises(NotFound):
            repository.get_snapshots(_principal(), (first.snapshot_id, missing))
    scoped = Principal(
        owner_id=first.owner_id,
        role="integration",
        token_id=uuid4(),
        integration_id=uuid4(),
        integration_scopes=("read",),
        source_namespace=first.source_id,
        run_scope=first.run_id,
    )
    assert repository.get_snapshots(scoped, (first.snapshot_id,)) == (first,)
    with pytest.raises(NotFound):
        repository.get_snapshots(scoped, ids)
    with pytest.raises(NotFound):
        repository.get_snapshots(
            scoped.model_copy(update={"source_namespace": "other"}), (first.snapshot_id,)
        )


def test_snapshot_visibility_precedes_document_validation(repository: DatabaseRepository) -> None:
    snapshot = _snapshot(repository)
    with repository.connection() as connection:
        connection.execute(
            """
            UPDATE regimex_snapshots
            SET document = jsonb_set(document::jsonb, '{run_id}', to_jsonb('changed'::text))
            WHERE snapshot_id = %s
            """,
            (snapshot.snapshot_id,),
        )
    with pytest.raises(Conflict, match="snapshot identity"):
        repository.get_snapshot(_principal(), snapshot.snapshot_id)

    integration = Principal(
        owner_id=snapshot.owner_id,
        role="integration",
        token_id=uuid4(),
        source_namespace=snapshot.source_id,
        run_scope="changed",
    )
    for viewer in (
        _principal("bob"),
        _principal("other-admin", "admin"),
        integration,
        integration.model_copy(update={"source_namespace": "another", "run_scope": None}),
    ):
        with pytest.raises(NotFound):
            repository.get_snapshot(viewer, snapshot.snapshot_id)
        with pytest.raises(NotFound):
            repository.get_snapshots(viewer, (snapshot.snapshot_id,))
        assert repository.list_snapshots(viewer) == ()


def test_snapshot_identity_and_owner_access_survive_new_repository(
    repository: DatabaseRepository,
) -> None:
    first = _snapshot(repository)
    assert _snapshot(repository) == first
    changed = first.model_copy(update={"content_sha256": "f" * 64})
    with pytest.raises(Conflict, match="different content"):
        repository.add_snapshot(changed)
    assert repository.get_snapshot(_principal(), first.snapshot_id) == first
    for role in ("user", "admin"):
        with pytest.raises(NotFound):
            repository.get_snapshot(_principal("bob", role), first.snapshot_id)
    assert repository.list_snapshots(_principal("bob")) == ()


def test_object_identity_cannot_change_under_a_registered_key(
    repository: DatabaseRepository,
) -> None:
    snapshot = _snapshot(repository)
    changed = snapshot.model_copy(
        update={"object": snapshot.object.model_copy(update={"version_id": "different"})}
    )
    with pytest.raises(Conflict, match="object key"):
        repository.add_snapshot(changed)


def test_model_catalog_reads_each_document_once_even_when_active_is_on_the_page(
    repository: DatabaseRepository,
) -> None:
    admin, reader = _principal("admin", "admin"), _principal()
    draft = _model(repository, "a-draft")
    active = _model(repository, "b-active")
    version = active.model_version_id
    repository.activate_model(admin, version, expected_previous=None)

    for viewer in (reader, admin):
        query = repository.model_catalog_query(viewer, limit=1, offset=0, published_only=True)
        with repository.read_connection() as connection:
            rows = connection.execute(query.query, query.parameters).fetchall()
        assert query.decode(rows) == ((active,), version)
        assert len(rows) == 1
        assert repository.model_catalog(viewer, limit=1, offset=1, published_only=True) == (
            (),
            version,
        )

    assert repository.model_catalog(admin, limit=1, offset=0, published_only=False) == (
        (draft,),
        version,
    )
    assert repository.model_catalog(reader, limit=1, offset=0, published_only=False) == (
        (active,),
        version,
    )


def test_publication_requires_admin_cas_and_has_audit(repository: DatabaseRepository) -> None:
    first, second = _model(repository), _model(repository, "baseline-2")
    assert repository.list_models(_principal()) == ()
    with pytest.raises(NotFound):
        repository.get_visible_model(_principal(), first.model_version_id)
    assert len(repository.list_models(_principal("admin", "admin"))) == 2
    with pytest.raises(Forbidden):
        repository.activate_model(_principal(), first.model_version_id, expected_previous=None)
    repository.activate_model(
        _principal("admin", "admin"), first.model_version_id, expected_previous=None
    )
    with pytest.raises(Conflict, match="changed"):
        repository.activate_model(
            _principal("admin", "admin"), second.model_version_id, expected_previous=None
        )
    repository.activate_model(
        _principal("admin", "admin"),
        second.model_version_id,
        expected_previous=first.model_version_id,
    )
    with pytest.raises(Conflict, match="immutable"):
        repository.activate_model(
            _principal("admin", "admin"), "active", expected_previous=second.model_version_id
        )
    assert repository.get_active_model() == second
    assert repository.list_models(_principal()) == (first, second)
    with repository.connection() as connection:
        assert connection.execute("SELECT count(*) FROM regimex_publication_audit").fetchone() == (
            2,
        )


def test_intake_replays_original_resolved_model_before_new_active_lookup(
    repository: DatabaseRepository,
) -> None:
    principal, snapshot = _ready(repository)
    original = repository.submit_analysis(
        principal, snapshot.snapshot_id, idempotency_key="same", request_sha256="d" * 64
    )
    second = _model(repository, "baseline-2")
    repository.activate_model(
        _principal("admin", "admin"), second.model_version_id, expected_previous="baseline-1"
    )
    replay = repository.submit_analysis(
        principal, snapshot.snapshot_id, idempotency_key="same", request_sha256="d" * 64
    )
    assert replay == original
    assert replay.operation.model is not None
    assert replay.operation.model.model_version_id == "baseline-1"
    with pytest.raises(Conflict, match="different request"):
        repository.submit_analysis(
            principal, snapshot.snapshot_id, idempotency_key="same", request_sha256="e" * 64
        )
    assert _counts(repository) == (1, 1)
    with repository.connection() as connection:
        row = connection.execute(
            "SELECT task_name,queue_name,args FROM procrastinate_jobs"
        ).fetchone()
        assert row == ("regimex.analysis", "analysis", {"operation_id": str(original.analysis_id)})


def test_replay_follows_the_original_job_when_analysis_ids_are_independent(
    repository: DatabaseRepository,
) -> None:
    owner, snapshot = _ready(repository)

    def submit(key: str) -> UUID:
        return repository.submit_analysis(
            owner,
            snapshot.snapshot_id,
            idempotency_key=key,
            request_sha256=hashlib.sha256(key.encode()).hexdigest(),
        ).analysis_id

    first, second = submit("first"), submit("second")
    # Each table has its own primary key. A job ID can name a different analysis.
    moved = uuid4()
    with repository.connection() as connection:
        for job, analysis in ((first, moved), (second, first)):
            connection.execute(
                "UPDATE regimex_analyses SET analysis_id=%s WHERE operation_id=%s",
                (analysis, job),
            )
            connection.execute(
                "UPDATE regimex_operations SET document=jsonb_set(document,'{resource_id}',"
                "to_jsonb(%s::text)) WHERE operation_id=%s",
                (str(analysis), job),
            )
    assert submit("first") == moved
    assert submit("second") == first
    assert _counts(repository) == (2, 2)


@pytest.mark.parametrize("metadata", (True, False))
def test_analysis_history_is_recent_before_pagination_with_owner_source_and_run_scope(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch, metadata: bool
) -> None:
    from regimex.infrastructure import database as database_module

    owner, snapshot = _ready(repository)
    foreign_source = repository.add_snapshot(
        snapshot.model_copy(
            update={
                "snapshot_id": uuid4(),
                "source_id": "another-source",
                "object": _object("snapshots/alice/another-source"),
            }
        )
    )
    other_run = repository.add_snapshot(
        snapshot.model_copy(
            update={
                "snapshot_id": uuid4(),
                "run_id": "another-run",
                "object": _object("snapshots/alice/another-run"),
            }
        )
    )
    other_owner = repository.add_snapshot(
        snapshot.model_copy(
            update={
                "snapshot_id": uuid4(),
                "owner_id": "bob",
                "object": _object("snapshots/bob"),
            }
        )
    )
    current_time = datetime(2026, 1, 1, tzinfo=UTC)
    next_id = UUID(int=1, version=4)

    # Deterministic clock/IDs make both UUID directions incorrect. All SQL,
    # transactional queue deliveries and resource authorization remain real.
    monkeypatch.setattr(repository, "_now", lambda connection: current_time)
    monkeypatch.setattr(database_module, "uuid4", lambda: next_id)
    order = []
    for index in range(24):
        current_time = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=index // 2)
        identity = 2000 - index if index < 22 else 10000 - (index - 22) * 1000
        next_id = UUID(int=identity, version=4)
        analysis = repository.submit_analysis(
            owner,
            snapshot.snapshot_id,
            idempotency_key=f"history-{index}",
            request_sha256="d" * 64,
            max_pending=64,
        )
        order.append((current_time, next_id))
        assert analysis.analysis_id == next_id
    expected = [identity for _, identity in sorted(order, reverse=True)]
    hidden = []
    for index, (who, source) in enumerate(
        ((owner, foreign_source), (owner, other_run), (_principal("bob"), other_owner))
    ):
        current_time = datetime(2026, 1, 2, tzinfo=UTC) + timedelta(minutes=index)
        next_id = UUID(int=20000 + index, version=4)
        hidden.append(
            repository.submit_analysis(
                who,
                source.snapshot_id,
                idempotency_key=f"out-of-scope-{index}",
                request_sha256="e" * 64,
                max_pending=64,
            ).analysis_id
        )
    read = repository.list_analysis_summaries if metadata else repository.list_analyses
    scoped = Principal(
        owner_id=owner.owner_id,
        role="integration",
        token_id=UUID(int=30000, version=4),
        source_namespace=snapshot.source_id,
        run_scope=snapshot.run_id,
    )
    first_page = [item.analysis_id for item in read(scoped, limit=20)]
    second_page = [item.analysis_id for item in read(scoped, limit=20, offset=20)]
    assert first_page == expected[:20]
    assert second_page == expected[20:]
    assert first_page[0] == UUID(int=10000, version=4)
    assert not read(scoped, limit=20, offset=24)
    assert [item.analysis_id for item in read(owner, limit=100)] == [
        hidden[1],
        hidden[0],
        *expected,
    ]
    source_only = scoped.model_copy(update={"run_scope": None})
    assert [item.analysis_id for item in read(source_only, limit=100)] == [hidden[1], *expected]
    assert [item.analysis_id for item in read(_principal("bob"), limit=20)] == [hidden[2]]
    assert not read(_principal("unrelated"), limit=20)


def test_submission_rollback_removes_both_resource_and_queue_task(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    principal, snapshot = _ready(repository)
    enqueue = repository._enqueue

    def crash(connection: psycopg.Connection[tuple[object, ...]], operation: Operation) -> None:
        enqueue(connection, operation)
        raise RuntimeError("crash after queue insertion")

    monkeypatch.setattr(repository, "_enqueue", crash)
    with pytest.raises(RuntimeError, match="after queue"):
        repository.submit_analysis(
            principal, snapshot.snapshot_id, idempotency_key="same", request_sha256="d" * 64
        )
    assert _counts(repository) == (0, 0)
    assert repository.list_analyses(principal) == ()


def test_history_filters_precede_pagination_and_preserve_source_scope(
    repository: DatabaseRepository,
) -> None:
    owner, original = _ready(repository)
    snapshot = repository.add_snapshot(
        original.model_copy(
            update={
                "snapshot_id": uuid4(),
                "run_id": "Replay_Demo",
                "source_snapshot_id": "market%close",
                "object": _object("snapshots/alice/replay-demo"),
                "instrument_ids": ("BTC/USD", "ETH/USD"),
                "step_count": 300,
            }
        )
    )
    active = []
    failed = []
    for index in range(30):
        analysis = repository.submit_analysis(
            owner,
            snapshot.snapshot_id,
            idempotency_key=f"search-{index}",
            request_sha256="a" * 64,
            max_pending=64,
        )
        if index % 6 == 0:
            operation = repository.claim_operation(analysis.analysis_id)
            assert operation is not None and operation.attempt_token is not None
            repository.fail_operation(
                operation.operation_id,
                operation.attempt_token,
                OperationFailure(code="invalid_data", message="Invalid test input."),
            )
            failed.append(analysis.analysis_id)
        else:
            active.append(analysis.analysis_id)
    # Newer nonmatching and out-of-scope records must not consume filtered pages.
    for index in range(6):
        repository.submit_analysis(
            owner,
            original.snapshot_id,
            idempotency_key=f"other-{index}",
            request_sha256="b" * 64,
            max_pending=64,
        )
    hidden = []
    for index, changes in enumerate(
        ({"source_id": "foreign-source"}, {"run_id": "foreign-run"}, {"owner_id": "bob"})
    ):
        other = repository.add_snapshot(
            snapshot.model_copy(
                update={
                    "snapshot_id": uuid4(),
                    "object": _object(f"snapshots/history-hidden-{index}"),
                    **changes,
                }
            )
        )
        analysis = repository.submit_analysis(
            _principal(other.owner_id),
            other.snapshot_id,
            idempotency_key=f"hidden-{index}",
            request_sha256="c" * 64,
            max_pending=64,
        )
        hidden.append(analysis.analysis_id)
    scoped = Principal(
        owner_id=owner.owner_id,
        role="integration",
        token_id=uuid4(),
        source_namespace=snapshot.source_id,
        run_scope=snapshot.run_id,
    )
    assert repository.claim_operation(active[0]) is not None
    assert repository.cancel_operation(owner, active[0]).state == "cancel_requested"
    assert repository.claim_operation(active[1]) is not None
    assert [
        item.analysis_id for item in repository.list_analysis_summaries(scoped, state="running")
    ] == [active[1]]
    assert [
        item.analysis_id
        for item in repository.list_analysis_summaries(scoped, state="cancel_requested")
    ] == [active[0]]
    first = repository.list_analysis_summaries(scoped, q="btc/usd", state="active", limit=20)
    second = repository.list_analysis_summaries(
        scoped, q="btc/usd", state="active", limit=20, offset=20
    )
    assert [item.analysis_id for item in (*first, *second)] == list(reversed(active))
    assert len(first) == 20 and len(second) == 5
    assert first[0].instrument_ids == ("BTC/USD", "ETH/USD")
    assert first[0].step_count == 300
    assert first[0].run_id == snapshot.run_id
    assert first[0].source_snapshot_id == "market%close"
    assert first[0].source_id == snapshot.source_id
    assert [
        item.analysis_id for item in repository.list_analysis_summaries(scoped, state="failed")
    ] == list(reversed(failed))
    for text in (
        "BTC/USD",
        "eth/usd",
        "REPLAY_DEMO",
        "MARKET%CLOSE",
        "LOCAL-UPLOAD",
        "BASELINE-1",
    ):
        found = repository.list_analysis_summaries(scoped, q=text)
        assert {item.analysis_id for item in found} == set(active + failed)
    selected = repository.list_analysis_summaries(scoped, q=str(active[0]).upper())
    assert [item.analysis_id for item in selected] == [active[0]]
    for literal, additionally_visible in (("%", hidden[:2]), ("_", hidden[:1])):
        found = repository.list_analysis_summaries(owner, q=literal)
        assert {item.analysis_id for item in found} == set(active + failed + additionally_visible)
    assert repository.list_analysis_summaries(owner, q="' OR 1=1 --") == ()
    assert repository.list_analysis_summaries(_principal("unrelated"), q="BTC/USD") == ()
    assert [
        item.analysis_id
        for item in repository.list_analysis_summaries(_principal("bob"), q="btc/usd")
    ] == hidden[2:]


def test_history_reads_saved_snapshots_without_display_metadata(
    repository: DatabaseRepository,
) -> None:
    analysis_id = _submit(repository)
    analysis = repository.get_analysis(_principal(), analysis_id)
    with repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_snapshots SET document=document-'instrument_ids'-'step_count' "
            "WHERE snapshot_id=%s",
            (analysis.snapshot_id,),
        )
    summary = repository.get_analysis_summary(_principal(), analysis_id)
    assert summary.run_id == "run-1"
    assert summary.instrument_ids == ()
    assert summary.step_count is None
    assert repository.list_analysis_summaries(_principal(), q="RUN-1") == (summary,)


def test_concurrent_idempotency_and_quota_are_serialized(repository: DatabaseRepository) -> None:
    principal, snapshot = _ready(repository)

    def submit(key: str) -> UUID:
        return repository.submit_analysis(
            principal,
            snapshot.snapshot_id,
            idempotency_key=key,
            request_sha256="d" * 64,
            max_pending=1,
        ).analysis_id

    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = tuple(executor.map(submit, ["same"] * 4))
    assert len(set(ids)) == 1
    assert _counts(repository) == (1, 1)
    with pytest.raises(CapacityExceeded):
        submit("different")


def test_unpublished_models_and_other_owners_cannot_be_analyzed(
    repository: DatabaseRepository,
) -> None:
    principal, snapshot = _ready(repository)
    _model(repository, "candidate")
    for model, who, expected in (
        ("candidate", principal, NotFound),
        ("active", _principal("bob"), NotFound),
    ):
        with pytest.raises(expected):
            repository.submit_analysis(
                who,
                snapshot.snapshot_id,
                model_version_id=model,
                idempotency_key="same",
                request_sha256="d" * 64,
            )
    assert _counts(repository) == (0, 0)


def test_concurrent_delivery_claims_once_and_terminal_delivery_is_a_noop(
    repository: DatabaseRepository,
) -> None:
    operation_id = _submit(repository)
    with ThreadPoolExecutor(max_workers=4) as executor:
        attempts = tuple(executor.map(repository.claim_operation, [operation_id] * 4))
    active = [operation for operation in attempts if operation is not None]
    assert len(active) == 1
    token = active[0].attempt_token
    assert token is not None
    result, report = _result(repository, operation_id, {"rows": [0, None, 1.5]})
    completed = repository.complete_analysis(operation_id, token, result, report=report)
    assert completed.result_sha256 == hashlib.sha256(json_bytes(result)).hexdigest()
    assert repository.claim_operation(operation_id) is None
    assert repository.get_analysis(_principal(), operation_id).result == result
    with pytest.raises(StaleAttempt):
        repository.complete_analysis(operation_id, token, {"overwritten": True}, report=report)


def test_cancelled_and_recovered_attempts_cannot_commit(repository: DatabaseRepository) -> None:
    operation_id = _submit(repository)
    first = repository.claim_operation(operation_id)
    assert first is not None and first.attempt_token is not None
    recovered = repository.recover_operations(datetime.now(UTC))
    assert len(recovered) == 1 and recovered[0].state == "queued"
    second = repository.claim_operation(operation_id)
    assert second is not None and second.attempt_token is not None
    assert second.attempt_token != first.attempt_token
    _, report = _result(repository, operation_id, {})
    with pytest.raises(StaleAttempt):
        repository.complete_analysis(
            operation_id, first.attempt_token, {"stale": True}, report=report
        )
    with pytest.raises(NotFound):
        repository.cancel_operation(_principal("bob"), operation_id)
    cancelled = repository.cancel_operation(_principal(), operation_id)
    assert cancelled.state == "cancel_requested"
    with pytest.raises(StaleAttempt):
        repository.complete_analysis(
            operation_id, first.attempt_token, {"stale": True}, report=report
        )
    assert repository.get_operation(_principal(), operation_id) == cancelled
    with pytest.raises(StaleAttempt):
        repository.complete_analysis(
            operation_id, second.attempt_token, {"late": True}, report=report
        )
    assert repository.get_operation(_principal(), operation_id).state == "cancelled"
    assert repository.get_analysis(_principal(), operation_id).result is None
    assert _counts(repository) == (1, 2)


def test_attempt_heartbeat_reuses_only_an_idle_session_and_commits_each_stage(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    from regimex.infrastructure.heartbeat_connection import HeartbeatConnection

    operation_id = _submit(repository)
    attempt = repository.claim_operation(operation_id)
    assert attempt is not None and attempt.attempt_token is not None
    connections: list[HeartbeatConnection] = []
    save = repository._save

    def observe(connection: psycopg.Connection[tuple[object, ...]], value: Operation) -> None:
        if isinstance(connection, HeartbeatConnection):
            connections.append(connection)
        save(connection, value)

    monkeypatch.setattr(repository, "_save", observe)
    with repository.attempt_heartbeat(operation_id, attempt.attempt_token) as renew:
        first = renew("loading")
        assert repository.get_operation_internal(operation_id) == first
        assert connections[0].info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        # Simulate a long computation without sleeping through the transaction timeout.
        connections[0]._deadline = 0.0
        with ThreadPoolExecutor(max_workers=1) as background:
            second = background.submit(renew, "predicting").result(timeout=5)
        assert repository.get_operation_internal(operation_id) == second
        repository.cancel_operation(_principal(), operation_id)
        assert renew("rendering").state == "cancel_requested"
    assert len(connections) == 3 and len(set(connections)) == 1
    assert connections[0].closed


def test_attempt_heartbeat_replaces_an_idle_connection_lost_before_a_write(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    from regimex.infrastructure import read_sessions
    from regimex.infrastructure.heartbeat_connection import HeartbeatConnection

    operation_id = _submit(repository)
    attempt = repository.claim_operation(operation_id)
    assert attempt is not None and attempt.attempt_token is not None
    ready = read_sessions.require_ready
    sessions: list[HeartbeatConnection] = []

    def check(connection: read_sessions.Connection) -> None:
        if isinstance(connection, HeartbeatConnection):
            sessions.append(connection)
            if len(sessions) == 2:
                connection.close()
                raise psycopg.OperationalError("idle connection lost")
        ready(connection)

    monkeypatch.setattr(read_sessions, "require_ready", check)
    with repository.attempt_heartbeat(operation_id, attempt.attempt_token) as renew:
        renew("loading")
        second = renew("predicting")
    assert repository.get_operation_internal(operation_id) == second
    assert len(sessions) == 3 and sessions[0] is sessions[1] and sessions[1] is not sessions[2]
    assert all(session.closed for session in sessions)


@pytest.mark.parametrize("used", [False, True])
def test_attempt_heartbeat_cannot_reopen_after_its_supervisor_exits(
    repository: DatabaseRepository, used: bool
) -> None:
    operation_id = _submit(repository)
    attempt = repository.claim_operation(operation_id)
    assert attempt is not None and attempt.attempt_token is not None
    with repository.attempt_heartbeat(operation_id, attempt.attempt_token) as renew:
        if used:
            renew("loading")
    with pytest.raises(RuntimeError, match="heartbeat session has ended"):
        renew("predicting")


def test_attempt_heartbeat_rechecks_restore_and_attempt_ownership(
    repository: DatabaseRepository,
) -> None:
    operation_id = _submit(repository)
    attempt = repository.claim_operation(operation_id)
    assert attempt is not None and attempt.attempt_token is not None
    with repository.attempt_heartbeat(operation_id, attempt.attempt_token) as renew:
        renew("loading")
        repository.recover_operations(stale_after=timedelta())
        with pytest.raises(StaleAttempt):
            renew("predicting")
    replacement = repository.claim_operation(operation_id)
    assert replacement is not None and replacement.attempt_token is not None
    with repository.attempt_heartbeat(operation_id, replacement.attempt_token) as renew:
        renew("loading")
        with repository.connection() as connection:
            connection.execute("DELETE FROM regimex_restore_state")
        with pytest.raises(ServiceError) as error:
            renew("predicting")
        assert error.value.code == "restore_incomplete"


def test_attempt_heartbeat_does_not_replay_an_interrupted_write(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    operation_id = _submit(repository)
    attempt = repository.claim_operation(operation_id)
    assert attempt is not None and attempt.attempt_token is not None
    save = repository._save
    writes = 0

    def interrupt(connection: psycopg.Connection[tuple[object, ...]], value: Operation) -> None:
        nonlocal writes
        writes += 1
        save(connection, value)
        raise psycopg.OperationalError("interrupted")

    with repository.attempt_heartbeat(operation_id, attempt.attempt_token) as renew:
        first = renew("loading")
        monkeypatch.setattr(repository, "_save", interrupt)
        with pytest.raises(psycopg.OperationalError, match="interrupted"):
            renew("predicting")
    assert writes == 1 and repository.get_operation_internal(operation_id) == first


def test_lease_uses_database_time_when_api_worker_and_maintenance_clocks_differ(
    repository: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex import service_worker
    from regimex.infrastructure import database

    offset = timedelta(days=1)

    class HostClock:
        @staticmethod
        def now(tz: tzinfo | None = None) -> datetime:
            return datetime.now(tz) + offset

    monkeypatch.setattr(database, "datetime", HostClock)
    monkeypatch.setattr(service_worker, "datetime", HostClock, raising=False)
    settings = ServiceSettings(
        database_dsn=SecretStr(repository._dsn),
        database_schema=repository.schema,
        object_root=tmp_path / "objects",
        work_root=tmp_path / "work",
    )
    operation_id = _submit(repository)
    offset = -timedelta(days=1)
    attempt = repository.claim_operation(operation_id)
    assert attempt is not None and attempt.attempt_token is not None
    beat = repository.heartbeat_operation(operation_id, attempt.attempt_token, "predicting")
    with repository.connection() as connection:
        clock = connection.execute("SELECT clock_timestamp()").fetchone()
    assert clock is not None and beat.heartbeat_at is not None
    assert beat.created_at <= beat.heartbeat_at <= cast(datetime, clock[0])
    assert cast(datetime, clock[0]) - beat.created_at < timedelta(minutes=1)

    offset = timedelta(days=2)
    assert service_worker.recover_operations(settings, repository) == 0
    assert repository.get_operation(_principal(), operation_id) == beat
    (expired,) = repository.recover_operations(stale_after=timedelta())
    assert expired.state == "queued"


def test_recovery_handles_both_occurrences_of_a_repeated_local_hour(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.infrastructure.database import DatabaseRepository

    monkeypatch.setenv("PGTZ", "America/New_York")
    owner, snapshot = _ready(repository)
    operations: list[Operation] = []
    # Both instants are 01:30 in New York, on opposite sides of the clock change.
    clock = datetime(2024, 11, 3, 5, 30, tzinfo=UTC)
    monkeypatch.setattr(repository, "_now", lambda *_: clock)
    for key in ("first", "second"):
        analysis = repository.submit_analysis(
            owner, snapshot.snapshot_id, idempotency_key=key, request_sha256="d" * 64
        )
        attempt = repository.claim_operation(analysis.operation.operation_id)
        assert attempt is not None
        operations.append(attempt)
        clock += timedelta(hours=1)

    reopened = DatabaseRepository(repository._dsn, schema=repository.schema)
    with reopened.serve_reads(max_size=1):
        for operation in operations:
            assert reopened.get_operation(owner, operation.operation_id) == operation
    recovered = reopened.recover_operations(operations[0].updated_at)
    assert [item.operation_id for item in recovered] == [operations[0].operation_id]
    assert reopened.get_operation(owner, operations[1].operation_id) == operations[1]


def test_exhausted_recovery_is_terminal_and_queued_cancel_never_starts(
    repository: DatabaseRepository,
) -> None:
    operation_id = _submit(repository)
    for _ in range(3):
        operation = repository.claim_operation(operation_id)
        assert operation is not None
        repository.recover_operations(datetime.now(UTC))
    final = repository.get_operation(_principal(), operation_id)
    assert final.state == "failed" and final.failure is not None
    assert final.failure.code == "attempts_exhausted"
    assert _counts(repository) == (1, 3)
    snapshot = repository.list_snapshots(_principal())[0]
    another = repository.submit_analysis(
        _principal(), snapshot.snapshot_id, idempotency_key="cancel-me", request_sha256="d" * 64
    )
    assert repository.cancel_operation(_principal(), another.analysis_id).state == "cancelled"
    assert repository.claim_operation(another.analysis_id) is None


@pytest.mark.parametrize("clock_offset", [timedelta(days=-1), timedelta(days=1)])
def test_transient_failure_requeues_atomically_and_heartbeats_are_fenced(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch, clock_offset: timedelta
) -> None:
    from procrastinate import utils as queue_clock

    monkeypatch.setattr(queue_clock, "utcnow", lambda: datetime.now(UTC) + clock_offset)
    operation_id = _submit(repository)
    operation = repository.claim_operation(operation_id)
    assert operation is not None and operation.attempt_token is not None
    heartbeat = repository.heartbeat_operation(operation_id, operation.attempt_token, "predicting")
    assert heartbeat.stage == "predicting"
    assert repository.recover_operations(operation.created_at) == ()
    retried = repository.fail_operation(
        operation_id,
        operation.attempt_token,
        OperationFailure(
            code="infrastructure_failure", message="Temporary failure.", retryable=True
        ),
    )
    assert retried.state == "queued" and _counts(repository) == (1, 2)
    with repository.connection() as connection:
        row = connection.execute(
            "SELECT scheduled_at BETWEEN %s AND clock_timestamp() + interval '2 seconds' "
            "FROM procrastinate_jobs ORDER BY id DESC LIMIT 1",
            (retried.updated_at + timedelta(seconds=2),),
        ).fetchone()
        assert row == (True,)
    with pytest.raises(StaleAttempt):
        repository.heartbeat_operation(operation_id, operation.attempt_token, "late")


def test_result_limits_reject_nonfinite_without_partial_commit(
    repository: DatabaseRepository,
) -> None:
    operation_id = _submit(repository)
    operation = repository.claim_operation(operation_id)
    assert operation is not None and operation.attempt_token is not None
    _, report = _result(repository, operation_id, {})
    with pytest.raises(ValueError):
        repository.complete_analysis(
            operation_id, operation.attempt_token, {"score": float("nan")}, report=report
        )
    with pytest.raises(ValueError, match="16 MiB"):
        repository.complete_analysis(
            operation_id, operation.attempt_token, {"large": "x" * 2**24}, report=report
        )
    assert repository.get_analysis(_principal(), operation_id).result is None
    assert repository.get_operation(_principal(), operation_id).state == "running"


def test_integration_source_scope_applies_to_reads_lists_replays_and_cancellation(
    repository: DatabaseRepository,
) -> None:
    integration = repository.authenticate(
        repository.create_token("platform", "integration", source_namespace="local-upload")
    )
    other_source = repository.authenticate(
        repository.create_token("platform", "integration", source_namespace="other-source")
    )
    model = _model(repository)
    repository.activate_model(
        _principal("admin", "admin"), model.model_version_id, expected_previous=None
    )
    first = _snapshot(repository, integration.owner_id)
    second = repository.add_snapshot(
        first.model_copy(
            update={
                "snapshot_id": uuid4(),
                "source_id": "other-source",
                "object": _object("snapshots/other-source"),
            }
        )
    )
    analysis = repository.submit_analysis(
        other_source, second.snapshot_id, idempotency_key="foreign-source", request_sha256="d" * 64
    )
    assert repository.list_snapshots(integration) == (first,)
    assert repository.list_analyses(integration) == ()
    with pytest.raises(NotFound):
        repository.get_snapshot(integration, second.snapshot_id)
    with pytest.raises(NotFound):
        repository.get_analysis(integration, analysis.analysis_id)
    with pytest.raises(NotFound):
        repository.get_operation(integration, analysis.analysis_id)
    with pytest.raises(NotFound):
        repository.cancel_operation(integration, analysis.analysis_id)
    with pytest.raises(NotFound):
        repository.submit_analysis(
            integration,
            second.snapshot_id,
            idempotency_key="foreign-source",
            request_sha256="d" * 64,
        )
    with pytest.raises(NotFound):
        repository.submit_analysis(
            integration,
            second.snapshot_id,
            idempotency_key="new-foreign-source",
            request_sha256="e" * 64,
        )
    assert _counts(repository) == (1, 1)


def test_concurrent_recovery_requeues_once_and_result_survives_reopening(
    repository: DatabaseRepository,
) -> None:
    operation_id = _submit(repository)
    assert repository.claim_operation(operation_id) is not None
    cutoff = datetime.now(UTC)
    with ThreadPoolExecutor(max_workers=4) as executor:
        recovered = tuple(executor.map(repository.recover_operations, [cutoff] * 4))
    assert sum(len(batch) for batch in recovered) == 1
    assert _counts(repository) == (1, 2)
    operation = repository.claim_operation(operation_id)
    assert operation is not None and operation.attempt_token is not None
    result, report = _result(repository, operation_id, {"complete": True})
    repository.complete_analysis(operation_id, operation.attempt_token, result, report=report)
    reopened = type(repository)(repository._dsn, schema=repository.schema)
    assert reopened.get_analysis(_principal(), operation_id).result == result
    assert reopened.claim_operation(operation_id) is None
    with reopened.connection() as connection:
        connection.execute(
            "UPDATE regimex_analyses SET result=%s WHERE operation_id=%s",
            ('{"changed":true}', operation_id),
        )
    with pytest.raises(Conflict, match="committed digest"):
        reopened.get_analysis(_principal(), operation_id)


def test_transient_retry_failure_rolls_back_state_and_new_delivery(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    operation_id = _submit(repository)
    operation = repository.claim_operation(operation_id)
    assert operation is not None and operation.attempt_token is not None
    enqueue = repository._enqueue

    def crash(connection: psycopg.Connection[tuple[object, ...]], value: Operation) -> None:
        enqueue(connection, value)
        raise RuntimeError("crash after retry enqueue")

    monkeypatch.setattr(repository, "_enqueue", crash)
    with pytest.raises(RuntimeError, match="after retry"):
        repository.fail_operation(
            operation_id,
            operation.attempt_token,
            OperationFailure(
                code="infrastructure_failure", message="Temporary failure.", retryable=True
            ),
        )
    assert repository.get_operation(_principal(), operation_id).state == "running"
    assert _counts(repository) == (1, 1)


def test_failed_delivery_before_claim_is_repaired_with_a_bounded_budget(
    repository: DatabaseRepository,
) -> None:
    operation_id = _submit(repository)
    assert repository.recover_queued_deliveries() == ()
    for attempt in range(1, 4):
        with repository.connection() as connection:
            connection.execute("UPDATE procrastinate_jobs SET status='failed'")
        recovered = repository.recover_queued_deliveries()
        assert len(recovered) == 1 and recovered[0].attempt == attempt
        assert recovered[0].state == ("failed" if attempt == 3 else "queued")
        # A future scheduled task is still live, and cannot trigger another repair.
        assert repository.recover_queued_deliveries() == ()
    assert _counts(repository) == (1, 3)
    assert repository.claim_operation(operation_id) is None


@pytest.mark.parametrize(
    ("offset_days", "previous_attempts", "clock_available"),
    [
        (-1, 0, True),
        (1, 1, True),
        (1, 3, True),
        (1, 0, False),
    ],
    ids=["worker-behind", "worker-ahead", "exhausted", "clock-unavailable"],
)
def test_worker_retries_a_transient_delivery_before_claim_on_database_time(
    repository: DatabaseRepository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offset_days: int,
    previous_attempts: int,
    clock_available: bool,
) -> None:
    import psycopg
    from procrastinate import utils as queue_clock

    from regimex.service_bootstrap import create_service
    from regimex.service_worker import create_analysis_worker

    settings = ServiceSettings(
        database_dsn=SecretStr(repository._dsn),
        database_schema=repository.schema,
        object_root=tmp_path / "objects",
        work_root=tmp_path / "work",
    )
    service = create_service(settings)
    operation_id = _submit(repository)
    app = create_analysis_worker(settings, service)

    def disconnect(*_args: object, **_kwargs: object) -> None:
        raise psycopg.OperationalError("brief loss of the claim connection")

    monkeypatch.setattr(service.repository, "claim_operation", disconnect)
    monkeypatch.setattr(
        queue_clock, "utcnow", lambda: datetime.now(UTC) + timedelta(days=offset_days)
    )
    if not clock_available:
        monkeypatch.setattr(service.repository, "delivery_failure_time", disconnect)

    async def drain() -> None:
        async with app.open_async():
            await asyncio.wait_for(
                app.run_worker_async(
                    queues=["analysis"],
                    concurrency=1,
                    wait=False,
                    listen_notify=False,
                    install_signal_handlers=False,
                ),
                timeout=15,
            )

    with repository.connection() as connection:
        before = connection.execute(
            "UPDATE procrastinate_jobs SET attempts=%s RETURNING clock_timestamp()",
            (previous_attempts,),
        ).fetchone()
    assert before is not None
    asyncio.run(drain())
    with repository.connection() as connection:
        delay = timedelta(seconds=2 ** (previous_attempts + 1))
        rows = connection.execute(
            "SELECT j.status,j.attempts,j.scheduled_at BETWEEN %s AND clock_timestamp() "
            "+ %s FROM regimex_deliveries d JOIN procrastinate_jobs j "
            "ON d.job_id=j.id WHERE d.operation_id=%s",
            (cast(datetime, before[0]) + delay, delay, operation_id),
        ).fetchall()
    assert repository.get_operation_internal(operation_id).attempt == 0
    if clock_available and previous_attempts < 3:
        assert rows == [("todo", previous_attempts + 1, True)]
        assert repository.recover_queued_deliveries() == ()
    else:
        assert rows == [("failed", previous_attempts + 1, None)]
        (repaired,) = repository.recover_queued_deliveries()
        assert (repaired.state, repaired.attempt) == ("queued", 1)


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("version", ["future", 1.2, None])
def test_unknown_operation_version_does_not_block_recovery(
    repository: DatabaseRepository, running: bool, version: str | float | None
) -> None:
    owner, snapshot = _ready(repository)
    unknown, current = sorted(
        repository.submit_analysis(
            owner, snapshot.snapshot_id, idempotency_key=key, request_sha256="d" * 64
        ).operation.operation_id
        for key in ("first", "second")
    )
    if running:
        assert repository.claim_operation(unknown) is not None
        assert repository.claim_operation(current) is not None
    with repository.connection() as connection:
        original = connection.execute(
            """
            UPDATE regimex_operations
               SET document = CASE WHEN %s THEN document - 'version'
                                   ELSE jsonb_set(document, '{version}', %s::jsonb) END
             WHERE operation_id = %s
             RETURNING document
            """,
            (version is None, json.dumps(version), unknown),
        ).fetchone()
        if not running:
            connection.execute("UPDATE procrastinate_jobs SET status='failed'")

    if running:
        recovered = repository.recover_operations(datetime.now(UTC), limit=1)
    else:
        recovered = repository.recover_queued_deliveries(limit=1)
    assert [(operation.operation_id, operation.state) for operation in recovered] == [
        (current, "queued")
    ]
    assert _counts(repository) == (2, 3)
    with pytest.raises(UnsupportedContract):
        repository.get_operation(owner, unknown)
    with repository.connection() as connection:
        retained = connection.execute(
            "SELECT document FROM regimex_operations WHERE operation_id=%s", (unknown,)
        ).fetchone()
        assert original is not None and retained == original


@pytest.mark.parametrize("running", [False, True])
def test_invalid_operation_cannot_block_recovery_for_other_owners(
    repository: DatabaseRepository, running: bool, caplog: pytest.LogCaptureFixture
) -> None:
    alice, snapshot = _ready(repository)
    bob = _principal("bob")
    invalid, valid = sorted(
        repository.submit_analysis(
            principal, item.snapshot_id, idempotency_key="same-key", request_sha256="d" * 64
        ).operation.operation_id
        for principal, item in ((alice, snapshot), (bob, _snapshot(repository, "bob")))
    )
    if running:
        assert repository.claim_operation(invalid) is not None
        assert repository.claim_operation(valid) is not None
    with repository.connection() as connection:
        # Exercise both a mismatched indexed field and a malformed document.
        original = connection.execute(
            "UPDATE regimex_operations SET document=CASE WHEN %s THEN "
            "jsonb_set(document,'{owner_id}',to_jsonb('private-owner'::text)) "
            "ELSE document-'model' END WHERE operation_id=%s RETURNING document,state",
            (running, invalid),
        ).fetchone()
        if not running:
            connection.execute("UPDATE procrastinate_jobs SET status='failed'")
    if running:
        recovered = repository.recover_operations(stale_after=timedelta(), limit=1)
    else:
        recovered = repository.recover_queued_deliveries(limit=1)
    assert [(item.operation_id, item.state) for item in recovered] == [(valid, "queued")]
    assert _counts(repository) == (2, 3)
    assert any(getattr(record, "operation_id", None) == str(invalid) for record in caplog.records)
    assert "private-owner" not in caplog.text
    with repository.connection() as connection:
        retained = connection.execute(
            "SELECT document,state FROM regimex_operations WHERE operation_id=%s", (invalid,)
        ).fetchone()
        assert original is not None and retained == original


@pytest.mark.parametrize("lost_worker", ["unregistered", "stale"])
def test_abandoned_delivery_before_claim_consumes_one_attempt(
    repository: DatabaseRepository, lost_worker: str
) -> None:
    operation_id = _submit(repository)
    for attempt in range(1, 4):
        with repository.connection() as connection:
            # Make a scheduled retry eligible without sleeping through its backoff.
            connection.execute(
                "UPDATE procrastinate_jobs SET scheduled_at=now() WHERE status='todo'"
            )
            worker = connection.execute(
                "SELECT * FROM procrastinate_register_worker_v1()"
            ).fetchone()
            assert worker is not None
            delivery = connection.execute(
                "SELECT id FROM procrastinate_fetch_job_v2(ARRAY['analysis']::varchar[],%s)",
                worker,
            ).fetchone()
            assert delivery is not None and delivery[0] is not None
        assert repository.recover_queued_deliveries(stalled_worker_seconds=60) == ()
        with repository.connection() as connection:
            if lost_worker == "unregistered":
                connection.execute("SELECT procrastinate_unregister_worker_v1(%s)", worker)
            else:
                connection.execute(
                    "UPDATE procrastinate_workers SET last_heartbeat=now()-interval '5 minutes' "
                    "WHERE id=%s",
                    worker,
                )
        with ThreadPoolExecutor(max_workers=2) as executor:
            repairs = list(
                executor.map(
                    lambda _: repository.recover_queued_deliveries(stalled_worker_seconds=60),
                    range(2),
                )
            )
        assert sum(map(len, repairs)) == 1
        operation = repository.get_operation(_principal(), operation_id)
        assert operation.attempt == attempt
        assert operation.state == ("failed" if attempt == 3 else "queued")
    assert repository.claim_operation(operation_id) is None


def test_recovery_closes_lost_maintenance_jobs_and_leaves_other_tasks_alone(
    repository: DatabaseRepository,
) -> None:
    with repository.connection() as connection:
        for task in ("regimex.recover", "unrelated"):
            repository.queue_app.configure_task(
                name=task, queue="maintenance", connection=connection
            ).defer()
        worker = connection.execute("SELECT * FROM procrastinate_register_worker_v1()").fetchone()
        assert worker is not None
        for _ in range(2):
            job = connection.execute(
                "SELECT id FROM procrastinate_fetch_job_v2(ARRAY['maintenance']::varchar[],%s)",
                worker,
            ).fetchone()
            assert job is not None and job[0] is not None
        connection.execute("SELECT procrastinate_unregister_worker_v1(%s)", worker)
    assert repository.recover_queued_deliveries(stalled_worker_seconds=60) == ()
    with repository.connection() as connection:
        assert connection.execute(
            "SELECT task_name,status FROM procrastinate_jobs ORDER BY task_name"
        ).fetchall() == [("regimex.recover", "failed"), ("unrelated", "doing")]


def test_recovery_prunes_successful_ticks_and_preserves_periodic_deduplication(
    repository: DatabaseRepository, tmp_path: Path
) -> None:
    from regimex.service_worker import recover_operations

    settings = ServiceSettings(
        database_dsn=SecretStr(repository._dsn),
        database_schema=repository.schema,
        object_root=tmp_path / "objects",
        work_root=tmp_path / "work",
    )
    defer_tick = (
        "SELECT procrastinate_defer_periodic_job_v2("
        "'maintenance',NULL,NULL,'regimex.recover',0,'',17,'{}'::jsonb)"
    )
    with repository.connection() as connection:
        connection.execute(
            "INSERT INTO procrastinate_jobs(queue_name,task_name,status) "
            "SELECT 'maintenance','regimex.recover','succeeded' FROM generate_series(1,1000)"
        )
        tick = connection.execute(defer_tick).fetchone()
        assert tick is not None and tick[0] is not None
        connection.execute("UPDATE procrastinate_jobs SET status='doing' WHERE id=%s", tick)
        connection.execute("UPDATE procrastinate_jobs SET status='succeeded' WHERE id=%s", tick)
        connection.execute(
            "INSERT INTO procrastinate_jobs(queue_name,task_name,status) VALUES "
            "('maintenance','regimex.recover','failed'), ('maintenance','regimex.recover','todo'),"
            "('maintenance','unrelated','succeeded'), ('analysis','regimex.analysis','succeeded'),"
            "('analysis','regimex.recover','succeeded')"
        )
    assert recover_operations(settings, repository) == 0
    with repository.connection() as connection:
        assert connection.execute(
            "SELECT id FROM procrastinate_jobs WHERE queue_name='maintenance' "
            "AND task_name='regimex.recover' AND status='succeeded'"
        ).fetchall() == [tick]
        assert connection.execute(
            "SELECT count(*) FROM procrastinate_events WHERE job_id=%s", tick
        ).fetchone() == (3,)
    assert recover_operations(settings, repository) == 0
    with repository.connection() as connection:
        assert connection.execute(
            "SELECT queue_name,task_name,status FROM procrastinate_jobs ORDER BY id"
        ).fetchall() == [
            ("maintenance", "regimex.recover", "failed"),
            ("maintenance", "regimex.recover", "todo"),
            ("maintenance", "unrelated", "succeeded"),
            ("analysis", "regimex.analysis", "succeeded"),
            ("analysis", "regimex.recover", "succeeded"),
        ]
        assert connection.execute(
            "SELECT count(*) FROM procrastinate_events WHERE job_id=%s", tick
        ).fetchone() == (0,)
        assert connection.execute(defer_tick).fetchone() == (None,)


def test_queued_repair_rechecks_delivery_after_locking_the_operation(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from psycopg import ServerCursor

    owner, snapshot = _ready(repository)
    first, second = sorted(
        repository.submit_analysis(
            owner, snapshot.snapshot_id, idempotency_key=key, request_sha256="d" * 64
        ).operation.operation_id
        for key in ("first", "second")
    )
    with repository.connection() as connection:
        connection.execute("DELETE FROM procrastinate_jobs")

    fetch = ServerCursor.fetchmany

    def fetch_after_repair(
        cursor: ServerCursor[tuple[object, ...]], size: int = 0
    ) -> list[tuple[object, ...]]:
        # A second transaction commits its repair after DECLARE took the snapshot
        # but before FETCH takes the row lock. Both operations are still queued.
        monkeypatch.setattr(ServerCursor, "fetchmany", fetch)
        (repaired,) = repository.recover_queued_deliveries(limit=1)
        assert (repaired.operation_id, repaired.attempt) == (first, 1)
        return fetch(cursor, size)

    monkeypatch.setattr(ServerCursor, "fetchmany", fetch_after_repair)
    (repaired,) = repository.recover_queued_deliveries(limit=1)
    assert (repaired.operation_id, repaired.attempt) == (second, 1)
    assert repository.get_operation(owner, first).attempt == 1
    assert _counts(repository) == (2, 2)


def test_pruned_delivery_and_concurrent_repair_do_not_lose_or_duplicate_work(
    repository: DatabaseRepository,
) -> None:
    operation_id = _submit(repository)
    with repository.connection() as connection:
        connection.execute("DELETE FROM procrastinate_jobs")
    with ThreadPoolExecutor(max_workers=4) as executor:
        repairs = tuple(executor.map(lambda _: repository.recover_queued_deliveries(), range(4)))
    assert sum(len(batch) for batch in repairs) == 1
    assert _counts(repository) == (1, 1)
    operation = repository.claim_operation(operation_id)
    assert operation is not None and operation.attempt_token is not None
    result, report = _result(repository, operation_id, {"repaired": True})
    repository.complete_analysis(operation_id, operation.attempt_token, result, report=report)
    assert repository.get_analysis(_principal(), operation_id).result == result


def test_polling_and_lists_do_not_transfer_or_decode_result_payload(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from psycopg.types.json import set_json_loads

    operation_id = _submit(repository)
    assert not repository.get_analysis_summary(_principal(), operation_id).result_available
    operation = repository.claim_operation(operation_id)
    assert operation is not None and operation.attempt_token is not None
    payload, report = _result(repository, operation_id, {"large": "x" * 1024**2})
    repository.complete_analysis(operation_id, operation.attempt_token, payload, report=report)
    assert repository.get_analysis(_principal(), operation_id).result == payload
    snapshot = repository.list_snapshots(_principal())[0]
    queued = repository.submit_analysis(
        _principal(), snapshot.snapshot_id, idempotency_key="queued", request_sha256="d" * 64
    )
    original_connection = repository.connection

    def metadata_only_decoder(data: str | bytes) -> object:
        if len(data) > 64 * 1024:
            raise AssertionError("metadata retrieval transferred a large JSON payload")
        return cast(object, json.loads(data))

    @contextmanager
    def bounded_connection() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
        with original_connection() as connection:
            set_json_loads(metadata_only_decoder, context=connection)
            yield connection

    monkeypatch.setattr(repository, "connection", bounded_connection)
    summary = repository.get_analysis_summary(_principal(), operation_id)
    assert summary.result_available and summary.operation.state == "succeeded"
    summaries = repository.list_analysis_summaries(_principal(), limit=100)
    assert {item.analysis_id for item in summaries} == {operation_id, queued.analysis_id}
    assert len(json_bytes([item.model_dump(mode="json") for item in summaries])) < 8192
    assert len(repository.list_analysis_summaries(_principal(), limit=1, offset=1)) == 1
    assert repository.list_analysis_summaries(_principal("bob")) == ()
    with pytest.raises(NotFound):
        repository.get_analysis_summary(_principal("bob"), operation_id)
    integration = Principal(
        owner_id="alice", role="integration", token_id=uuid4(), source_namespace=snapshot.source_id
    )
    assert repository.get_operation(integration, operation_id).state == "succeeded"
    assert repository.cancel_operation(integration, operation_id).state == "succeeded"
    with pytest.raises(AssertionError, match="large JSON"):
        repository.get_analysis(_principal(), operation_id)
    # An unauthorized result request also avoids loading another owner's payload.
    with pytest.raises(NotFound):
        repository.get_analysis(_principal("bob"), operation_id)


@pytest.mark.parametrize("renderer", SAVED_REPORT_RENDERERS)
def test_success_requires_a_matching_report_in_the_same_commit(
    repository: DatabaseRepository, renderer: str
) -> None:
    operation_id = _submit(repository)
    operation = repository.claim_operation(operation_id)
    assert operation is not None and operation.attempt_token is not None
    payload, report = _result(repository, operation_id, {"complete": True})
    report = report.model_copy(update={"renderer_version": renderer})
    with pytest.raises(ValueError, match="requires current report metadata"):
        repository.complete_analysis(
            operation_id, operation.attempt_token, payload, report=cast(AnalysisReportRecord, None)
        )
    with pytest.raises(Conflict, match="report identity"):
        repository.complete_analysis(
            operation_id,
            operation.attempt_token,
            payload,
            report=report.model_copy(update={"result_sha256": "0" * 64}),
        )
    summary = repository.get_analysis_summary(_principal(), operation_id)
    assert summary.operation.state == "running"
    assert not summary.result_available and not summary.report_available
    repository.complete_analysis(operation_id, operation.attempt_token, payload, report=report)
    summary = repository.get_analysis_summary(_principal(), operation_id)
    assert summary.operation.state == "succeeded"
    assert summary.result_available and summary.report_available
    assert repository.get_analysis_report(_principal(), operation_id) == report


@pytest.mark.parametrize(
    "table",
    [
        "regimex_snapshots",
        "regimex_tokens",
        "regimex_sessions",
        "regimex_worker_queues",
        "procrastinate_workers",
        "regimex_deployment",
        "regimex_deletion_plans",
        "regimex_training_metrics",
        "regimex_integrations",
    ],
)
def test_missing_service_table_fails_schema_readiness_on_a_writable_database(
    repository: DatabaseRepository, tmp_path: Path, table: str
) -> None:
    from psycopg import sql

    from regimex.service_diagnostics import diagnose

    with repository.connection() as connection:
        connection.execute(
            sql.SQL("ALTER TABLE {} RENAME TO displaced").format(sql.Identifier(table))
        )
    assert not repository.readiness()
    assert not repository.readiness(require_writable=False)
    checks = diagnose(
        ServiceSettings(
            database_dsn=SecretStr(repository._dsn),
            database_schema=repository.schema,
            object_root=tmp_path / "objects",
            work_root=tmp_path / "work",
        )
    ).checks
    status = {check.name: check.status for check in checks}
    assert status["database"] == "passed"
    assert status["schema"] == "failed"
    assert status["intake_permissions"] == "skipped"


def test_claim_checks_the_document_against_the_locked_operation(
    repository: DatabaseRepository,
) -> None:
    analysis_id = _submit(repository)
    with repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_operations SET document=jsonb_set(document,'{operation_id}', "
            "to_jsonb(%s::text)) WHERE operation_id=%s",
            (str(uuid4()), analysis_id),
        )
    with pytest.raises(Conflict, match="stored identity"):
        repository.claim_operation(analysis_id)
    with repository.connection() as connection:
        assert connection.execute(
            "SELECT state FROM regimex_operations WHERE operation_id=%s", (analysis_id,)
        ).fetchone() == ("queued",)


def test_wrong_queue_cannot_consume_the_first_attempt(repository: DatabaseRepository) -> None:
    operation_id = _submit(repository)
    assert repository.claim_operation(operation_id, queue="admin") is None
    claimed = repository.claim_operation(operation_id, queue="analysis")
    assert claimed is not None and claimed.attempt == 1


def test_snapshot_identity_is_checked_in_single_and_history_reads(
    repository: DatabaseRepository,
) -> None:
    analysis_id = _submit(repository)
    summary = repository.get_analysis_summary(_principal(), analysis_id)
    with repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_snapshots SET document=jsonb_set(document,'{snapshot_id}', "
            "to_jsonb(%s::text)) WHERE snapshot_id=%s",
            (str(uuid4()), summary.snapshot_id),
        )
    with pytest.raises(Conflict, match="snapshot identity"):
        repository.get_snapshot(_principal(), summary.snapshot_id)
    with pytest.raises(Conflict, match="snapshot identity"):
        repository.list_analysis_summaries(_principal())
    with pytest.raises(Conflict, match="snapshot identity"):
        repository.list_snapshots(_principal())


def test_job_and_history_hide_an_analysis_linked_to_another_owners_snapshot(
    repository: DatabaseRepository,
) -> None:
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.infrastructure.history_repository import HistoryRepository

    job = _submit(repository)
    foreign = _snapshot(repository, "bob")
    with repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_analyses SET snapshot_id=%s WHERE operation_id=%s",
            (foreign.snapshot_id, job),
        )
    reopened = DatabaseRepository(repository._dsn, schema=repository.schema)
    integration = Principal(
        owner_id="alice",
        role="integration",
        source_namespace=foreign.source_id,
        run_scope=foreign.run_id,
        token_id=uuid4(),
    )
    for principal in (_principal(), _principal("alice", "admin"), integration, _principal("bob")):
        with pytest.raises(NotFound):
            reopened.get_operation(principal, job)
        with pytest.raises(NotFound):
            reopened.cancel_operation(principal, job)
        with pytest.raises(NotFound):
            reopened.get_analysis_summary(principal, job)
        assert reopened.list_analysis_summaries(principal) == ()
        (experiment,) = HistoryRepository(reopened).list_experiments(principal)
        assert experiment.analysis_count == 0
    assert reopened.get_operation_internal(job).state == "queued"


@pytest.mark.parametrize("field", ["{resource_id}", "{model,model_version_id}"])
def test_history_rejects_job_pointing_to_another_analysis(
    repository: DatabaseRepository, field: str
) -> None:
    analysis_id = _submit(repository)
    with repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_operations SET document=jsonb_set(document,%s::text[], "
            "to_jsonb(%s::text)) WHERE operation_id=%s",
            (field, str(uuid4()), analysis_id),
        )
    from regimex.infrastructure.history_repository import HistoryRepository

    with pytest.raises(Conflict, match="does not belong"):
        repository.get_analysis_summary(_principal(), analysis_id)
    with pytest.raises(Conflict, match="does not belong"):
        HistoryRepository(repository).list_experiments(_principal())
    with pytest.raises(NotFound):
        repository.get_operation(_principal(), analysis_id)
    with pytest.raises(NotFound):
        repository.cancel_operation(_principal(), analysis_id)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("model_version_id", "unregistered", "registered identity"),
        ("inference_policy_sha256", "0" * 64, "inference runtime"),
    ],
)
def test_model_reads_check_identity_and_runtime_in_active_and_listed_rows(
    repository: DatabaseRepository, field: str, value: str, reason: str
) -> None:
    principal, _ = _ready(repository)
    with repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_models SET document=jsonb_set(document,ARRAY[%s::text], "
            "to_jsonb(%s::text))",
            (field, value),
        )
    for version in ("active", "baseline-1"):
        with pytest.raises(Conflict, match=reason):
            repository.get_model(version)
    with pytest.raises(Conflict, match=reason):
        repository.list_models(principal)


def test_wrong_queue_delivery_cannot_block_repair(repository: DatabaseRepository) -> None:
    operation_id = _submit(repository)
    with repository.connection() as connection:
        connection.execute("UPDATE procrastinate_jobs SET queue_name='admin'")
    (repaired,) = repository.recover_queued_deliveries()
    assert repaired.operation_id == operation_id and repaired.attempt == 1
    assert not repository.recover_queued_deliveries()


@pytest.mark.parametrize("view", ["history", "worker"])
def test_full_analysis_reads_check_the_indexed_snapshot(
    repository: DatabaseRepository, view: str
) -> None:
    operation_id = _submit(repository)
    with repository.connection() as connection:
        connection.execute(
            """
            UPDATE regimex_snapshots
            SET document = jsonb_set(document::jsonb, '{run_id}', to_jsonb('changed'::text))
            """
        )
    assert repository.list_analyses(_principal("bob")) == ()
    with pytest.raises(Conflict, match="snapshot identity"):
        if view == "history":
            repository.list_analyses(_principal())
        else:
            repository.get_analysis_internal(operation_id)


def test_internal_analysis_checks_pinned_model(repository: DatabaseRepository) -> None:
    operation_id = _submit(repository)
    analysis, snapshot, model = repository.analysis_inputs(operation_id)
    assert analysis.snapshot_id == snapshot.snapshot_id
    assert analysis.operation.model is not None
    assert model.model_version_id == analysis.operation.model.model_version_id
    with repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_operations SET document="
            "jsonb_set(document,'{model,model_version_id}','\"different-model\"') "
            "WHERE operation_id=%s",
            (operation_id,),
        )
    with pytest.raises(Conflict, match="model"):
        repository.get_analysis_internal(operation_id)
    with pytest.raises(Conflict, match="model"):
        repository.analysis_inputs(operation_id)


def test_readiness_checks_queue_writer_privileges(repository: DatabaseRepository) -> None:
    from psycopg import sql

    from regimex.infrastructure.service_probes import accepts_writes

    role = sql.Identifier("readiness_" + uuid4().hex)
    with repository.connection() as connection, connection.transaction(force_rollback=True):
        connection.execute(sql.SQL("CREATE ROLE {}").format(role))
        connection.execute(
            sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(
                sql.Identifier(repository.schema), role
            )
        )
        connection.execute(
            sql.SQL(
                "GRANT INSERT ON regimex_operations,regimex_snapshots,procrastinate_jobs TO {}"
            ).format(role)
        )
        connection.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
        assert not accepts_writes(connection, repository.schema)


def test_readiness_requires_session_access_for_the_serving_role(
    repository: DatabaseRepository,
) -> None:
    from psycopg import sql

    role = sql.Identifier("session_reader_" + uuid4().hex)
    schema = sql.Identifier(repository.schema)
    with repository.connection() as connection, connection.transaction(force_rollback=True):
        connection.execute(sql.SQL("CREATE ROLE {}").format(role))
        connection.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(schema, role))
        for kind in ("TABLES", "SEQUENCES"):
            connection.execute(
                sql.SQL("GRANT ALL ON ALL {} IN SCHEMA {} TO {}").format(
                    sql.SQL(kind), schema, role
                )
            )
        connection.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
        assert repository.schema_ready(connection)
        connection.execute("RESET ROLE")
        connection.execute(
            sql.SQL("REVOKE SELECT ON regimex_terminal_activities FROM {}").format(role)
        )
        connection.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
        assert not repository.schema_ready(connection)
        connection.execute("RESET ROLE")
        connection.execute(
            sql.SQL("GRANT SELECT (owner_id) ON regimex_terminal_activities TO {}").format(role)
        )
        connection.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
        assert repository.schema_ready(connection)
        connection.execute("RESET ROLE")
        connection.execute(sql.SQL("REVOKE SELECT ON regimex_sessions FROM {}").format(role))
        connection.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
        assert repository.schema_ready(connection, require_writable=False)
        assert not repository.schema_ready(connection)


def test_readiness_reuses_the_packaged_queue_schema(
    repository: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    original = repository.queue_app.schema_manager.get_schema

    def counted() -> str:
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(
        type(repository.queue_app.schema_manager), "get_schema", staticmethod(counted)
    )
    assert repository.readiness() and repository.readiness()
    assert calls <= 1


def test_interrupted_result_stream_releases_the_connection(repository: DatabaseRepository) -> None:
    from psycopg.rows import dict_row

    from regimex.infrastructure.read_sessions import stream_rows

    with repository.connection() as connection:
        with stream_rows(
            connection, "SELECT i FROM generate_series(1,10) AS i", (), row_factory=dict_row
        ) as rows:
            assert next(rows) == {"i": 1}
        assert connection.execute("SELECT 42").fetchone() == (42,)
