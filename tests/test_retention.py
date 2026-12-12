"""Actual PostgreSQL and local bytes prove reviewed orphan deletion fencing."""

import hashlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Never
from uuid import uuid4

import pytest

pytest.importorskip("psycopg", reason="install the service extra")
pytest.importorskip("alembic", reason="install the service extra")
pytest.importorskip("procrastinate", reason="install the service extra")

import psycopg

from regimex.application.retention import RetentionLimits, RetentionService
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.maintenance import (
    ServicesStoppedAttestation,
    maintenance_lock,
    quiescent_transaction,
)
from regimex.infrastructure.object_store import LocalObjectStore, ObjectInfo
from regimex.infrastructure.retention_repository import RetentionRepository
from regimex.model_registry import InferenceRuntime
from regimex.operations import Operation
from regimex.retention_contracts import CleanupReceipt
from regimex.service_contracts import (
    CapacityExceeded,
    Conflict,
    Forbidden,
    ModelRecord,
    NotFound,
    Principal,
)
from regimex.storage import content_hash


@dataclass
class Clock:
    now: datetime

    def __call__(self) -> datetime:
        return self.now


@dataclass
class Context:
    repository: RetentionRepository
    service: RetentionService
    store: LocalObjectStore
    principal: Principal
    root: Path
    clock: Clock


def stopped() -> ServicesStoppedAttestation:
    return ServicesStoppedAttestation(
        stopped_at=datetime.now(UTC) - timedelta(seconds=1),
        statement="Artificial test installation; all other processes and storage writers stopped.",
        api_stopped=True,
        analysis_workers_stopped=True,
        administrative_workers_stopped=True,
        maintenance_stopped=True,
        garbage_collection_stopped=True,
        exclusive_object_access=True,
    )


@pytest.fixture
def context(tmp_path: Path) -> Iterator[Context]:
    dsn = os.environ.get("REGIMEX_TEST_DATABASE_DSN")
    if not dsn:
        pytest.skip("set REGIMEX_TEST_DATABASE_DSN to a disposable PostgreSQL database")
    database = DatabaseRepository(dsn, schema="regimex_retention_" + uuid4().hex)
    try:
        database.migrate()
        repository = RetentionRepository(database)
        store = LocalObjectStore(
            tmp_path / "objects", max_object_bytes=1024**2, max_total_bytes=8 * 1024**2
        )
        clock = Clock(datetime.now(UTC) + timedelta(days=2))
        identity = Principal(owner_id="operator", role="admin", token_id=uuid4())
        yield Context(
            repository,
            RetentionService(repository, store, clock=clock),
            store,
            identity,
            tmp_path,
            clock,
        )
    finally:
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(
                psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    psycopg.sql.Identifier(database.schema)
                )
            )


def upload(
    context: Context, key: str, data: bytes = b"payload", *, register: bool = False
) -> ObjectInfo:
    path = context.root / uuid4().hex
    path.write_bytes(data)
    info = context.store.put(key, path, expected_sha256=hashlib.sha256(data).hexdigest())
    if register:
        with context.repository.database.connection() as connection:
            context.repository.database._object(connection, info)
    return info


def test_preserves_every_ledger_object_and_collects_only_reviewed_old_orphans(
    context: Context,
) -> None:
    registered = upload(context, "reproducibility/unreferenced-ledger-entry", register=True)
    orphan = upload(context, "models/cancelled-attempt/weights")
    young = upload(context, "snapshots/still-within-grace")
    # Advance only this artificial payload's observed timestamp to represent a
    # recent upload; real version verification still uses actual local bytes.
    os.utime(context.store.root / young.key, (context.clock.now.timestamp(),) * 2)
    young = context.store.stat(young.key)
    plan = context.service.plan(context.principal, attestation=stopped())
    assert [item.object for item in plan.objects] == [orphan]
    assert plan.registered_objects == 1 and not plan.multipart
    review = context.root / "review.json"
    assert context.service.export_plan(context.principal, plan.plan_id, review) == plan
    assert review.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        context.service.export_plan(context.principal, plan.plan_id, review)
    with pytest.raises(Conflict, match="review digest"):
        context.service.apply(
            context.principal, plan.plan_id, expected_sha256="f" * 64, attestation=stopped()
        )
    assert context.store.stat(orphan.key) == orphan
    receipt = context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    assert receipt.complete and [event.status for event in receipt.events] == ["deleted"]
    assert context.store.stat(registered.key) == registered
    assert context.store.stat(young.key) == young
    with pytest.raises(FileNotFoundError):
        context.store.stat(orphan.key)
    replay = context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    assert replay.complete and replay.events == receipt.events


def test_review_byte_limit_uses_exported_bytes_and_is_rechecked_before_apply(
    context: Context,
) -> None:
    info = upload(context, "objects/" + "世" * 75)
    attestation = stopped()
    plan = context.service.plan(context.principal, attestation=attestation)
    service = RetentionService(
        context.repository,
        context.store,
        clock=context.clock,
        limits=RetentionLimits(max_plan_bytes=len(plan.model_dump_json().encode()) + 8),
    )
    with pytest.raises(CapacityExceeded, match="serialized byte limit"):
        service.plan(context.principal, attestation=attestation)
    with pytest.raises(CapacityExceeded, match="serialized byte limit"):
        service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=attestation
        )
    assert context.store.stat(info.key) == info


def test_plan_export_can_retry_after_a_failed_file_sync(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = context.service.plan(context.principal, attestation=stopped())
    directory = context.root / "output"
    directory.mkdir()
    output = directory / "review.json"

    def fail_sync(fd: int) -> Never:
        raise OSError("simulated disk writeback error")

    with monkeypatch.context() as disk:
        disk.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError, match="writeback"):
            context.service.export_plan(context.principal, plan.plan_id, output)
    assert list(directory.iterdir()) == []
    context.service.export_plan(context.principal, plan.plan_id, output)
    assert type(plan).model_validate_json(output.read_bytes()) == plan


@pytest.mark.parametrize("isolation", ["READ COMMITTED", "REPEATABLE READ"])
def test_stale_writer_cannot_register_deleted_version_but_new_generation_can(
    context: Context, isolation: str
) -> None:
    orphan = upload(context, "snapshots/late-registration")
    database = context.repository.database
    with database.connection() as stale:
        stale.execute("SET application_name='artificial-stale-client'")
        stale.execute(psycopg.sql.SQL("SET TRANSACTION ISOLATION LEVEL " + isolation))
        stale.execute("SELECT 1")
        plan = context.service.plan(context.principal, attestation=stopped())
        context.service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        )
        with pytest.raises(psycopg.Error) as failure:
            database._object(stale, orphan)
        assert failure.value.sqlstate in {"P0001", "40001"}
        stale.rollback()
    fresh = upload(context, orphan.key)
    assert fresh.version_id != orphan.version_id
    with database.connection() as connection:
        database._object(connection, fresh)
    assert context.store.stat(fresh.key) == fresh
    with (
        database.connection() as connection,
        pytest.raises(psycopg.errors.RaiseException, match="fenced"),
    ):
        # The trigger runs even when ON CONFLICT would find a newer registered
        # generation at this key and otherwise discard the stale INSERT.
        database._object(connection, orphan)


@pytest.mark.parametrize("response", ["acknowledged", "missing", "old_receipt"])
def test_acknowledged_cleanup_stays_pending_while_reviewed_items_exist(
    context: Context, monkeypatch: pytest.MonkeyPatch, response: str
) -> None:
    orphan = upload(context, "orphan/retained-after-ack")
    temporary = context.store.root / f".regimex-temporary-{uuid4().hex}"
    temporary.write_bytes(b"unfinished")
    context.clock.now = datetime.now(UTC) + timedelta(days=1)
    plan = context.service.plan(context.principal, attestation=stopped())
    assert [item.object for item in plan.objects] == [orphan]
    assert [item.key for item in plan.multipart] == [temporary.name]

    def apply() -> CleanupReceipt:
        return context.service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        )

    if response == "old_receipt":
        with context.repository.database.connection() as connection:
            context.repository.append_event(
                connection,
                plan.plan_id,
                kind="object",
                key=orphan.key,
                identity=orphan.version_id,
                status="deleted",
            )
            upload_id = plan.multipart[0].upload_id
            context.repository.append_event(
                connection,
                plan.plan_id,
                kind="multipart",
                key=temporary.name,
                identity=upload_id,
                status="mpu_aborted",
            )

    def acknowledge(*args: object, **kwargs: object) -> None:
        if response == "missing":
            raise FileNotFoundError

    with monkeypatch.context() as provider:
        provider.setattr(context.store, "delete_version", acknowledge)
        provider.setattr(context.store, "abort_multipart", acknowledge)
        receipt = apply()
    assert not receipt.complete
    assert {event.status for event in receipt.events[-2:]} == {"failed", "mpu_failed"}
    assert not context.service.get_receipt(context.principal, plan.plan_id).complete

    receipt = apply()
    assert receipt.complete
    assert [event.status for event in receipt.events[-2:]] == ["deleted", "mpu_aborted"]
    assert context.store.inventory() == ()
    assert context.store.list_multipart_uploads() == ()


def test_crash_after_physical_deletion_keeps_fence_and_resumes_audit(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    orphan = upload(context, "orphan/crash")
    plan = context.service.plan(context.principal, attestation=stopped())
    actual_delete = context.store.delete_version

    def crash_after_delete(info: ObjectInfo) -> Never:
        actual_delete(info)
        raise RuntimeError("artificial process death after deletion before audit")

    monkeypatch.setattr(context.store, "delete_version", crash_after_delete)
    with pytest.raises(RuntimeError, match="artificial process death"):
        context.service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        )
    with (
        context.repository.database.connection() as connection,
        pytest.raises(psycopg.errors.RaiseException, match="fenced"),
    ):
        context.repository.database._object(connection, orphan)
    monkeypatch.setattr(context.store, "delete_version", actual_delete)
    receipt = context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    assert receipt.complete and receipt.events[-1].status == "already_missing"


def test_candidate_registered_after_review_aborts_before_any_deletion(context: Context) -> None:
    first = upload(context, "orphan/first")
    second = upload(context, "orphan/second")
    plan = context.service.plan(context.principal, attestation=stopped())
    with context.repository.database.connection() as connection:
        context.repository.database._object(connection, second)
    with pytest.raises(Conflict, match="became registered"):
        context.service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        )
    assert context.store.stat(first.key) == first and context.store.stat(second.key) == second
    with context.repository.database.connection() as connection:
        assert connection.execute(
            "SELECT count(*) FROM regimex_object_delete_fences"
        ).fetchone() == (0,)


def test_fenced_bundle_member_rolls_back_the_entire_model_registration(context: Context) -> None:
    weights = upload(context, "models/abandoned/weights")
    plan = context.service.plan(context.principal, attestation=stopped())
    context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    manifest = upload(context, "models/retry/manifest", b"non-executable SQL transaction fixture")
    # This fixture exercises the commit boundary only; it is never loaded as a
    # scientific bundle or treated as model-quality evidence.
    runtime = InferenceRuntime()
    model = ModelRecord(
        model_version_id="retry-candidate",
        architecture_id="baseline",
        bundle_sha256="a" * 64,
        manifest=manifest,
        members={"weights.npz": weights},
        inference_runtime=runtime,
        inference_policy_sha256=content_hash(runtime.model_dump(mode="json")),
        created_at=datetime.now(UTC),
    )
    database = context.repository.database
    with pytest.raises(psycopg.errors.RaiseException, match="fenced"):
        database.register_model(context.principal, model)
    with database.connection() as connection:
        assert connection.execute("SELECT 1 FROM regimex_models").fetchone() is None
        assert (
            connection.execute(
                "SELECT 1 FROM regimex_objects WHERE object_key=%s", (manifest.key,)
            ).fetchone()
            is None
        )
        assert (
            connection.execute(
                "SELECT 1 FROM regimex_object_version_claims WHERE object_key=%s", (manifest.key,)
            ).fetchone()
            is None
        )
    fresh = upload(context, weights.key)
    assert fresh.version_id != weights.version_id
    retried = model.model_copy(update={"members": {"weights.npz": fresh}})
    assert database.register_model(context.principal, retried) == retried
    assert database.get_active_model() is None


def test_killed_collector_leaves_committed_fence_and_resumes_from_missing_payload(
    context: Context,
) -> None:
    orphan = upload(context, "orphan/actual-process-death")
    plan = context.service.plan(context.principal, attestation=stopped())
    script = """
import os, signal
from datetime import UTC, datetime, timedelta
from pathlib import Path
from regimex.application.retention import RetentionService
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.maintenance import ServicesStoppedAttestation
from regimex.infrastructure.object_store import LocalObjectStore
from regimex.infrastructure.retention_repository import RetentionRepository
from regimex.service_contracts import Principal

class KilledCollector(LocalObjectStore):
    def delete_version(self, info):
        super().delete_version(info)
        os.kill(os.getpid(), signal.SIGKILL)

database = DatabaseRepository(os.environ['REGIMEX_TEST_DATABASE_DSN'],
    schema=os.environ['REGIMEX_GC_TEST_SCHEMA'])
store = KilledCollector(Path(os.environ['REGIMEX_GC_TEST_ROOT']),
    max_object_bytes=1024**2, max_total_bytes=8*1024**2)
principal = Principal.model_validate_json(os.environ['REGIMEX_GC_TEST_PRINCIPAL'])
attestation = ServicesStoppedAttestation.model_validate_json(os.environ['REGIMEX_GC_TEST_STOPPED'])
service = RetentionService(RetentionRepository(database), store,
    clock=lambda: datetime.now(UTC)+timedelta(days=2))
from uuid import UUID
service.apply(principal, UUID(os.environ['REGIMEX_GC_TEST_PLAN']),
    expected_sha256=os.environ['REGIMEX_GC_TEST_SHA'], attestation=attestation)
"""
    environment = dict(os.environ)
    environment.update(
        REGIMEX_GC_TEST_SCHEMA=context.repository.database.schema,
        REGIMEX_GC_TEST_ROOT=str(context.store.root),
        REGIMEX_GC_TEST_PRINCIPAL=context.principal.model_dump_json(),
        REGIMEX_GC_TEST_STOPPED=stopped().model_dump_json(),
        REGIMEX_GC_TEST_PLAN=str(plan.plan_id),
        REGIMEX_GC_TEST_SHA=plan.sha256,
    )
    process = subprocess.run(
        [sys.executable, "-c", script], env=environment, capture_output=True, text=True, timeout=30
    )
    assert process.returncode == -signal.SIGKILL, process.stderr
    with pytest.raises(FileNotFoundError):
        context.store.stat(orphan.key)
    with (
        context.repository.database.connection() as connection,
        pytest.raises(psycopg.errors.RaiseException, match="fenced"),
    ):
        context.repository.database._object(connection, orphan)
    receipt = context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    assert receipt.complete and receipt.events[-1].status == "already_missing"


def test_killed_local_upload_is_reconciled_only_after_review_and_grace(context: Context) -> None:
    source = context.root / "large-source"
    source.write_bytes(b"partial-upload" * 4096)
    environment = dict(os.environ)
    environment.update(
        REGIMEX_GC_TEST_ROOT=str(context.store.root),
        REGIMEX_GC_TEST_SOURCE=str(source),
    )
    script = """
import hashlib, os, signal
from pathlib import Path
from regimex.infrastructure import object_store
original = object_store._stream
def killed_copy(source, destination, *, limit, checkpoint=None):
    if destination is not None:
        os.write(destination, os.read(source, 64))
        os.kill(os.getpid(), signal.SIGKILL)
    return original(source, destination, limit=limit, checkpoint=checkpoint)
store = object_store.LocalObjectStore(Path(os.environ['REGIMEX_GC_TEST_ROOT']),
    max_object_bytes=1024**2, max_total_bytes=8*1024**2)
source = Path(os.environ['REGIMEX_GC_TEST_SOURCE'])
object_store._stream = killed_copy
store.put('uploads/unfinished', source,
    expected_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
"""
    child = subprocess.run(
        [sys.executable, "-c", script], env=environment, capture_output=True, text=True, timeout=30
    )
    assert child.returncode == -signal.SIGKILL, child.stderr
    assert not context.store.inventory()
    uploads = context.store.list_multipart_uploads()
    assert len(uploads) == 1
    assert (context.store.root / uploads[0].key).read_bytes() == source.read_bytes()[:64]
    service = RetentionService(
        context.repository, context.store, limits=RetentionLimits(minimum_grace_seconds=1)
    )
    young = service.plan(context.principal, attestation=stopped(), grace_seconds=1)
    assert not young.multipart
    time.sleep(1.1)
    plan = service.plan(context.principal, attestation=stopped(), grace_seconds=1)
    assert plan.multipart == uploads and not plan.objects
    receipt = service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    assert receipt.complete and receipt.events[-1].status == "mpu_aborted"
    assert not context.store.list_multipart_uploads()
    context.store.assert_empty_store()


def test_plan_is_bound_to_admin_owner_installation_and_store(context: Context) -> None:
    orphan = upload(context, "orphan/identity")
    plan = context.service.plan(context.principal, attestation=stopped())
    with pytest.raises(Forbidden):
        context.service.get_plan(
            context.principal.model_copy(update={"role": "user"}), plan.plan_id
        )
    with pytest.raises(NotFound):
        context.service.get_plan(
            context.principal.model_copy(update={"owner_id": "other"}), plan.plan_id
        )
    other_store = LocalObjectStore(
        context.root / "another-store", max_object_bytes=1024**2, max_total_bytes=1024**2
    )
    different_scope = RetentionService(context.repository, other_store, clock=context.clock)
    with pytest.raises(Conflict, match="store location"):
        different_scope.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        )
    with context.repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_maintenance_identity SET installation_id=%s WHERE singleton", (uuid4(),)
        )
    with pytest.raises(Conflict, match="database installation"):
        context.service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        )
    assert context.store.stat(orphan.key) == orphan


def test_plan_limit_allows_collecting_one_reviewed_batch_at_a_time(context: Context) -> None:
    first = upload(context, "orphan/first")
    second = upload(context, "orphan/second")
    service = RetentionService(
        context.repository,
        context.store,
        clock=context.clock,
        limits=RetentionLimits(max_plan_entries=1),
    )
    for expected in (first, second):
        plan = service.plan(context.principal, attestation=stopped())
        assert [item.object for item in plan.objects] == [expected]
        assert service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        ).complete
    assert context.store.inventory() == ()


def test_cleanup_scans_large_registered_inventory_for_a_single_orphan(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    registered = upload(context, "registered/retained", register=True)
    orphan = upload(context, "orphan/one")
    inventory = context.store.inventory
    sample = next(item for item in inventory() if item.key == registered.key)
    history = tuple(
        sample.model_copy(update={"version_id": f"retained-{i}"}) for i in range(10_000)
    )
    monkeypatch.setattr(context.store, "inventory", lambda: history + inventory())
    plan = context.service.plan(context.principal, attestation=stopped())
    assert [item.object for item in plan.objects] == [orphan]
    receipt = context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    assert receipt.complete
    assert context.store.stat(registered.key) == registered


def test_cleanup_resumes_after_a_long_retry_history_and_pages_the_receipt(context: Context) -> None:
    orphan = upload(context, "orphan/retry")
    plan = context.service.plan(context.principal, attestation=stopped())
    with context.repository.database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_orphan_cleanup_events(plan_id,kind,object_key,identity,status) "
            "SELECT %s, 'object', %s, %s, 'failed' FROM generate_series(1,10001)",
            (plan.plan_id, orphan.key, orphan.version_id),
        )
    receipt = context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    events = list(receipt.events)
    while receipt.next_after_event_id is not None:
        assert receipt.complete and len(receipt.events) == 1000
        receipt = context.service.get_receipt(
            context.principal, plan.plan_id, after_event_id=receipt.next_after_event_id
        )
        events.extend(receipt.events)
    assert receipt.complete and len(events) == 10002 and events[-1].status == "deleted"
    assert [item.event_id for item in events] == sorted({item.event_id for item in events})


def test_cleanup_audit_fences_and_claim_states_cannot_be_rewritten(context: Context) -> None:
    upload(context, "orphan/immutable")
    plan = context.service.plan(context.principal, attestation=stopped())
    context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    for table in (
        "regimex_orphan_plans",
        "regimex_object_delete_fences",
        "regimex_orphan_cleanup_events",
    ):
        with (
            context.repository.database.connection() as connection,
            pytest.raises(psycopg.errors.RaiseException, match="immutable"),
        ):
            connection.execute(
                psycopg.sql.SQL("DELETE FROM {}").format(psycopg.sql.Identifier(table))
            )
    with (
        context.repository.database.connection() as connection,
        pytest.raises(psycopg.errors.RaiseException, match="cannot be changed"),
    ):
        connection.execute("UPDATE regimex_object_version_claims SET state='registered'")


def test_shared_table_locks_block_resource_commits(context: Context) -> None:
    orphan = upload(context, "orphan/blocked-commit")
    database = context.repository.database

    def writer() -> str | None:
        with database.connection() as connection:
            connection.execute("SET LOCAL lock_timeout='100ms'")
            try:
                database._object(connection, orphan)
            except psycopg.errors.LockNotAvailable as exc:
                return exc.sqlstate
        return None

    with database.connection() as maintenance:
        maintenance.autocommit = True
        maintenance.execute("SET application_name='artificial-maintenance'")
        maintenance_lock(maintenance, database.schema)
        with (
            quiescent_transaction(maintenance, schema=database.schema),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            assert pool.submit(writer).result(timeout=5) == "55P03"
    with database.connection() as connection:
        database._object(connection, orphan)


def test_queued_operation_and_open_service_session_prevent_cleanup(context: Context) -> None:
    now = datetime.now(UTC)
    operation = Operation(
        operation_id=uuid4(),
        owner_id=context.principal.owner_id,
        kind="generation",
        resource_id="artificial",
        request_sha256="a" * 64,
        idempotency_key="pending",
        created_at=now,
        updated_at=now,
    )
    with context.repository.database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_operations(operation_id,owner_id,kind,idempotency_key,"
            "request_sha256,state,document) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (
                operation.operation_id,
                operation.owner_id,
                operation.kind,
                operation.idempotency_key,
                operation.request_sha256,
                operation.state,
                psycopg.types.json.Jsonb(operation.model_dump(mode="json")),
            ),
        )
    with pytest.raises(Conflict, match="zero queued"):
        context.service.plan(context.principal, attestation=stopped())
    with context.repository.database.connection() as connection:
        connection.execute(
            "DELETE FROM regimex_operations WHERE operation_id=%s", (operation.operation_id,)
        )
    with context.repository.database.connection() as active:
        active.execute("SELECT 1")
        with pytest.raises(Conflict, match="sessions remain"):
            context.service.plan(context.principal, attestation=stopped())


def test_initial_schema_registers_object_claims_and_preserves_them_on_migrate(
    context: Context,
) -> None:
    database = context.repository.database
    info = upload(context, "reproducibility/artifact", register=True)
    with database.connection() as connection:
        identity = connection.execute(
            "SELECT installation_id FROM regimex_maintenance_identity WHERE singleton"
        ).fetchone()
        assert identity is not None
    database.migrate()
    assert database.readiness()
    with database.connection() as connection:
        assert connection.execute(
            "SELECT state FROM regimex_object_version_claims WHERE object_key=%s AND version_id=%s",
            (info.key, info.version_id),
        ).fetchone() == ("registered",)
        assert connection.execute("SELECT ready FROM regimex_restore_state").fetchone() == (True,)
        assert (
            connection.execute(
                "SELECT installation_id FROM regimex_maintenance_identity WHERE singleton"
            ).fetchone()
            == identity
        )
        database._object(connection, info)
    assert context.store.stat(info.key) == info


def test_oversized_first_orphan_does_not_block_smaller_candidates(context: Context) -> None:
    large = upload(context, "a-large", b"12345")
    small = upload(context, "b-small", b"12")
    service = RetentionService(
        context.repository,
        context.store,
        clock=context.clock,
        limits=RetentionLimits(max_verified_bytes=2),
    )
    plan = service.plan(context.principal, attestation=stopped())
    assert [entry.object for entry in plan.objects] == [small]
    assert service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    ).complete
    with pytest.raises(CapacityExceeded, match="verification exceeds"):
        service.plan(context.principal, attestation=stopped())
    assert context.store.stat(large.key) == large


def test_verification_that_crosses_retention_deadline_preserves_object(
    context: Context,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = upload(context, "long-read")
    plan = context.service.plan(context.principal, attestation=stopped())
    stat_version = context.store.stat_version
    expired = False

    def verify(key: str, version: str) -> ObjectInfo:
        nonlocal expired
        expired = True
        return stat_version(key, version)

    def check(_deadline: float) -> None:
        if expired:
            raise CapacityExceeded("Offline retention exceeded its wall-time limit.")

    monkeypatch.setattr(context.store, "stat_version", verify)
    monkeypatch.setattr(context.service, "_check_time", check)
    with pytest.raises(CapacityExceeded, match="wall-time"):
        context.service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        )
    assert context.store.stat(info.key) == info


def test_only_delete_marker_does_not_charge_absent_payload(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.infrastructure.object_inventory import StoredVersion
    from regimex.infrastructure.storage_quotas import StorageQuotaRepository

    quotas = StorageQuotaRepository(context.repository.database)
    info = ObjectInfo(key="marker-only", size_bytes=7, sha256="1" * 64, version_id="reservation")
    quotas.reserve(context.principal.owner_id, "source", info)
    marker = StoredVersion(
        key=info.key,
        version_id="marker",
        size_bytes=0,
        last_modified=stopped().stopped_at,
        is_delete_marker=True,
    )
    monkeypatch.setattr(context.store, "inventory", lambda: (marker,))
    plan = context.service.plan(context.principal, attestation=stopped())
    assert quotas.owner_usage(context.principal).reserved_bytes == 7
    context.service.apply(
        context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    )
    assert quotas.owner_usage(context.principal).reserved_bytes == 0


@pytest.mark.parametrize("changes", [{"api_stopped": 1}, {"statement": " \t"}])
def test_offline_confirmation_requires_explicit_boolean_and_statement(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        ServicesStoppedAttestation.model_validate(stopped().model_dump() | changes)


def test_offline_snapshot_reports_missing_search_path(context: Context) -> None:
    with psycopg.connect(context.repository.database._dsn, autocommit=True) as connection:
        connection.execute("SET search_path=unavailable_schema")
        with (
            pytest.raises(Conflict, match="schema is unavailable"),
            quiescent_transaction(connection),
        ):
            pytest.fail("the absent schema cannot be locked")


def test_an_event_for_another_generation_cannot_complete_a_cleanup(context: Context) -> None:
    orphan = upload(context, "orphan/report")
    plan = context.service.plan(context.principal, attestation=stopped())
    with context.repository.database.connection() as connection:
        context.repository.append_event(
            connection,
            plan.plan_id,
            kind="object",
            key=orphan.key,
            identity="another-version",
            status="deleted",
        )
    assert not context.service.get_receipt(context.principal, plan.plan_id).complete


def test_disputed_missing_response_survives_interrupted_inventory(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    orphan = upload(context, "orphan/disputed")
    plan = context.service.plan(context.principal, attestation=stopped())

    def reported_missing(*args: object) -> Never:
        raise FileNotFoundError

    def unavailable() -> Never:
        raise OSError("inventory unavailable")

    with monkeypatch.context() as provider:
        provider.setattr(context.store, "stat_version", reported_missing)
        provider.setattr(context.store, "inventory", unavailable)
        with pytest.raises(OSError, match="inventory unavailable"):
            context.service.apply(
                context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
            )
    assert not context.service.get_receipt(context.principal, plan.plan_id).complete
    assert context.store.stat(orphan.key) == orphan


def test_retention_rechecks_clock_before_removal(context: Context) -> None:
    orphan = upload(context, "orphan/clock")
    plan = context.service.plan(context.principal, attestation=stopped())
    context.clock.now -= timedelta(days=2)
    with pytest.raises(Conflict, match="retention clock"):
        context.service.apply(
            context.principal, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
        )
    assert context.store.stat(orphan.key) == orphan


def test_retention_plan_document_must_match_requested_identity(context: Context) -> None:
    from psycopg.types.json import Jsonb

    first = context.service.plan(context.principal, attestation=stopped())
    other = context.service.plan(context.principal, attestation=stopped())
    with context.repository.database.connection() as connection:
        connection.execute("ALTER TABLE regimex_orphan_plans DISABLE TRIGGER USER")
        connection.execute(
            "UPDATE regimex_orphan_plans SET document=%s,sha256=%s WHERE plan_id=%s",
            (Jsonb(other.model_dump(mode="json")), other.sha256, first.plan_id),
        )
    with pytest.raises(Conflict, match="review digest"):
        context.service.get_plan(context.principal, first.plan_id)


def test_plan_and_event_contracts_check_combined_inventory() -> None:
    from regimex.infrastructure.object_inventory import IncompleteUpload
    from regimex.retention_contracts import CleanupEvent, OrphanObject, OrphanPlanPayload

    now = datetime.now(UTC)
    old = now - timedelta(days=2)
    info = ObjectInfo(key="objects/one", sha256="1" * 64, size_bytes=1, version_id="v1")
    with pytest.raises(ValueError, match="1000 candidates in total"):
        OrphanPlanPayload(
            plan_id=uuid4(),
            installation_id=uuid4(),
            owner_id="owner",
            store_scope_id="local:" + "a" * 64,
            created_at=now,
            cutoff_at=now - timedelta(days=1),
            grace_seconds=86400,
            attestation=stopped(),
            registered_objects=0,
            objects=(OrphanObject(object=info, last_modified=old),),
            multipart=tuple(
                IncompleteUpload(key="uploads", upload_id=str(i), initiated_at=old)
                for i in range(1000)
            ),
        )
    with pytest.raises(ValueError, match="candidate kind"):
        CleanupEvent(
            event_id=1,
            plan_id=uuid4(),
            kind="object",
            key=info.key,
            identity=info.version_id,
            status="mpu_aborted",
            occurred_at=now,
        )


def test_maintenance_is_exclusive_with_migration_but_scoped_to_its_schema(context: Context) -> None:
    import psycopg

    from regimex.infrastructure.maintenance import service_application_name

    database = context.repository.database
    with (
        context.repository.maintenance(context.principal, stopped()),
        pytest.raises(Conflict, match="maintenance"),
    ):
        database.migrate()
    other = "other_" + uuid4().hex
    with psycopg.connect(database._dsn, application_name=service_application_name(other)):
        context.service.plan(context.principal, attestation=stopped())
    # Existing untagged deployments still block maintenance across schemas.
    with (
        psycopg.connect(database._dsn, application_name="regimex"),
        pytest.raises(Conflict, match="sessions remain"),
    ):
        context.service.plan(context.principal, attestation=stopped())


def test_full_object_plan_does_not_depend_on_multipart_inventory(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = upload(context, "orphan")
    service = RetentionService(
        context.repository,
        context.store,
        clock=context.clock,
        limits=RetentionLimits(max_plan_entries=1),
    )
    monkeypatch.setattr(
        context.store,
        "list_multipart_uploads",
        lambda: pytest.fail("No space for multipart candidates"),
    )
    assert service.plan(context.principal, attestation=stopped()).objects[0].object == candidate
    with pytest.raises(ValueError, match="date range"):
        service.plan(context.principal, attestation=stopped(), grace_seconds=10**100)
