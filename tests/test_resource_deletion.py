"""Real ownership, concurrency and failure recovery for resource removal."""

import hashlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from threading import Event
from typing import cast
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from support.experiments import export

pytest.importorskip("psycopg")
pytest.importorskip("alembic")
pytest.importorskip("procrastinate")

from psycopg.types.json import Jsonb
from test_object_store_contract import Backend
from test_object_store_contract import backend as backend
from test_s3_object_store import Context
from test_s3_object_store import actual_s3 as actual_s3
from test_service_database import _model, _result
from test_storage_quotas import database as database
from test_storage_quotas import principal, service

from regimex.application.deletion import DeletionService
from regimex.application.service import AnalysisService
from regimex.deletion_contracts import DeletionKind, DeletionReceipt
from regimex.history_contracts import WorkspaceLimits
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.deletion_repository import DeletionRepository
from regimex.infrastructure.object_store import ObjectInfo, ObjectIntegrityError
from regimex.infrastructure.storage_quotas import release_absent_reservations
from regimex.model_registry import ArchitectureRegistry
from regimex.operations import OperationFailure
from regimex.service_contracts import Conflict, NotFound, SnapshotRecord, StaleAttempt


def deletion(value: AnalysisService) -> DeletionService:
    return DeletionService(DeletionRepository(value.repository), value.store)


def submit(value: AnalysisService, snapshot: SnapshotRecord, *, key: str = "analysis") -> UUID:
    database = value.repository
    if database.get_active_model() is None:
        model = _model(database)
        database.activate_model(
            principal("administrator", admin=True), model.model_version_id, expected_previous=None
        )
    return database.submit_analysis(
        principal(snapshot.owner_id),
        snapshot.snapshot_id,
        idempotency_key=key,
        request_sha256=hashlib.sha256(key.encode()).hexdigest(),
    ).analysis_id


def complete(value: AnalysisService, identity: UUID, path: Path) -> ObjectInfo:
    claimed = value.repository.claim_operation(identity)
    assert claimed is not None and claimed.attempt_token is not None
    result, report = _result(value.repository, identity, {})
    path.write_bytes(b"<!doctype html><title>Deliberate report fixture</title>")
    info = value.store_owned_object(
        report.owner_id,
        report.source.source_id,
        f"reports/{identity}/{claimed.attempt_token}.html",
        path,
        expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    value.repository.complete_analysis(
        identity, claimed.attempt_token, result, report=report.model_copy(update={"object": info})
    )
    return info


def test_delete_experiment_reclaims_quota_and_rejects_identity_replay(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    assert (preview.experiment_count, preview.analysis_count, preview.object_count) == (1, 0, 1)
    assert preview.size_bytes == snapshot.object.size_bytes
    assert not preview.blockers
    assert database.get_snapshot(owner, snapshot.snapshot_id) == snapshot
    with pytest.raises(Conflict, match="confirmation"):
        deleter.apply(owner, preview.plan_id, expected_sha256="f" * 64)
    receipt = deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert receipt.state == "completed"
    assert receipt.reclaimed_bytes == preview.size_bytes
    assert receipt.pending_bytes == receipt.pending_objects == 0
    assert value.storage_usage(owner).used_bytes == value.storage_usage(owner).reserved_bytes == 0
    with pytest.raises(NotFound):
        database.get_snapshot(owner, snapshot.snapshot_id)
    with pytest.raises(FileNotFoundError):
        value.store.stat(snapshot.object.key)
    with pytest.raises(Conflict, match="deleted"):
        value.create_snapshot(owner, export())
    assert value.storage_usage(owner).reserved_bytes == 0
    assert deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256) == receipt


def test_storage_side_effects_require_durable_database_commits(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    from psycopg import sql
    from psycopg.conninfo import make_conninfo
    from test_retention import stopped

    from regimex.application.retention import RetentionService
    from regimex.infrastructure.retention_repository import RetentionRepository

    database = DatabaseRepository(
        make_conninfo(database._dsn, options="-csynchronous_commit=off"), schema=database.schema
    )
    with database.connection() as connection:
        assert connection.execute("SHOW synchronous_commit").fetchone() == ("off",)
        connection.execute("""CREATE FUNCTION require_durable_write() RETURNS trigger AS $$
            BEGIN
                IF current_setting('synchronous_commit') <> 'on' THEN
                    RAISE EXCEPTION 'Storage change was allowed before durable commit';
                END IF;
                RETURN NULL;
            END $$ LANGUAGE plpgsql""")
        for table in (
            "regimex_storage_reservations",
            "regimex_deleted_object_keys",
            "regimex_object_delete_fences",
        ):
            connection.execute(
                sql.SQL(
                    "CREATE TRIGGER durable_write AFTER INSERT ON {} "
                    "FOR EACH ROW EXECUTE FUNCTION require_durable_write()"
                ).format(sql.Identifier(table))
            )
    value = service(database, tmp_path)
    owner = principal("owner", admin=True)
    snapshot = value.create_snapshot(owner, export())
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    assert (
        deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256).state == "completed"
    )
    payload = tmp_path / "orphan"
    payload.write_bytes(b"fixture")
    value.store.put("orphan", payload, expected_sha256=hashlib.sha256(b"fixture").hexdigest())
    retention = RetentionService(
        RetentionRepository(database),
        value.store,
        clock=lambda: datetime.now(UTC) + timedelta(days=2),
    )
    plan = retention.plan(owner, attestation=stopped())
    assert len(plan.objects) == 1
    assert retention.apply(
        owner, plan.plan_id, expected_sha256=plan.sha256, attestation=stopped()
    ).complete


@pytest.mark.parametrize("alteration", ["object", "count", "owner"])
def test_modified_review_cannot_authorize_removal(
    database: DatabaseRepository, tmp_path: Path, alteration: str
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    foreign = value.create_snapshot(principal("other"), export())
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    with database.connection() as connection:
        if alteration == "owner":
            connection.execute(
                "UPDATE regimex_deletion_plans SET owner_id='other' WHERE plan_id=%s",
                (preview.plan_id,),
            )
            owner = principal("other")
        else:
            row = connection.execute(
                "SELECT document FROM regimex_deletion_plans WHERE plan_id=%s", (preview.plan_id,)
            ).fetchone()
            assert row is not None
            document = cast(dict[str, object], row[0])
            if alteration == "object":
                document["objects"] = [foreign.object.model_dump(mode="json")]
            else:
                cast(dict[str, object], document["preview"])["size_bytes"] = 0
            connection.execute(
                "UPDATE regimex_deletion_plans SET document=%s WHERE plan_id=%s",
                (Jsonb(document), preview.plan_id),
            )
    with pytest.raises(Conflict, match=r"integrity|identity"):
        deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert database.get_snapshot(principal(), snapshot.snapshot_id) == snapshot
    assert database.get_snapshot(principal("other"), foreign.snapshot_id) == foreign
    assert value.store.stat(snapshot.object.key) == snapshot.object
    assert value.store.stat(foreign.object.key) == foreign.object


@pytest.mark.parametrize("disagreement", ["owner", "connection", "missing"])
def test_inconsistent_charge_rolls_back_deletion_before_tombstones_commit(
    database: DatabaseRepository, tmp_path: Path, disagreement: str
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    analysis = submit(value, snapshot)
    report = complete(value, analysis, tmp_path / "report")
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    with database.connection() as connection:
        if disagreement == "missing":
            connection.execute(
                "DELETE FROM regimex_storage_reservations WHERE object_key=%s", (report.key,)
            )
        elif disagreement == "owner":
            connection.execute(
                "UPDATE regimex_storage_reservations SET owner_id='other' WHERE object_key=%s",
                (report.key,),
            )
        else:
            token = database.create_token(
                "other", "integration", source_namespace=snapshot.source_id
            )
            connection.execute(
                "UPDATE regimex_storage_reservations SET integration_id=%s WHERE object_key=%s",
                (database.authenticate(token).integration_id, report.key),
            )
    with pytest.raises(Conflict, match="inventory"):
        deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert database.get_snapshot(owner, snapshot.snapshot_id) == snapshot
    assert database.get_analysis_summary(owner, analysis).report_available
    assert value.store.stat(snapshot.object.key) == snapshot.object
    assert value.store.stat(report.key) == report
    assert not deleter.list_pending(owner)


def test_charge_changed_during_storage_io_is_preserved_until_corrected(
    database: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    remove = value.store.delete_version

    def change_charge(info: ObjectInfo) -> None:
        remove(info)
        with database.connection() as connection:
            connection.execute(
                "UPDATE regimex_storage_reservations SET owner_id='other' WHERE object_key=%s",
                (info.key,),
            )

    monkeypatch.setattr(value.store, "delete_version", change_charge)
    with pytest.raises(Conflict, match="inventory"):
        deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert value.storage_usage(principal("other")).reserved_bytes == snapshot.object.size_bytes
    with database.connection() as connection:
        connection.execute(
            "UPDATE regimex_storage_reservations SET owner_id=%s WHERE object_key=%s",
            (owner.owner_id, snapshot.object.key),
        )
    assert deleter.receipt(owner, preview.plan_id).state == "pending"
    assert (
        deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256).state == "completed"
    )
    assert value.storage_usage(owner).reserved_bytes == 0


def test_modified_pending_object_cannot_redirect_retry(
    database: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = service(database, tmp_path)
    snapshot = value.create_snapshot(principal(), export())
    foreign = value.create_snapshot(principal("other"), export())
    deleter = deletion(value)
    preview = deleter.preview(principal(), "experiment", snapshot.snapshot_id)
    remove = value.store.delete_version

    def fail(info: ObjectInfo) -> None:
        raise OSError("deliberate outage")

    monkeypatch.setattr(value.store, "delete_version", fail)
    assert (
        deleter.apply(principal(), preview.plan_id, expected_sha256=preview.sha256).state
        == "pending"
    )
    monkeypatch.setattr(value.store, "delete_version", remove)
    with database.connection() as connection:
        connection.execute(
            "UPDATE regimex_deletion_objects SET document=%s WHERE deletion_id=%s",
            (Jsonb(foreign.object.model_dump(mode="json")), preview.plan_id),
        )
    with pytest.raises(Conflict, match="inventory"):
        deleter.apply(principal(), preview.plan_id, expected_sha256=preview.sha256)
    assert value.store.stat(snapshot.object.key) == snapshot.object
    assert value.store.stat(foreign.object.key) == foreign.object
    assert value.storage_usage(principal()).reserved_bytes == snapshot.object.size_bytes


@pytest.mark.parametrize("stale_error", [StaleAttempt, RuntimeError])
def test_stale_worker_unwinds_after_cancelled_analysis_is_deleted(
    database: DatabaseRepository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stale_error: type[Exception],
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    identity = submit(value, snapshot)

    def stale_read(operation_id: UUID) -> None:
        running = database.get_operation_internal(operation_id)
        assert running.attempt_token is not None
        database.cancel_operation(owner, operation_id)
        cancelled = database.fail_operation(
            operation_id,
            running.attempt_token,
            OperationFailure(
                code="infrastructure_failure", message="Deliberate cancelled attempt."
            ),
        )
        assert cancelled.state == "cancelled"
        deleter = deletion(value)
        preview = deleter.preview(owner, "analysis", operation_id)
        assert (
            deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256).state
            == "completed"
        )
        raise stale_error()

    monkeypatch.setattr(database, "analysis_inputs", stale_read)
    result = value.run_analysis(identity)
    assert result is not None and result.state == "cancelled"
    assert value.run_analysis(identity) is None
    with pytest.raises(NotFound):
        database.get_analysis_summary(owner, identity)


def test_resource_deletion_on_actual_storage_provider(
    database: DatabaseRepository, tmp_path: Path, backend: Backend
) -> None:
    value = AnalysisService(
        database, backend.create(1024**2, 8 * 1024**2), ArchitectureRegistry(), tmp_path / "work"
    )
    snapshot = value.create_snapshot(principal(), export())
    deleter = deletion(value)
    preview = deleter.preview(principal(), "experiment", snapshot.snapshot_id)
    receipt = deleter.apply(principal(), preview.plan_id, expected_sha256=preview.sha256)
    assert receipt.state == "completed" and receipt.reclaimed_bytes == snapshot.object.size_bytes
    assert not value.store.inventory()
    assert (
        value.storage_usage(principal()).used_bytes
        == value.storage_usage(principal()).reserved_bytes
        == 0
    )


@pytest.mark.parametrize("remaining", ["replacement", "hidden_replacement", "marker_only"])
def test_s3_deletion_charges_only_if_a_payload_generation_remains(
    database: DatabaseRepository, tmp_path: Path, actual_s3: Context, remaining: str
) -> None:
    path = tmp_path / "payload"
    path.write_bytes(b"reviewed generation")
    info = actual_s3.objects.put(
        "snapshots/one", path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    snapshot = database.add_snapshot(
        SnapshotRecord(
            snapshot_id=uuid4(),
            owner_id="alice",
            source_id="simulator",
            run_id="run",
            source_snapshot_id="snapshot",
            content_sha256="a" * 64,
            object=info,
            created_at=datetime.now(UTC),
        )
    )
    deleter = DeletionService(DeletionRepository(database), actual_s3.objects)
    preview = deleter.preview(principal(), "experiment", snapshot.snapshot_id)
    # Out-of-band mutation deliberately violates the supported writer contract.
    # Removal must still preserve that unreviewed version and keep the charge.
    replacement = None
    if remaining != "marker_only":
        actual_s3.client.put_object(
            Bucket=actual_s3.bucket, Key=actual_s3.key(info.key), Body=b"replacement"
        )
        replacement = actual_s3.objects.stat(info.key)
        assert replacement.version_id != info.version_id
    if remaining != "replacement":
        actual_s3.client.delete_object(Bucket=actual_s3.bucket, Key=actual_s3.key(info.key))
        with pytest.raises(FileNotFoundError):
            actual_s3.objects.stat(info.key)
    receipt = deleter.apply(principal(), preview.plan_id, expected_sha256=preview.sha256)
    if replacement is not None:
        assert receipt.state == "pending" and receipt.pending_bytes == info.size_bytes
        assert actual_s3.objects.stat_version(info.key, replacement.version_id) == replacement
    else:
        assert receipt.state == "completed" and receipt.reclaimed_bytes == info.size_bytes
        inventory = actual_s3.objects.inventory()
        assert len(inventory) == 1 and inventory[0].is_delete_marker


def test_delete_analysis_preserves_snapshot_and_removes_result_report_and_job_visibility(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    identity = submit(value, snapshot)
    report = complete(value, identity, tmp_path / "report.html")
    deleter = deletion(value)
    preview = deleter.preview(owner, "analysis", identity)
    assert (preview.experiment_count, preview.analysis_count) == (0, 1)
    assert preview.size_bytes == report.size_bytes
    result = deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert result.state == "completed"
    assert value.read_snapshot(owner, snapshot.snapshot_id) == export()
    assert value.storage_usage(owner).used_bytes == snapshot.object.size_bytes
    for getter in (
        database.get_analysis_summary,
        database.get_analysis_report,
        database.get_operation,
    ):
        with pytest.raises(NotFound):
            getter(owner, identity)
    with pytest.raises(NotFound):
        submit(value, snapshot)
    new = submit(value, snapshot, key="new-analysis")
    assert new != identity
    database.cancel_operation(owner, new)
    remaining = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    assert remaining.analysis_count == remaining.experiment_count == 1
    assert (
        deleter.apply(owner, remaining.plan_id, expected_sha256=remaining.sha256).state
        == "completed"
    )


@pytest.mark.parametrize("state", ["queued", "running", "cancel_requested"])
def test_active_analyses_block_both_deletion_targets(
    database: DatabaseRepository, tmp_path: Path, state: str
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    identity = submit(value, snapshot)
    if state != "queued":
        assert database.claim_operation(identity) is not None
    if state == "cancel_requested":
        database.cancel_operation(owner, identity)
    for kind, target in (("analysis", identity), ("experiment", snapshot.snapshot_id)):
        preview = deletion(value).preview(owner, cast(DeletionKind, kind), target)
        assert preview.blockers[0].code == "active_analyses"
        with pytest.raises(Conflict, match="blocked"):
            deletion(value).apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert database.get_snapshot(owner, snapshot.snapshot_id) == snapshot


def test_changed_membership_invalidates_review_without_deleting_anything(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    identity = submit(value, snapshot)
    database.cancel_operation(owner, identity)
    with pytest.raises(Conflict, match="changed"):
        deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert database.get_snapshot(owner, snapshot.snapshot_id) == snapshot
    assert database.get_analysis_summary(owner, identity).operation.state == "cancelled"


def test_catalog_binding_and_shared_objects_are_retained(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    value = service(database, tmp_path)
    snapshot = value.create_snapshot(principal(), export())
    with database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_catalog_bindings "
            "(snapshot_id,source_namespace,group_namespace,group_id,document) "
            "VALUES (%s,'fixture','fixture','fixture',%s)",
            (snapshot.snapshot_id, Jsonb({})),
        )
    preview = deletion(value).preview(principal(), "experiment", snapshot.snapshot_id)
    assert preview.blockers[0].code == "catalog_reference"
    with pytest.raises(Conflict, match="blocked"):
        deletion(value).apply(principal(), preview.plan_id, expected_sha256=preview.sha256)
    with database.connection() as connection:
        connection.execute(
            "DELETE FROM regimex_catalog_bindings WHERE snapshot_id=%s", (snapshot.snapshot_id,)
        )
    shared = database.add_snapshot(
        snapshot.model_copy(
            update={"snapshot_id": uuid4(), "source_snapshot_id": "another-identity"}
        )
    )
    preview = deletion(value).preview(principal(), "experiment", snapshot.snapshot_id)
    assert preview.blockers[0].code == "shared_objects"
    with pytest.raises(Conflict, match="blocked"):
        deletion(value).apply(principal(), preview.plan_id, expected_sha256=preview.sha256)
    assert database.get_snapshot(principal(), shared.snapshot_id) == shared


def test_pending_page_batches_verified_evidence_without_crossing_owners(
    database: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    deleter = deletion(value)

    def offline(info: ObjectInfo) -> None:
        raise OSError("Storage offline")

    monkeypatch.setattr(value.store, "delete_version", offline)
    receipts: list[DeletionReceipt] = []
    for seed in range(7):
        creator = principal("other") if seed == 3 else owner
        snapshot = value.create_snapshot(creator, export(run=f"deletion-{seed}"))
        preview = deleter.preview(creator, "experiment", snapshot.snapshot_id)
        receipt = deleter.apply(creator, preview.plan_id, expected_sha256=preview.sha256)
        if creator == owner:
            receipts.insert(0, receipt)
    assert len(receipts) == 6 and all(item.state == "pending" for item in receipts)
    with database.read_connection() as connection:
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        with patch.object(connection, "execute", wraps=connection.execute) as execute:
            page = deleter.repository.pending_page(connection, owner, limit=4, offset=1)
        assert page == tuple(receipts[1:5])
        assert execute.call_count <= 5
    with patch("regimex.infrastructure.deletion_repository.MAX_DELETION_ITEMS", 2):
        assert deleter.list_pending(owner, limit=5) == tuple(receipts[:5])
        workspace = value.workspace(owner, WorkspaceLimits(deletions=5))
        assert workspace.deletions == tuple(receipts[:5])
    with database.connection() as connection:
        connection.execute(
            "UPDATE regimex_deletion_objects SET document='{}' WHERE deletion_id=%s",
            (receipts[3].deletion_id,),
        )
    assert deleter.list_pending(owner, limit=3) == tuple(receipts[:3])
    with pytest.raises(Conflict, match="object schema"):
        deleter.list_pending(owner, limit=4)
    with pytest.raises(Conflict, match="object schema"):
        value.workspace(owner, WorkspaceLimits(deletions=4))


def test_failed_physical_removal_is_discoverable_charged_and_retryable(
    database: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    remove = value.store.delete_version

    def fail(info: ObjectInfo) -> None:
        raise OSError("private provider diagnostic")

    monkeypatch.setattr(value.store, "delete_version", fail)
    receipt = deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert receipt.state == "pending"
    assert receipt.pending_bytes == snapshot.object.size_bytes
    assert "private provider" not in receipt.model_dump_json()
    assert value.storage_usage(owner).reserved_bytes == snapshot.object.size_bytes
    assert deleter.list_pending(owner) == (receipt,)
    with pytest.raises(NotFound):
        deleter.receipt(principal("another"), preview.plan_id)
    with database.connection() as connection:
        assert (
            release_absent_reservations(
                connection, frozenset(), created_before=datetime.now(UTC) + timedelta(days=1)
            )
            == 0
        )
    monkeypatch.setattr(value.store, "delete_version", remove)
    from test_retention import stopped

    from regimex.application.retention import RetentionService
    from regimex.infrastructure.retention_repository import RetentionRepository

    orphan_path = tmp_path / "orphan"
    orphan_path.write_bytes(b"old unregistered content")
    orphan = value.store.put(
        "orphan/object",
        orphan_path,
        expected_sha256=hashlib.sha256(orphan_path.read_bytes()).hexdigest(),
    )
    collector = RetentionService(
        RetentionRepository(database),
        value.store,
        clock=lambda: datetime.now(UTC) + timedelta(days=2),
    )
    operator = principal("operator", admin=True)
    cleanup = collector.plan(operator, attestation=stopped())
    assert [item.object for item in cleanup.objects] == [orphan]
    assert collector.apply(
        operator, cleanup.plan_id, expected_sha256=cleanup.sha256, attestation=stopped()
    ).complete
    assert value.store.stat(snapshot.object.key) == snapshot.object
    restored_controller = deletion(value)
    completed = restored_controller.apply(
        owner, receipt.deletion_id, expected_sha256=receipt.sha256
    )
    assert completed.state == "completed"
    assert completed.reclaimed_bytes == snapshot.object.size_bytes
    assert not restored_controller.list_pending(owner)
    assert value.storage_usage(owner).reserved_bytes == 0


def test_retry_after_crash_between_unlink_and_quota_commit(
    database: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = service(database, tmp_path)
    snapshot = value.create_snapshot(principal(), export())
    deleter = deletion(value)
    preview = deleter.preview(principal(), "experiment", snapshot.snapshot_id)
    original = deleter.repository.record_object

    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated process interruption")

    monkeypatch.setattr(deleter.repository, "record_object", crash)
    with pytest.raises(RuntimeError, match="interruption"):
        deleter.apply(principal(), preview.plan_id, expected_sha256=preview.sha256)
    assert value.storage_usage(principal()).reserved_bytes == snapshot.object.size_bytes
    with pytest.raises(FileNotFoundError):
        value.store.stat(snapshot.object.key)
    monkeypatch.setattr(deleter.repository, "record_object", original)
    assert (
        deleter.apply(principal(), preview.plan_id, expected_sha256=preview.sha256).state
        == "completed"
    )


def test_missing_local_storage_does_not_confirm_a_reviewed_deletion(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    root = tmp_path / "objects"
    moved = root.rename(tmp_path / "offline-volume")
    try:
        with pytest.raises(Conflict, match="storage volume"):
            deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
        assert database.get_snapshot(owner, snapshot.snapshot_id) == snapshot
        assert not deleter.list_pending(owner)
    finally:
        moved.rename(root)
    assert value.store.stat(snapshot.object.key) == snapshot.object
    assert (
        deleter.apply(owner, preview.plan_id, expected_sha256=preview.sha256).state == "completed"
    )


@pytest.mark.parametrize("when", ["before_preview", "after_preview", "pending"])
def test_recreated_volume_with_a_sibling_cannot_release_offline_payloads(
    database: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    original = service(database, tmp_path)
    owner = principal()
    snapshot = original.create_snapshot(owner, export())
    controller = deletion(original)
    if when != "before_preview":
        preview = controller.preview(owner, "experiment", snapshot.snapshot_id)

    def fail(info: ObjectInfo) -> None:
        raise OSError("storage temporarily unavailable")

    if when == "pending":
        with monkeypatch.context() as patch:
            patch.setattr(original.store, "delete_version", fail)
            pending = controller.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
            assert pending.state == "pending"

    root = tmp_path / "objects"
    offline = root.rename(tmp_path / "offline")
    replacement = service(database, tmp_path)
    sibling = tmp_path / "sibling"
    sibling.write_bytes(b"other")
    replacement.store.put(
        str(Path(snapshot.object.key).with_name("sibling")),
        sibling,
        expected_sha256=hashlib.sha256(b"other").hexdigest(),
    )
    wrong = deletion(replacement)
    if when == "before_preview":
        preview = wrong.preview(owner, "experiment", snapshot.snapshot_id)
    usage = original.storage_usage(owner)
    with pytest.raises(Conflict, match=r"[Ss]torage"):
        wrong.apply(owner, preview.plan_id, expected_sha256=preview.sha256)
    assert original.storage_usage(owner) == usage
    assert (offline / snapshot.object.key).exists()
    root.rename(tmp_path / "replacement")
    offline.rename(root)
    if when == "before_preview":
        preview = controller.preview(owner, "experiment", snapshot.snapshot_id)
    assert (
        controller.apply(owner, preview.plan_id, expected_sha256=preview.sha256).state
        == "completed"
    )
    assert original.storage_usage(owner).reserved_bytes == 0


def test_snapshot_replay_is_serialized_with_confirmed_deletion(
    database: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    deleter = deletion(value)
    preview = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    started, release = Event(), Event()
    stat = value.store.stat

    def paused_stat(key: str, *, checkpoint: Callable[[], None] | None = None) -> ObjectInfo:
        started.set()
        assert release.wait(5)
        return stat(key, checkpoint=checkpoint)

    monkeypatch.setattr(value.store, "stat", paused_stat)
    with ThreadPoolExecutor(max_workers=2) as executor:
        upload = executor.submit(value.create_snapshot, owner, export())
        assert started.wait(5)
        removal = executor.submit(
            deleter.apply, owner, preview.plan_id, expected_sha256=preview.sha256
        )
        release.set()
        assert upload.result(timeout=10) == snapshot
        assert removal.result(timeout=10).state == "completed"
    with pytest.raises(FileNotFoundError):
        value.store.stat(snapshot.object.key)
    assert value.storage_usage(owner).reserved_bytes == 0


def test_deletion_review_uses_database_clock_on_different_hosts(
    database: DatabaseRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.infrastructure import deletion_repository

    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    deleter = deletion(value)

    class SlowClock:
        @staticmethod
        def now(tz: tzinfo | None = None) -> datetime:
            return datetime.now(tz) - timedelta(hours=1)

    with monkeypatch.context() as skewed:
        skewed.setattr(deletion_repository, "datetime", SlowClock, raising=False)
        first = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    second = deleter.preview(owner, "experiment", snapshot.snapshot_id)
    assert first.created_at <= second.created_at < first.expires_at
    assert deleter.apply(owner, first.plan_id, expected_sha256=first.sha256).state == "completed"


@pytest.mark.parametrize(
    "disagreement",
    [
        "snapshot",
        "operation",
        "report",
        "object",
        "malformed_operation",
        "malformed_report",
        "job_digest",
        "report_index",
        "missing_result",
    ],
)
def test_deletion_review_checks_the_registered_generations_before_tombstoning(
    database: DatabaseRepository, tmp_path: Path, disagreement: str
) -> None:
    value = service(database, tmp_path)
    owner = principal()
    snapshot = value.create_snapshot(owner, export())
    analysis = submit(value, snapshot)
    report_object = complete(value, analysis, tmp_path / "report")
    with database.connection() as connection:
        if disagreement == "snapshot":
            connection.execute(
                "UPDATE regimex_snapshots SET "
                "document=jsonb_set(document,'{object,version_id}',%s) "
                "WHERE snapshot_id=%s",
                (Jsonb("another-generation"), snapshot.snapshot_id),
            )
        elif disagreement == "operation":
            connection.execute(
                "UPDATE regimex_operations SET document=jsonb_set(document,'{resource_id}',%s) "
                "WHERE operation_id=%s",
                (Jsonb(str(uuid4())), analysis),
            )
        elif disagreement == "job_digest":
            connection.execute(
                """
                UPDATE regimex_operations
                SET document=jsonb_set(document,'{result_sha256}',to_jsonb(repeat('0',64)))
                WHERE operation_id=%s
                """,
                (analysis,),
            )
        elif disagreement == "report_index":
            connection.execute("ALTER TABLE regimex_analysis_reports DISABLE TRIGGER USER")
            connection.execute(
                "UPDATE regimex_analysis_reports SET result_sha256=repeat('0',64) "
                "WHERE analysis_id=%s",
                (analysis,),
            )
        elif disagreement == "missing_result":
            connection.execute(
                "UPDATE regimex_analyses SET result=NULL WHERE analysis_id=%s", (analysis,)
            )
        elif disagreement == "malformed_operation":
            connection.execute(
                "UPDATE regimex_operations SET document=document - 'created_at' "
                "WHERE operation_id=%s",
                (analysis,),
            )
        elif disagreement == "malformed_report":
            connection.execute(
                "UPDATE regimex_analysis_reports SET document=document #- '{object,version_id}' "
                "WHERE analysis_id=%s",
                (analysis,),
            )
        elif disagreement == "report":
            connection.execute("ALTER TABLE regimex_analysis_reports DISABLE TRIGGER USER")
            connection.execute(
                "UPDATE regimex_analysis_reports SET "
                "document=jsonb_set(document,'{object,version_id}',%s) "
                "WHERE analysis_id=%s",
                (Jsonb("another-generation"), analysis),
            )
        else:
            connection.execute(
                "UPDATE regimex_objects SET size_bytes=size_bytes+1 WHERE object_key=%s",
                (report_object.key,),
            )
    error = ObjectIntegrityError if disagreement == "malformed_report" else Conflict
    with pytest.raises(error):
        deletion(value).preview(owner, "experiment", snapshot.snapshot_id)
    assert value.store.stat(report_object.key) == report_object
