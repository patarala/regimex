"""Two nodes with independent staging directories, one PostgreSQL schema and a real S3 prefix."""

import io
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Event, Thread
from typing import TYPE_CHECKING, BinaryIO
from uuid import uuid4

import pytest
from support.postgres import Postgres
from test_object_store_contract import cleanup_owned_test_prefix, digest, s3_configuration, source

from regimex.infrastructure.object_store import ObjectCapacityError, ObjectConflictError
from regimex.infrastructure.s3_object_store import S3ObjectStore, WriteReconciliation
from regimex.infrastructure.s3_transfer import _Client

if TYPE_CHECKING:
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.infrastructure.maintenance import Connection
    from regimex.infrastructure.object_inventory import StoredVersion


@dataclass
class Nodes:
    first: S3ObjectStore
    second: S3ObjectStore
    database: DatabaseRepository


@pytest.fixture
def nodes(tmp_path: Path, postgres: Postgres) -> Iterator[Nodes]:
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.infrastructure.s3_coordination import S3Coordinator

    config = s3_configuration(tmp_path / "host-a")
    with postgres.database("s3_cluster_") as database:
        first, second = (
            S3ObjectStore(
                config.model_copy(update={"lock_root": tmp_path / host}),
                coordinator=S3Coordinator(
                    DatabaseRepository(database._dsn, schema=database.schema)
                ),
                max_object_bytes=4,
                max_total_bytes=4,
            )
            for host in ("host-a", "host-b")
        )
        try:
            assert first.root != second.root and first.scope_id == second.scope_id
            yield Nodes(first, second, database)
        finally:
            cleanup_owned_test_prefix(first)


def test_two_uploads_compete_for_the_last_bytes(nodes: Nodes, tmp_path: Path) -> None:
    file = source(tmp_path, b"abcd")
    start = Barrier(2)

    def put(store: S3ObjectStore, key: str) -> str:
        start.wait(10)
        try:
            return store.put(key, file, expected_sha256=digest(b"abcd")).key
        except ObjectCapacityError:
            return "full"

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(put, store, key)
            for store, key in [(nodes.first, "left"), (nodes.second, "right")]
        ]
        results = [f.result(20) for f in futures]
    assert results.count("full") == 1
    versions = nodes.first.inventory()
    assert len(versions) == 1 and versions[0].size_bytes == 4
    known = nodes.second.stat(versions[0].key)
    assert nodes.first.put(known.key, file, expected_sha256=known.sha256) == known


def test_unfinished_deletion_blocks_switching_s3_scope(nodes: Nodes, tmp_path: Path) -> None:
    from regimex.infrastructure.object_store import ObjectIntegrityError

    plan = uuid4()
    with nodes.database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_deletion_plans "
            "(plan_id,owner_id,source_id,run_id,target_kind,target_id,sha256,document,"
            "created_at,expires_at,applied_at) VALUES "
            "(%s,'owner','source','run','analysis',%s,%s,"
            "jsonb_build_object('store_scope_id','old-scope'),now(),now(),now())",
            (plan, uuid4(), "a" * 64),
        )
    file = source(tmp_path, b"abcd")
    with pytest.raises(ObjectIntegrityError, match="pending deletions"):
        nodes.first.check()
    with pytest.raises(ObjectIntegrityError, match="pending deletions"):
        nodes.second.put("blocked", file, expected_sha256=digest(b"abcd"))
    with nodes.database.connection() as connection:
        assert not connection.execute("SELECT 1 FROM regimex_s3_namespaces").fetchone()
        connection.execute(
            "UPDATE regimex_deletion_plans SET completed_at=now() WHERE plan_id=%s", (plan,)
        )
    assert nodes.first.inventory() == ()
    delivered = nodes.first.put("ready", file, expected_sha256=digest(b"abcd"))
    assert nodes.second.stat("ready") == delivered


def test_unfinished_orphan_cleanup_blocks_only_retained_fenced_versions(
    nodes: Nodes, tmp_path: Path
) -> None:
    from regimex.infrastructure.object_store import ObjectIntegrityError

    store = nodes.first
    client = store._sdk().client
    location = {"Bucket": store.config.bucket, "Key": store.config.prefix + "/orphan"}
    version = client.put_object(**location, Body=b"old")["VersionId"]
    plan = uuid4()
    with nodes.database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_orphan_plans "
            "(plan_id,installation_id,owner_id,store_scope_id,sha256,document) "
            "SELECT %s,installation_id,'owner','old-scope',%s,'{}'::jsonb "
            "FROM regimex_maintenance_identity WHERE singleton",
            (plan, "a" * 64),
        )
        connection.execute(
            "INSERT INTO regimex_object_delete_fences "
            "(object_key,version_id,sha256,size_bytes,plan_id,store_scope_id) "
            "VALUES ('orphan',%s,%s,3,%s,'old-scope')",
            (version, digest(b"old"), plan),
        )
    with pytest.raises(ObjectIntegrityError, match="orphan cleanup"):
        store.capacity_report()
    path = source(tmp_path, b"abcd")
    with pytest.raises(ObjectIntegrityError, match="orphan cleanup"):
        store.put("ready", path, expected_sha256=digest(b"abcd"))
    assert len(store.inventory()) == 1
    client.delete_object(**location, VersionId=version)
    assert store.capacity_report()["retained_versions"] == 0
    delivered = nodes.second.put("ready", path, expected_sha256=digest(b"abcd"))
    assert store.stat("ready") == delivered


def test_first_s3_write_must_find_existing_registrations_in_the_prefix(
    nodes: Nodes, tmp_path: Path
) -> None:
    from regimex.infrastructure.object_store import ObjectIntegrityError

    with nodes.database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_objects (object_key,version_id,sha256,size_bytes,document) "
            "VALUES ('retained','previous-version',%s,3,'{}'::jsonb)",
            (digest(b"old"),),
        )
    with pytest.raises(ObjectIntegrityError, match="registered object generation"):
        nodes.first.capacity_report()
    with pytest.raises(ObjectIntegrityError, match="registered object generation"):
        nodes.second.put("new", source(tmp_path, b"abcd"), expected_sha256=digest(b"abcd"))
    assert nodes.first.inventory() == ()


def test_concurrent_first_writer_can_register_after_another_nodes_inventory(
    nodes: Nodes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = source(tmp_path, b"ab")
    inventory = nodes.first._inventory
    calls = 0

    def interleaved(
        client: _Client, *, checkpoint: Callable[[], None] | None = None
    ) -> tuple[StoredVersion, ...]:
        nonlocal calls
        versions = inventory(client, checkpoint=checkpoint)
        calls += 1
        if calls == 1:
            written = nodes.second.put("other", file, expected_sha256=digest(b"ab"))
            with nodes.database.connection() as connection:
                connection.execute(
                    "INSERT INTO regimex_objects "
                    "(object_key,version_id,sha256,size_bytes,document) "
                    "VALUES ('other',%s,%s,2,'{}'::jsonb)",
                    (written.version_id, written.sha256),
                )
        return versions

    monkeypatch.setattr(nodes.first, "_inventory", interleaved)
    assert nodes.first.put("first", file, expected_sha256=digest(b"ab")).size_bytes == 2
    assert nodes.second.capacity_report()["retained_payload_bytes"] == 4


def test_independent_uploads_can_fill_reserved_capacity_concurrently(
    nodes: Nodes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checksum = digest(b"ab")
    file = source(tmp_path, b"ab")
    inside, release = Event(), Event()
    send = nodes.first._send_put

    def delayed(
        client: _Client,
        key: str,
        upload: BinaryIO,
        size: int,
        checksum: str,
        *,
        metadata: dict[str, str] | None = None,
    ) -> dict[str, object]:
        inside.set()
        assert release.wait(20)
        return send(client, key, upload, size, checksum, metadata=metadata)

    monkeypatch.setattr(nodes.first, "_send_put", delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(nodes.first.put, "first", file, expected_sha256=checksum)
        try:
            assert inside.wait(15)
            assert nodes.second.put("second", file, expected_sha256=checksum).size_bytes == 2
            with pytest.raises(ObjectCapacityError):
                nodes.second.put("third", file, expected_sha256=checksum)
        finally:
            release.set()
        assert first.result(10).size_bytes == 2
    assert nodes.second.capacity_report() == {
        "retained_versions": 2,
        "retained_payload_bytes": 4,
        "pending_writes": 0,
        "reserved_payload_bytes": 0,
    }


def test_lost_database_lock_cannot_overbook_an_inflight_upload(
    nodes: Nodes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove the writer's database session while its provider request is outstanding."""
    pytest.importorskip("psycopg")
    from regimex.infrastructure.object_store import ObjectInfo

    first, second = nodes.first, nodes.second
    file = source(tmp_path, b"abcd")
    checksum = digest(b"abcd")
    starting, resume = Event(), Event()
    backend_pid = []
    original_put, original_send = first._put_reserved, first._send_put

    def remember(
        db: Connection,
        client: _Client,
        key: str,
        temporary: int,
        size: int,
        checksum: str,
        checkpoint: Callable[[], None] | None,
    ) -> ObjectInfo:
        backend_pid.append(db.info.backend_pid)
        return original_put(db, client, key, temporary, size, checksum, checkpoint)

    def paused(
        client: _Client,
        key: str,
        upload: BinaryIO,
        size: int,
        checksum: str,
        *,
        metadata: dict[str, str] | None = None,
    ) -> dict[str, object]:
        starting.set()
        assert resume.wait(20)
        return original_send(client, key, upload, size, checksum, metadata=metadata)

    monkeypatch.setattr(first, "_put_reserved", remember)
    monkeypatch.setattr(first, "_send_put", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(first.put, "first", file, expected_sha256=checksum)
        try:
            assert starting.wait(15)
            with nodes.database.connection() as db:
                assert db.execute(
                    "SELECT pg_terminate_backend(%s, 5000)", (backend_pid[0],)
                ).fetchone() == (True,)
            with pytest.raises(ObjectCapacityError):
                second.put("competes", file, expected_sha256=checksum)
            with pytest.raises(ObjectConflictError, match="unconfirmed"):
                second.put("first", file, expected_sha256=checksum)
        finally:
            resume.set()
        with pytest.raises(OSError, match="coordination database"):
            pending.result(10)

    # The late request committed to S3. Its original owner cannot publish it.
    observed = second.stat("first")
    with pytest.raises(ObjectConflictError, match="Reconcile"):
        second.delete(observed)
    assert second.put("first", file, expected_sha256=checksum) == observed
    assert len(second.inventory()) == 1
    first.delete(observed)
    assert second.put("competes", file, expected_sha256=checksum).key == "competes"


def test_missing_uncertain_write_requires_provider_drain_to_release(
    nodes: Nodes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from regimex.application.retention import RetentionService
    from regimex.infrastructure.maintenance import ServicesStoppedAttestation
    from regimex.infrastructure.object_store import ObjectInfo
    from regimex.infrastructure.retention_repository import RetentionRepository
    from regimex.infrastructure.storage_quotas import StorageQuotaRepository
    from regimex.service_contracts import Principal

    file = source(tmp_path, b"abcd")
    checksum = digest(b"abcd")
    owner = Principal(owner_id="alice", role="admin", token_id=uuid4())
    quotas = StorageQuotaRepository(nodes.database)
    quotas.reserve(
        owner.owner_id,
        "simulator",
        ObjectInfo(key="first", sha256=checksum, size_bytes=4, version_id="reservation"),
    )

    def disconnected(*args: object, **kwargs: object) -> dict[str, object]:
        raise OSError("connection lost before any response")

    monkeypatch.setattr(nodes.first, "_send_put", disconnected)
    with pytest.raises(OSError, match="connection lost"):
        nodes.first.put("first", file, expected_sha256=checksum)
    assert nodes.second.capacity_report() == {
        "retained_versions": 0,
        "retained_payload_bytes": 0,
        "pending_writes": 1,
        "reserved_payload_bytes": 4,
    }
    with pytest.raises(OSError, match="connection lost"):
        nodes.first.put("zero", source(tmp_path, b"", name="empty"), expected_sha256=digest(b""))
    monkeypatch.setattr("regimex.infrastructure.s3_object_store._RECONCILE_BATCH_SIZE", 1)
    attestation = ServicesStoppedAttestation(
        stopped_at=datetime.now(UTC),
        statement="Dedicated test",
        api_stopped=True,
        analysis_workers_stopped=True,
        administrative_workers_stopped=True,
        maintenance_stopped=True,
        garbage_collection_stopped=True,
        exclusive_object_access=True,
    )
    retention = RetentionService(
        RetentionRepository(nodes.database),
        nodes.second,
        clock=lambda: datetime.now(UTC) + timedelta(days=2),
    )
    plan = retention.plan(owner, attestation=attestation)
    retention.apply(owner, plan.plan_id, expected_sha256=plan.sha256, attestation=attestation)
    assert quotas.owner_usage(owner).reserved_bytes == 4
    assert nodes.second.reconcile_pending_writes(
        attestation, provider_drained=False
    ) == WriteReconciliation(0, 0, 2, "first")
    with pytest.raises(ObjectCapacityError):
        nodes.second.put("second", file, expected_sha256=checksum)
    assert nodes.second.reconcile_pending_writes(
        attestation, provider_drained=True, after_key="first"
    ) == WriteReconciliation(0, 1, 1, None)
    # HEAD cannot establish absence when an out-of-band marker hides a retained version.
    client = nodes.second._sdk().client
    address = {"Bucket": nodes.second.config.bucket, "Key": nodes.second._full_key("first")}
    hidden = client.put_object(**address, Body=b"abcd")
    marker = client.delete_object(**address)
    with pytest.raises(ObjectConflictError, match="generation"):
        nodes.second.reconcile_pending_writes(attestation, provider_drained=True)
    assert nodes.second.capacity_report()["pending_writes"] == 1
    client.delete_object(**address, VersionId=hidden["VersionId"])
    client.delete_object(**address, VersionId=marker["VersionId"])
    assert nodes.second.reconcile_pending_writes(
        attestation, provider_drained=True
    ) == WriteReconciliation(0, 1, 0, None)
    retention.apply(owner, plan.plan_id, expected_sha256=plan.sha256, attestation=attestation)
    assert quotas.owner_usage(owner).reserved_bytes == 0
    assert nodes.second.put("second", file, expected_sha256=checksum).size_bytes == 4


def test_retryable_provider_response_does_not_transmit_a_write_token_twice(
    nodes: Nodes, tmp_path: Path
) -> None:
    tokens: list[str] = []

    class BusyProvider(BaseHTTPRequestHandler):
        def do_PUT(self) -> None:
            tokens.append(self.headers["x-amz-meta-regimex-write-id"])
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), BusyProvider) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            config = nodes.first.config.model_copy(
                update={
                    "endpoint_url": f"http://127.0.0.1:{server.server_port}",
                    "ca_bundle": None,
                    "allow_loopback_http": True,
                    "max_attempts": 3,
                    "lock_root": tmp_path / "retry-client",
                }
            )
            store = S3ObjectStore(
                config, max_object_bytes=4, max_total_bytes=4, coordinator=nodes.first.coordinator
            )
            token = str(uuid4())
            with pytest.raises(OSError, match="transmitted twice"):
                store._send_put(
                    store._sdk().client,
                    "payload",
                    io.BytesIO(b"ab"),
                    2,
                    digest(b"ab"),
                    metadata={"regimex-write-id": token},
                )
            assert tokens == [token]
        finally:
            server.shutdown()
            thread.join()


def test_namespace_and_limit_mismatch_fail_before_provider_access(
    nodes: Nodes, tmp_path: Path
) -> None:
    from regimex.infrastructure.object_store import ObjectIntegrityError

    file = source(tmp_path, b"abcd")
    nodes.first.put("bound", file, expected_sha256=digest(b"abcd"))
    first = nodes.first
    for path, prefix, limit in (
        ("different-limit", first.config.prefix, 8),
        ("different-prefix", first.config.prefix + "-other", 4),
    ):
        other = S3ObjectStore(
            first.config.model_copy(update={"prefix": prefix, "lock_root": tmp_path / path}),
            max_object_bytes=4,
            max_total_bytes=limit,
            coordinator=first.coordinator,
        )
        with pytest.raises(ObjectIntegrityError, match="namespaces or capacity"):
            other.check()


@pytest.mark.parametrize("operation", ("materialize", "read_bytes"))
def test_checked_read_and_exact_deletion_on_different_nodes(
    operation: str,
    nodes: Nodes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = nodes.first, nodes.second
    file = source(tmp_path, b"abcd")
    known = first.put("read-me", file, expected_sha256=digest(b"abcd"))
    inside, deleting, release = Event(), Event(), Event()
    client = first._sdk().client
    get_object = client.get_object

    def slow_get(**kwargs: object) -> dict[str, object]:
        inside.set()
        assert release.wait(10)
        return get_object(**kwargs)

    monkeypatch.setattr(client, "get_object", slow_get)

    def download() -> bytes:
        if operation == "read_bytes":
            return first.read_bytes(known)
        saved = tmp_path / "download"
        assert (
            first.materialize(
                known.key, saved, expected_size_bytes=known.size_bytes, expected_sha256=known.sha256
            )
            == known
        )
        return saved.read_bytes()

    def remove() -> None:
        deleting.set()
        second.delete(known)

    with ThreadPoolExecutor(max_workers=2) as pool:
        reader = pool.submit(download)
        try:
            assert inside.wait(10)
            deletion = pool.submit(remove)
            assert deleting.wait(10)
            with pytest.raises(TimeoutError):
                deletion.result(0.15)
        finally:
            release.set()
        assert reader.result(10) == b"abcd"
        deletion.result(10)
    with pytest.raises(FileNotFoundError):
        second.stat(known.key)
