"""Exercise offline recovery against an S3 peer that stops replying mid-request."""

import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from urllib.parse import parse_qs, urlsplit

import pytest
from pydantic import SecretStr
from support.recovery_fixture import DatabaseFactory, RecoverySource, make_source, stopped
from support.recovery_fixture import databases as databases
from support.recovery_fixture import module_databases as module_databases
from support.recovery_fixture import tools as tools

from regimex.application import recovery
from regimex.application.recovery_objects import Transfer, transfer_objects
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.maintenance import maintenance_lock
from regimex.infrastructure.object_store import ObjectInfo, ObjectStore
from regimex.infrastructure.s3_config import S3Config
from regimex.infrastructure.s3_coordination import S3Coordinator
from regimex.infrastructure.s3_object_store import S3ObjectStore
from regimex.recovery_contracts import PostgresTools, RecoveryLimits

STAGES: dict[str, Transfer] = {
    "download": "backup",
    "inventory": "check_empty",
    "upload": "restore",
}


@dataclass
class StalledRequest:
    target: Transfer
    deadline: float | None = None
    entered_at: float | None = None
    disconnected_at: float | None = None
    entered: Event = field(default_factory=Event)
    disconnected: Event = field(default_factory=Event)


active_request = ContextVar[StalledRequest]("active_request")


def transfer(
    operation: Transfer,
    store: ObjectStore,
    objects: tuple[ObjectInfo, ...],
    archive: Path,
    *,
    deadline: float,
) -> dict[str, ObjectInfo]:
    request = active_request.get(None)
    if request is not None and operation == request.target:
        # Include cold Python and SDK startup. Keep the real deadline well below
        # either socket timeout, even when the three transfers run together.
        deadline = min(deadline, time.monotonic() + 15)
        request.deadline = deadline
    return transfer_objects(operation, store, objects, archive, deadline=deadline)


@contextmanager
def unresponsive_s3(stage: str, payload: bytes) -> Iterator[tuple[str, StalledRequest]]:
    request = StalledRequest(STAGES[stage])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def stall(self) -> None:
            request.entered_at = time.monotonic()
            request.entered.set()
            self.close_connection = True
            self.connection.settimeout(60)
            try:
                if self.connection.recv(1) != b"":
                    return
            except ConnectionResetError:
                pass
            except TimeoutError:
                return
            request.disconnected_at = time.monotonic()
            request.disconnected.set()

        def reply(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def object_headers(self) -> None:
            self.send_response(200)
            self.send_header("x-amz-version-id", "fixture-version")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_HEAD(self) -> None:
            if stage == "download":
                self.object_headers()
            else:
                self.send_error(404)

        def do_GET(self) -> None:
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            if "versioning" in query:
                self.reply(
                    b"<VersioningConfiguration><Status>Enabled</Status></VersioningConfiguration>"
                )
            elif "versions" in query and stage == "inventory":
                self.stall()
            elif "versions" in query:
                self.reply(
                    b"<ListVersionsResult><IsTruncated>false</IsTruncated></ListVersionsResult>"
                )
            elif "uploads" in query:
                self.reply(
                    b"<ListMultipartUploadsResult><IsTruncated>false</IsTruncated>"
                    b"</ListMultipartUploadsResult>"
                )
            elif stage == "download" and "versionId" in query:
                self.object_headers()
                self.wfile.write(payload[:1])
                self.stall()
            else:
                self.send_error(404)

        def do_PUT(self) -> None:
            # The server has accepted every byte. The client still has to wait for
            # the version ID before it can verify the object or publish the restore.
            if stage != "upload":
                self.send_error(405)
                return
            if self.rfile.read(int(self.headers["Content-Length"])) != payload:
                self.send_error(400)
                return
            self.stall()

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", request
        finally:
            server.shutdown()
            thread.join()


def check_stalled_request(
    stage: str,
    minimal: RecoverySource,
    database: DatabaseRepository,
    tools: PostgresTools,
    tmp_path: Path,
) -> None:
    import psycopg

    backup = minimal.archive(tmp_path / "source-backup", tools)
    (info,) = backup.result.manifest.objects
    payload = (backup.directory / "objects" / info.sha256).read_bytes()
    destination = tmp_path / "interrupted-backup"
    limits = RecoveryLimits(timeout_seconds=120)
    with unresponsive_s3(stage, payload) as (endpoint, request), active_request.set(request):
        config = S3Config(
            endpoint_url=endpoint,
            allow_loopback_http=True,
            region="us-east-1",
            bucket="test-bucket",
            prefix="data",
            lock_root=tmp_path / "coordination",
            read_timeout_seconds=60,
            max_attempts=1,
        )
        store = S3ObjectStore(
            config,
            coordinator=S3Coordinator(database),
            max_object_bytes=len(payload),
            max_total_bytes=len(payload),
        )
        try:
            if stage == "download":
                recovery.backup_service(
                    SecretStr(database._dsn),
                    database.schema,
                    store,
                    destination,
                    tools=tools,
                    attestation=stopped(),
                    limits=limits,
                )
            else:
                recovery.restore_service(
                    SecretStr(database._dsn),
                    store,
                    backup.directory,
                    expected_manifest_sha256=backup.result.manifest_sha256,
                    tools=tools,
                    attestation=stopped(),
                    limits=limits,
                )
        except TimeoutError as error:
            assert "wall-time" in str(error)
        else:
            raise AssertionError("Recovery completed despite a stalled S3 request.")
        assert request.deadline is not None
        assert request.deadline <= time.monotonic() < request.deadline + 5
        assert request.entered.is_set()
        assert request.disconnected.wait(5)
        assert request.entered_at is not None and request.entered_at < request.deadline
        assert request.disconnected_at is not None and request.disconnected_at >= request.deadline
        # A subsequent maintenance command must be able to acquire both locks.
        with psycopg.connect(database._dsn) as connection:
            maintenance_lock(connection, database.schema)
        S3ObjectStore(
            config,
            coordinator=S3Coordinator(database),
            max_object_bytes=len(payload),
            max_total_bytes=len(payload),
        )

    if stage == "download":
        assert database.readiness()
        assert not (destination / "manifest.json").exists()
        assert not (destination / "objects" / info.sha256).exists()
    else:
        if stage == "upload":
            database.migrate()
        assert not database.readiness()


def prepare_request(
    databases: DatabaseFactory, stage: str, root: Path
) -> tuple[RecoverySource, DatabaseRepository, Path]:
    source = make_source(databases, root)
    target = source.source if stage == "download" else databases(source.source.schema)
    return source, target, root


def selected_stages(request: pytest.FixtureRequest) -> Iterator[str]:
    worker = getattr(request.config, "workerinput", None)
    if worker is not None and not worker.get("regimex_whole_files"):
        return
    for item in request.session.items:
        if (
            item.parent is request.node
            and isinstance(item, pytest.Function)
            and item.obj is test_offline_deadline_closes_stalled_s3_request
        ):
            stage = item.callspec.params["stage"]
            assert isinstance(stage, str) and stage in STAGES
            yield stage


@pytest.fixture(scope="module")
def stalled_requests(
    request: pytest.FixtureRequest,
    module_databases: DatabaseFactory,
    tools: PostgresTools,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[str, Future[None]]]:
    pytest.importorskip("boto3")
    # Prepare each source serially. Only overlap the selected cases' independent
    # network waits, keeping their databases, server ports and files separate.
    cases = {
        stage: prepare_request(module_databases, stage, tmp_path_factory.mktemp(stage))
        for stage in selected_stages(request)
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AWS_ACCESS_KEY_ID", "deadline-test")
        patch.setenv("AWS_SECRET_ACCESS_KEY", "deadline-test")
        patch.setenv("NO_PROXY", "127.0.0.1")
        patch.setattr(recovery, "transfer_objects", transfer)
        with ThreadPoolExecutor(max_workers=len(STAGES)) as workers:
            yield {
                stage: workers.submit(check_stalled_request, stage, source, target, tools, root)
                for stage, (source, target, root) in cases.items()
            }


@pytest.mark.parametrize("stage", list(STAGES))
def test_offline_deadline_closes_stalled_s3_request(
    stage: str,
    stalled_requests: dict[str, Future[None]],
    databases: DatabaseFactory,
    tools: PostgresTools,
    tmp_path: Path,
) -> None:
    if stalled_requests:
        stalled_requests[stage].result()
    else:
        # A scheduler that splits files already parallelizes the stages for us.
        source, target, root = prepare_request(databases, stage, tmp_path)
        check_stalled_request(stage, source, target, tools, root)
