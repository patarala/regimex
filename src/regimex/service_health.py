"""Bounded operational probes, distinct from scientific worker capability."""

import fcntl
import ipaddress
import os
import socket
import ssl
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from http.client import HTTPException, HTTPResponse
from pathlib import Path
from typing import Annotated, Literal, cast
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
from procrastinate.connector import BaseConnector
from procrastinate.manager import JobManager
from pydantic import AwareDatetime, Field

from regimex.contracts import StrictModel
from regimex.diagnostic_contracts import QueueName, QueueStatus
from regimex.infrastructure.database import DatabaseRepository
from regimex.json_input import decode_json, parse_record
from regimex.service_bootstrap import create_database
from regimex.service_settings import ServiceSettings
from regimex.storage import json_bytes, open_binary_input

PROBE_TIMEOUT_SECONDS = 5


class WorkerIdentity(StrictModel):
    worker_id: Annotated[int, Field(ge=1)]
    queue: QueueName
    pid: Annotated[int, Field(ge=1)]
    boot_id: Annotated[str, Field(min_length=1, max_length=128)]
    start_ticks: Annotated[str, Field(pattern=r"^[0-9]{1,32}$")]
    created_at: AwareDatetime


def _process_identity(pid: int) -> tuple[str, str]:
    # Linux procfs start ticks plus the boot identity protect against PID reuse.
    # A PID alone cannot identify the worker that registered a database heartbeat.
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    # The Linux task name is an arbitrary byte string. Only the numeric fields
    # after its closing parenthesis belong to the health identity.
    process = Path(f"/proc/{pid}/stat").read_bytes()
    _, delimiter, values = process.rpartition(b") ")
    fields = values.split()
    if not delimiter or len(fields) < 20 or not fields[19].isdigit():
        raise ValueError("worker process stat has no start time")
    if fields[0] == b"Z":
        raise ValueError("worker process is a zombie")
    if fields[0] in {b"T", b"t", b"X", b"x"}:
        raise ValueError("worker process is stopped or dead")
    return boot, fields[19].decode("ascii")


def worker_identity_path(settings: ServiceSettings, queue: QueueName) -> Path:
    return settings.work_root / f"worker-{queue}.json"


def write_worker_identity(settings: ServiceSettings, queue: QueueName, worker_id: int) -> None:
    boot, ticks = _process_identity(os.getpid())
    identity = WorkerIdentity(
        worker_id=worker_id,
        queue=queue,
        pid=os.getpid(),
        boot_id=boot,
        start_ticks=ticks,
        created_at=datetime.now(UTC),
    )
    target = worker_identity_path(settings, queue)
    temporary = target.with_name(target.name + ".incoming-" + uuid4().hex)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(json_bytes(identity.model_dump(mode="json")))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def read_worker_identity(settings: ServiceSettings, queue: QueueName) -> WorkerIdentity:
    with open_binary_input(worker_identity_path(settings, queue)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("worker identity must be a private regular file")
        payload = stream.read(4097)
    if len(payload) > 4096:
        raise ValueError("worker identity exceeds its byte limit")
    identity = parse_record(payload, WorkerIdentity)
    if identity.queue != queue or _process_identity(identity.pid) != (
        identity.boot_id,
        identity.start_ticks,
    ):
        raise ValueError("worker identity does not describe the current process")
    return identity


def worker_healthy(settings: ServiceSettings, queue: QueueName) -> bool:
    """Verify this container's exact live process and queue-library heartbeat row.

    This deliberately does not claim installed models can execute. Model metadata
    readiness and actual saved-model analysis remain separate checks.
    """
    try:
        identity = read_worker_identity(settings, queue)
        repository = create_database(settings)
        if not repository.readiness():
            return False
        with repository.connection() as connection:
            row = connection.execute(
                "SELECT w.last_heartbeat BETWEEN now() - %s * interval '1 second' AND now() "
                "FROM procrastinate_workers w JOIN regimex_worker_queues q ON q.worker_id=w.id "
                "WHERE w.id=%s AND q.queue_name=%s",
                (settings.stale_seconds, identity.worker_id, queue),
            ).fetchone()
        return row is not None and row[0] is True
    except OSError, ValueError, psycopg.Error:
        return False


@contextmanager
def worker_health_lease(settings: ServiceSettings, queue: QueueName) -> Iterator[None]:
    """A work directory identifies one live instance of each worker queue."""
    settings.work_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(
        settings.work_root / f"worker-{queue}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
    )
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("worker health lock must be a private regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                "this queue already has a worker using the configured work directory"
            ) from None
        path = worker_identity_path(settings, queue)
        path.unlink(missing_ok=True)
        try:
            yield
        finally:
            path.unlink(missing_ok=True)
    finally:
        os.close(descriptor)


class TrackedJobManager(JobManager):
    """Bind the documented queue manager registration to our local health identity."""

    def __init__(
        self,
        *,
        connector: BaseConnector,
        settings: ServiceSettings,
        queue: QueueName,
        slots: int = 1,
    ) -> None:
        super().__init__(connector=connector)
        self.settings = settings
        self.queue = queue
        if type(slots) is not int or slots < 1:
            raise ValueError("worker slots must be a positive integer")
        self.slots = slots

    async def register_worker(self) -> int:
        worker_id = await super().register_worker()
        try:
            await self.connector.execute_query_async(
                "INSERT INTO regimex_worker_queues (worker_id,queue_name,slots) "
                "VALUES (%(worker_id)s,%(queue)s,%(slots)s)",
                worker_id=worker_id,
                queue=self.queue,
                slots=self.slots,
            )
            write_worker_identity(self.settings, self.queue, worker_id)
        except BaseException as error:
            try:
                await super().unregister_worker(worker_id)
            except Exception as cleanup:
                error.add_note(f"Worker registration cleanup failed ({type(cleanup).__name__}).")
            raise
        return worker_id

    async def unregister_worker(self, worker_id: int) -> None:
        await super().unregister_worker(worker_id)
        target = worker_identity_path(self.settings, self.queue)
        try:
            identity = read_worker_identity(self.settings, self.queue)
        except OSError, ValueError:
            return
        if identity.worker_id == worker_id:
            target.unlink(missing_ok=True)


def queue_status(
    repository: DatabaseRepository, queue: QueueName, *, stale_seconds: int
) -> QueueStatus:
    """Use queue-specific heartbeats and delivery occupancy, without exposing other owners."""
    if type(stale_seconds) is not int or stale_seconds < 1:
        raise ValueError("heartbeat freshness must be a positive number of seconds")
    checked_at = datetime.now(UTC)
    try:
        with repository.read_connection() as connection:
            row = connection.execute(
                "SELECT count(*), count(*) FILTER (WHERE q.slots > "
                "(SELECT count(*) FROM procrastinate_jobs j "
                "WHERE j.worker_id=w.id AND j.status='doing')), now() "
                "FROM regimex_worker_queues q JOIN procrastinate_workers w "
                "ON q.worker_id=w.id WHERE q.queue_name=%s "
                "AND w.last_heartbeat BETWEEN now() - %s * interval '1 second' AND now()",
                (queue, stale_seconds),
            ).fetchone()
        assert row is not None
        checked_at = cast(datetime, row[2])
        if row[0] == 0:
            return QueueStatus(
                state="unavailable",
                checked_at=checked_at,
                message="No worker has a recent heartbeat. "
                "Ask an administrator to check the worker.",
            )
        if row[1] == 0:
            return QueueStatus(
                state="busy",
                checked_at=checked_at,
                message="All workers are busy. Queued tasks start when a worker is free.",
            )
        return QueueStatus(
            state="available",
            checked_at=checked_at,
            message="A worker has a recent heartbeat and a free slot.",
        )
    except OSError, ValueError, psycopg.Error:
        return QueueStatus(
            state="unknown",
            checked_at=checked_at,
            message="Worker availability could not be checked. "
            "Try again or contact an administrator.",
        )


def analysis_queue_status(repository: DatabaseRepository, *, stale_seconds: int) -> QueueStatus:
    return queue_status(repository, "analysis", stale_seconds=stale_seconds)


@contextmanager
def _response_deadline(connection: socket.socket) -> Iterator[None]:
    # A per-read socket timeout starts over after each header or chunk. Shutdown
    # via a duplicate descriptor also interrupts TLS after wrap_socket takes ownership.
    with connection.dup() as control:

        def interrupt() -> None:
            with suppress(OSError):
                control.shutdown(socket.SHUT_RDWR)

        timer = threading.Timer(PROBE_TIMEOUT_SECONDS, interrupt)
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            timer.join()


def api_healthy(
    settings: ServiceSettings,
    *,
    component: Literal["ready", "models"],
    port: int,
    connect_host: str | None = None,
    ca_file: Path | None = None,
) -> bool:
    """Probe the local listener while verifying its configured TLS name and CA."""
    origin = urlsplit(settings.auth_policy.origin)
    host = origin.hostname
    assert host is not None
    if origin.scheme != "https" and ca_file is not None:
        raise ValueError("a CA file requires an HTTPS public origin")
    if connect_host is None:
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        connect_host = host if loopback else "127.0.0.1"
    try:
        with (
            socket.create_connection((connect_host, port), timeout=PROBE_TIMEOUT_SECONDS) as raw,
            _response_deadline(raw),
        ):
            connection = raw
            if origin.scheme == "https":
                context = ssl.create_default_context(
                    cafile=None if ca_file is None else str(ca_file)
                )
                connection = context.wrap_socket(raw, server_hostname=host)
            try:
                connection.sendall(
                    (
                        f"GET /health/{component} HTTP/1.1\r\nHost: {origin.netloc}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("ascii")
                )
                with HTTPResponse(connection) as response:
                    response.begin()
                    length = response.length
                    lengths = response.headers.get_all("Content-Length", [])
                    encodings = response.headers.get_all("Transfer-Encoding", [])
                    if (
                        response.status != 200
                        or len(response.headers.get_all("Content-Type", [])) != 1
                        or response.headers.get_content_type() != "application/json"
                        or (
                            lengths
                            and (
                                len(lengths) != 1
                                or length is None
                                or not lengths[0].isascii()
                                or not lengths[0].isdecimal()
                            )
                        )
                        or (
                            encodings and (lengths or [v.lower() for v in encodings] != ["chunked"])
                        )
                        or response.headers.get("Content-Encoding", "identity").lower()
                        != "identity"
                        or (length is not None and length > 4096)
                    ):
                        return False
                    payload = response.read(4097)
                    if len(payload) > 4096 or (length is not None and len(payload) != length):
                        return False
                data = decode_json(payload)
                return isinstance(data, dict) and (
                    data.get("database") is True and data.get("status") == "ready"
                    if component == "ready"
                    else data.get("deployment_configured") is True
                )
            finally:
                if connection is not raw:
                    connection.close()
    except OSError, ValueError, RecursionError, HTTPException:
        return False
