"""Real TLS readiness, queue heartbeats, worker death and private operational logs."""

import asyncio
import hashlib
import json
import logging
import os
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("procrastinate")
pytest.importorskip("alembic")
pytest.importorskip("uvicorn")

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr
from typer.testing import CliRunner

from regimex.cli import app
from regimex.infrastructure.database import DatabaseRepository
from regimex.service_health import (
    api_healthy,
    queue_status,
    read_worker_identity,
    worker_healthy,
    write_worker_identity,
)
from regimex.service_logging import RedactingJSONFormatter
from regimex.service_settings import ServiceSettings


@pytest.fixture
def database() -> Iterator[DatabaseRepository]:
    maintenance = os.environ.get("REGIMEX_TEST_DATABASE_DSN")
    if not maintenance:
        pytest.skip(
            "set a disposable PostgreSQL cluster DSN with CREATEDB and CREATEROLE "
            "for health process tests"
        )
    name = "regimex_health_" + uuid4().hex
    password = uuid4().hex
    with psycopg.connect(maintenance, autocommit=True) as connection:
        connection.execute(
            sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}").format(
                sql.Identifier(name), sql.Literal(password)
            )
        )
        try:
            connection.execute(
                sql.SQL("CREATE DATABASE {} OWNER {}").format(
                    sql.Identifier(name), sql.Identifier(name)
                )
            )
        except BaseException:
            connection.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(name)))
            raise
    repository = DatabaseRepository(
        make_conninfo(maintenance, dbname=name, user=name, password=password)
    )
    try:
        repository.migrate()
        with repository.connection() as connection:
            assert connection.execute(
                "SELECT rolsuper,rolcreatedb,rolcreaterole FROM pg_roles WHERE rolname=current_user"
            ).fetchone() == (False, False, False)
        yield repository
    finally:
        with psycopg.connect(maintenance, autocommit=True) as connection:
            connection.execute(
                sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(sql.Identifier(name))
            )
            connection.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
            )
            connection.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(name)))


def settings(
    database: DatabaseRepository, root: Path, *, origin: str = "https://localhost"
) -> ServiceSettings:
    return ServiceSettings(
        database_dsn=SecretStr(database._dsn),
        object_root=root / "objects",
        work_root=root / "work",
        public_origin=origin,
        heartbeat_seconds=1,
        stale_seconds=3,
    )


def environment(value: ServiceSettings, root: Path) -> dict[str, str]:
    result = {key: entry for key, entry in os.environ.items() if not key.startswith("REGIMEX_")}
    dsn = root / "database-dsn"
    dsn.write_text(value.database_dsn.get_secret_value())
    dsn.chmod(0o600)
    result.update(
        REGIMEX_DATABASE_DSN_FILE=str(dsn),
        REGIMEX_OBJECT_ROOT=str(value.object_root),
        REGIMEX_WORK_ROOT=str(value.work_root),
        REGIMEX_PUBLIC_ORIGIN=value.public_origin,
        REGIMEX_HEARTBEAT_SECONDS="1",
        REGIMEX_STALE_SECONDS="3",
    )
    return result


@contextmanager
def running(root: Path, env: dict[str, str], *args: str) -> Iterator[subprocess.Popen[bytes]]:
    with (root / "service.log").open("ab") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "regimex", "service", *args],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        )
        try:
            yield child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
                    raise AssertionError("fixture process did not stop gracefully") from None


def healthy_until(value: ServiceSettings, child: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        assert child.poll() is None
        if worker_healthy(value, "analysis"):
            return
        time.sleep(0.05)
    raise AssertionError("worker did not publish a live registered heartbeat")


def test_exact_worker_heartbeat_stale_death_unregister_and_database_unavailable(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    value = settings(database, tmp_path)
    env = environment(value, tmp_path)
    assert not worker_healthy(value, "analysis")
    with running(tmp_path, env, "worker", "--queue", "analysis") as child:
        healthy_until(value, child)
        identity = read_worker_identity(value, "analysis")
        with database.connection() as connection:
            assert connection.execute(
                "SELECT queue_name,slots FROM regimex_worker_queues WHERE worker_id=%s",
                (identity.worker_id,),
            ).fetchone() == ("analysis", 1)
        assert queue_status(database, "analysis", stale_seconds=3).state == "available"
        assert not worker_healthy(value, "admin")
        # The local probe sees the suspended process directly. Other nodes must
        # wait for its last database heartbeat to expire.
        child.send_signal(signal.SIGSTOP)
        try:
            deadline = time.monotonic() + 5
            while worker_healthy(value, "analysis") and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not worker_healthy(value, "analysis")
            while (
                queue_status(database, "analysis", stale_seconds=3).state == "available"
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
            assert queue_status(database, "analysis", stale_seconds=3).state == "unavailable"
        finally:
            child.send_signal(signal.SIGCONT)
        healthy_until(value, child)
        maintenance = os.environ["REGIMEX_TEST_DATABASE_DSN"]
        database_name = psycopg.conninfo.conninfo_to_dict(database._dsn)["dbname"]
        assert isinstance(database_name, str)
        with psycopg.connect(maintenance, autocommit=True) as connection:
            connection.execute(
                sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS false").format(
                    sql.Identifier(database_name)
                )
            )
            try:
                assert not worker_healthy(value, "analysis")
            finally:
                connection.execute(
                    sql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS true").format(
                        sql.Identifier(database_name)
                    )
                )
        healthy_until(value, child)
    assert child.returncode == 0 and not worker_healthy(value, "analysis")
    with database.connection() as connection:
        assert connection.execute("SELECT * FROM regimex_worker_queues").fetchall() == []
        assert (
            connection.execute(
                "SELECT 1 FROM procrastinate_workers WHERE id=%s", (identity.worker_id,)
            ).fetchone()
            is None
        )
    with running(tmp_path, env, "worker", "--queue", "analysis") as killed:
        healthy_until(value, killed)
        second = read_worker_identity(value, "analysis")
        assert second.worker_id != identity.worker_id
        killed.kill()
        killed.wait(timeout=5)
        # A fresh DB heartbeat left by an abruptly dead process is insufficient.
        assert not worker_healthy(value, "analysis")
        with database.connection() as connection:
            assert connection.execute(
                "SELECT 1 FROM procrastinate_workers WHERE id=%s", (second.worker_id,)
            ).fetchone() == (1,)
    log = (tmp_path / "service.log").read_text()
    assert value.database_dsn.get_secret_value() not in log


def test_queue_status_uses_actual_queue_capacity_and_heartbeat_freshness(
    database: DatabaseRepository,
) -> None:
    assert queue_status(database, "analysis", stale_seconds=3).state == "unavailable"
    with database.connection() as connection:
        unmanaged = connection.execute(
            "INSERT INTO procrastinate_workers DEFAULT VALUES RETURNING id"
        ).fetchone()
        assert unmanaged is not None
        connection.execute(
            "INSERT INTO regimex_worker_queues VALUES (%s,'admin',1)", (unmanaged[0],)
        )
    assert queue_status(database, "analysis", stale_seconds=3).state == "unavailable"
    with database.connection() as connection:
        worker = connection.execute(
            "INSERT INTO procrastinate_workers DEFAULT VALUES RETURNING id"
        ).fetchone()
        assert worker is not None
        connection.execute("INSERT INTO regimex_worker_queues VALUES (%s,'analysis',2)", worker)
        connection.execute(
            "INSERT INTO procrastinate_jobs (queue_name,task_name,status,worker_id) "
            "VALUES ('analysis','regimex.analysis','doing',%s)",
            worker,
        )
    assert queue_status(database, "analysis", stale_seconds=3).state == "available"
    with database.connection() as connection:
        connection.execute(
            "INSERT INTO procrastinate_jobs (queue_name,task_name,status,worker_id) "
            "VALUES ('analysis','regimex.analysis','doing',%s)",
            worker,
        )
    busy = queue_status(database, "analysis", stale_seconds=3)
    assert busy.state == "busy" and busy.worker_capability == "not_probed"
    assert str(worker[0]) not in busy.message
    with database.connection() as connection:
        free = connection.execute(
            "INSERT INTO procrastinate_workers DEFAULT VALUES RETURNING id"
        ).fetchone()
        assert free is not None
        connection.execute("INSERT INTO regimex_worker_queues VALUES (%s,'analysis',1)", free)
    assert queue_status(database, "analysis", stale_seconds=3).state == "available"
    with database.connection() as connection:
        connection.execute(
            "UPDATE procrastinate_workers SET last_heartbeat=now()-interval '5 seconds' "
            "WHERE id=%s",
            free,
        )
    assert queue_status(database, "analysis", stale_seconds=3).state == "busy"
    with database.connection() as connection:
        connection.execute(
            "UPDATE procrastinate_workers SET last_heartbeat=now()-interval '5 seconds' "
            "WHERE id=%s",
            worker,
        )
    assert queue_status(database, "analysis", stale_seconds=3).state == "unavailable"
    with database.connection() as connection:
        connection.execute("DELETE FROM procrastinate_workers")
        assert connection.execute("SELECT * FROM regimex_worker_queues").fetchall() == []
        connection.execute("DELETE FROM regimex_restore_state")
    assert queue_status(database, "analysis", stale_seconds=3).state == "unknown"


def test_local_worker_health_requires_registration_for_its_queue(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    config = settings(database, tmp_path)
    config.work_root.mkdir()
    with database.connection() as connection:
        row = connection.execute(
            "INSERT INTO procrastinate_workers DEFAULT VALUES RETURNING id"
        ).fetchone()
        assert row is not None and isinstance(row[0], int)
        worker_id = row[0]
    write_worker_identity(config, "analysis", worker_id)
    assert not worker_healthy(config, "analysis")
    with database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_worker_queues VALUES (%s, 'admin', 1)", (worker_id,)
        )
    assert not worker_healthy(config, "analysis")


def test_queue_registry_migration_preserves_existing_resources_and_is_repeatable(
    database: DatabaseRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alembic import command
    from alembic.config import Config

    database = DatabaseRepository(database._dsn, schema="regimex_queue_upgrade")
    original_upgrade = command.upgrade

    def initial_schema(config: Config, revision: str) -> None:
        original_upgrade(config, "0001_initial" if revision == "head" else revision)

    with monkeypatch.context() as patch:
        patch.setattr(command, "upgrade", initial_schema)
        database.migrate()
    credential = "rgx_" + "q" * 43
    with database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_tokens (token_id,token_sha256,owner_id,role,created_at) "
            "VALUES (%s,%s,'fixture','user',clock_timestamp())",
            (uuid4(), hashlib.sha256(credential.encode("ascii")).hexdigest()),
        )
    assert not database.readiness()
    assert queue_status(database, "analysis", stale_seconds=3).state == "unknown"
    database.migrate()
    database.migrate()
    assert database.readiness()
    assert database.authenticate(credential).owner_id == "fixture"


def test_service_status_authenticates_and_exposes_only_safe_queue_evidence(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from regimex.api import create_app
    from regimex.service_bootstrap import create_service

    value = settings(database, tmp_path)
    credential = database.create_token("private-diagnostic-owner", "user")
    with TestClient(create_app(create_service(value))) as client:
        assert client.get("/api/v1/service-status").status_code == 401
        headers = {"Authorization": f"Bearer {credential}"}
        absent = client.get("/api/v1/service-status", headers=headers)
        assert absent.status_code == 200
        assert absent.json()["state"] == "unavailable"
        assert absent.headers["Cache-Control"] == "private, no-store"
        with database.connection() as connection:
            worker = connection.execute(
                "INSERT INTO procrastinate_workers DEFAULT VALUES RETURNING id"
            ).fetchone()
            assert worker is not None
            connection.execute("INSERT INTO regimex_worker_queues VALUES (%s,'analysis',1)", worker)
        available = client.get("/api/v1/service-status", headers=headers)
        assert available.status_code == 200
        assert available.json()["state"] == "available"
        assert available.json()["worker_capability"] == "not_probed"
        assert set(available.json()) == {"state", "checked_at", "message", "worker_capability"}
        for private in (credential, "private-diagnostic-owner", database._dsn, str(tmp_path)):
            assert private not in available.text


def test_doctor_reports_missing_model_and_workers_without_private_connection_details(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    value = settings(database, tmp_path)
    env = environment(value, tmp_path)
    result = CliRunner().invoke(app, ["service", "doctor", "--json"], env=env)
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    checks = {item["name"]: item for item in report["checks"]}
    assert report["healthy"] is False
    assert checks["database"]["status"] == checks["schema"]["status"] == "passed"
    assert checks["intake_permissions"]["status"] == "passed"
    assert checks["storage"]["status"] == "passed"
    assert checks["active_model"]["status"] == checks["analysis_queue"]["status"] == "failed"
    assert checks["model_load"]["status"] == "skipped"
    assert value.database_dsn.get_secret_value() not in result.output
    assert str(value.object_root) not in result.output


def certificate(root: Path, name: str) -> tuple[Path, Path]:
    executable = shutil.which("openssl")
    if executable is None:
        pytest.skip("openssl is required for actual TLS/SNI health tests")
    cert, key = root / (name + ".pem"), root / (name + ".key")
    subprocess.run(
        [
            executable,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    key.chmod(0o600)
    return cert, key


@pytest.mark.parametrize(
    "response",
    [
        b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + b"[" * 1850 + b"]" * 1850,
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n"
        b'{"database":false,"database":true,"status":"ready"}',
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: -1\r\n\r\n"
        b'{"database":true,"status":"ready"}',
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
        + b"9" * 5000
        + b'\r\n\r\n{"database":true,"status":"ready"}',
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\n\r\n"
        b'{"database":true,"status":"ready"}',
        b"Incomplete HTTP status line\r\n",
        b'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\n{"status":"ready","database":true}',
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n"
        b'{"status":"unavailable","database":true}',
        b'HTTP/1.1 200 OK\r\nContent-Length: 64\r\n\r\n{"database":true}',
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n20\r\n{",
    ],
)
def test_api_probe_reports_unusable_response_as_unhealthy(
    response: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = ServiceSettings(
        database_dsn=SecretStr("unused"),
        public_origin="http://127.0.0.1",
        allow_loopback_http=True,
    )
    client, server = socket.socketpair()
    with client, server:
        server.sendall(response)
        server.shutdown(socket.SHUT_WR)
        monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: client)
        assert not api_healthy(config, component="ready", port=8000)


def test_ready_probe_reaches_ipv6_loopback_listener(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    try:
        with socket.socket(socket.AF_INET6) as selected:
            selected.bind(("::1", 0))
            port = selected.getsockname()[1]
    except OSError as error:
        pytest.skip(f"IPv6 loopback unavailable: {error}")
    value = ServiceSettings(
        database_dsn=SecretStr(database._dsn),
        public_origin=f"http://[::1]:{port}",
        allow_loopback_http=True,
        object_root=tmp_path / "objects",
        work_root=tmp_path / "work",
    )
    env = {**environment(value, tmp_path), "REGIMEX_ALLOW_LOOPBACK_HTTP": "true"}
    with running(tmp_path, env, "serve", "--host", "::1", "--port", str(port)) as child:
        deadline = time.monotonic() + 15
        while not api_healthy(value, component="ready", port=port):
            assert child.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        result = CliRunner().invoke(app, ["service", "health", "--port", str(port)], env=env)
        assert result.exit_code == 0, result.output
        assert not api_healthy(value, component="ready", port=port, connect_host="127.0.0.1")


def started_api_processes(root: Path) -> set[int]:
    # Ignore a final record still being written by a starting child.
    lines = (root / "service.log").read_bytes().split(b"\n")[:-1]
    events = (json.loads(line) for line in lines)
    return {event["process_id"] for event in events if event.get("action") == "api_started"}


@pytest.mark.parametrize("failure", [None, "serving", "closing"])
def test_api_stopped_requires_a_normal_lifespan_and_pool_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure: str | None,
) -> None:
    from regimex.service_bootstrap import create_app

    @contextmanager
    def reads(database: DatabaseRepository, *, max_size: int) -> Iterator[None]:
        yield
        if failure == "closing":
            raise RuntimeError(failure)

    monkeypatch.setattr(DatabaseRepository, "serve_reads", reads)
    api = create_app(settings=settings(DatabaseRepository("dbname=unused"), tmp_path))

    async def serve() -> None:
        async with api.router.lifespan_context(api):
            if failure == "serving":
                raise RuntimeError(failure)

    with caplog.at_level(logging.INFO, logger="regimex.http"):
        if failure:
            with pytest.raises(RuntimeError, match=failure):
                asyncio.run(serve())
        else:
            asyncio.run(serve())
    actions = [
        vars(record).get("action") for record in caplog.records if record.name == "regimex.http"
    ]
    assert actions == (["api_started"] if failure else ["api_started", "api_stopped"])


@pytest.mark.parametrize("processes", [1, 2])
def test_direct_tls_readiness_sni_ca_origin_and_redacted_request_logs(
    database: DatabaseRepository, tmp_path: Path, processes: int
) -> None:
    with socket.socket() as selected:
        selected.bind(("127.0.0.1", 0))
        port = selected.getsockname()[1]
    value = settings(database, tmp_path, origin=f"https://localhost:{port}")
    env = environment(value, tmp_path)
    env["REGIMEX_API_PROCESSES"] = str(processes)
    env["REGIMEX_HTTP_HEADER_TIMEOUT_SECONDS"] = "1"
    cert, key = certificate(tmp_path, "service")
    wrong, _ = certificate(tmp_path, "wrong")
    rejected = CliRunner().invoke(app, ["service", "serve"], env=env)
    assert rejected.exit_code == 1 and "direct TLS" in rejected.output
    with running(
        tmp_path,
        env,
        "serve",
        "--port",
        str(port),
        "--tls-cert-file",
        str(cert),
        "--tls-key-file",
        str(key),
    ) as child:
        deadline = time.monotonic() + 15
        while len(started_api_processes(tmp_path)) < processes or not api_healthy(
            value, component="ready", port=port, ca_file=cert
        ):
            assert child.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        assert not api_healthy(value, component="models", port=port, ca_file=cert)
        assert not api_healthy(value, component="ready", port=port, ca_file=wrong)
        result = CliRunner().invoke(
            app,
            [
                "service",
                "health",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--ca-file",
                str(cert),
            ],
            env=env,
        )
        assert result.exit_code == 0, result.output
        assert not api_healthy(
            value.model_copy(update={"public_origin": f"https://wrong.example:{port}"}),
            component="ready",
            port=port,
            connect_host="127.0.0.1",
            ca_file=cert,
        )
        request = Request(
            value.public_origin + "/health/live?token=private-query-marker",
            headers={"Authorization": "Bearer private-header-marker"},
        )
        with urlopen(
            request, context=ssl.create_default_context(cafile=str(cert)), timeout=5
        ) as response:
            assert response.status == 200
        tls = ssl.create_default_context(cafile=str(cert))
        with (
            socket.create_connection(("127.0.0.1", port), timeout=5) as raw,
            tls.wrap_socket(raw, server_hostname="localhost") as stream,
        ):
            stream.sendall(b"GET /health/live HTTP/1.1\r\nHost: local")
            assert stream.recv(256).startswith(b"HTTP/1.1 408 ")
    log = (tmp_path / "service.log").read_text()
    assert "private-query-marker" not in log and "private-header-marker" not in log
    assert value.database_dsn.get_secret_value() not in log
    lines = [json.loads(line) for line in log.splitlines()]
    server_pids = {item["process_id"] for item in lines if item.get("action") == "api_started"}
    assert len(server_pids) == processes
    assert all(
        item["process_id"] in server_pids for item in lines if item.get("action") == "request"
    )
    assert any(item.get("route") == "/health/live" and item.get("status") == 200 for item in lines)


@pytest.mark.skipif(sys.platform != "linux", reason="Uvicorn rolling restart uses SIGHUP")
def test_api_process_replacement_preserves_an_active_browser_session(
    database: DatabaseRepository, tmp_path: Path
) -> None:
    with socket.socket() as selected:
        selected.bind(("127.0.0.1", 0))
        port = selected.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    env = environment(settings(database, tmp_path), tmp_path)
    env.update(
        REGIMEX_API_PROCESSES="2", REGIMEX_PUBLIC_ORIGIN=origin, REGIMEX_ALLOW_LOOPBACK_HTTP="true"
    )
    token = database.create_token("browser", "user")

    def restore(cookie: str) -> str:
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request("GET", "/api/v1/session", headers={"Cookie": cookie})
            response = connection.getresponse()
            assert response.status == 200
            data = json.loads(response.read())
            assert data["principal"] == {"owner_id": "browser", "role": "user"}
            return str(data["csrf_token"])
        finally:
            connection.close()

    with running(tmp_path, env, "serve", "--port", str(port)) as child:
        deadline = time.monotonic() + 30
        while len(started_api_processes(tmp_path)) < 2:
            assert child.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request(
                "POST",
                "/api/v1/session",
                body=json.dumps({"token": token}),
                headers={"Origin": origin, "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            assert response.status == 200
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
            csrf = json.loads(response.read())["csrf_token"]
        finally:
            connection.close()
        child.send_signal(signal.SIGHUP)
        # Replacements start one at a time, after the initial pair has come up.
        deadline = time.monotonic() + 30
        while len(started_api_processes(tmp_path)) < 4:
            assert child.poll() is None and time.monotonic() < deadline
            assert restore(cookie) == csrf
            time.sleep(0.1)
        assert restore(cookie) == csrf
    log = (tmp_path / "service.log").read_text()
    assert token not in log and cookie not in log and csrf not in log
    events = (json.loads(line) for line in log.splitlines())
    stopped = [event["process_id"] for event in events if event.get("action") == "api_stopped"]
    assert len(stopped) == 4 and set(stopped) == started_api_processes(tmp_path)


def test_structured_log_redacts_credentials_without_hiding_scientific_warning() -> None:
    formatter = RedactingJSONFormatter(("private-dsn-value",))
    record = logging.LogRecord(
        "regimex.worker",
        logging.WARNING,
        __file__,
        1,
        (
            "ConvergenceWarning: optimizer reached its iteration limit; "
            "password=private-password; private-dsn-value"
        ),
        (),
        None,
    )
    record.payload = {"Authorization": "Bearer private-unlisted-extra"}
    result = formatter.format(record)
    assert "ConvergenceWarning: optimizer reached its iteration limit" in result
    assert not any(
        value in result
        for value in ("private-password", "private-dsn-value", "private-unlisted-extra")
    )


@pytest.mark.parametrize(
    "message",
    [
        "host=db.example user=fixture password='synthetic PASSWORD_TAIL_729'",
        'password="synthetic \\"quoted\\" PASSWORD_TAIL_729"',
        "Authorization: Bearer AUTH_SECRET_929",
        "Authorization: Basic AUTH_SECRET_929",
        '{"Authorization": "Bearer AUTH_SECRET_929"}',
        "AWS_SECRET_ACCESS_KEY='synthetic PASSWORD_TAIL_729'",
    ],
)
def test_structured_logs_redact_quoted_assignments_and_complete_authorization(message: str) -> None:
    formatter = RedactingJSONFormatter(
        ("postgresql://fixture:synthetic%20PASSWORD_TAIL_729@db.example/regimex",)
    )
    record = logging.LogRecord("worker", logging.ERROR, __file__, 1, message, (), None)
    record.action = message
    result = formatter.format(record)
    assert not any(secret in result for secret in ("PASSWORD_TAIL_729", "AUTH_SECRET_929"))


def test_queue_availability_uses_the_clock_that_checked_the_heartbeat(
    database: DatabaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime, timedelta, tzinfo

    class SkewedClock:
        @staticmethod
        def now(tz: tzinfo | None = None) -> datetime:
            return datetime.now(tz) - timedelta(days=2)

    monkeypatch.setattr("regimex.service_health.datetime", SkewedClock)
    start = datetime.now(UTC)
    reported = queue_status(database, "analysis", stale_seconds=5)
    assert reported.state == "unavailable"
    assert start <= reported.checked_at <= datetime.now(UTC)


def test_non_utf8_linux_process_name_preserves_worker_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from regimex.service_health import _process_identity

    raw = b"321 (worker) \xff) S " + b"0 " * 18 + b"12345"
    monkeypatch.setattr(Path, "read_bytes", lambda path: raw)
    assert _process_identity(321)[1] == "12345"
    monkeypatch.setattr(Path, "read_bytes", lambda path: b"321 (worker) S")
    with pytest.raises(ValueError, match="start time"):
        _process_identity(321)


def test_readiness_headers_cannot_extend_the_entire_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from regimex import service_health

    config = ServiceSettings(
        database_dsn=SecretStr("unused"), public_origin="http://127.0.0.1", allow_loopback_http=True
    )
    client, server = socket.socketpair()
    with client, server:
        server.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n")
        monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: client)
        monkeypatch.setattr(service_health, "PROBE_TIMEOUT_SECONDS", 0.1)

        def finish() -> None:
            # Release even if a regression removes the total timeout.
            try:
                server.sendall(b'\r\n{"status":"ready","database":true}')
                server.shutdown(socket.SHUT_WR)
            except OSError:
                pass

        delayed = threading.Timer(1, finish)
        delayed.start()
        try:
            assert not api_healthy(config, component="ready", port=8000)
        finally:
            delayed.cancel()
            delayed.join()


def test_http_log_counts_only_delivered_chunks_and_records_interruption(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import asyncio

    from starlette.types import Message, Receive, Scope, Send

    from regimex.service_logging import _RequestLog

    async def simulate(interrupted: bool) -> None:
        async def handler(scope: Scope, receive: Receive, send: Send) -> None:
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"one", "more_body": True})
            await send({"type": "http.response.body", "body": b"two"})

        async def send(message: Message) -> None:
            if "headers" in message:
                assert dict(message["headers"])[b"x-request-id"]
            if interrupted and message.get("body") == b"two":
                raise OSError("receiver disconnected")

        async def receive() -> Message:
            return {"type": "http.disconnect"}

        await _RequestLog(handler)({"type": "http", "method": "GET"}, receive, send)

    with caplog.at_level(logging.INFO, logger="regimex.http"):
        asyncio.run(simulate(False))
        with pytest.raises(OSError):
            asyncio.run(simulate(True))
    success, incomplete = caplog.records[-2:]
    assert vars(success)["response_complete"] and vars(success)["bytes_sent"] == 6
    assert not vars(incomplete)["response_complete"] and vars(incomplete)["bytes_sent"] == 3
    assert 0 <= vars(success)["headers_ms"] <= vars(success)["duration_ms"]


def test_queue_availability_rejects_an_impossibly_future_worker_heartbeat(
    database: DatabaseRepository,
) -> None:
    with database.connection() as connection:
        worker = connection.execute(
            "INSERT INTO procrastinate_workers(last_heartbeat) "
            "VALUES (now()+interval '1 day') RETURNING id"
        ).fetchone()
        assert worker is not None
        connection.execute(
            "INSERT INTO regimex_worker_queues VALUES (%s,'analysis',1)", (worker[0],)
        )
    assert queue_status(database, "analysis", stale_seconds=30).state == "unavailable"
