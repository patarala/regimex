"""Operational entry points remain discoverable in a core-only installation."""

import hashlib
import json
import logging
import os
import stat
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from regimex.cli import app


def test_service_help_keeps_optional_runtime_unloaded() -> None:
    script = """
import sys
from typer.testing import CliRunner

from regimex.cli import app

result = CliRunner().invoke(app, ["service", "--help"])
assert result.exit_code == 0, result.output
for command in ("register-model", "worker", "doctor"):
    assert command in result.output, command
for module in ("fastapi", "psycopg", "procrastinate", "sqlalchemy", "alembic",
               "numpy", "sklearn", "torch", "plotly"):
    assert module not in sys.modules, module
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env={**os.environ, "NO_COLOR": "1"},
    )


def test_health_commands_defer_queue_and_migration_imports(tmp_path: Path) -> None:
    pytest.importorskip("psycopg")
    script = """
import json
import sys
from unittest.mock import patch

from typer.testing import CliRunner

from regimex.cli import app

for component, options in (("ready", []), ("worker", ["--queue", "analysis"])):
    with patch("socket.create_connection", side_effect=OSError):
        result = CliRunner().invoke(app, ["service", "health", "--component", component, *options])
    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["status"] == "unhealthy"
    for module in ("sqlalchemy", "alembic", "procrastinate", "regimex.infrastructure.database"):
        assert module not in sys.modules, module
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env={
            **{key: value for key, value in os.environ.items() if not key.startswith("REGIMEX_")},
            "REGIMEX_DATABASE_DSN": "dbname=offline_test",
            "REGIMEX_WORK_ROOT": str(tmp_path / "work"),
            "REGIMEX_OBJECT_ROOT": str(tmp_path / "objects"),
        },
    )


def test_service_needs_explicit_database_configuration() -> None:
    result = CliRunner().invoke(app, ["service", "migrate"], env={"REGIMEX_DATABASE_DSN": ""})
    assert result.exit_code == 1
    assert "REGIMEX_DATABASE_DSN" in result.output


def test_service_command_restores_the_callers_logging_configuration(tmp_path: Path) -> None:
    pytest.importorskip("psycopg")
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    access = logging.getLogger("uvicorn.access")
    access_disabled, showwarning = access.disabled, warnings.showwarning
    result = CliRunner().invoke(
        app,
        ["service", "storage-check"],
        env={
            "REGIMEX_DATABASE_DSN": "dbname=not_connected",
            "REGIMEX_OBJECT_ROOT": str(tmp_path / "objects"),
        },
    )
    assert result.exit_code == 0, result.output
    assert root.handlers == handlers and root.level == level
    assert access.disabled == access_disabled and warnings.showwarning is showwarning


@pytest.mark.parametrize("driver", ["psycopg", "sqlalchemy"])
def test_migration_errors_keep_driver_details_private(
    monkeypatch: pytest.MonkeyPatch, driver: str
) -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("sqlalchemy")
    import psycopg
    from sqlalchemy.exc import SQLAlchemyError

    from regimex.infrastructure.database import DatabaseRepository

    error = psycopg.OperationalError if driver == "psycopg" else SQLAlchemyError
    migrate = Mock(side_effect=error("confidential driver detail"))
    monkeypatch.setattr(DatabaseRepository, "migrate", migrate)
    result = CliRunner().invoke(
        app, ["service", "migrate"], env={"REGIMEX_DATABASE_DSN": "dbname=offline_test"}
    )
    migrate.assert_called_once_with()
    assert result.exit_code == 1
    assert "database" in result.output.lower()
    assert "confidential" not in result.output


def test_service_command_reads_its_dsn_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("psycopg")
    from regimex import service_settings
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.storage import open_binary_input

    dsn = tmp_path / "private.dsn"
    dsn.write_text("dbname=offline_test")
    dsn.chmod(0o600)
    monkeypatch.delenv("REGIMEX_DATABASE_DSN", raising=False)
    read = Mock(wraps=open_binary_input)
    monkeypatch.setattr(service_settings, "open_binary_input", read)
    monkeypatch.setattr(DatabaseRepository, "readiness", Mock(return_value=True))
    result = CliRunner().invoke(
        app,
        ["service", "health", "--component", "database"],
        env={"REGIMEX_DATABASE_DSN_FILE": str(dsn)},
    )
    assert result.exit_code == 0, result.output
    read.assert_called_once_with(str(dsn))


@pytest.mark.parametrize(
    "command",
    ["connections", "register-model", "activate-model", "storage-gc-receipt"],
)
def test_operator_commands_refuse_shared_tokens_before_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    pytest.importorskip("psycopg")
    from regimex import service_bootstrap
    from regimex.infrastructure.database import DatabaseRepository

    token = tmp_path / "admin.token"
    token.write_bytes(b"fixture-operator-credential")
    token.chmod(0o640)
    authenticate = Mock(side_effect=AssertionError("unexpected authentication"))
    monkeypatch.setattr(DatabaseRepository, "authenticate", authenticate)
    service = Mock(authenticate=authenticate)
    monkeypatch.setattr(service_bootstrap, "create_service", lambda settings: service)
    options = {
        "connections": ["list"],
        "register-model": ["--bundle", str(tmp_path), "--manifest-sha256", "1" * 64],
        "activate-model": ["--model-version-id", "candidate"],
        "storage-gc-receipt": ["--plan-id", "00000000-0000-0000-0000-000000000001"],
    }
    result = CliRunner().invoke(
        app,
        ["service", command, "--token-file", str(token), *options[command]],
        env={"REGIMEX_DATABASE_DSN": "dbname=not_connected"},
    )
    authenticate.assert_not_called()
    assert result.exit_code == 1 and "private" in result.output
    assert "fixture-operator-credential" not in result.output


@pytest.mark.parametrize("command", ["register-model", "activate-model"])
def test_model_commands_require_a_bounded_token_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    pytest.importorskip("psycopg")
    from regimex import service_bootstrap

    token = tmp_path / "operator.token"
    token.write_bytes(b"x" * 4097)
    token.chmod(0o600)
    service = Mock()
    monkeypatch.setattr(service_bootstrap, "create_service", lambda settings: service)
    options = (
        ["--bundle", str(tmp_path), "--manifest-sha256", "1" * 64]
        if command == "register-model"
        else ["--model-version-id", "candidate"]
    )
    result = CliRunner().invoke(
        app,
        ["service", command, "--token-file", str(token), *options],
        env={"REGIMEX_DATABASE_DSN": "dbname=not_connected"},
    )
    assert result.exit_code == 1 and "4096-byte limit" in result.output
    service.authenticate.assert_not_called()


@pytest.mark.parametrize("mode", ["defaults", "threads", "file", "conflict", "device", "inactive"])
def test_register_model_inference_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    pytest.importorskip("psycopg")
    from regimex import service_bootstrap
    from regimex.infrastructure.admin_repository import AdminRepository
    from regimex.model_registry import InferenceRuntime

    token = tmp_path / "admin.token"
    token.write_text("fixture")
    token.chmod(0o600)
    service = Mock()
    service.register_bundle.return_value.model_version_id = "fixture\nmodel"
    monkeypatch.setattr(service_bootstrap, "create_service", lambda settings: service)
    monkeypatch.setattr(AdminRepository, "get_training_run_for_model", Mock(return_value=None))
    options = [
        "service",
        "register-model",
        "--bundle",
        str(tmp_path),
        "--manifest-sha256",
        "1" * 64,
        "--token-file",
        str(token),
    ]
    if mode == "inactive":
        options.extend(["--expected-previous", "previous"])
    expected = InferenceRuntime()
    if mode in {"threads", "conflict"}:
        options.extend(["--threads", "3"])
        expected = InferenceRuntime(threads=3)
    if mode in {"file", "conflict", "device"}:
        config = tmp_path / "runtime.json"
        expected = InferenceRuntime(threads=1, max_batch_size=2, model_cache_budget_bytes=67108864)
        data = expected.model_dump()
        if mode == "device":
            data["device"] = "cuda"
        config.write_text(json.dumps(data))
        options.extend(["--runtime-file", str(config)])
    result = CliRunner().invoke(app, options, env={"REGIMEX_DATABASE_DSN": "dbname=not_connected"})
    if mode == "inactive":
        assert result.exit_code == 1 and "--expected-previous requires --activate" in result.output
        service.authenticate.assert_not_called()
    elif mode in {"conflict", "device"}:
        assert result.exit_code == 1
        assert ("threads" if mode == "conflict" else "device") in result.output
        service.register_bundle.assert_not_called()
    else:
        assert result.exit_code == 0, result.output
        registration = service.register_bundle.call_args.kwargs
        assert registration["inference_runtime"] == expected
        assert registration["record_training"] is True
        assert registration["launch_source"].model_dump() == {
            "channel": "cli",
            "command": "regimex service register-model",
        }
        assert registration["activate"] is False
        assert registration["external_evaluations"] == ()


def test_register_model_imports_selected_final_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("psycopg")
    from regimex import service_bootstrap
    from regimex.infrastructure.admin_repository import AdminRepository
    from regimex.storage import digest, write_json

    token = tmp_path / "admin.token"
    token.write_text("fixture")
    token.chmod(0o600)
    sha = "1" * 64
    freeze = tmp_path / "freeze.json"
    native = tmp_path / "native.json"
    write_json(freeze, {"challenger": "forest", "bundle_sha256": sha, "protocol_sha256": "2" * 64})
    write_json(
        native,
        {
            "challenger": "forest",
            "freeze_sha256": digest(freeze),
            "experiments": 384,
            "native_qualified": True,
            "scores": {"forest": {"interval_macro_f1": 0.93, "point_macro_f1": 0.97}},
        },
    )
    service = Mock()
    service.register_bundle.return_value.model_version_id = "fixture\nmodel"
    monkeypatch.setattr(service_bootstrap, "create_service", lambda settings: service)
    find_run = Mock(return_value=Mock(run_id="f6aea2bc-ef47-46c9-b39a-1a80ba058e31"))
    monkeypatch.setattr(AdminRepository, "get_training_run_for_model", find_run)
    args = [
        "service",
        "register-model",
        "--bundle",
        str(tmp_path),
        "--token-file",
        str(token),
        "--manifest-sha256",
        sha,
        "--selection-file",
        str(freeze),
        "--native-final",
        str(native),
        "--name",
        "Offline forest",
    ]
    env = {"REGIMEX_DATABASE_DSN": "dbname=not_connected"}
    result = CliRunner().invoke(app, args, env=env)
    assert result.exit_code == 0, result.output
    assert "Registered fixture model (" in result.stdout
    assert "/training/f6aea2bc-ef47-46c9-b39a-1a80ba058e31" in result.stdout
    find_run.assert_called_once_with(
        service.authenticate.return_value, service.register_bundle.return_value.model_version_id
    )
    registration = service.register_bundle.call_args.kwargs
    assert registration["display_name"] == "Offline forest"
    (report,) = registration["external_evaluations"]
    assert report.kind == "native_final" and report.sample_count == 384
    assert report.report_sha256 == digest(native) and report.interval_macro_f1 == 0.93
    write_json(freeze, {"challenger": "other", "bundle_sha256": sha, "protocol_sha256": "2" * 64})
    result = CliRunner().invoke(app, args, env=env)
    assert result.exit_code == 1 and "different selection" in result.output
    service.register_bundle.assert_called_once()


def test_database_failure_does_not_print_connection_credentials() -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("sqlalchemy")
    result = CliRunner().invoke(
        app,
        ["service", "migrate"],
        env={"REGIMEX_DATABASE_DSN": "postgresql://user:private-example@127.0.0.1:1/missing"},
    )
    assert result.exit_code == 1
    assert "infrastructure" in result.output
    assert "private-example" not in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("structured", [False, True])
def test_doctor_reports_database_failure_without_credentials(
    tmp_path: Path, structured: bool
) -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("sqlalchemy")
    result = CliRunner().invoke(
        app,
        ["service", "doctor", *(["--json"] if structured else [])],
        env={
            "REGIMEX_DATABASE_DSN": "postgresql://user:private-doctor-value@127.0.0.1:1/missing",
            "REGIMEX_OBJECT_ROOT": str(tmp_path / "objects"),
            "REGIMEX_WORK_ROOT": str(tmp_path / "work"),
        },
    )
    assert result.exit_code == 1
    if structured:
        report = json.loads(result.stdout)
        checks = {item["name"]: item["status"] for item in report["checks"]}
        assert checks["database"] == "failed"
        assert checks["schema"] == checks["model_load"] == "skipped"
        assert checks["storage"] == "passed"
    else:
        assert "FAIL database: PostgreSQL is unavailable." in result.stdout
        assert "PASS storage:" in result.stdout
        assert "SKIP model_load:" in result.stdout
    assert "private-doctor-value" not in result.output
    assert "Traceback" not in result.output
    assert "Error: 1" not in result.output


def test_http_development_server_rejects_a_public_listener() -> None:
    pytest.importorskip("uvicorn")
    pytest.importorskip("psycopg")
    result = CliRunner().invoke(
        app,
        ["service", "serve", "--host", "0.0.0.0"],
        env={
            "REGIMEX_DATABASE_DSN": "dbname=not_connected",
            "REGIMEX_PUBLIC_ORIGIN": "http://127.0.0.1:8000",
            "REGIMEX_ALLOW_LOOPBACK_HTTP": "true",
        },
    )
    assert result.exit_code == 1 and "literal loopback listener" in result.output


def test_https_server_rejects_a_readable_private_key_before_startup(tmp_path: Path) -> None:
    pytest.importorskip("uvicorn")
    pytest.importorskip("psycopg")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert.write_text("deliberate validation fixture")
    key.write_text("deliberate private key placeholder")
    key.chmod(0o644)
    result = CliRunner().invoke(
        app,
        ["service", "serve", "--tls-cert-file", str(cert), "--tls-key-file", str(key)],
        env={
            "REGIMEX_DATABASE_DSN": "dbname=not_connected",
            "REGIMEX_PUBLIC_ORIGIN": "https://localhost",
            "REGIMEX_ALLOW_LOOPBACK_HTTP": "false",
        },
    )
    assert result.exit_code == 1 and "private file" in result.output


@pytest.mark.parametrize(
    ("active_limit", "queue_limit", "connection_limit", "expected"),
    [
        (None, None, None, 800),
        ("16", "10", None, 800),
        ("16", "800", None, 840),
        ("8", "0", None, 800),
        ("6", None, "18", 18),
    ],
)
def test_server_installs_intake_deadlines_without_automatic_protocol_selection(
    monkeypatch: pytest.MonkeyPatch,
    active_limit: str | None,
    queue_limit: str | None,
    connection_limit: str | None,
    expected: int,
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("psycopg")
    from regimex import service_bootstrap

    application = object()
    captured: dict[str, Any] = {}

    def run(app: object, **options: Any) -> None:
        assert app is application
        captured.update(options)

    factory = Mock(return_value=application)
    monkeypatch.setattr(service_bootstrap, "create_app", factory)
    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.delenv("REGIMEX_API_PROCESSES", raising=False)
    monkeypatch.setenv("WEB_CONCURRENCY", "7")
    for variable, value in (
        ("REGIMEX_HTTP_CONCURRENCY_LIMIT", active_limit),
        ("REGIMEX_HTTP_QUEUE_LIMIT", queue_limit),
        ("REGIMEX_HTTP_CONNECTION_LIMIT", connection_limit),
    ):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)
    result = CliRunner().invoke(
        app,
        ["service", "serve"],
        env={
            "REGIMEX_DATABASE_DSN": "dbname=not_connected",
            "REGIMEX_PUBLIC_ORIGIN": "http://127.0.0.1:8000",
            "REGIMEX_ALLOW_LOOPBACK_HTTP": "true",
        },
    )
    assert result.exit_code == 0, result.output
    factory.assert_called_once()
    assert factory.call_args.kwargs["settings"].transport_limit == expected
    assert isinstance(captured["http"], type)
    assert captured["workers"] == 1
    assert captured["timeout_worker_healthcheck"] == 15
    assert captured["factory"] is False
    assert captured["lifespan"] == "on"
    assert captured["ws"] == "none"
    assert captured["limit_concurrency"] == expected
    assert captured["proxy_headers"] is False


def test_unusable_scratch_directory_fails_before_spawning_api_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("psycopg")
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    work = tmp_path / "work"
    work.write_text("occupied")
    result = CliRunner().invoke(
        app,
        ["service", "serve"],
        env={
            "REGIMEX_DATABASE_DSN": "dbname=not_connected",
            "REGIMEX_PUBLIC_ORIGIN": "http://127.0.0.1:8000",
            "REGIMEX_ALLOW_LOOPBACK_HTTP": "true",
            "REGIMEX_WORK_ROOT": str(work),
            "REGIMEX_OBJECT_ROOT": str(tmp_path / "objects"),
            "REGIMEX_API_PROCESSES": "2",
        },
    )
    assert result.exit_code == 1 and str(work) in result.output
    run.assert_not_called()


def test_local_storage_check_reads_inventory_without_contacting_the_database(
    tmp_path: Path,
) -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("sqlalchemy")
    from regimex.infrastructure.object_store import LocalObjectStore

    source = tmp_path / "payload.bin"
    source.write_bytes(b"abc")
    root = tmp_path / "objects"
    LocalObjectStore(root, max_object_bytes=512 * 1024**2, max_total_bytes=4 * 1024**3).put(
        "deliberate-fixture/payload.bin", source, expected_sha256=hashlib.sha256(b"abc").hexdigest()
    )
    result = CliRunner().invoke(
        app,
        ["service", "storage-check"],
        env={
            "REGIMEX_DATABASE_DSN": "dbname=not_connected",
            "REGIMEX_OBJECT_ROOT": str(root),
            "REGIMEX_WORK_ROOT": str(tmp_path / "work"),
        },
    )
    assert result.exit_code == 0, result.output
    inventory = json.loads(result.output)
    assert inventory["backend"] == "local"
    assert inventory["retained_versions"] == 1 and inventory["retained_payload_bytes"] == 3
    assert inventory["scope"] == "configuration_and_inventory"
    assert "deliberate-fixture" not in result.output


def test_local_reconciliation_repairs_a_corrupted_quota(tmp_path: Path) -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("sqlalchemy")
    from regimex.infrastructure import object_store

    root = tmp_path / "objects"
    store = object_store.LocalObjectStore(root, max_object_bytes=100, max_total_bytes=100)
    payload = tmp_path / "source"
    payload.write_bytes(b"abc")
    store.put("one", payload, expected_sha256=hashlib.sha256(b"abc").hexdigest())
    os.setxattr(root, object_store._USAGE_ATTRIBUTE, b"corrupt")
    stopped = tmp_path / "stopped.json"
    stopped.write_text(
        json.dumps(
            {
                "stopped_at": "2026-01-01T00:00:00Z",
                "statement": "The fixture owns this offline store.",
                "api_stopped": True,
                "analysis_workers_stopped": True,
                "administrative_workers_stopped": True,
                "maintenance_stopped": True,
                "garbage_collection_stopped": True,
                "exclusive_object_access": True,
            }
        )
    )
    result = CliRunner().invoke(
        app,
        ["service", "storage-reconcile-local", "--attestation-file", str(stopped)],
        env={"REGIMEX_DATABASE_DSN": "dbname=not_connected", "REGIMEX_OBJECT_ROOT": str(root)},
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"retained_versions": 1, "retained_payload_bytes": 3}
    store.delete(store.stat("one"))


@pytest.mark.parametrize("ready", [True, False])
def test_database_health_checks_the_packaged_schema(
    monkeypatch: pytest.MonkeyPatch, ready: bool
) -> None:
    pytest.importorskip("psycopg")
    from regimex.infrastructure.database import DatabaseRepository

    probe = Mock(return_value=ready)
    monkeypatch.setattr(DatabaseRepository, "readiness", probe)
    result = CliRunner().invoke(
        app,
        ["service", "health", "--component", "database"],
        env={"REGIMEX_DATABASE_DSN": "dbname=offline_test"},
    )
    assert result.exit_code == (0 if ready else 1), result.output
    assert json.loads(result.stdout)["status"] == ("healthy" if ready else "unhealthy")
    probe.assert_called_once_with()


def test_failed_token_issuance_preserves_an_operator_replacement(tmp_path: Path) -> None:
    from regimex.operator_commands import new_token_file

    destination = tmp_path / "operator.token"
    with pytest.raises(FileExistsError), new_token_file(destination) as save:
        assert not destination.exists()
        destination.write_text("replacement")
        save("new-issuer-token")

    assert destination.read_text() == "replacement"


def test_token_sync_failure_keeps_a_replacement_at_the_published_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.operator_commands import new_token_file

    destination = tmp_path / "operator.token"
    fsync = os.fsync

    def replace_before_directory_sync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            replacement = tmp_path / "replacement"
            replacement.write_text("replacement")
            replacement.replace(destination)
            raise OSError("directory sync failed")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", replace_before_directory_sync)
    with pytest.raises(OSError, match="directory sync failed"), new_token_file(destination) as save:
        save("test-issuer-token")
    assert destination.read_text() == "replacement"


@pytest.mark.parametrize("command", [["recover"], ["worker", "--queue", "maintenance"]])
def test_queue_recovery_runs_without_object_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    pytest.importorskip("procrastinate")
    from regimex.infrastructure.database import DatabaseRepository

    root = tmp_path / "objects"
    root.write_text("unavailable")
    work = tmp_path / "work"
    run = Mock()
    recover = Mock(return_value=0)
    monkeypatch.setattr(DatabaseRepository, "readiness", lambda _: True)
    monkeypatch.setattr("regimex.service_worker.recover_operations", recover)
    monkeypatch.setattr("procrastinate.App.run_worker", run)
    result = CliRunner().invoke(
        app,
        ["service", *command],
        env={
            "REGIMEX_DATABASE_DSN": "dbname=fixture",
            "REGIMEX_WORK_ROOT": str(work),
            "REGIMEX_OBJECT_BACKEND": "local",
            "REGIMEX_OBJECT_ROOT": str(root),
        },
    )
    assert result.exit_code == 0, result.output
    assert root.read_text() == "unavailable"
    if command[0] == "recover":
        recover.assert_called_once()
        assert isinstance(recover.call_args.args[1], DatabaseRepository)
        assert not work.exists()
    else:
        assert run.call_args.kwargs["queues"] == ["maintenance"]
        assert (work / "worker-maintenance.lock").is_file()
        assert not (work / "model-cache").exists()


@pytest.mark.parametrize(
    ("queue", "extra"), [("admin", []), ("analysis", []), ("analysis", ["--fresh-process"])]
)
def test_worker_registers_its_queue_and_reserves_cleanup_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queue: str, extra: list[str]
) -> None:
    pytest.importorskip("procrastinate")
    import procrastinate

    from regimex.infrastructure.database import DatabaseRepository

    registrations: list[str] = []

    def run(worker: procrastinate.App, **options: Any) -> None:
        assert options["shutdown_graceful_timeout"] == 105
        assert options["queues"] == [queue]
        registrations.extend(name for name in worker.tasks if name.startswith("regimex."))

    monkeypatch.setattr(DatabaseRepository, "readiness", lambda _: True)
    monkeypatch.setattr(procrastinate.App, "run_worker", run)
    result = CliRunner().invoke(
        app,
        ["service", "worker", "--queue", queue, "--stop-timeout-seconds", "120", *extra],
        env={
            "REGIMEX_DATABASE_DSN": "dbname=fixture",
            "REGIMEX_OBJECT_BACKEND": "local",
            "REGIMEX_OBJECT_ROOT": str(tmp_path / "objects"),
            "REGIMEX_WORK_ROOT": str(tmp_path / "work"),
        },
    )
    assert result.exit_code == 0, result.output
    assert set(registrations) == {"regimex.recover", f"regimex.{queue}"}


def test_token_sink_cannot_append_to_an_issued_secret(tmp_path: Path) -> None:
    from regimex.operator_commands import new_token_file

    destination = tmp_path / "token"
    with new_token_file(destination) as save:
        save("first")
        with pytest.raises(ValueError, match="one issued secret"):
            save("second")
    assert destination.read_text() == "first\n"
