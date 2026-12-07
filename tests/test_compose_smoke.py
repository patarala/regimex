"""The container smoke starts and cleans up its own deployment."""

import hashlib
import json
import os
import shutil
import ssl
import stat
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest
from support import compose_service_smoke


def test_smoke_download_checks_the_http_contract(tmp_path: Path) -> None:
    if shutil.which("openssl") is None:
        pytest.skip("openssl is required for the local HTTPS fixture")
    secrets = tmp_path / "secrets"
    ca = compose_service_smoke.prepare_secrets(secrets, s3_credentials=None, s3_ca=None)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(secrets / "api.crt", secrets / "api.key")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.rsplit("/", 1)[-1]
            body = b"{}" if path != "oversize" else b" " * 65537
            self.send_response(403 if path == "oversize" else 200)
            self.send_header(
                "Content-Type", "text/html" if path == "report" else "application/json"
            )
            self.send_header("Content-Length", str(len(body) + (path == "truncated")))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.socket = context.wrap_socket(server.socket, server_side=True)
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            api = compose_service_smoke.API(f"https://localhost:{server.server_port}", ca, {})
            assert api.json("/api/v1/status", owner=None) == {}
            for path, expected, message in (
                ("1/report", 200, "attachment"),
                ("report/preview", 200, "text/html"),
                ("oversize", 403, "unexpected size"),
                ("truncated", 200, "unexpected size"),
            ):
                with pytest.raises(AssertionError, match=message):
                    api.raw(f"/api/v1/{path}", owner=None, expected=expected)
        finally:
            server.shutdown()
            worker.join()


def test_smoke_polling_keeps_the_receipt_bound_to_published_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = compose_service_smoke.API.__new__(compose_service_smoke.API)
    job: dict[str, compose_service_smoke.JSONValue] = {
        "operation_id": "job",
        "kind": "analysis",
        "resource_id": "analysis",
        "model": {"model_version_id": "v1"},
    }
    receipt: dict[str, compose_service_smoke.JSONValue] = {
        "analysis_id": "analysis",
        "snapshot_id": "snapshot",
        "snapshot_sha256": "digest",
        "job": job,
        "polling_url": "/api/v1/analyses/analysis",
    }
    published: dict[str, compose_service_smoke.JSONValue] = {
        **receipt,
        "job": {**job, "state": "succeeded"},
        "result_available": True,
        "report_available": True,
    }
    response = published.copy()
    monkeypatch.setattr(api, "json", lambda path: response)
    assert api.completed(receipt) == published
    for field, value, message in (
        ("snapshot_id", "other", "identity"),
        ("result_available", False, "publish both"),
        ("job", {**job, "state": "running"}, "unfinished"),
        ("job", {**job, "state": "cancelled"}, "did not succeed"),
    ):
        response = {**published, field: value}
        with pytest.raises(AssertionError, match=message):
            api.completed(receipt)


@pytest.mark.parametrize("source", ["local", "build", "release"])
def test_clean_engine_fetches_runtime_database_before_starting_services(
    monkeypatch: pytest.MonkeyPatch, source: str, tmp_path: Path
) -> None:
    available = {"application"} if source == "local" else set()
    started: list[str] = []

    def engine(
        arguments: list[str], environment: dict[str, str], *, required: bool = True
    ) -> subprocess.CompletedProcess[bytes]:
        if arguments[1:3] == ["run", "--rm"]:
            assert "postgres" in available
            available.add("private secrets")
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        if arguments[-3:] == ["config", "--images", "postgres"]:
            return subprocess.CompletedProcess(arguments, 0, b"postgres:fixture", b"")
        action = arguments[2]
        if action == "build":
            assert source == "build"
            available.add("application")
        elif action == "pull" and arguments[3:5] == ["--policy", "missing"]:
            assert source == "release" and arguments[5:] == ["api", "analysis-worker", "ops"]
            available.add("application")
        elif action == "pull":
            assert arguments[3:] == ["postgres"]
            available.add("postgres")
        elif action == "run":
            assert arguments[3:9] == [
                "--rm",
                "--no-deps",
                "-T",
                "--entrypoint",
                "python",
                "migrate",
            ]
            return subprocess.CompletedProcess(arguments, 0, b"ready\n", b"")
        elif action == "up":
            # A build-stage cache cannot supply an absent runtime image.
            assert available == {"application", "postgres", "private secrets"}
            assert arguments[arguments.index("--pull") + 1] == "never"
            assert "--no-build" in arguments
            assert "--wait" in arguments and "--wait-timeout" in arguments
            started.append(arguments[-1])
        return subprocess.CompletedProcess(arguments, 0, b"", b"")

    monkeypatch.setattr(compose_service_smoke, "command", engine)
    compose_service_smoke.start_services(
        ["docker", "compose"],
        {"REGIMEX_SECRETS_DIR": str(tmp_path)},
        build=source == "build",
        pull_release=source == "release",
    )
    assert started == ["postgres", "maintenance-worker"]


def test_nonempty_image_mountpoints_stop_the_smoke_before_concurrent_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def engine(
        arguments: list[str], environment: dict[str, str], *, required: bool = True
    ) -> subprocess.CompletedProcess[bytes]:
        if arguments[2] == "up":
            assert arguments[-1] == "postgres"
        output = b"invalid\n" if arguments[2] == "run" else b""
        return subprocess.CompletedProcess(arguments, 0, output, b"")

    monkeypatch.setattr(compose_service_smoke, "assign_secret_owners", lambda *_: None)
    monkeypatch.setattr(compose_service_smoke, "command", engine)
    with pytest.raises(RuntimeError, match="mountpoints must be empty"):
        compose_service_smoke.start_services(["docker", "compose"], {}, build=False)


def test_failed_database_pull_prevents_service_start(monkeypatch: pytest.MonkeyPatch) -> None:
    started = False

    def unavailable_registry(
        arguments: list[str], environment: dict[str, str], *, required: bool = True
    ) -> subprocess.CompletedProcess[bytes]:
        nonlocal started
        if arguments[2] == "pull":
            raise RuntimeError("registry unavailable")
        if arguments[2] == "up":
            started = True
        return subprocess.CompletedProcess(arguments, 0, b"", b"")

    monkeypatch.setattr(compose_service_smoke, "command", unavailable_registry)
    with pytest.raises(RuntimeError, match="registry unavailable"):
        compose_service_smoke.start_services(["docker", "compose"], {}, build=False)
    assert not started


def test_bootstrap_with_existing_schema_is_rejected_before_migrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def engine(
        arguments: list[str], environment: dict[str, str], *, required: bool = True
    ) -> subprocess.CompletedProcess[bytes]:
        assert "migrate" not in arguments
        inventory = b"5; 2615 2200 SCHEMA - public regimex\n" if "exec" in arguments else b""
        return subprocess.CompletedProcess(arguments, 0, inventory, b"")

    monkeypatch.setattr(compose_service_smoke, "assign_secret_owners", lambda *_: None)
    monkeypatch.setattr(compose_service_smoke, "command", engine)
    with pytest.raises(RuntimeError, match="before migration"):
        compose_service_smoke.start_services(["docker", "compose"], {}, build=False)


def test_smoke_environment_isolates_images_and_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGIMEX_IMAGE_TAG", "production")
    pinned = "registry.example.org/regimex-api@sha256:" + "a" * 64
    monkeypatch.setenv("REGIMEX_API_IMAGE", pinned)
    monkeypatch.setenv("REGIMEX_S3_PREFIX", "test-bucket/base")
    monkeypatch.setenv("REGIMEX_S3_BUCKET", "test-bucket")
    monkeypatch.setenv("REGIMEX_ANALYSIS_REPLICAS", "32")
    monkeypatch.setenv("COMPOSE_PROFILES", "ops")
    monkeypatch.setenv("DOCKER_CONTEXT", "ci")

    environment = compose_service_smoke.smoke_environment("mine", build=True, s3=True)
    assert environment["REGIMEX_IMAGE_TAG"] == "mine"
    assert "REGIMEX_API_IMAGE" not in environment
    assert environment["REGIMEX_S3_PREFIX"] == "test-bucket/base/mine"
    assert environment["REGIMEX_S3_BUCKET"] == "test-bucket"
    assert environment["DOCKER_CONTEXT"] == "ci"
    assert "COMPOSE_PROFILES" not in environment
    assert "REGIMEX_ANALYSIS_REPLICAS" not in environment

    local = compose_service_smoke.smoke_environment("mine", build=False, s3=False)
    assert local["REGIMEX_IMAGE_TAG"] == "production"
    assert local["REGIMEX_API_IMAGE"] == pinned
    assert "REGIMEX_S3_BUCKET" not in local


def test_smoke_uses_the_release_file_over_host_image_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pins = {
        "REGIMEX_API_IMAGE": "ghcr.io/owner/service-api@sha256:" + "a" * 64,
        "REGIMEX_WORKER_IMAGE": "ghcr.io/owner/service-cpu@sha256:" + "b" * 64,
        "REGIMEX_OPS_IMAGE": "ghcr.io/owner/service-ops@sha256:" + "c" * 64,
    }
    release = tmp_path / "images.env"
    release.write_text("\n".join(f"{key}={value}" for key, value in pins.items()))
    for key in pins:
        monkeypatch.setenv(key, "old:local")

    env = compose_service_smoke.smoke_environment("test", build=False, s3=False, images_env=release)
    assert {key: env[key] for key in pins} == pins


@pytest.mark.parametrize("mistake", ["missing", "duplicate", "foreign", "floating", "expansion"])
def test_release_image_settings_reject_an_inexact_installation(
    tmp_path: Path, mistake: str
) -> None:
    pin = "ghcr.io/owner/service@sha256:" + "a" * 64
    lines = [f"{name}={pin}" for name in compose_service_smoke.IMAGE_VARIABLES]
    if mistake == "missing":
        lines.pop()
    elif mistake == "duplicate":
        lines.append(lines[0])
    elif mistake == "foreign":
        lines.append("COMPOSE_PROJECT_NAME=production")
    elif mistake == "floating":
        lines[0] = "REGIMEX_API_IMAGE=ghcr.io/owner/service:latest"
    else:
        lines[0] = f"REGIMEX_API_IMAGE=${{HOST_IMAGE}}@sha256:{'a' * 64}"
    release = tmp_path / "images.env"
    release.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="release image"):
        compose_service_smoke.release_image_pins(release)


def test_failed_worker_probe_history_distinguishes_timeout_without_exposing_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe_log = [
        {"ExitCode": 0, "Output": ""},
        {"ExitCode": -1, "Output": "Health check exceeded timeout (8s): private fixture"},
        {
            "ExitCode": 1,
            "Output": 'private log line\n{"component":"worker","status":"unhealthy"}\n',
        },
        {"ExitCode": 1, "Output": "unrecognized private fixture"},
    ]
    container_id = "b5" * 32

    def engine(
        arguments: list[str], environment: dict[str, str], *, required: bool = True
    ) -> subprocess.CompletedProcess[bytes]:
        assert arguments == [
            "docker",
            "inspect",
            "--type",
            "container",
            "--format",
            "{{json .State.Health.Log}}",
            container_id,
        ]
        return subprocess.CompletedProcess(arguments, 0, json.dumps(probe_log).encode(), b"")

    monkeypatch.setattr(compose_service_smoke, "command", engine)
    assert compose_service_smoke.worker_probe_history("docker", container_id, {}) == [
        {"exit_code": 0, "reason": "healthy"},
        {"exit_code": -1, "reason": "timed_out"},
        {"exit_code": 1, "reason": "worker_unhealthy"},
        {"exit_code": 1, "reason": "probe_error"},
    ]


def test_partial_build_removes_only_its_own_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    removed = []

    def engine(
        arguments: list[str], environment: dict[str, str], *, required: bool = True
    ) -> subprocess.CompletedProcess[bytes]:
        if arguments[2] == "ls":
            return subprocess.CompletedProcess(
                arguments, 0, b"regimex-api:mine\nregimex-api:production\npostgres:16\n", b""
            )
        assert arguments[1:3] == ["image", "rm"]
        removed.extend(arguments[3:])
        return subprocess.CompletedProcess(arguments, 0, b"", b"")

    monkeypatch.setattr(compose_service_smoke, "command", engine)
    compose_service_smoke.remove_smoke_images("docker", "mine", {})
    assert removed == ["regimex-api:mine"]


def test_mounted_secrets_work_with_private_host_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("openssl") is None:
        pytest.skip("openssl is required to prepare the test certificates")
    mounts = tmp_path / "secrets"
    credentials = tmp_path / "provider.credentials"
    credentials.write_text("private fixture")
    provider_ca = tmp_path / "provider.crt"
    provider_ca.write_text("public fixture")
    previous = os.umask(0o077)
    try:
        ca = compose_service_smoke.prepare_secrets(
            mounts, s3_credentials=credentials, s3_ca=provider_ca
        )
    finally:
        os.umask(previous)

    assert ca.read_bytes() == (mounts / "api.crt").read_bytes()
    assert (mounts / "s3-ca.crt").read_text() == provider_ca.read_text()
    for name in ("api.crt", "api-ca.crt", "s3-ca.crt"):
        assert stat.S_IMODE((mounts / name).stat().st_mode) == 0o444
    private_files = {
        "s3-credentials",
        "database-password",
        "application-password",
        "database-dsn",
        "api.key",
    }
    for name in private_files:
        assert stat.S_IMODE((mounts / name).stat().st_mode) == 0o600

    commands: list[list[str]] = []

    def engine(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[bytes]:
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, b"postgres:fixture\n", b"")

    monkeypatch.setattr(compose_service_smoke, "command", engine)
    compose_service_smoke.assign_secret_owners(
        ["docker", "compose"], {"REGIMEX_SECRETS_DIR": str(mounts)}
    )
    get_image, assign = commands
    assert get_image[-3:] == ["config", "--images", "postgres"]
    assert {arg for arg in assign if arg.endswith(":rw")} == {
        f"{mounts / name}:/tmp/{name}:rw" for name in private_files
    }
    assert assign[assign.index("--cap-add") + 1] == "CHOWN"
    assert assign[assign.index("--network") + 1] == "none"
    assert assign[assign.index("-ec") + 1].splitlines() == [
        "chown 999:999 database-password application-password",
        'chown 10001:10001 "$@"',
    ]
    assert set(assign[assign.index("chown-smoke-secrets") + 1 :]) == {
        "s3-credentials",
        "database-dsn",
        "api.key",
    }


def test_release_tcn_requires_the_pinned_manifest_and_architecture(tmp_path: Path) -> None:
    name = "models/tcn/manifest.json"
    manifest = tmp_path / name
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"architecture_id": "tcn", "model_version_id": "saved-tcn"}))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    checksums = tmp_path / "SHA256SUMS"
    entry = f"{digest}  {name}\n"
    checksums.write_text(entry)
    assert compose_service_smoke.release_tcn_model(tmp_path) == {
        "model_version_id": "saved-tcn",
        "bundle_sha256": digest,
    }
    manifest.write_text(json.dumps({"architecture_id": "baseline", "model_version_id": "other"}))
    with pytest.raises(ValueError, match="SHA256SUMS"):
        compose_service_smoke.release_tcn_model(tmp_path)
    checksum = f"{hashlib.sha256(manifest.read_bytes()).hexdigest()}  {name}\n"
    checksums.write_text(checksum + checksum)
    with pytest.raises(ValueError, match="exactly once"):
        compose_service_smoke.release_tcn_model(tmp_path)
    checksums.write_text(checksum)
    with pytest.raises(ValueError, match="must contain a TCN"):
        compose_service_smoke.release_tcn_model(tmp_path)


@pytest.mark.parametrize("timeout", [False, True])
def test_command_failure_keeps_credentials_and_paths_out_of_diagnostics(
    monkeypatch: pytest.MonkeyPatch, timeout: bool
) -> None:
    def fail(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if timeout:
            raise subprocess.TimeoutExpired(arguments, 1800, stderr=b"private output")
        return subprocess.CompletedProcess(arguments, 1, b"private token", b"private output")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError) as caught:
        compose_service_smoke.command(
            ["docker", "compose", "run", "ops", "cat", "/private/credentials"],
            {"AWS_SECRET_ACCESS_KEY": "private fixture"},
        )
    assert str(caught.value) == "Compose command category=run service=ops " + (
        "timed_out" if timeout else "exit_code=1"
    )


def test_volume_copy_failure_reports_only_its_category_and_requested_services(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            arguments,
            1,
            b"",
            b"Error response from daemon: failed to mkdir "
            b"/var/lib/docker/volumes/private/_data/private: file exists",
        )

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError) as caught:
        compose_service_smoke.command(["docker", "compose", "--profile", "ops", "up", "api"], {})
    assert (
        str(caught.value)
        == "Compose command category=up service=api exit_code=1 reason=volume_copy_conflict"
    )
