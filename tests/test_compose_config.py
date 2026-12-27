"""Check the storage and access paths after Docker Compose has merged the files."""

import json
import os
import runpy
import shutil
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from regimex.service_settings import ServiceSettings

ROOT = Path(__file__).resolve().parents[1]
STORE_CLIENTS = (
    "api",
    "api-standby",
    "analysis-worker",
    "admin-worker",
    "ops",
)


@pytest.fixture(scope="module")
def compose() -> list[str]:
    for command in (["docker", "compose"], ["docker-compose"]):
        if (
            shutil.which(command[0])
            and subprocess.run([*command, "version"], capture_output=True).returncode == 0
        ):
            return command
    pytest.skip("Docker Compose is required to resolve the deployment")


@pytest.mark.parametrize("s3", [False, True], ids=["local", "s3"])
def test_effective_compose_storage(
    compose: list[str], s3: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = ["-f", "compose.yaml"]
    if s3:
        files.extend(["-f", "compose.s3.yaml"])
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("REGIMEX_", "COMPOSE_"))
    }
    env.update(
        REGIMEX_API_IMAGE="registry.example.org/regimex-api@sha256:" + "a" * 64,
        REGIMEX_WORKER_IMAGE="registry.example.org/regimex-cpu@sha256:" + "b" * 64,
        REGIMEX_OPS_IMAGE="registry.example.org/regimex-ops@sha256:" + "c" * 64,
        REGIMEX_DATABASE_SCHEMA="lab",
        REGIMEX_HTTPS_PORT="12443",
        REGIMEX_ANALYSIS_STOP_SECONDS="36",
        REGIMEX_ADMIN_STOP_SECONDS="37",
        REGIMEX_MAINTENANCE_STOP_SECONDS="38",
        REGIMEX_API_PROCESSES="2",
        REGIMEX_HEARTBEAT_SECONDS="9",
        REGIMEX_STALE_SECONDS="48",
        REGIMEX_MAX_ADMIN_PENDING_PER_OWNER="27",
        REGIMEX_HTTP_CONCURRENCY_LIMIT="6",
        REGIMEX_HTTP_QUEUE_LIMIT="12",
        REGIMEX_HTTP_CONNECTION_LIMIT="20",
        REGIMEX_S3_ENDPOINT_URL="https://store.example.org",
        REGIMEX_S3_BUCKET="experiments",
        REGIMEX_S3_PREFIX="test",
    )
    output = subprocess.check_output(
        [
            *compose,
            "--env-file",
            os.devnull,
            *files,
            "--profile",
            "*",
            "config",
            "--format",
            "json",
        ],
        cwd=ROOT,
        env=env,
    )
    services = json.loads(output)["services"]
    for role in ("api", "api-standby", "migrate", "maintenance-worker"):
        assert services[role]["image"] == env["REGIMEX_API_IMAGE"]
    for role in ("analysis-worker", "admin-worker"):
        assert services[role]["image"] == env["REGIMEX_WORKER_IMAGE"]
    assert services["ops"]["image"] == env["REGIMEX_OPS_IMAGE"]
    api = services["api"]
    assert api["environment"]["REGIMEX_PUBLIC_ORIGIN"] == "https://localhost:12443"
    assert api["environment"]["REGIMEX_HTTP_CONCURRENCY_LIMIT"] == "6"
    assert api["environment"]["REGIMEX_API_PROCESSES"] == "2"
    assert services["api-standby"]["environment"]["REGIMEX_API_PROCESSES"] == "2"
    assert "REGIMEX_API_PROCESSES" not in services["analysis-worker"]["environment"]
    assert api["environment"]["REGIMEX_HTTP_QUEUE_LIMIT"] == "12"
    assert api["environment"]["REGIMEX_HTTP_CONNECTION_LIMIT"] == "20"
    assert str(api["ports"][0]["published"]) == "12443"
    standby = services["api-standby"]
    standby_services = subprocess.check_output(
        [
            *compose,
            "--env-file",
            os.devnull,
            *files,
            "--profile",
            "standby",
            "config",
            "--services",
        ],
        cwd=ROOT,
        env=env,
        text=True,
    )
    assert standby_services.splitlines() == ["api-standby"]
    assert standby["profiles"] == ["standby"]
    assert str(standby["ports"][0]["published"]) != str(api["ports"][0]["published"])
    for field in (
        "environment",
        "secrets",
        "networks",
        "volumes",
        "healthcheck",
        "command",
        "image",
    ):
        assert standby[field] == api[field], field
    for name, seconds in (
        ("analysis-worker", 36),
        ("admin-worker", 37),
        ("maintenance-worker", 38),
    ):
        worker = services[name]
        assert int(worker["command"][-1]) == seconds
        assert worker["command"][-2] == "--stop-timeout-seconds"
        assert worker["stop_grace_period"] == f"{seconds}s"
    migration = services["migrate"]
    assert migration["environment"]["REGIMEX_DATABASE_SCHEMA"] == "lab"
    assert {secret["source"] for secret in migration["secrets"]} == {"database_dsn"}
    assert not migration.get("volumes")
    assert set(migration["networks"]) == {"backend"}

    maintenance = services["maintenance-worker"]
    assert maintenance["environment"]["REGIMEX_DATABASE_SCHEMA"] == "lab"
    assert maintenance["environment"]["REGIMEX_HEARTBEAT_SECONDS"] == "9"
    assert maintenance["environment"]["REGIMEX_STALE_SECONDS"] == "48"
    assert maintenance["environment"]["REGIMEX_MAX_ADMIN_PENDING_PER_OWNER"] == "27"
    assert {secret["source"] for secret in maintenance["secrets"]} == {"database_dsn"}
    assert not maintenance.get("volumes")
    assert set(maintenance["networks"]) == {"backend"}
    assert "REGIMEX_OBJECT_BACKEND" not in maintenance["environment"]
    assert "REGIMEX_OBJECT_ROOT" not in maintenance["environment"]

    # Resolve relative defaults from the image's WORKDIR, inside the writable tmpfs.
    worker_env = {k: v for k, v in maintenance["environment"].items() if v is not None}
    del worker_env["REGIMEX_DATABASE_DSN_FILE"]
    worker_env["REGIMEX_DATABASE_DSN"] = "postgresql://localhost/regimex"
    if "REGIMEX_WORK_ROOT" in worker_env:
        work = Path(worker_env["REGIMEX_WORK_ROOT"])
        if work.is_absolute():
            worker_env["REGIMEX_WORK_ROOT"] = str(tmp_path / work.relative_to("/work"))
    with monkeypatch.context() as context, patch.dict(os.environ, worker_env, clear=True):
        context.chdir(tmp_path)
        assert ServiceSettings.from_env().work_root.resolve().is_relative_to(tmp_path)

    for name in STORE_CLIENTS:
        service = services[name]
        settings = service["environment"]
        assert settings["REGIMEX_DATABASE_SCHEMA"] == "lab"
        assert settings["REGIMEX_OBJECT_BACKEND"] == ("s3" if s3 else "local")
        mounts = {v["target"]: v["source"] for v in service["volumes"] if v["type"] == "volume"}
        secrets = {item["source"] for item in service["secrets"]}
        if s3:
            assert mounts[settings["REGIMEX_S3_LOCK_ROOT"]] == "s3-staging"
            assert "objects" not in mounts.values()
            assert {"s3_credentials", "s3_ca"} <= secrets
        else:
            assert mounts["/data"] == "objects"
            assert {"s3_credentials", "s3_ca"}.isdisjoint(secrets)
        assert ("storage" in service["networks"]) is s3
        if name == "ops":
            assert mounts["/operator-output"] == "operator-output"
        else:
            assert "/operator-output" not in mounts


def test_update_builders_match_compose_image_tags(compose: list[str]) -> None:
    services = json.loads(
        subprocess.check_output(
            [*compose, "-f", "compose.yaml", "--profile", "service", "config", "--format", "json"],
            cwd=ROOT,
            env={k: v for k, v in os.environ.items() if not k.startswith(("REGIMEX_", "COMPOSE_"))},
        )
    )["services"]
    builders = runpy.run_path(str(ROOT / "deploy/update_components.py"))["BUILDERS"]
    assert set(builders) == {"api", "analysis-worker", "maintenance-worker", "admin-worker"}
    for role, builder in builders.items():
        assert services[builder]["build"]["target"] == ("api" if builder == "api" else "worker")
        assert services[role]["image"] == services[builder]["image"]


def test_host_limits_and_application_budgets_are_independent(
    compose: list[str], tmp_path: Path
) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("REGIMEX_", "COMPOSE_"))}
    base = [*compose, "--profile", "*", "-f", "compose.yaml"]

    def services(*args: str) -> dict[str, dict[str, Any]]:
        project: dict[str, dict[str, dict[str, Any]]] = json.loads(
            subprocess.check_output([*base, *args, "config", "--format", "json"], cwd=ROOT, env=env)
        )
        return project["services"]

    for service in services("--env-file", os.devnull).values():
        assert not service.get("cpus") and not service.get("mem_limit")
        assert not service.get("cpuset")

    settings = tmp_path / "host.env"
    settings.write_text(
        "REGIMEX_ANALYSIS_WORKER_CPUS=0.75\nREGIMEX_ANALYSIS_WORKER_MEMORY=3g\n"
        "REGIMEX_ANALYSIS_CPUSET=0\nREGIMEX_WORK_TMPFS_SIZE=2g\n"
        "REGIMEX_MAX_STORE_BYTES=8589934592\nREGIMEX_ADMIN_MEMORY_BUDGET_BYTES=536870912\n"
    )
    override = tmp_path / "host.yaml"
    override.write_text("services:\n  api:\n    cpus: 1.5\n    mem_limit: 768m\n")
    configured = services("--env-file", str(settings), "-f", str(override))
    assert float(configured["api"]["cpus"]) == 1.5
    assert int(configured["api"]["mem_limit"]) == 768 * 1024**2
    worker = configured["analysis-worker"]
    assert float(worker["cpus"]) == 0.75 and int(worker["mem_limit"]) == 3 * 1024**3
    assert worker["cpuset"] == "0"
    for role in STORE_CLIENTS:
        assert configured[role]["environment"]["REGIMEX_MAX_STORE_BYTES"] == "8589934592"
        assert configured[role]["environment"]["REGIMEX_ADMIN_MEMORY_BUDGET_BYTES"] == "536870912"
    assert any("size=2g," in mount for mount in worker["tmpfs"])


def test_cluster_roles_use_external_state_and_share_one_origin(compose: list[str]) -> None:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("REGIMEX_", "COMPOSE_"))
    }
    env.update(
        REGIMEX_PUBLIC_ORIGIN="https://regimex.example.org",
        REGIMEX_S3_ENDPOINT_URL="https://storage.example.org",
        REGIMEX_S3_BUCKET="regimex",
        REGIMEX_S3_PREFIX="primary",
    )
    roles = {
        "api": "api",
        "analysis-worker": "analysis",
        "admin-worker": "training",
        "maintenance-worker": "maintenance",
        "ops": "ops",
        "migrate": "ops",
    }
    output = subprocess.check_output(
        [
            *compose,
            "--env-file",
            os.devnull,
            "-f",
            "compose.yaml",
            "-f",
            "compose.s3.yaml",
            "-f",
            "compose.cluster.yaml",
            "--profile",
            "*",
            "config",
            "--format",
            "json",
        ],
        cwd=ROOT,
        env=env,
    )
    services = json.loads(output)["services"]
    assert set(services) == set(roles)
    for name, service in services.items():
        assert service["profiles"] == [roles[name]]
        assert not service.get("depends_on")
        assert "storage" in service["networks"]
        assert "ports" not in service or name == "api"
        secrets = {secret["source"] for secret in service.get("secrets", [])}
        assert {"database_ca", "database_dsn"} <= secrets
        settings = service["environment"]
        assert settings["PGSSLMODE"] == "verify-full"
        assert settings["PGSSLROOTCERT"] == "/run/secrets/database_ca"
        if name in {"maintenance-worker", "migrate"}:
            assert secrets == {"database_ca", "database_dsn"}
            assert not service.get("volumes")
            assert "REGIMEX_OBJECT_BACKEND" not in settings
        else:
            mounts = {v["target"]: v["source"] for v in service["volumes"]}
            assert mounts["/coordination"] == "node-staging"
            assert {"s3_ca", "s3_credentials"} <= secrets
            assert settings["REGIMEX_OBJECT_BACKEND"] == "s3"
            assert "REGIMEX_S3_COORDINATION" not in settings
            assert settings["REGIMEX_PUBLIC_ORIGIN"] == env["REGIMEX_PUBLIC_ORIGIN"]
