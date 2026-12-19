"""Infrastructure settings fail before connecting or exposing secrets."""

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from regimex.service_settings import ServiceSettings


def test_environment_settings_keep_credentials_private(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "postgresql://user:private-password@localhost/db")
    monkeypatch.setenv("REGIMEX_DATABASE_SCHEMA", "test_service")
    monkeypatch.setenv("REGIMEX_DATABASE_READ_POOL_SIZE", "3")
    monkeypatch.setenv("REGIMEX_API_PROCESSES", "2")
    monkeypatch.setenv("REGIMEX_OBJECT_ROOT", "/tmp/regimex-test-objects")
    monkeypatch.setenv("REGIMEX_HEARTBEAT_SECONDS", "2")
    monkeypatch.setenv("REGIMEX_HTTP_HEADER_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("REGIMEX_HTTP_BODY_TIMEOUT_SECONDS", "20")
    settings = ServiceSettings.from_env()
    assert settings.database_schema == "test_service"
    assert settings.database_read_pool_size == 3
    assert settings.api_processes == 2
    assert settings.object_root == Path("/tmp/regimex-test-objects")
    assert settings.heartbeat_seconds == 2
    assert settings.http_header_timeout_seconds == 5
    assert settings.http_body_timeout_seconds == 20
    assert "private-password" not in repr(settings)
    assert "private-password" not in settings.model_dump_json()


def test_missing_connection_fails_with_useful_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REGIMEX_DATABASE_DSN", raising=False)
    with pytest.raises(ValueError, match="REGIMEX_DATABASE_DSN"):
        ServiceSettings.from_env()


def test_private_database_file_is_bounded_and_not_exposed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("REGIMEX_DATABASE_DSN", raising=False)
    path = tmp_path / "database-dsn"
    path.write_text("postgresql://fixture:private-file-password@localhost/service\n")
    path.chmod(0o600)
    monkeypatch.setenv("REGIMEX_DATABASE_DSN_FILE", str(path))
    settings = ServiceSettings.from_env()
    assert "private-file-password" in settings.database_dsn.get_secret_value()
    assert "private-file-password" not in repr(settings)
    path.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        ServiceSettings.from_env()
    path.chmod(0o600)
    path.write_bytes(b"x" * 8193)
    with pytest.raises(ValueError, match="byte limit"):
        ServiceSettings.from_env()


def test_database_file_and_value_cannot_silently_override_each_other(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=one")
    monkeypatch.setenv("REGIMEX_DATABASE_DSN_FILE", str(tmp_path / "unused"))
    with pytest.raises(ValueError, match="exactly one"):
        ServiceSettings.from_env()


@pytest.mark.parametrize(
    "changes",
    [
        {"database_schema": "public;drop schema public"},
        {"stale_seconds": 20, "heartbeat_seconds": 10},
        {"object_root": Path("objects"), "work_root": Path("objects")},
        {"object_root": Path("objects"), "work_root": Path("objects/work")},
        {"object_root": Path("work/objects"), "work_root": Path("work")},
        {"max_object_bytes": 10, "max_store_bytes": 1},
        {"max_owner_storage_bytes": 0},
        {"max_integration_storage_bytes": 0},
        {"max_integration_storage_bytes": 2**63},
        {"max_owner_storage_bytes": 20, "max_integration_storage_bytes": 10},
        {"public_origin": "http://example.invalid"},
        {"public_origin": "http://127.0.0.1:8000"},
        {"public_origin": "https://example.invalid", "allow_loopback_http": True},
        {"public_origin": "https://example.invalid/private/path"},
        {"session_ttl_seconds": 59},
        {"http_concurrency_limit": 1},
        {"api_processes": 0},
        {"database_read_pool_size": 0},
        {"http_queue_limit": -1},
        {"http_connection_limit": 1},
        {"http_header_timeout_seconds": 0},
        {"http_header_timeout_seconds": 61},
        {"http_body_timeout_seconds": 0},
        {"http_body_timeout_seconds": 301},
        {"max_sessions_per_token": 0},
        {"analysis_time_budget_seconds": 0},
        {"analysis_memory_budget_bytes": 1},
        {"analysis_scratch_budget_bytes": 0},
    ],
)
def test_invalid_settings_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ServiceSettings.model_validate({"database_dsn": SecretStr("dbname=local"), **changes})


def test_analysis_budgets_reach_the_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("procrastinate")
    from regimex.service_bootstrap import create_service

    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_OBJECT_ROOT", str(tmp_path / "objects"))
    monkeypatch.setenv("REGIMEX_WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.setenv("REGIMEX_ANALYSIS_TIME_BUDGET_SECONDS", "17")
    monkeypatch.setenv("REGIMEX_ANALYSIS_MEMORY_BUDGET_BYTES", str(1024**3))
    monkeypatch.setenv("REGIMEX_ANALYSIS_SCRATCH_BUDGET_BYTES", "123456")
    monkeypatch.setenv("REGIMEX_MAX_OWNER_STORAGE_BYTES", "1000000")
    monkeypatch.setenv("REGIMEX_MAX_INTEGRATION_STORAGE_BYTES", "2000000")
    service = create_service(ServiceSettings.from_env())
    assert service.time_budget_seconds == 17
    assert service.memory_budget_bytes == 1024**3
    assert service.scratch_budget_bytes == 123456
    assert service.storage_quotas.max_owner_storage_bytes == 1000000
    assert service.storage_quotas.max_integration_storage_bytes == 2000000


def test_s3_environment_has_explicit_scope_limits_and_external_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_OBJECT_BACKEND", "s3")
    monkeypatch.setenv("REGIMEX_WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.setenv("REGIMEX_S3_ENDPOINT_URL", "https://objects.example.invalid")
    monkeypatch.setenv("REGIMEX_S3_REGION", "us-east-1")
    monkeypatch.setenv("REGIMEX_S3_BUCKET", "private-fixtures")
    monkeypatch.setenv("REGIMEX_S3_PREFIX", "installation-one")
    monkeypatch.setenv("REGIMEX_S3_READ_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sdk-only-private-key")
    settings = ServiceSettings.from_env()
    assert settings.object_backend == "s3" and settings.s3 is not None
    assert settings.s3.lock_root == tmp_path / "work" / "s3-coordination"
    assert settings.s3.read_timeout_seconds == 7
    assert settings.s3.coordination == "local"
    assert "sdk-only-private-key" not in settings.model_dump_json()
    # S3 never reads the local object root. Its coordination directory must leave job
    # inputs outside its own staging tree and avoid the cache's managed entries.
    monkeypatch.setenv("REGIMEX_OBJECT_ROOT", str(settings.work_root))
    for location in (tmp_path, settings.work_root, settings.work_root / "model-cache/staging"):
        monkeypatch.setenv("REGIMEX_S3_LOCK_ROOT", str(location))
        with pytest.raises(ValueError, match="S3 coordination"):
            ServiceSettings.from_env()
    monkeypatch.delenv("REGIMEX_S3_LOCK_ROOT")
    monkeypatch.setenv("REGIMEX_S3_COORDINATION", "postgres")
    assert ServiceSettings.from_env().s3 == settings.s3.model_copy(
        update={"coordination": "postgres"}
    )
    monkeypatch.setenv("REGIMEX_MAX_STORE_BYTES", str(2**63))
    with pytest.raises(ValueError, match="signed 64-bit"):
        ServiceSettings.from_env()
    monkeypatch.setenv("REGIMEX_MAX_STORE_BYTES", str(2**63 - 1))
    assert ServiceSettings.from_env().max_store_bytes == 2**63 - 1
    monkeypatch.setenv("REGIMEX_S3_COORDINATION", "unknown")
    with pytest.raises(ValueError, match="Invalid S3"):
        ServiceSettings.from_env()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("REGIMEX_S3_ALLOW_LOOPBACK_HTTP", "perhaps"),
        ("REGIMEX_S3_READ_TIMEOUT_SECONDS", "many"),
        ("REGIMEX_S3_UNRECOGNIZED", "ignored-setting"),
    ],
)
def test_invalid_s3_environment_does_not_silently_fall_back(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_OBJECT_BACKEND", "s3")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="REGIMEX_S3"):
        ServiceSettings.from_env()


def test_s3_settings_require_the_explicit_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.delenv("REGIMEX_OBJECT_BACKEND", raising=False)
    monkeypatch.setenv("REGIMEX_S3_BUCKET", "unused-bucket")
    with pytest.raises(ValueError, match="REGIMEX_OBJECT_BACKEND=s3"):
        ServiceSettings.from_env()


def test_invalid_s3_endpoint_does_not_echo_embedded_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_OBJECT_BACKEND", "s3")
    monkeypatch.setenv("REGIMEX_S3_ENDPOINT_URL", "https://example-user:private-password@localhost")
    monkeypatch.setenv("REGIMEX_S3_REGION", "us-east-1")
    monkeypatch.setenv("REGIMEX_S3_BUCKET", "private-fixtures")
    monkeypatch.setenv("REGIMEX_S3_PREFIX", "private-installation")
    with pytest.raises(ValueError) as failure:
        ServiceSettings.from_env()
    assert "private-password" not in str(failure.value)


def test_browser_origin_and_session_policy_are_explicit_environment_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_PUBLIC_ORIGIN", "http://127.0.0.1:8000")
    monkeypatch.setenv("REGIMEX_ALLOW_LOOPBACK_HTTP", "true")
    monkeypatch.setenv("REGIMEX_SESSION_TTL_SECONDS", "600")
    monkeypatch.setenv("REGIMEX_MAX_SESSIONS_PER_TOKEN", "3")
    settings = ServiceSettings.from_env()
    assert settings.auth_policy.origin == "http://127.0.0.1:8000"
    assert not settings.auth_policy.secure
    assert settings.auth_policy.session_ttl_seconds == 600
    assert settings.auth_policy.max_sessions_per_token == 3


def test_invalid_browser_transport_option_does_not_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_ALLOW_LOOPBACK_HTTP", "perhaps")
    with pytest.raises(ValueError, match="REGIMEX_ALLOW_LOOPBACK_HTTP"):
        ServiceSettings.from_env()


def test_invalid_public_origin_does_not_echo_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_PUBLIC_ORIGIN", "https://example-user:private-secret@localhost")
    with pytest.raises(ValueError) as failure:
        ServiceSettings.from_env()
    assert "private-secret" not in str(failure.value)


@pytest.mark.parametrize("name", ["WORK_ROOT", "OBJECT_ROOT", "S3_LOCK_ROOT", "S3_CA_BUNDLE"])
def test_blank_explicit_path_cannot_select_current_directory(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=fixture")
    if name.startswith("S3_"):
        monkeypatch.setenv("REGIMEX_OBJECT_BACKEND", "s3")
    monkeypatch.setenv("REGIMEX_" + name, " ")
    with pytest.raises(ValueError, match="REGIMEX_" + name + " requires"):
        ServiceSettings.from_env()


@pytest.mark.parametrize("endpoint", ["https://store\\service", "\x01https://example.test"])
def test_s3_endpoint_rejects_ambiguous_authority(tmp_path: Path, endpoint: str) -> None:
    from regimex.infrastructure.s3_config import S3Config

    with pytest.raises(ValueError, match="origin"):
        S3Config(
            endpoint_url=endpoint,
            region="local",
            bucket="fixture",
            prefix="data",
            lock_root=tmp_path,
        )
