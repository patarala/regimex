"""HTTP boundary checks and owner isolation against disposable PostgreSQL."""

import hashlib
import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Never, cast
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from support.postgres import Postgres

pytest.importorskip("fastapi", reason="install the service extra")
psycopg = pytest.importorskip("psycopg", reason="install the service extra")

from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb
from pydantic import JsonValue, ValidationError
from support.experiments import with_boolean_step

from regimex import exports
from regimex.api import create_app
from regimex.application.service import AnalysisResult, AnalysisService, PredictionSequence
from regimex.directions import AnalysisConfig, DirectionInterval, summarize_interval
from regimex.exports import ExportPayloadV2, ExportV2, seal_export
from regimex.infrastructure import database
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.object_store import LocalObjectStore, ObjectInfo
from regimex.model_registry import ArchitectureRegistry, InferenceRuntime, baseline_descriptor
from regimex.operations import Operation
from regimex.report_contracts import AnalysisReportRecord
from regimex.service_contracts import ModelRecord, NotFound, Principal, Unauthorized
from regimex.storage import json_bytes

EXPORT = Path(__file__).parent / "fixtures" / "experiment-v2.json"
TOKEN = "boundary-test-credential"


def export_fixture() -> ExportV2:
    return ExportV2.model_validate_json(EXPORT.read_bytes())


class _ValidationService:
    """Only validation/health are exercised here; persistence tests use PostgreSQL."""

    def __init__(self, *, integration: bool = False) -> None:
        self.principal = Principal(
            owner_id="boundary-user",
            role="integration" if integration else "user",
            token_id=uuid4(),
            source_namespace="bound-source" if integration else None,
        )

    def authenticate(self, raw_token: str) -> Principal:
        if raw_token != TOKEN:
            raise Unauthorized()
        return self.principal

    def is_ready(self, *, require_model: bool = False) -> bool:
        return not require_model


@pytest.fixture
def boundary_client() -> Iterator[TestClient]:
    # This fixture deliberately has no storage/model methods. Any accidental
    # computation or persistence in /validate makes the test fail immediately.
    service = cast(AnalysisService, _ValidationService())
    with TestClient(create_app(service)) as client:
        yield client


def authorization(token: str = TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize(("workspace_seeds", "expected_neural_seeds"), [(5, 5), (64, 32)])
def test_architecture_catalog_reports_applicable_training_limits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workspace_seeds: int,
    expected_neural_seeds: int,
) -> None:
    from regimex.service_bootstrap import create_service
    from regimex.service_settings import ServiceSettings

    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_OBJECT_ROOT", str(tmp_path / "objects"))
    monkeypatch.setenv("REGIMEX_WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.setenv("REGIMEX_MAX_TRAINING_SEEDS", str(workspace_seeds))
    monkeypatch.setenv("REGIMEX_MAX_TRAINING_EPOCHS", "2")
    monkeypatch.setenv("REGIMEX_MAX_TRAINING_UPDATES", "24")
    service = create_service(ServiceSettings.from_env())
    admin = Principal(owner_id="fixture-admin", role="admin", token_id=uuid4())
    monkeypatch.setattr(service, "authenticate", lambda _: admin)
    with TestClient(create_app(service)) as client:
        catalog = client.get("/api/v1/architectures", headers=authorization())
        detail = client.get("/api/v1/architectures/tcn", headers=authorization())
        old_name = client.get("/api/v1/architectures/persistence", headers=authorization())
    assert catalog.status_code == detail.status_code == 200
    limits = {item["architecture_id"]: item for item in catalog.json()["items"]}
    assert limits["adaptive"]["max_training_seeds"] == 1
    assert limits["adaptive"]["max_training_epochs"] is None
    assert limits["adaptive"]["max_training_updates"] is None
    assert limits["baseline"]["max_training_seeds"] == 1
    assert limits["tcn"]["max_training_seeds"] == expected_neural_seeds
    assert limits["tcn"] == detail.json()
    assert limits["tcn"]["max_training_epochs"] == 2
    assert limits["tcn"]["max_training_updates"] == 24
    assert "persistence" not in limits
    assert old_name.status_code == 404
    assert limits["segment-moe"]["max_training_seeds"] == expected_neural_seeds
    assert limits["segment-moe"]["max_training_epochs"] == 2
    assert limits["segment-moe"]["max_training_updates"] is None
    assert limits["baseline"]["max_training_epochs"] is None
    assert limits["baseline"]["max_training_updates"] is None


def test_routing_errors_share_the_api_error_envelope(boundary_client: TestClient) -> None:
    missing = boundary_client.get("/api/v1/no-such-endpoint")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    method = boundary_client.delete("/api/v1/validate")
    assert method.status_code == 405
    assert method.json()["error"]["code"] == "method_not_allowed"
    assert method.headers["Allow"] == "POST"
    assert all("no-store" in response.headers["Cache-Control"] for response in (missing, method))


def test_validation_uses_strict_json_contract_without_model_or_storage(
    boundary_client: TestClient,
) -> None:
    export = export_fixture()
    response = boundary_client.post(
        "/api/v1/validate",
        json=export.model_dump(mode="json"),
        headers={"Authorization": f"Bearer   {TOKEN}"},
    )
    assert response.status_code == 200
    assert response.json()["content_sha256"] == export.content_sha256
    assert response.json()["instrument_ids"] == ["A/Q"]
    assert response.headers["Cache-Control"] == "private, no-store"


@pytest.mark.parametrize("credential", [None, "Basic abc", "Bearer wrong-token"])
def test_validation_requires_opaque_bearer_authentication(
    boundary_client: TestClient, credential: str | None
) -> None:
    response = boundary_client.post(
        "/api/v1/validate",
        json=export_fixture().model_dump(mode="json"),
        headers={} if credential is None else {"Authorization": credential},
    )
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.json()["error"]["code"] == "unauthorized"


def test_validation_errors_do_not_echo_values_and_do_not_coerce_numbers(
    boundary_client: TestClient,
) -> None:
    value = export_fixture().model_dump(mode="json")
    value["time_grid"]["step_count"] = "2"
    value["external_user_id"] = "must-never-appear-in-error"
    response = boundary_client.post("/api/v1/validate", json=value, headers=authorization())
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_data"
    assert "must-never-appear-in-error" not in response.text
    assert "int_type" in response.text


def test_repeated_row_errors_fit_the_client_diagnostic_budget(boundary_client: TestClient) -> None:
    value = export_fixture().model_dump(mode="json")
    value["observations"] = [
        dict(value["observations"][0], step=i, trade_count=-1) for i in range(1024)
    ]
    value["observations"].extend(export_fixture().model_dump(mode="json")["observations"])
    response = boundary_client.post("/api/v1/validate", json=value, headers=authorization())
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["detail_count"] == 1024
    assert [item["location"][-2:] for item in error["details"]] == [
        [str(i), "trade_count"] for i in range(5)
    ]
    assert len(response.content) < 64 * 1024


@pytest.mark.parametrize("header", ["X-External-User-Id", "X-Owner-Id", "X-Source-Namespace"])
def test_http_caller_cannot_assert_owner_or_source(
    boundary_client: TestClient, header: str
) -> None:
    response = boundary_client.post(
        "/api/v1/validate",
        json=export_fixture().model_dump(mode="json"),
        headers={**authorization(), header: "another-owner"},
    )
    assert response.status_code == 403


def test_integration_validation_requires_credential_source_scope() -> None:
    service = cast(AnalysisService, _ValidationService(integration=True))
    with TestClient(create_app(service)) as client:
        response = client.post(
            "/api/v1/validate",
            json=export_fixture().model_dump(mode="json"),
            headers=authorization(),
        )
    assert response.status_code == 403


def test_liveness_database_readiness_and_deployment_configuration_are_distinct(
    boundary_client: TestClient,
) -> None:
    assert boundary_client.get("/health/live").json() == {"status": "alive"}
    assert boundary_client.get("/health/ready").status_code == 200
    configured = boundary_client.get("/health/models")
    assert configured.status_code == 503
    assert configured.json() == {
        "deployment_configured": False,
        "worker_capability": "not_probed",
    }


@pytest.mark.parametrize(("path", "status"), [("live", 200), ("ready", 200), ("models", 503)])
def test_health_probes_can_check_headers_without_caching_a_status(
    boundary_client: TestClient, path: str, status: int
) -> None:
    response = boundary_client.head(f"/health/{path}")
    assert response.status_code == status and response.content == b""
    assert response.headers["cache-control"] == "no-store"
    assert boundary_client.get(f"/health/{path}").headers["cache-control"] == "no-store"


def test_database_failure_uses_stable_error_without_echoing_connection_details() -> None:
    class Unavailable(_ValidationService):
        def authenticate(self, raw_token: str) -> Principal:
            raise psycopg.OperationalError("connection failed: password=must-not-leak")

    service = cast(AnalysisService, Unavailable())
    with TestClient(create_app(service)) as client:
        response = client.post(
            "/api/v1/validate",
            json=export_fixture().model_dump(mode="json"),
            headers=authorization(),
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "infrastructure_failure"
    assert "must-not-leak" not in response.text
    assert response.headers["Cache-Control"] == "private, no-store"


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Content-Length": str(16 * 1024**2 + 1)}, 413),
        ({"Content-Length": "-1"}, 400),
        ({"Content-Length": "+2"}, 400),
        ({"Content-Length": "0_2"}, 400),
        ({"Content-Length": "not-a-number"}, 400),
        ({"Content-Length": "4"}, 400),
        ({"Content-Encoding": "gzip"}, 415),
    ],
)
def test_intake_rejects_oversize_invalid_lengths_and_encoded_bodies(
    boundary_client: TestClient, headers: dict[str, str], status: int
) -> None:
    response = boundary_client.post("/api/v1/snapshots", content=b"{}", headers=headers)
    assert response.status_code == status
    assert response.headers["Cache-Control"] == "private, no-store"
    assert response.json()["error"]["code"] == (
        "capacity_limit" if status == 413 else "invalid_request"
    )


def test_openapi_describes_real_json_requests_and_resolves_component_references(
    boundary_client: TestClient,
) -> None:
    from regimex import __version__

    schema = boundary_client.get("/openapi.json").json()
    assert schema["info"]["x-regimex-version"] == __version__
    assert schema["info"]["version"] == "3.0"
    assert schema["paths"]["/api/v1/snapshots"]["post"]["requestBody"]["required"] is True
    assert schema["paths"]["/api/v1/analyses"]["post"]["security"] == [{"HTTPBearer": []}]
    for resource, method in (("snapshots", "post"), ("validate", "post"), ("models", "get")):
        validation = schema["paths"][f"/api/v1/{resource}"][method]["responses"]["422"]
        assert validation["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/APIErrorResponse"
        }
    components = schema["components"]["schemas"]
    assert components["APIErrorResponse"]["required"] == ["error"]
    assert "result_version" in components["AnalysisResult"]["required"]

    def check(value: object) -> None:
        if isinstance(value, dict):
            if "$ref" in value:
                reference = value["$ref"]
                assert isinstance(reference, str) and reference.startswith("#/components/schemas/")
                assert reference.rsplit("/", 1)[1] in components
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)

    check(schema)


def test_strict_json_dependency_describes_every_route_using_it() -> None:
    from typing import Annotated

    from fastapi import Depends

    from regimex.contracts import StrictModel
    from regimex.http_json import json_body

    class Batch(StrictModel):
        samples: tuple[int, ...]

    app = create_app(cast(AnalysisService, _ValidationService()))
    Intake = Annotated[Batch, Depends(json_body(Batch))]

    @app.post("/api/v1/batches")
    @app.put("/api/v1/batches/current")
    def count_samples(batch: Intake) -> int:
        return len(batch.samples)

    schema = app.openapi()
    for path, verb in (("/api/v1/batches", "post"), ("/api/v1/batches/current", "put")):
        operation = schema["paths"][path][verb]
        body = operation["requestBody"]
        assert body["required"] is True
        assert body["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/Batch"
        }
        assert "422" in operation["responses"]
    assert schema["components"]["schemas"]["Batch"]["required"] == ["samples"]

    with TestClient(app) as client:
        assert client.post("/api/v1/batches", json={"samples": [1, 2]}).json() == 2
        response = client.put(
            "/api/v1/batches/current",
            content='{"samples":[1],"samples":[2]}',
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422


def test_strict_request_schema_survives_an_intermediate_dependency() -> None:
    from typing import Annotated

    from fastapi import Depends

    from regimex.api_schema import RegimexAPI
    from regimex.contracts import StrictModel
    from regimex.http_json import json_body

    class Batch(StrictModel):
        samples: tuple[int, ...]

    def count_samples(batch: Annotated[Batch, Depends(json_body(Batch))]) -> int:
        return len(batch.samples)

    app = RegimexAPI()

    @app.post("/batches")
    def submit(size: Annotated[int, Depends(count_samples)]) -> int:
        return size

    schema = app.openapi()
    content = schema["paths"]["/batches"]["post"]["requestBody"]["content"]
    assert content["application/json"]["schema"] == {"$ref": "#/components/schemas/Batch"}


def test_request_definitions_cannot_overwrite_an_unrelated_response_schema() -> None:
    from typing import Annotated

    from fastapi import Depends
    from pydantic import create_model

    from regimex.api_schema import RegimexAPI
    from regimex.contracts import StrictModel
    from regimex.http_json import json_body

    class Entry(StrictModel):
        label: str

    class Batch(StrictModel):
        entries: tuple[Entry, ...]

    app = RegimexAPI()

    @app.post("/batches", response_model=create_model("Entry", count=(int, ...)))
    def submit(batch: Annotated[Batch, Depends(json_body(Batch))]) -> dict[str, int]:
        return {"count": len(batch.entries)}

    with pytest.raises(ValueError, match="Entry"):
        app.openapi()
    assert app.openapi_schema is None


def test_api_import_and_openapi_do_not_import_optional_science() -> None:
    script = """
import importlib.abc
import sys
from typing import cast
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = {'numpy','sklearn','torch','threadpoolctl','matplotlib','plotly'}
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Scientific import at API startup: ' + fullname)
sys.meta_path.insert(0, Block())
from regimex import exports
from regimex.api import create_app
from regimex.application.service import AnalysisService
create_app(cast(AnalysisService, object())).openapi()
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


@dataclass
class PersistentAPI:
    repository: DatabaseRepository
    service: AnalysisService
    client: TestClient
    tokens: dict[str, str] = field(repr=False)

    def headers(self, owner: str = "alice") -> dict[str, str]:
        return authorization(self.tokens[owner])


@pytest.fixture
def persistent_api(tmp_path: Path, postgres: Postgres) -> Iterator[PersistentAPI]:
    with postgres.database("regimex_api_") as repository:
        tokens = {
            "alice": repository.create_token("alice", "user"),
            "bob": repository.create_token("bob", "user"),
            "admin": repository.create_token("administrator", "admin"),
            "integration": repository.create_token(
                "source-account", "integration", source_namespace="test-simulator"
            ),
        }
        service = AnalysisService(
            repository,
            LocalObjectStore(
                tmp_path / "objects", max_object_bytes=1024**2, max_total_bytes=16 * 1024**2
            ),
            ArchitectureRegistry((baseline_descriptor(),)),
            tmp_path / "work",
        )
        with repository.queue_app.open(), TestClient(create_app(service)) as client:
            yield PersistentAPI(repository, service, client, tokens)


def register_metadata(api: PersistentAPI, version: str = "http-fixture") -> ModelRecord:
    # These deliberately non-executable records exercise HTTP persistence only.
    # Actual baseline restoration/computation is tested by the service workflow.
    digest = hashlib.sha256(version.encode()).hexdigest()
    record = ModelRecord(
        model_version_id=version,
        architecture_id="baseline",
        bundle_sha256=digest,
        manifest=ObjectInfo(
            key=f"metadata-fixtures/{digest}/manifest.json",
            size_bytes=2,
            sha256=hashlib.sha256(b"{}").hexdigest(),
            version_id=version,
        ),
        members={},
        inference_runtime=InferenceRuntime(),
        inference_policy_sha256=hashlib.sha256(
            json_bytes(InferenceRuntime().model_dump(mode="json"))
        ).hexdigest(),
        created_at=datetime.now(UTC),
    )
    admin = api.repository.authenticate(api.tokens["admin"])
    api.repository.register_model(admin, record)
    return record


def report_metadata_fixture(
    api: PersistentAPI,
    tmp_path: Path,
    *,
    analysis_id: UUID,
    snapshot_id: UUID,
    operation: Operation,
    result: dict[str, JsonValue],
) -> AnalysisReportRecord:
    """Store report metadata for persistence tests; workflow tests exercise rendering."""
    assert operation.model is not None
    export = export_fixture()
    report_path = tmp_path / f"{analysis_id}.html"
    report_path.write_bytes(b"<!doctype html><title>Committed report fixture</title>")
    report_object = api.service.store.put(
        f"reports/{analysis_id}.html",
        report_path,
        expected_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
    )
    return AnalysisReportRecord(
        analysis_id=analysis_id,
        owner_id=operation.owner_id,
        snapshot_id=snapshot_id,
        snapshot_sha256=export.content_sha256,
        source=export.source,
        model=operation.model,
        result_sha256=hashlib.sha256(json_bytes(result)).hexdigest(),
        plotly_version="persistence-fixture",
        object=report_object,
        created_at=datetime.now(UTC),
    )


def upload(api: PersistentAPI, *, owner: str = "alice", suffix: str = "") -> UUID:
    export = export_fixture()
    if suffix:
        value = export.model_dump(mode="json", exclude={"content_sha256"})
        value["source"]["run_id"] += suffix
        value["source"]["snapshot_id"] += suffix
        export = seal_export(ExportPayloadV2.model_validate_json(json.dumps(value)))
    response = api.client.post(
        "/api/v1/snapshots", json=export.model_dump(mode="json"), headers=api.headers(owner)
    )
    assert response.status_code == 201, response.text
    assert "object" not in response.json()
    assert response.headers["Location"].endswith(response.json()["snapshot_id"])
    return UUID(response.json()["snapshot_id"])


def test_real_tokens_revocation_upload_download_and_owner_isolation(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    snapshot_id = upload(api)
    metadata_url = f"/api/v1/snapshots/{snapshot_id}"
    export_url = f"{metadata_url}/export"
    assert api.client.get(metadata_url, headers=api.headers()).status_code == 200
    downloaded = api.client.get(export_url, headers=api.headers())
    assert downloaded.status_code == 200
    assert ExportV2.model_validate_json(downloaded.content) == export_fixture()
    assert "attachment" in downloaded.headers["Content-Disposition"]
    for owner in ("bob", "admin", "integration"):
        assert api.client.get(metadata_url, headers=api.headers(owner)).status_code == 404
        assert api.client.get(export_url, headers=api.headers(owner)).status_code == 404
    identity = api.repository.authenticate(api.tokens["alice"])
    api.repository.revoke_token(identity.token_id)
    assert api.client.get(metadata_url, headers=api.headers()).status_code == 401


def test_snapshot_identity_is_immutable_and_integration_upload_source_is_bound(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    snapshot_id = upload(api)
    assert upload(api) == snapshot_id
    assert upload(api, owner="integration") != snapshot_id
    value = export_fixture().model_dump(mode="json", exclude={"content_sha256"})
    value["producer"]["version"] = "changed"
    changed = seal_export(ExportPayloadV2.model_validate_json(json.dumps(value)))
    response = api.client.post(
        "/api/v1/snapshots", json=changed.model_dump(mode="json"), headers=api.headers()
    )
    assert response.status_code == 409
    value["source"]["source_id"] = "foreign-simulator"
    foreign = seal_export(ExportPayloadV2.model_validate_json(json.dumps(value)))
    response = api.client.post(
        "/api/v1/snapshots",
        json=foreign.model_dump(mode="json"),
        headers=api.headers("integration"),
    )
    assert response.status_code == 403


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_snapshot_download_rejects_lost_or_changed_committed_bytes_without_paths(
    persistent_api: PersistentAPI, damage: str
) -> None:
    api = persistent_api
    snapshot_id = upload(api)
    principal = api.repository.authenticate(api.tokens["alice"])
    snapshot = api.repository.get_snapshot(principal, snapshot_id)
    store = api.service.store
    assert isinstance(store, LocalObjectStore)
    path = store.root / snapshot.object.key
    # Simulate disk loss/corruption outside the adapter, not authorized deletion.
    if damage == "missing":
        path.unlink()
    else:
        path.chmod(0o600)
        path.write_bytes(b"damaged private-file-content")
    response = api.client.get(f"/api/v1/snapshots/{snapshot_id}/export", headers=api.headers())
    assert response.status_code == (503 if damage == "missing" else 409)
    assert response.json()["error"]["code"] == (
        "infrastructure_failure" if damage == "missing" else "incompatible_artifact"
    )
    assert str(store.root) not in response.text
    assert "private-file-content" not in response.text


def test_integration_source_scope_applies_when_credentials_share_an_owner(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    snapshot_id = upload(api, owner="integration")
    other_token = api.repository.create_token(
        "source-account", "integration", source_namespace="another-simulator"
    )
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    response = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id)},
        headers={**api.headers("integration"), "Idempotency-Key": "source-request"},
    )
    assert response.status_code == 202
    analysis = response.json()
    for route in (
        f"/api/v1/snapshots/{snapshot_id}",
        f"/api/v1/snapshots/{snapshot_id}/export",
        analysis["polling_url"],
        analysis["job"]["polling_url"],
        analysis["result_url"],
    ):
        assert api.client.get(route, headers=authorization(other_token)).status_code == 404
    assert (
        api.client.get("/api/v1/analyses", headers=authorization(other_token)).json()["items"] == []
    )
    assert (
        api.client.post(
            analysis["job"]["polling_url"] + "/cancel", headers=authorization(other_token)
        ).status_code
        == 404
    )
    # Matching owner/key alone cannot replay an operation from a different source.
    replay = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id)},
        headers={**authorization(other_token), "Idempotency-Key": "source-request"},
    )
    assert replay.status_code == 404


def test_models_and_architectures_enforce_role_and_publication_visibility(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    record = register_metadata(api)
    assert api.client.get("/api/v1/models", headers=api.headers()).json()["items"] == []
    assert (
        api.client.get(
            "/api/v1/model-versions/resolve",
            params={"model_version_id": record.model_version_id},
            headers=api.headers(),
        ).status_code
        == 404
    )
    assert (
        api.client.get("/api/v1/architectures", headers=api.headers("integration")).status_code
        == 403
    )
    architectures = api.client.get("/api/v1/architectures", headers=api.headers("admin"))
    assert architectures.status_code == 200
    assert architectures.json()["items"][0]["executable"] is None
    admin = api.repository.authenticate(api.tokens["admin"])
    api.repository.activate_model(admin, record.model_version_id, expected_previous=None)
    response = api.client.get("/api/v1/models", headers=api.headers())
    assert response.json()["items"][0]["quality_status"] == "validation_only"
    assert "manifest" not in response.text
    assert "members" not in response.text
    assert api.client.get("/api/v1/models?limit=0", headers=api.headers()).status_code == 422
    assert api.client.get("/api/v1/models?offset=1", headers=api.headers()).json()["items"] == []


def test_model_lookup_preserves_opaque_versions_and_publication_visibility(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    admin = api.repository.authenticate(api.tokens["admin"])
    path = "/api/v1/model-versions/resolve"
    previous = None
    for version in ("/", "..", "desk/東京 + 1", "x%2F?#&=y", "publish"):
        register_metadata(api, version)
        query = {"model_version_id": version}
        assert api.client.get(path, params=query, headers=api.headers()).status_code == 404
        candidate = api.client.get(path, params=query, headers=api.headers("admin"))
        assert candidate.status_code == 200 and candidate.json()["model_version_id"] == version
        api.repository.activate_model(admin, version, expected_previous=previous)
        assert api.client.get(path, params=query, headers=api.headers()).json() == candidate.json()
        previous = version
    active = api.client.get(path, params={"model_version_id": "active"}, headers=api.headers())
    assert active.status_code == 200 and active.json() == candidate.json()
    missing = api.client.get(
        path, params={"model_version_id": "missing/model"}, headers=api.headers()
    )
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"


def test_analysis_model_choices_exclude_unpublished_candidates_even_for_admin(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    first = register_metadata(api, "baseline-published")
    second = register_metadata(api, "tcn-published")
    register_metadata(api, "candidate-private")
    admin = api.repository.authenticate(api.tokens["admin"])
    api.repository.activate_model(admin, first.model_version_id, expected_previous=None)
    api.repository.activate_model(
        admin, second.model_version_id, expected_previous=first.model_version_id
    )
    assert len(api.client.get("/api/v1/models", headers=api.headers("admin")).json()["items"]) == 3
    for owner in ("alice", "admin"):
        pages = [
            api.client.get(
                "/api/v1/models",
                params={"published_only": True, "limit": 1, "offset": offset},
                headers=api.headers(owner),
            ).json()
            for offset in (0, 1, 2)
        ]
        assert [page["items"][0]["model_version_id"] for page in pages[:2]] == [
            first.model_version_id,
            second.model_version_id,
        ]
        assert pages[2]["items"] == []
        assert all(page["active_model_version_id"] == second.model_version_id for page in pages)


def test_saved_snapshot_reruns_keep_new_and_retried_requests_distinct(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    snapshot_id = upload(api)
    first, second = register_metadata(api, "first"), register_metadata(api, "second")
    admin = api.repository.authenticate(api.tokens["admin"])
    api.repository.activate_model(admin, first.model_version_id, expected_previous=None)
    api.repository.activate_model(admin, second.model_version_id, expected_previous="first")
    initial = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id), "model_version_id": "first"},
        headers={**api.headers(), "Idempotency-Key": "original"},
    )
    assert initial.status_code == 202
    body = {"snapshot_id": str(snapshot_id), "model_version_id": "second"}
    headers = {**api.headers(), "Idempotency-Key": "rerun"}
    rerun = api.client.post("/api/v1/analyses", json=body, headers=headers)
    assert rerun.status_code == 202
    assert rerun.json()["analysis_id"] != initial.json()["analysis_id"]
    assert rerun.json()["snapshot_id"] == initial.json()["snapshot_id"]
    assert rerun.json()["job"]["model"]["model_version_id"] == "second"
    assert api.client.post("/api/v1/analyses", json=body, headers=headers).json() == rerun.json()
    assert (
        api.client.post(
            "/api/v1/analyses", json={**body, "model_version_id": "first"}, headers=headers
        ).status_code
        == 409
    )
    assert (
        api.client.post(
            "/api/v1/analyses",
            json=body,
            headers={**api.headers("bob"), "Idempotency-Key": "foreign"},
        ).status_code
        == 404
    )
    other_snapshot = upload(api, suffix="-different")
    api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(other_snapshot)},
        headers={**api.headers(), "Idempotency-Key": "different"},
    )
    matching = api.client.get(
        "/api/v1/analyses",
        params={"snapshot_id": str(snapshot_id), "limit": 1, "offset": 1},
        headers=api.headers(),
    )
    assert matching.status_code == 200
    assert [item["analysis_id"] for item in matching.json()["items"]] == [
        initial.json()["analysis_id"]
    ]
    assert (
        api.client.get(
            "/api/v1/analyses", params={"snapshot_id": str(snapshot_id)}, headers=api.headers("bob")
        ).json()["items"]
        == []
    )
    assert (
        api.client.get("/api/v1/analyses?snapshot_id=wrong", headers=api.headers()).status_code
        == 422
    )


def test_analysis_intake_replay_conflicts_pagination_and_cancellation(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    snapshot_id = upload(api)
    first = register_metadata(api, "first")
    second = register_metadata(api, "second")
    admin = api.repository.authenticate(api.tokens["admin"])
    api.repository.activate_model(admin, first.model_version_id, expected_previous=None)
    headers = {**api.headers(), "Idempotency-Key": "same-request"}
    body = {"snapshot_id": str(snapshot_id)}
    response = api.client.post(
        "/api/v1/analyses", json=body, headers={**headers, "X-Regimex-Command": "analyze"}
    )
    assert response.status_code == 202, response.text
    submitted = response.json()
    assert submitted["job"]["launch_source"] == {"channel": "cli", "command": "regimex analyze"}
    analysis_url = submitted["polling_url"]
    job_url = submitted["job"]["polling_url"]
    assert submitted["job"]["model"]["model_version_id"] == "first"
    assert "attempt_token" not in response.text
    assert "idempotency_key" not in response.text
    api.repository.activate_model(admin, second.model_version_id, expected_previous="first")
    replay = api.client.post("/api/v1/analyses", json=body, headers=headers)
    assert replay.status_code == 202
    assert replay.json() == submitted
    changed = api.client.post(
        "/api/v1/analyses", json={**body, "model_version_id": "second"}, headers=headers
    )
    assert changed.status_code == 409
    assert api.client.post("/api/v1/analyses", json=body, headers=api.headers()).status_code == 422
    assert api.client.get("/api/v1/analyses", headers=api.headers()).json()["items"] == [submitted]
    assert api.client.get("/api/v1/analyses?offset=1", headers=api.headers()).json()["items"] == []
    assert api.client.get("/api/v1/analyses", headers=api.headers("bob")).json()["items"] == []
    for path in (analysis_url, job_url, submitted["result_url"]):
        assert api.client.get(path, headers=api.headers("bob")).status_code == 404
    assert api.client.get(submitted["result_url"], headers=api.headers()).status_code == 409
    assert api.client.post(f"{job_url}/cancel", headers=api.headers("bob")).status_code == 404
    cancelled = api.client.post(f"{job_url}/cancel", headers=api.headers())
    assert cancelled.status_code == 200
    assert cancelled.json()["state"] == "cancelled"
    assert cancelled.json()["launch_source"] == submitted["job"]["launch_source"]
    assert api.client.get(analysis_url, headers=api.headers()).json()["job"]["state"] == "cancelled"


@pytest.mark.parametrize(
    "values", [("submit-training",), ("analyze --token secret",), ("analyze", "analyze")]
)
def test_command_marker_must_be_a_single_name_for_this_endpoint(
    persistent_api: PersistentAPI, values: tuple[str, ...]
) -> None:
    api = persistent_api
    model = register_metadata(api, "published")
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    response = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(upload(api))},
        headers=[
            *api.headers().items(),
            ("Idempotency-Key", "unknown-command"),
            *(("X-Regimex-Command", value) for value in values),
        ],
    )
    assert response.status_code == 202, response.text
    assert response.json()["job"]["launch_source"] == {"channel": "api", "command": None}
    assert "secret" not in response.text


def test_history_search_and_state_filters_expose_safe_experiment_metadata(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    model = register_metadata(api, "history-baseline")
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    accepted = []
    for owner, suffix in (("alice", "-%_needle"), ("alice", "-other"), ("bob", "-%_needle")):
        snapshot_id = upload(api, owner=owner, suffix=suffix)
        response = api.client.post(
            "/api/v1/analyses",
            json={"snapshot_id": str(snapshot_id)},
            headers={**api.headers(owner), "Idempotency-Key": suffix},
        )
        assert response.status_code == 202, response.text
        accepted.append(response.json())
    first = accepted[0]
    assert first["job"]["launch_source"] == {"channel": "api", "command": None}
    assert first["source_id"] == export_fixture().source.source_id
    assert first["run_id"].endswith("-%_needle")
    assert first["source_snapshot_id"].endswith("-%_needle")
    assert first["instrument_ids"] == ["A/Q"]
    assert first["step_count"] == export_fixture().time_grid.step_count
    for text in ("NEEDLE", "%", "_"):
        response = api.client.get(
            "/api/v1/analyses", params={"q": text, "state": "active"}, headers=api.headers()
        )
        assert response.status_code == 200, response.text
        assert response.json()["items"] == [first]
    response = api.client.get(
        "/api/v1/analyses",
        params={"q": "a/q", "state": "queued", "limit": 1, "offset": 1},
        headers=api.headers(),
    )
    assert response.json()["items"] == [first]
    assert (
        api.client.post(first["job"]["polling_url"] + "/cancel", headers=api.headers()).status_code
        == 200
    )
    assert (
        api.client.get(
            "/api/v1/analyses", params={"q": "needle", "state": "active"}, headers=api.headers()
        ).json()["items"]
        == []
    )
    cancelled = api.client.get(
        "/api/v1/analyses", params={"q": "needle", "state": "cancelled"}, headers=api.headers()
    ).json()["items"]
    assert [item["analysis_id"] for item in cancelled] == [first["analysis_id"]]
    for params in ({"q": "x" * 129}, {"q": "\x00"}, {"state": "unknown"}):
        response = api.client.get("/api/v1/analyses", params=params, headers=api.headers())
        assert response.status_code == 422, response.text


def test_same_idempotency_key_is_independent_between_authenticated_owners(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    identities = []
    for owner in ("alice", "bob"):
        snapshot_id = upload(api, owner=owner)
        response = api.client.post(
            "/api/v1/analyses",
            json={"snapshot_id": str(snapshot_id)},
            headers={**api.headers(owner), "Idempotency-Key": "same-key"},
        )
        assert response.status_code == 202
        identities.append(response.json()["analysis_id"])
    assert identities[0] != identities[1]


def analysis_result_fixture(
    export: ExportV2, snapshot_id: UUID, operation: Operation
) -> AnalysisResult:
    assert operation.model is not None
    return AnalysisResult(
        result_version="2.0",
        analysis_id=UUID(operation.resource_id),
        snapshot_id=snapshot_id,
        snapshot_sha256=export.content_sha256,
        source=export.source,
        model=operation.model,
        architecture_id="baseline",
        implementation_version="0.1.0",
        decoder_version="duration-viterbi/1.0",
        analysis_profile_id="http-result-fixture",
        analysis=AnalysisConfig(),
        inference_runtime=InferenceRuntime(),
        class_names=("sideways", "growth", "decline"),
        time_grid=export.time_grid,
        instruments=export.instruments,
        sequences=(
            PredictionSequence(
                instrument_id="A/Q",
                probabilities=((1.0, 0.0, 0.0),) * export.time_grid.step_count,
                intervals=(
                    DirectionInterval(
                        instrument_id="A/Q",
                        start=0,
                        stop=export.time_grid.step_count,
                        direction=None,
                        status="insufficient_data",
                        statistics=summarize_interval(
                            export.observations, 0, export.time_grid.step_count
                        ),
                    ),
                ),
            ),
        ),
    )


@pytest.mark.parametrize(
    "body",
    [b'{"schema_version":"2.1","schema_version":"2.1"}', b'{"value":1e999}', b'{"x":0}'],
)
def test_invalid_upload_has_the_same_diagnostics_as_validation(
    boundary_client: TestClient, body: bytes
) -> None:
    headers = {**authorization(), "Content-Type": "application/json"}
    validation = boundary_client.post("/api/v1/validate", headers=headers, content=body)
    upload = boundary_client.post("/api/v1/snapshots", headers=headers, content=body)
    assert validation.status_code == upload.status_code == 422
    assert validation.json() == upload.json()


def test_http_upload_checks_the_digest_once_and_python_copies_are_revalidated(
    persistent_api: PersistentAPI,
) -> None:
    body = EXPORT.read_bytes()
    copied = ExportV2.model_validate_json(body).model_copy(update={"content_sha256": "0" * 64})
    with patch.object(exports, "_digest_fields", wraps=exports._digest_fields) as digest:
        response = persistent_api.client.post(
            "/api/v1/snapshots",
            headers={**persistent_api.headers(), "Content-Type": "application/json"},
            content=body,
        )
        assert response.status_code == 201, response.text
        digest.assert_called_once()
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        persistent_api.service.create_snapshot(
            persistent_api.service.authenticate(persistent_api.tokens["alice"]), copied
        )
    with pytest.raises(ValidationError, match=r"observations\.0\.step"):
        persistent_api.service.create_snapshot(
            persistent_api.service.authenticate(persistent_api.tokens["alice"]),
            with_boolean_step(ExportV2.model_validate_json(body)),
        )


def test_committed_result_survives_application_recreation_and_download_is_private(
    persistent_api: PersistentAPI, tmp_path: Path
) -> None:
    api = persistent_api
    snapshot_id = upload(api)
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    accepted = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id)},
        headers={**api.headers(), "Idempotency-Key": "result-fixture"},
    ).json()
    operation_id = UUID(accepted["job"]["operation_id"])
    claimed = api.repository.claim_operation(operation_id)
    assert claimed is not None and claimed.attempt_token is not None and claimed.model is not None
    export = export_fixture()
    result = analysis_result_fixture(export, snapshot_id, claimed)
    result_payload = result.model_dump(mode="json")
    result_payload["sequences"][0]["probabilities"][0] = [1, 0, 0]
    assert result_payload["result_version"] == "2.0"
    for previous_shape in (
        {key: value for key, value in result_payload.items() if key != "result_version"},
        {**result_payload, "result_version": "1.0"},
        {
            **result_payload,
            "sequences": [{**sequence, "events": []} for sequence in result_payload["sequences"]],
        },
    ):
        with pytest.raises(ValueError):
            AnalysisResult.model_validate_json(json.dumps(previous_shape))
    report = report_metadata_fixture(
        api,
        tmp_path,
        analysis_id=result.analysis_id,
        snapshot_id=snapshot_id,
        operation=claimed,
        result=result_payload,
    )
    api.repository.complete_analysis(
        operation_id, claimed.attempt_token, result_payload, report=report
    )
    with TestClient(create_app(api.service)) as restarted:
        response = restarted.get(accepted["result_url"], headers=api.headers())
        assert response.status_code == 200
        assert AnalysisResult.model_validate_json(response.content) == result
        assert response.content == json_bytes(result_payload)
        assert response.headers["Cache-Control"] == "private, no-store"
        assert "attachment" in response.headers["Content-Disposition"]
        assert restarted.get(accepted["result_url"], headers=api.headers("bob")).status_code == 404
        replay = restarted.post(
            "/api/v1/analyses",
            json={"snapshot_id": str(snapshot_id)},
            headers={**api.headers(), "Idempotency-Key": "result-fixture"},
        )
        status = restarted.get(accepted["polling_url"], headers=api.headers())
        assert replay.status_code == 202 and status.status_code == 200
        assert replay.json() == status.json()
        assert replay.json()["result_available"] is True
        assert replay.json()["report_available"] is True
        assert (
            restarted.get(accepted["result_url"], headers=api.headers()).content == response.content
        )
        with api.repository.connection() as connection:
            connection.execute(
                "UPDATE regimex_snapshots SET document=jsonb_set(document,'{step_count}',"
                "to_jsonb(%s::integer)) WHERE snapshot_id=%s",
                (result.time_grid.step_count + 1, snapshot_id),
            )
        inconsistent = restarted.get(accepted["result_url"], headers=api.headers())
        assert inconsistent.status_code == 409
        assert inconsistent.json()["error"]["code"] == "incompatible_artifact"


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        ("object_version", "incompatible_artifact"),
        ("null_document", "incompatible_artifact"),
        ("result_index", "conflict"),
    ],
)
def test_invalid_report_metadata_is_private_and_leaves_result_available(
    persistent_api: PersistentAPI, tmp_path: Path, damage: str, error: str
) -> None:
    api = persistent_api
    snapshot_id = upload(api)
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    owner = api.repository.authenticate(api.tokens["alice"])
    accepted = api.service.accept_analysis(owner, snapshot_id, idempotency_key="report-metadata")
    operation_id = accepted.operation.operation_id
    claimed = api.repository.claim_operation(operation_id)
    assert claimed is not None and claimed.attempt_token is not None
    result = analysis_result_fixture(export_fixture(), snapshot_id, claimed)
    payload = result.model_dump(mode="json")
    report = report_metadata_fixture(
        api,
        tmp_path,
        analysis_id=accepted.analysis_id,
        snapshot_id=snapshot_id,
        operation=claimed,
        result=payload,
    )
    api.repository.complete_analysis(operation_id, claimed.attempt_token, payload, report=report)
    with api.repository.connection() as connection:
        if damage == "object_version":
            # A restore can rotate the generation without changing the renderer.
            connection.execute(
                "UPDATE regimex_analysis_reports SET document = document #- '{object,version_id}' "
                "WHERE analysis_id = %s",
                (accepted.analysis_id,),
            )
        else:
            # Exercise persisted damage that normal updates cannot create.
            connection.execute("ALTER TABLE regimex_analysis_reports DISABLE TRIGGER USER")
            if damage == "null_document":
                connection.execute(
                    "UPDATE regimex_analysis_reports SET document='null'::jsonb "
                    "WHERE analysis_id=%s",
                    (accepted.analysis_id,),
                )
            else:
                connection.execute(
                    "UPDATE regimex_analysis_reports SET result_sha256=repeat('0',64) "
                    "WHERE analysis_id=%s",
                    (accepted.analysis_id,),
                )
            connection.execute("ALTER TABLE regimex_analysis_reports ENABLE TRIGGER USER")
    base = f"/api/v1/analyses/{accepted.analysis_id}"
    with patch.object(api.service.store, "read_bytes") as read:
        for path in (base + "/report", base + "/report/preview"):
            assert api.client.get(path, headers=api.headers("bob")).status_code == 404
            response = api.client.get(path, headers=api.headers())
            assert response.status_code == 409
            assert response.json()["error"]["code"] == error
            assert response.headers["Cache-Control"] == "private, no-store"
            assert report.object.key not in response.text
        read.assert_not_called()
    assert api.client.get(base + "/result", headers=api.headers()).content == json_bytes(payload)


def test_old_snapshot_status_recovers_only_a_verified_authorized_result(
    persistent_api: PersistentAPI, tmp_path: Path
) -> None:
    api = persistent_api
    snapshot_id = upload(api)
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    with api.repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_snapshots SET document=document-'instrument_ids'-'step_count' "
            "WHERE snapshot_id=%s",
            (snapshot_id,),
        )
    body = {"snapshot_id": str(snapshot_id)}
    headers = {**api.headers(), "Idempotency-Key": "old-snapshot"}
    queued = api.client.post("/api/v1/analyses", json=body, headers=headers).json()
    assert queued["instrument_ids"] == [] and queued["step_count"] is None
    operation_id = UUID(queued["job"]["operation_id"])
    claimed = api.repository.claim_operation(operation_id)
    assert claimed is not None and claimed.attempt_token is not None
    result = analysis_result_fixture(export_fixture(), snapshot_id, claimed)
    payload = result.model_dump(mode="json")
    report = report_metadata_fixture(
        api,
        tmp_path,
        analysis_id=result.analysis_id,
        snapshot_id=snapshot_id,
        operation=claimed,
        result=payload,
    )
    api.repository.complete_analysis(operation_id, claimed.attempt_token, payload, report=report)
    path = queued["polling_url"]
    with patch.object(
        api.repository, "result_document", wraps=api.repository.result_document
    ) as read:
        assert api.client.get(path, headers=api.headers("bob")).status_code == 404
        history = api.client.get("/api/v1/analyses", headers=api.headers()).json()["items"][0]
        assert history["result_available"] and history["instrument_ids"] == []
        read.assert_not_called()
        detail = api.client.get(path, headers=api.headers()).json()
        assert detail == {
            **history,
            "instrument_ids": ["A/Q"],
            "step_count": result.time_grid.step_count,
        }
        assert api.client.post("/api/v1/analyses", json=body, headers=headers).json() == detail
        read.assert_called_once()
    assert api.client.get(queued["result_url"], headers=api.headers()).content == json_bytes(
        payload
    )
    assert api.client.get(queued["report_url"], headers=api.headers()).status_code == 200
    assert api.client.get("/api/v1/analyses", headers=api.headers()).json()["items"] == [history]


def test_comparison_authorizes_both_saved_analyses_and_serves_offline_html(
    persistent_api: PersistentAPI, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex import exports

    api = persistent_api
    snapshot_id = upload(api)
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    saved = []
    digests = []
    for key in ("first-comparison", "second-comparison"):
        response = api.client.post(
            "/api/v1/analyses",
            json={"snapshot_id": str(snapshot_id)},
            headers={**api.headers(), "Idempotency-Key": key},
        )
        assert response.status_code == 202
        analysis_id = UUID(response.json()["analysis_id"])
        operation = api.repository.claim_operation(analysis_id)
        assert operation is not None and operation.attempt_token is not None
        result = analysis_result_fixture(export_fixture(), snapshot_id, operation)
        payload = result.model_dump(mode="json")
        if key == "second-comparison":
            payload["sequences"][0]["probabilities"][0] = [1, 0, 0]
        report = report_metadata_fixture(
            api,
            tmp_path,
            analysis_id=analysis_id,
            snapshot_id=snapshot_id,
            operation=operation,
            result=payload,
        )
        api.repository.complete_analysis(
            analysis_id, operation.attempt_token, payload, report=report
        )
        saved.append(analysis_id)
        digests.append(report.result_sha256)
    # Both analyses predate stored grid summaries. Comparison must authorize
    # the pair first, then load each saved result once.
    with api.repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_snapshots SET document=document-'instrument_ids'-'step_count' "
            "WHERE snapshot_id=%s",
            (snapshot_id,),
        )
    path = f"/api/v1/analyses/{saved[0]}/comparison"
    with (
        patch.object(exports, "_digest_fields", wraps=exports._digest_fields) as hash_export,
        patch.object(
            api.repository, "result_document", wraps=api.repository.result_document
        ) as read,
    ):
        download = api.client.get(path, params={"other": str(saved[1])}, headers=api.headers())
        hash_export.assert_called_once()
        assert [args[1] for args, _ in read.call_args_list] == saved
    assert download.status_code == 200, download.text
    assert "Analysis comparison" in download.text
    assert all(digest in download.text for digest in digests)
    assert all(str(item) in download.text for item in saved)
    assert download.headers["Content-Type"].startswith("text/html")
    assert download.headers["Cache-Control"] == "private, no-store"
    assert "attachment" in download.headers["Content-Disposition"]
    preview = api.client.get(
        path + "/preview", params={"other": str(saved[1])}, headers=api.headers()
    )
    assert preview.content == download.content
    assert "sandbox allow-scripts allow-downloads" in preview.headers["Content-Security-Policy"]
    assert "Content-Disposition" not in preview.headers
    assert api.client.get(path, params={"other": str(saved[1])}).status_code == 401
    assert (
        api.client.get(path, params={"other": "invalid"}, headers=api.headers()).status_code == 422
    )
    candidates = api.client.get(
        "/api/v1/analyses",
        params={"snapshot_id": str(snapshot_id), "state": "succeeded"},
        headers=api.headers(),
    )
    assert {item["analysis_id"] for item in candidates.json()["items"]} == {
        str(item) for item in saved
    }
    foreign_snapshot = upload(api, owner="bob")
    foreign = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(foreign_snapshot)},
        headers={**api.headers("bob"), "Idempotency-Key": "foreign"},
    ).json()["analysis_id"]
    different = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(upload(api, suffix="-other"))},
        headers={**api.headers(), "Idempotency-Key": "other"},
    ).json()["analysis_id"]
    pending = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id)},
        headers={**api.headers(), "Idempotency-Key": "pending"},
    ).json()["analysis_id"]

    def forbidden_read(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("Invalid or unauthorized comparison read snapshot bytes")

    with monkeypatch.context() as guard:
        guard.setattr(api.service, "read_snapshot", forbidden_read)
        guard.setattr(api.repository, "result_document", forbidden_read)
        for other, owner, status in (
            (saved[1], "bob", 404),
            (foreign, "alice", 404),
            (different, "alice", 409),
            (pending, "alice", 409),
            (saved[0], "alice", 409),
        ):
            response = api.client.get(
                path, params={"other": str(other)}, headers=api.headers(owner)
            )
            assert response.status_code == status, response.text

    with api.repository.connection() as connection:
        connection.execute(
            "UPDATE regimex_analyses SET result=jsonb_set(result::jsonb,'{architecture_id}', "
            "'\"tampered\"'::jsonb)::json WHERE analysis_id=%s",
            (saved[1],),
        )
    corrupted = api.client.get(path, params={"other": str(saved[1])}, headers=api.headers())
    assert corrupted.status_code == 409
    assert corrupted.json()["error"]["code"] == "conflict"
    assert "tampered" not in corrupted.text


def test_status_and_lists_read_metadata_without_loading_large_committed_results(
    persistent_api: PersistentAPI, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = persistent_api
    snapshot_id = upload(api, owner="integration")
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    response = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id)},
        headers={**api.headers("integration"), "Idempotency-Key": "large-result-metadata"},
    )
    assert response.status_code == 202
    accepted = response.json()
    operation_id = UUID(accepted["job"]["operation_id"])
    claimed = api.repository.claim_operation(operation_id)
    assert claimed is not None and claimed.attempt_token is not None and claimed.model is not None
    # This opaque JSON fixture exercises metadata allocation, not inference or
    # result-schema validity. The result-download tests validate that separately.
    export = export_fixture()
    payload: dict[str, JsonValue] = {
        "analysis_id": accepted["analysis_id"],
        "snapshot_id": str(snapshot_id),
        "snapshot_sha256": export.content_sha256,
        "source": export.source.model_dump(mode="json"),
        "model": claimed.model.model_dump(mode="json"),
        "metadata-allocation-fixture": "x" * (2 * 1024**2),
    }
    report = report_metadata_fixture(
        api,
        tmp_path,
        analysis_id=UUID(accepted["analysis_id"]),
        snapshot_id=snapshot_id,
        operation=claimed,
        result=payload,
    )
    api.repository.complete_analysis(operation_id, claimed.attempt_token, payload, report=report)

    def full_result_read(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("A metadata route attempted to load the full JSON result")

    monkeypatch.setattr(api.repository, "_analysis", full_result_read)
    monkeypatch.setattr(api.repository, "result_document", full_result_read)
    replay = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id)},
        headers={**api.headers("integration"), "Idempotency-Key": "large-result-metadata"},
    )
    assert replay.status_code == 202
    assert replay.json()["analysis_id"] == accepted["analysis_id"]
    assert replay.json()["result_available"] is True
    monkeypatch.setattr(api.repository, "get_analysis_internal", full_result_read)
    monkeypatch.setattr(api.repository, "get_analysis", full_result_read)
    for route in (accepted["polling_url"], accepted["job"]["polling_url"]):
        status = api.client.get(route, headers=api.headers("integration"))
        assert status.status_code == 200
        assert len(status.content) < 4096
        assert "metadata-allocation-fixture" not in status.text
    assert (
        api.client.get(accepted["polling_url"], headers=api.headers("integration")).json()[
            "result_available"
        ]
        is True
    )
    listing = api.client.get("/api/v1/analyses", headers=api.headers("integration"))
    assert listing.status_code == 200
    assert len(listing.content) < 4096
    assert len(listing.json()["items"]) == 1
    assert listing.json()["items"][0]["result_available"] is True
    assert "metadata-allocation-fixture" not in listing.text


def test_unsupported_stored_operation_is_private_explicit_and_unchanged(
    persistent_api: PersistentAPI,
) -> None:
    api = persistent_api
    snapshot_id = upload(api, owner="integration")
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    submitted = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id)},
        headers={**api.headers("integration"), "Idempotency-Key": "unsupported-operation"},
    )
    assert submitted.status_code == 202
    payload = submitted.json()
    operation_id = UUID(payload["job"]["operation_id"])
    with api.repository.connection() as connection:
        row = connection.execute(
            "SELECT document FROM regimex_operations WHERE operation_id=%s", (operation_id,)
        ).fetchone()
        assert row is not None
        historical = {**cast(dict[str, JsonValue], row[0]), "version": "1.0"}
        connection.execute(
            "UPDATE regimex_operations SET document=%s WHERE operation_id=%s",
            (psycopg.types.json.Json(historical), operation_id),
        )
    other_source = api.repository.create_token(
        "source-account", "integration", source_namespace="another-simulator"
    )
    other_run = api.repository.authenticate(api.tokens["integration"]).model_copy(
        update={"run_scope": "other-run"}
    )
    with pytest.raises(NotFound):
        api.repository.get_operation(other_run, operation_id)
    for path in (payload["polling_url"], payload["job"]["polling_url"]):
        response = api.client.get(path, headers=api.headers("integration"))
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "unsupported_contract"
        assert response.headers["Cache-Control"] == "private, no-store"
        for headers in (api.headers("alice"), authorization(other_source)):
            assert api.client.get(path, headers=headers).status_code == 404
    cancel = api.client.post(
        payload["job"]["polling_url"] + "/cancel", headers=api.headers("integration")
    )
    assert cancel.status_code == 409
    with api.repository.connection() as connection:
        row = connection.execute(
            "SELECT document FROM regimex_operations WHERE operation_id=%s", (operation_id,)
        ).fetchone()
        assert row == (historical,)


@pytest.mark.parametrize("resource", ["result", "report"])
@pytest.mark.parametrize("version", ["previous", "missing"])
def test_unsupported_saved_result_or_report_is_private_and_unchanged(
    persistent_api: PersistentAPI,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resource: str,
    version: str,
) -> None:
    api = persistent_api
    snapshot_id = upload(api, owner="integration")
    model = register_metadata(api)
    api.repository.activate_model(
        api.repository.authenticate(api.tokens["admin"]),
        model.model_version_id,
        expected_previous=None,
    )
    response = api.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": str(snapshot_id)},
        headers={**api.headers("integration"), "Idempotency-Key": "unsupported-saved-artifact"},
    )
    assert response.status_code == 202
    accepted = response.json()
    analysis_id = UUID(accepted["analysis_id"])
    operation_id = UUID(accepted["job"]["operation_id"])
    claimed = api.repository.claim_operation(operation_id)
    assert claimed is not None and claimed.attempt_token is not None and claimed.model is not None
    export = export_fixture()
    # The version must be rejected before interpreting a historical payload;
    # only the identity fields needed for the atomic persistence fixture remain.
    payload: dict[str, JsonValue] = {
        "analysis_id": str(analysis_id),
        "snapshot_id": str(snapshot_id),
        "snapshot_sha256": export.content_sha256,
        "source": export.source.model_dump(mode="json"),
        "model": claimed.model.model_dump(mode="json"),
    }
    if version == "previous":
        payload["result_version"] = "1.0"
    report = report_metadata_fixture(
        api,
        tmp_path,
        analysis_id=analysis_id,
        snapshot_id=snapshot_id,
        operation=claimed,
        result=payload,
    )

    def encode_historical_fixture(value: object) -> Jsonb:
        if resource == "report" and isinstance(value, dict) and "renderer_version" in value:
            value = dict(value)
            if version == "previous":
                value["renderer_version"] = "analysis-html/1.0"
            else:
                value.pop("renderer_version")
        return Jsonb(value)

    # Seed the former document at insertion, as an older application would have;
    # keep the database's report immutability triggers active for the whole test.
    with monkeypatch.context() as insertion:
        insertion.setattr(database, "Jsonb", encode_historical_fixture)
        api.repository.complete_analysis(
            operation_id, claimed.attempt_token, payload, report=report
        )
    state_query = (
        "SELECT a.result::text,o.document::text,r.document::text "
        "FROM regimex_analyses a JOIN regimex_operations o ON a.operation_id=o.operation_id "
        "JOIN regimex_analysis_reports r ON a.analysis_id=r.analysis_id WHERE a.analysis_id=%s"
    )
    with api.repository.connection() as connection:
        before = connection.execute(state_query, (analysis_id,)).fetchone()
    other_source = api.repository.create_token(
        "source-account", "integration", source_namespace="another-simulator"
    )
    paths = [f"/api/v1/analyses/{analysis_id}/{resource}"]
    if resource == "report":
        paths.append(paths[0] + "/preview")
    for path in paths:
        rejected = api.client.get(path, headers=api.headers("integration"))
        assert rejected.status_code == 409
        assert rejected.json()["error"]["code"] == "unsupported_contract"
        assert rejected.headers["Cache-Control"] == "private, no-store"
        for headers in (api.headers("alice"), authorization(other_source)):
            assert api.client.get(path, headers=headers).status_code == 404
    other_run = api.repository.authenticate(api.tokens["integration"]).model_copy(
        update={"run_scope": "other-run"}
    )
    with pytest.raises(NotFound):
        if resource == "result":
            api.service.get_result(other_run, analysis_id)
        else:
            api.service.read_report(other_run, analysis_id)
    with api.repository.connection() as connection:
        assert connection.execute(state_query, (analysis_id,)).fetchone() == before


def test_validation_rejects_export_too_large_after_canonical_encoding(
    boundary_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = export_fixture()
    raw = export.model_dump_json().encode()
    canonical = json_bytes(export.model_dump(mode="json"))
    assert len(raw) < len(canonical)
    monkeypatch.setattr("regimex.application.service.MAX_INPUT_BYTES", len(raw))
    result = boundary_client.post(
        "/api/v1/validate",
        content=raw,
        headers={**authorization(), "Content-Type": "application/json"},
    )
    assert result.status_code == 413 and result.json()["error"]["code"] == "capacity_limit"


def test_validation_rejects_conflicting_snapshot_digests(boundary_client: TestClient) -> None:
    body = export_fixture().model_dump_json().encode()
    response = boundary_client.post(
        "/api/v1/validate",
        content=b'{"content_sha256":"stale",' + body[1:],
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_data"
