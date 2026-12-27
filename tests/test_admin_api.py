"""Administrative boundary checks and an actual isolated training lifecycle."""

import importlib.util
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast
from uuid import UUID, uuid4

import pytest
from support.postgres import Postgres

pytest.importorskip("fastapi")
pytest.importorskip("psycopg")
pytest.importorskip("alembic")
pytest.importorskip("procrastinate")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx2 import Response
from pydantic import RootModel, SecretStr

from regimex.admin_api import TrainingRunRequest
from regimex.admin_contracts import (
    AdminSpec,
    PublicationSpec,
    ReferenceGenerationSpec,
    RequestFingerprint,
    TrainingSpec,
    catalog_import_id,
)
from regimex.api import create_app
from regimex.api_runs import AdminRunView
from regimex.application.admin_service import AdminService
from regimex.application.benchmark_service import BenchmarkService
from regimex.application.deletion import DeletionService
from regimex.application.service import AnalysisService
from regimex.catalog_api import AutomaticReferenceRequest
from regimex.data_catalog import content_hash
from regimex.directions import DEFAULT_ANALYSIS_PROFILE, AnalysisConfig
from regimex.infrastructure.admin_repository import AdminRepository
from regimex.infrastructure.deletion_repository import DeletionRepository
from regimex.infrastructure.s3_object_store import S3ObjectStore
from regimex.model_registry import ArchitectureRegistry, FixedUpdatePolicy, TrainingPolicy
from regimex.service_bootstrap import create_object_store
from regimex.service_contracts import Principal
from regimex.service_settings import ServiceSettings
from regimex.storage import json_bytes


@pytest.mark.parametrize("fixed", [False, True])
def test_training_intake_and_queue_roundtrip_keep_budget_type(fixed: bool) -> None:
    policy = (
        FixedUpdatePolicy(seeds=(11,), updates=4, validation_updates=(2, 4))
        if fixed
        else TrainingPolicy(optimizer="adamw", seeds=(11,))
    )
    body = TrainingRunRequest(
        dataset_id="development",
        labels_reference_set_id="training-labels",
        validation_reference_set_id="validation-references",
        architecture_id="tcn",
        parameters={},
        policy=policy,
        benchmark_selection_id="reserved",
    )
    parsed = TrainingRunRequest.model_validate_json(body.model_dump_json())
    spec = TrainingSpec.model_validate(
        {**parsed.model_dump(), "model_version_id": "candidate", "build_id": "source-fixture"}
    )
    restored = RootModel[AdminSpec].model_validate_json(spec.model_dump_json()).root
    assert isinstance(restored, TrainingSpec)
    assert type(restored.policy) is type(policy)
    assert restored == spec


def test_optional_timing_preserves_old_retry_and_worker_payloads_when_disabled() -> None:
    from regimex.application.training_candidate import TrainingRequest

    body = {
        "dataset_id": "development",
        "labels_reference_set_id": "labels",
        "validation_reference_set_id": "validation",
        "architecture_id": "tcn",
        "benchmark_selection_id": "reserved",
        "parameters": {},
        "policy": {"optimizer": "adamw", "seeds": [11]},
        "inference_runtime": {"model_cache_budget_bytes": 9007199254740993},
    }

    def parse(**options: bool) -> tuple[TrainingRunRequest, RequestFingerprint]:
        return TrainingRunRequest.model_validate_json(json_bytes({**body, **options})).resolve()

    original, identity = parse()
    assert parse(measure_warm_inference=False) == (original, identity)
    assert "measure_warm_inference" not in original.model_dump()
    old = original.new_candidate()
    assert "measure_warm_inference" not in old.model_dump()
    assert "measure_warm_inference" not in TrainingRequest.for_worker(old, "run").model_dump()
    enabled, changed = parse(measure_warm_inference=True)
    assert identity.sha256 not in (changed.sha256, *changed.previous_hashes)
    saved = RootModel[AdminSpec].model_validate_json(enabled.new_candidate().model_dump_json()).root
    assert isinstance(saved, TrainingSpec)
    worker = TrainingRequest.for_worker(saved, "run")
    assert worker.measure_warm_inference
    assert worker.verification_runtime.model_cache_budget_bytes == 9007199254740993


def test_catalog_imports_keep_the_same_ids_across_upgrades() -> None:
    request = "ab" * 32
    expected = "d7ce9c671b2d36be9eb2fa2f270cfc0180b6651b"
    dataset = catalog_import_id("dataset", owner_id="owner-1", request_sha256=request)
    reference = catalog_import_id("reference", owner_id="owner-1", request_sha256=request)
    assert dataset == f"dataset-{expected}"
    assert reference == f"reference-{expected}"
    assert dataset != catalog_import_id("dataset", owner_id="owner-2", request_sha256=request)
    assert dataset != catalog_import_id("dataset", owner_id="owner-1", request_sha256="ba" * 32)


def test_reference_retries_preserve_published_hashes_and_explicit_profile_fields() -> None:
    body = {"mode": "automatic", "dataset_id": "DATASET_ID", "partition": "train"}
    current = "117093ab9a5e7a8aebdca2158c21666c0f23576a32447c93eb40130eb98f7cee"
    previous_21 = "3c0ea083342ef7253144818651cba2aeeea838828b5867c09a4c945a5298fdef"
    previous = "ce2c48baaaaa4d420bf5c12c0d0787e719a2ce0bba97f8cd79b60faaae19f4ed"

    def fingerprint(**fields: object) -> RequestFingerprint:
        return RequestFingerprint.for_profile_request(
            AutomaticReferenceRequest.model_validate({**body, **fields})
        )

    assert fingerprint() == RequestFingerprint(
        sha256=current, previous_hashes=(previous_21, previous)
    )
    assert fingerprint(analysis={"min_duration": 32}) == fingerprint()
    for explicit in (
        fingerprint(analysis={"version": "2.2"}),
        fingerprint(analysis_profile_id="direction-32/2.2"),
    ):
        assert explicit.sha256 == current
        assert (
            previous not in explicit.previous_hashes and previous_21 not in explicit.previous_hashes
        )
    assert (
        fingerprint(analysis={"version": "2.1"}, analysis_profile_id="direction-32/2.1").sha256
        == previous_21
    )
    changed = fingerprint(analysis={"min_duration": 64})
    assert previous not in (changed.sha256, *changed.previous_hashes)
    exact = fingerprint(analysis_profile_id="direction-32/2.3")
    assert exact == fingerprint(analysis_profile_id="direction-32/2.3", analysis={"version": "2.3"})
    assert exact.sha256 != current
    assert exact.previous_hashes == ()


def test_training_replay_fills_only_an_omitted_profile() -> None:
    body = {
        "dataset_id": "dataset",
        "labels_reference_set_id": "train",
        "validation_reference_set_id": "valid",
        "architecture_id": "baseline",
        "parameters": {"regularization": [1.0]},
        "policy": {"optimizer": "lbfgs", "seeds": [11]},
        "benchmark_selection_id": "bench",
    }
    request = TrainingRunRequest.model_validate_json(json_bytes(body))
    omitted = TrainingRunRequest.model_validate_json(
        json_bytes({**body, "policy": {"optimizer": "lbfgs"}})
    )
    resolved, compatible = omitted.resolve()
    assert resolved.policy == request.policy
    assert compatible.sha256 == request.resolve()[1].sha256
    historical = RequestFingerprint.for_profile_request(omitted)
    assert {historical.sha256, *historical.previous_hashes} <= set(compatible.previous_hashes)
    explicit_seeds = TrainingRunRequest.model_validate_json(
        json_bytes({**body, "policy": {"optimizer": "lbfgs", "seeds": [11, 23, 47]}})
    )
    assert explicit_seeds.resolve()[0].policy.seeds == (11, 23, 47)
    external = omitted.model_copy(update={"architecture_id": "other-lbfgs"})
    assert external.resolve()[0].policy.seeds == (11, 23, 47)
    original = request.model_dump(mode="json")
    assert "display_name" not in original
    unnamed = TrainingRunRequest.model_validate_json(json_bytes({**body, "display_name": None}))
    assert RequestFingerprint.for_profile_request(
        unnamed
    ) == RequestFingerprint.for_profile_request(request)
    named = TrainingRunRequest.model_validate_json(json_bytes({**body, "display_name": "Trial 1"}))
    assert RequestFingerprint.for_profile_request(named).sha256 == content_hash(
        {**original, "display_name": "Trial 1"}
    )
    previous = tuple(
        content_hash({**original, "analysis_profile_id": f"direction-32/{version}"})
        for version in ("2.1", "2.0")
    )
    assert RequestFingerprint.for_profile_request(request) == RequestFingerprint(
        sha256=content_hash(original), previous_hashes=previous
    )
    changed = TrainingRunRequest.model_validate_json(json_bytes({**body, "parameters": {}}))
    fingerprint = RequestFingerprint.for_profile_request(changed)
    assert not set(previous).intersection((fingerprint.sha256, *fingerprint.previous_hashes))


def test_segment_moe_retries_recognize_original_architecture_and_profile(
    admin_boundary: TestClient,
) -> None:
    request = TrainingRunRequest.model_validate_json(
        json_bytes(
            {
                "dataset_id": "dataset",
                "labels_reference_set_id": "train",
                "validation_reference_set_id": "valid",
                "architecture_id": "segment-moe",
                "parameters": {"hidden_width": 32},
                "policy": {"optimizer": "adamw", "seeds": [11]},
                "benchmark_selection_id": "bench",
            }
        )
    )
    legacy = request.model_copy(update={"architecture_id": "persistence"})
    response = admin_boundary.post(
        "/api/v1/training-runs",
        headers={"Authorization": "Bearer fixture", "Idempotency-Key": "old-architecture"},
        json=legacy.model_dump(mode="json"),
    )
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["location"] == ["architecture_id"]
    assert "segment-moe" in response.text
    resolved, fingerprint = request.resolve()
    assert resolved.architecture_id == "segment-moe"
    assert resolved.resolve() == (resolved, fingerprint)
    assert fingerprint.sha256 == content_hash(resolved.model_dump(mode="json"))
    previous = RequestFingerprint.for_profile_request(legacy)
    assert {previous.sha256, *previous.previous_hashes} <= set(fingerprint.previous_hashes)
    changed = request.model_copy(update={"parameters": {"hidden_width": 64}}).resolve()[1]
    assert previous.sha256 not in (changed.sha256, *changed.previous_hashes)


@pytest.fixture
def admin_boundary() -> Iterator[TestClient]:
    class AuthenticationOnly:
        def authenticate(self, _raw_token: str) -> Principal:
            return Principal(owner_id="admin", role="admin", token_id=uuid4())

    # Invalid HTTP input must be rejected before application or persistence calls.
    application = create_app(
        cast(AnalysisService, AuthenticationOnly()),
        admin_service=cast(AdminService, object()),
        benchmark_service=cast(BenchmarkService, object()),
    )
    with TestClient(application) as client:
        yield client


@pytest.mark.parametrize("value", [0, 1, None, "false", "true"])
def test_warm_timing_requires_a_json_boolean(admin_boundary: TestClient, value: object) -> None:
    response = admin_boundary.post(
        "/api/v1/training-runs",
        headers={"Authorization": "Bearer fixture", "Idempotency-Key": "invalid-timing"},
        json={
            "dataset_id": "development",
            "labels_reference_set_id": "labels",
            "validation_reference_set_id": "validation",
            "architecture_id": "tcn",
            "benchmark_selection_id": "reserved",
            "parameters": {},
            "policy": {"optimizer": "adamw"},
            "measure_warm_inference": value,
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["location"] == ["measure_warm_inference"]


@pytest.mark.parametrize(
    ("policy", "location", "message"),
    [
        ({"optimizer": "lbfgs", "seeds": [11, -1]}, ["policy", "seeds", "1"], "equal to 0"),
        ({"optimizer": "extra_trees", "seeds": [-1]}, ["policy", "seeds", "0"], "equal to 0"),
        ({"updates": 2, "validation_updates": [1]}, ["policy"], "end at the budget"),
        ({"budget": "fit", "optimizer": "adamw"}, ["policy", "optimizer"], "extra_trees"),
        ({"budget": "updates", "updates": 2}, ["policy", "validation_updates"], "required"),
        ({"budget": "other"}, ["policy"], "budget must be"),
    ],
)
def test_training_policy_errors_identify_only_the_submitted_budget(
    admin_boundary: TestClient, policy: dict[str, object], location: list[str], message: str
) -> None:
    response = admin_boundary.post(
        "/api/v1/training-runs",
        headers={"Authorization": "Bearer fixture", "Idempotency-Key": "invalid-policy"},
        json={
            "dataset_id": "dataset",
            "labels_reference_set_id": "train",
            "validation_reference_set_id": "valid",
            "architecture_id": "baseline",
            "parameters": {},
            "policy": policy,
            "benchmark_selection_id": "benchmark",
        },
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_data"
    (detail,) = error["details"]
    assert detail["location"] == location
    assert message in detail["message"]


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/api/v1/models/publish", {"evaluation_run_id": str(uuid4())}),
        (
            "POST",
            "/api/v1/models/publish?model_version_id={identifier}",
            {"evaluation_run_id": str(uuid4())},
        ),
        (
            "POST",
            "/api/v1/models/publish?model_version_id=desk%00north",
            {"evaluation_run_id": str(uuid4())},
        ),
        ("GET", "/api/v1/catalog/datasets?dataset_id={identifier}", None),
        ("GET", "/api/v1/training-options/benchmarks?dataset_id={identifier}", None),
        ("GET", "/api/v1/training-options/benchmarks?dataset_id=desk%00north", None),
        ("GET", "/api/v1/catalog/reference-sets/annotations?reference_set_id={identifier}", None),
        ("POST", "/api/v1/benchmarks/open?benchmark_id={identifier}", None),
        ("GET", "/api/v1/benchmarks?benchmark_id=desk%00north", None),
        (
            "POST",
            "/api/v1/benchmarks",
            {"benchmark_id": "desk\x00north", "dataset_id": "dataset", "reference_set_id": "set"},
        ),
        ("GET", "/api/v1/metrics?model_version_id={identifier}", None),
        ("GET", "/api/v1/model-versions/resolve", None),
        ("GET", "/api/v1/model-versions/resolve?model_version_id={identifier}", None),
        ("GET", "/api/v1/model-versions/resolve?model_version_id=desk%00north", None),
        ("GET", "/api/v1/reference-sets?dataset_id=desk%00north", None),
        ("GET", "/api/v1/training-runs?q={identifier}", None),
        ("GET", "/api/v1/training-runs?q=desk%00north", None),
    ],
)
def test_invalid_resource_identifiers_fail_at_http_boundary_before_application_calls(
    admin_boundary: TestClient, method: str, path: str, body: dict[str, str] | None
) -> None:
    response = admin_boundary.request(
        method,
        path.format(identifier="x" * 129),
        json=body,
        headers={"Authorization": "Bearer fixture", "Idempotency-Key": "invalid-identifier"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_data"
    assert "x" * 129 not in response.text


def test_model_versions_are_no_longer_routed_by_path(admin_boundary: TestClient) -> None:
    headers = {"Authorization": "Bearer fixture", "Idempotency-Key": "old-route"}
    for version in ("candidate", "active"):
        lookup = admin_boundary.get(f"/api/v1/models/{version}", headers=headers)
        publication = admin_boundary.post(
            f"/api/v1/models/{version}/publish",
            json={"evaluation_run_id": str(uuid4())},
            headers=headers,
        )
        for response in (lookup, publication):
            assert response.status_code == 404
            assert response.json()["error"]["code"] == "not_found"
    # "publish" remains a valid version name, but this URL only accepts publication.
    method = admin_boundary.get("/api/v1/models/publish", headers=headers)
    assert method.status_code == 405 and method.headers["Allow"] == "POST"


def test_scientific_intake_rejects_duplicate_snapshots_and_active_model_alias(
    admin_boundary: TestClient,
) -> None:
    from test_data_catalog import annotations, snapshot

    snapshot_id = str(uuid4())
    document = annotations(snapshot(1), human=True)
    entry = {"snapshot_id": snapshot_id, "annotation": document.model_dump(mode="json")}
    review = {
        "dataset_id": "dataset",
        "reviewer": document.reviewer,
        "blind_review": True,
        "independent": True,
        "annotations": [entry, entry],
    }
    requests = (
        (
            "datasets",
            {
                "mode": "snapshots",
                "members": [
                    {"snapshot_id": snapshot_id, "partition": partition}
                    for partition in ("train", "validation", "test")
                ],
            },
            "members",
        ),
        ("reference-sets", {**review, "mode": "human_import", "partition": "train"}, "annotations"),
        ("benchmarks/reference-sets", review, "annotations"),
        (
            "evaluations",
            {"model_version_id": "active", "dataset_id": "dataset", "reference_set_id": "set"},
            "model_version_id",
        ),
        (
            "models/publish?model_version_id=active",
            {"evaluation_run_id": str(uuid4())},
            "model_version_id",
        ),
    )
    for route, body, field in requests:
        response = admin_boundary.post(
            f"/api/v1/{route}",
            json=body,
            headers={"Authorization": "Bearer fixture", "Idempotency-Key": "invalid-request"},
        )
        assert response.status_code == 422, route
        error = response.json()["error"]
        assert error["code"] == "invalid_data"
        assert any(item["location"][-1] == field for item in error["details"]), route


def test_a_new_method_on_an_existing_path_is_not_delegated_automatically() -> None:
    from regimex.integration_api import install_delegated_routes

    app = FastAPI()

    def normal_view() -> str:
        return "resource"

    app.add_api_route("/api/v1/analyses", normal_view, methods=["GET"])
    app.add_api_route("/api/v1/analyses", normal_view, methods=["DELETE"])
    install_delegated_routes(app)
    paths = app.openapi()["paths"]
    assert set(paths["/api/v1/analyses"]) == {"get", "delete"}
    assert set(paths["/api/v1/integration/analyses"]) == {"get"}


def test_openapi_matches_intake_modes_and_delegated_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.application.integration_access import DELEGATED_OPERATIONS
    from regimex.service_bootstrap import create_app as configured_app

    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "dbname=not_connected")
    monkeypatch.setenv("REGIMEX_OBJECT_ROOT", str(tmp_path / "objects"))
    monkeypatch.setenv("REGIMEX_WORK_ROOT", str(tmp_path / "work"))
    schema = configured_app().openapi()
    paths = schema["paths"]
    group = paths["/api/v1/training-groups/{group_id}"]
    assert set(group) == {"put", "get"}
    for endpoint, model, minimum in (
        (group["put"], "TrainingGroupRequest", 2),
        (paths["/api/v1/training-estimates"]["post"], "TrainingEstimateRequest", 1),
    ):
        body = endpoint["requestBody"]["content"]["application/json"]["schema"]
        assert body == {"$ref": f"#/components/schemas/{model}"}
        runs = schema["components"]["schemas"][model]["properties"]["runs"]
        assert runs["minItems"] == minimum and runs["maxItems"] == 8
        assert runs["items"] == {"$ref": "#/components/schemas/TrainingRunRequest"}
    # Registry IDs are opaque and can contain slashes or names such as "registry".
    for path in paths:
        for name in ("model_version_id", "benchmark_id", "dataset_id", "reference_set_id"):
            assert "{" + name + "}" not in path, path
    for resource, verb, parameter in (
        ("model-versions/resolve", "get", "model_version_id"),
        ("models/publish", "post", "model_version_id"),
        ("catalog/datasets", "get", "dataset_id"),
        ("catalog/datasets/manifest", "get", "dataset_id"),
        ("catalog/reference-sets", "get", "reference_set_id"),
        ("catalog/reference-sets/annotations", "get", "reference_set_id"),
        ("catalog/reference-sets/manifest", "get", "reference_set_id"),
        ("benchmarks", "get", "benchmark_id"),
        ("benchmarks/selection-start", "post", "benchmark_id"),
        ("benchmarks/freeze", "post", "benchmark_id"),
        ("benchmarks/open", "post", "benchmark_id"),
        ("benchmarks/evaluations", "post", "benchmark_id"),
    ):
        operation = paths[f"/api/v1/{resource}"][verb]
        (identifier,) = [p for p in operation["parameters"] if p["name"] == parameter]
        assert identifier["in"] == "query" and identifier["required"] is True
    publication = schema["components"]["schemas"]["PublicationRequest"]
    assert {tuple(choice["required"]) for choice in publication["oneOf"]} == {
        ("evaluation_run_id",),
        ("imported_training_run_id",),
    }
    for resource, imported in (("datasets", "DatasetView"), ("reference-sets", "ReferenceView")):
        responses = paths[f"/api/v1/{resource}"]["post"]["responses"]
        assert "200" not in responses
        for status, model in (("201", imported), ("202", "AdminRunView")):
            assert responses[status]["content"]["application/json"]["schema"] == {
                "$ref": f"#/components/schemas/{model}"
            }

    prefix = "/api/v1/integration/"
    advertised = {
        (verb.upper(), path.removeprefix(prefix))
        for path, verbs in paths.items()
        if path.startswith(prefix)
        for verb in verbs
    }
    shared = {
        (verb, path.removeprefix("/api/v1/"))
        for verb, path in DELEGATED_OPERATIONS
        if not path.endswith("/preview")
    }
    assert advertised == shared | {
        ("POST", "analysis-intake"),
        ("GET", "analyses/{analysis_id}/delivery"),
    }
    assertions = {"X-Regimex-Subject", "X-Regimex-Run-ID"}
    for path, methods in paths.items():
        for operation in methods.values():
            headers = {
                item["name"]: item
                for item in operation.get("parameters", [])
                if item["in"] == "header" and item["name"] in assertions
            }
            assert headers.keys() == (assertions if path.startswith(prefix) else set())
            for header in headers.values():
                assert header["required"] is True
                assert header["schema"]["pattern"] == r"^[A-Za-z0-9._:@-]{1,128}$"
    for base in ("/api/v1", "/api/v1/integration"):
        result = paths[base + "/analyses/{analysis_id}/result"]["get"]["responses"]["200"]
        assert result["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/AnalysisResult"
        }
        receipts = paths[base + "/deletions/{plan_id}"]["post"]["responses"]
        for status in ("200", "202"):
            assert receipts[status]["content"]["application/json"]["schema"] == {
                "$ref": "#/components/schemas/DeletionReceipt"
            }
        for resource in ("report", "comparison"):
            download = paths[base + "/analyses/{analysis_id}/" + resource]["get"]
            assert set(download["responses"]["200"]["content"]) == {"text/html"}


def test_complete_api_factory_and_schemas_do_not_import_scientific_libraries(
    tmp_path: Path,
) -> None:
    code = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'numpy','sklearn','torch','matplotlib','plotly'}:
            raise AssertionError('optional import at API startup: '+fullname)
sys.meta_path.insert(0,Block())
for name in ['admin_api', 'benchmark_api', 'catalog_api', 'deletion_api', 'integration_api']:
    __import__('regimex.' + name)
assert 'regimex.api' not in sys.modules, 'Route modules must not import the application factory'
from regimex.service_bootstrap import create_app
app=create_app()
schema=app.openapi()
assert '/api/v1/catalog/datasets' in schema['paths']
assert '/api/v1/training-runs' in schema['paths']
assert '/api/v1/model-versions/resolve' in schema['paths']
assert '/api/v1/models/publish' in schema['paths']
def check(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key=='$ref' and item.startswith('#/components/schemas/'):
                assert item.rsplit('/',1)[-1] in schema['components']['schemas'],item
            check(item)
    elif isinstance(value,list):
        for item in value: check(item)
check(schema)
assert not {'numpy','sklearn','torch','matplotlib','plotly'} & sys.modules.keys()
for name in ('computation_worker', 'application.admin_worker', 'application.admin_results',
             'application.training_checkpoint', 'application.training_progress'):
    assert 'regimex.' + name not in sys.modules, name
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "REGIMEX_DATABASE_DSN": "dbname=not_connected",
            "REGIMEX_OBJECT_ROOT": str(tmp_path / "objects"),
            "REGIMEX_WORK_ROOT": str(tmp_path / "work"),
        },
        check=True,
        capture_output=True,
        text=True,
    )


def test_s3_api_factory_needs_no_sdk_credentials_or_provider_contact(tmp_path: Path) -> None:
    code = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'boto3','botocore','numpy','sklearn','torch'}:
            raise AssertionError('eager dependency or provider contact: '+fullname)
sys.meta_path.insert(0,Block())
from regimex.service_bootstrap import create_app
app=create_app()
assert '/api/v1/analyses' in app.openapi()['paths']
assert not {'boto3','botocore','numpy','sklearn','torch'} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "REGIMEX_DATABASE_DSN": "dbname=not_connected",
            "REGIMEX_OBJECT_BACKEND": "s3",
            "REGIMEX_S3_ENDPOINT_URL": "https://objects.example.invalid",
            "REGIMEX_S3_REGION": "us-east-1",
            "REGIMEX_S3_BUCKET": "private-fixtures",
            "REGIMEX_S3_PREFIX": "offline-startup",
            "REGIMEX_OBJECT_ROOT": str(tmp_path / "unused-objects"),
            "REGIMEX_WORK_ROOT": str(tmp_path / "work"),
        },
        check=True,
        capture_output=True,
        text=True,
    )


@dataclass
class AdministrativeAPI:
    client: TestClient
    service: AdminService
    analysis: AnalysisService
    benchmark: BenchmarkService
    token: str
    user_token: str

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}", "Idempotency-Key": uuid4().hex}


@pytest.fixture(params=("local", "s3"))
def administrative_api(
    request: pytest.FixtureRequest, tmp_path: Path, postgres: Postgres
) -> Iterator[AdministrativeAPI]:
    from test_object_store_contract import cleanup_owned_test_prefix, s3_configuration

    config = s3_configuration(tmp_path / "coordination") if request.param == "s3" else None
    with postgres.database("regimex_admin_api_") as database:
        settings = ServiceSettings(
            database_dsn=SecretStr(database._dsn),
            database_schema=database.schema,
            object_root=tmp_path / "objects",
            object_backend="s3" if config is not None else "local",
            s3=config,
            work_root=tmp_path / "work",
            max_object_bytes=16 * 1024**2,
            max_store_bytes=64 * 1024**2,
            # A mixed fit trains and calibrates several estimators in one job.
            admin_time_budget_seconds=180,
        )
        objects = create_object_store(settings)
        analysis = AnalysisService(
            database,
            objects,
            ArchitectureRegistry.discover(),
            tmp_path / "work",
            heartbeat_seconds=0.05,
        )
        administration = AdminRepository(database)
        benchmark = BenchmarkService(database, administration, analysis.store, analysis.work_root)
        admin = AdminService(
            analysis,
            administration,
            settings,
            authorize_selection=benchmark.authorize_selection,
            authorize_final_evaluation=benchmark.authorize_final_evaluation,
        )
        token = database.create_token("fixture-administrator", "admin")
        user = database.create_token("fixture-user", "user")
        try:
            with (
                database.serve_reads(max_size=settings.database_read_pool_size),
                TestClient(
                    create_app(
                        analysis,
                        admin_service=admin,
                        benchmark_service=benchmark,
                        deletion_service=DeletionService(
                            DeletionRepository(database), analysis.store
                        ),
                    )
                ) as client,
            ):
                yield AdministrativeAPI(client, admin, analysis, benchmark, token, user)
        finally:
            for root, directories, files in os.walk(tmp_path / "work"):
                Path(root).chmod(0o700)
                for name in directories:
                    (Path(root) / name).chmod(0o700)
                for name in files:
                    (Path(root) / name).chmod(0o600)
            if isinstance(objects, S3ObjectStore):
                cleanup_owned_test_prefix(objects)


@pytest.mark.parametrize("version", ["2.0", "2.1"])
def test_reference_request_replays_the_original_profile_and_operation_after_upgrade(
    administrative_api: AdministrativeAPI, version: Literal["2.0", "2.1"]
) -> None:
    from test_admin_repository import dataset_records

    context = administrative_api
    repository = context.service.repository
    owner = context.analysis.authenticate(context.token)
    dataset, snapshots, bindings = dataset_records("dataset", owner=owner.owner_id)
    for snapshot in snapshots:
        repository.database.add_snapshot(snapshot)
    repository.add_dataset(owner, dataset, bindings=bindings)
    body = {"mode": "automatic", "dataset_id": "dataset", "partition": "train"}
    resolved = AutomaticReferenceRequest.model_validate(
        {**body, "analysis_profile_id": f"direction-32/{version}", "analysis": {"version": version}}
    )
    old_digest = content_hash(resolved.model_dump(mode="json"))
    spec = ReferenceGenerationSpec(
        dataset_id="dataset",
        partition="train",
        reference_set_id="first",
        analysis=AnalysisConfig(version=version),
        analysis_profile_id=resolved.analysis_profile_id,
    )
    original = repository.submit(owner, spec, idempotency_key="same", request_sha256=old_digest)
    headers = {**context.headers, "Idempotency-Key": "same"}
    response = context.client.post("/api/v1/reference-sets", headers=headers, json=body)
    assert response.status_code == 202, response.text
    assert response.json()["run_id"] == str(original.run_id)
    saved = repository.get_run_internal(original.run_id)
    assert saved == original and saved.operation.request_sha256 == old_digest
    # The transactional check must also replay when another submission wins
    # the race after the application's initial lookup.
    assert (
        repository.submit(
            owner,
            spec.model_copy(update={"reference_set_id": "concurrent"}),
            idempotency_key="same",
            request_sha256=RequestFingerprint.for_profile_request(
                AutomaticReferenceRequest.model_validate(body)
            ),
        )
        == original
    )
    changed = {
        **body,
        "analysis_profile_id": "direction-32/" + ("2.1" if version == "2.0" else "2.0"),
    }
    assert (
        context.client.post("/api/v1/reference-sets", headers=headers, json=changed).status_code
        == 409
    )


def test_administrative_intake_is_strict_authenticated_and_bounded(
    administrative_api: AdministrativeAPI,
) -> None:
    context = administrative_api
    body = {"mode": "generate", "plan": {"seed": 991, "experiment_count": 3, "step_count": 64}}
    assert context.client.post("/api/v1/datasets", json=body).status_code == 401
    assert (
        context.client.post(
            "/api/v1/datasets",
            json=body,
            headers={
                "Authorization": f"Bearer {context.user_token}",
                "Idempotency-Key": "user-forbidden",
            },
        ).status_code
        == 403
    )
    assert (
        context.client.post(
            "/api/v1/datasets",
            json={**body, "dataset_id": "caller-owned-id"},
            headers=context.headers,
        ).status_code
        == 422
    )
    assert (
        context.client.post(
            "/api/v1/datasets",
            json={
                "mode": "generate",
                "plan": {"seed": 991, "experiment_count": 3, "step_count": 64, "labeling": {}},
            },
            headers=context.headers,
        ).status_code
        == 422
    )
    oversized = {
        "mode": "generate",
        "plan": {"seed": 992, "experiment_count": 129, "step_count": 64},
    }
    assert (
        context.client.post("/api/v1/datasets", json=oversized, headers=context.headers).status_code
        == 429
    )


def test_training_group_is_atomic_owner_scoped_and_replayable(
    administrative_api: AdministrativeAPI, tmp_path: Path
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import DEFAULT, patch

    from test_admin_repository import principal
    from test_benchmark_service import references, reserved, training

    from regimex.service_contracts import Conflict

    api = administrative_api
    repository = api.service.repository
    owner = principal()
    dataset, _ = reserved(api.benchmark, tmp_path)
    for partition in ("train", "validation"):
        references(api.benchmark, tmp_path, dataset, partition)
    api.benchmark.start_selection(owner, "fresh")
    token = repository.database.create_token(owner.owner_id, "admin")
    headers = {"Authorization": f"Bearer {token}", "X-Regimex-Command": "submit-training"}
    user = {"Authorization": f"Bearer {api.user_token}"}
    path = f"/api/v1/training-groups/{uuid4()}"
    first = training(dataset).model_dump(
        mode="json", exclude={"model_version_id", "build_id", "kind"}
    )
    first["training_runtime"] = {"threads": 1, "time_budget_seconds": 90}
    second = {
        **first,
        "architecture_id": "tcn",
        "parameters": {"channels": 4, "dilations": [1, 2]},
        "policy": {"optimizer": "adamw", "epochs": 2, "seeds": [11], "validation_interval": 1},
        "display_name": "Second",
        "measure_warm_inference": True,
    }
    data = {"runs": [first, second]}
    limits = api.client.get("/api/v1/architectures", headers=headers).json()
    assert limits["max_training_group_size"] == 4
    assert {"baseline", "tcn"} <= set(limits["warm_inference_architectures"])
    assert (
        "warm_inference_architectures"
        not in api.client.get("/api/v1/architectures", headers=user).json()
    )
    assert api.client.put(path, headers=user, json=data).status_code == 403
    assert api.client.get(path, headers=user).status_code == 403
    for invalid in (
        [first],
        [first] * 5,
        [first] * 9,
        [first, {**second, "dataset_id": "other"}],
        [first, {**second, "benchmark_selection_id": "other"}],
        [first, {**second, "parameters": {"not_a_parameter": 0}}],
        [first, {**second, "group": {}}],
    ):
        rejected = api.client.put(path, headers=headers, json={"runs": invalid})
        assert rejected.status_code == 422, rejected.text

    with patch.object(
        repository,
        "_insert_run",
        wraps=repository._insert_run,
        side_effect=(DEFAULT, Conflict("Second version is unavailable.")),
    ) as mocked:
        failure = api.client.put(path, headers=headers, json=data)
        assert failure.status_code == 409, failure.text
        assert mocked.call_count == 2
    assert api.client.get(path, headers=headers).status_code == 404
    assert api.client.get("/api/v1/training-runs", headers=headers).json()["items"] == []

    def send() -> list[str]:
        response = api.client.put(path, headers=headers, json=data)
        assert response.status_code == 202, response.text
        assert response.headers["Location"] == path
        return [row["run_id"] for row in response.json()["items"]]

    with ThreadPoolExecutor(2) as pool:
        submissions = [pool.submit(send) for _ in range(2)]
        left, right = (future.result() for future in submissions)
    assert left == right and len(set(left)) == 2
    assert api.client.get(path, headers=api.headers).status_code == 404
    saved = api.client.get(path, headers=headers).json()
    assert saved["group_id"] == path.split("/")[-1]
    assert [row["run_id"] for row in saved["items"]] == left
    for i, row in enumerate(saved["items"], 1):
        assert row["training"].get("measure_warm_inference", False) is (i == 2)
        assert row["training"]["group"] == {"group_id": saved["group_id"], "position": i, "size": 2}
        assert row["job"]["launch_source"]["command"] == "regimex submit-training"
    for changed in (
        [second, first],
        [first, second, first],
        [first, {**second, "display_name": "New"}],
        [first, {**second, "measure_warm_inference": False}],
    ):
        assert api.client.put(path, headers=headers, json={"runs": changed}).status_code == 409
    other_path = f"/api/v1/training-groups/{uuid4()}"
    full = api.client.put(other_path, headers=headers, json={"runs": [first, second, first]})
    assert full.status_code == 429
    assert api.client.get(other_path, headers=headers).status_code == 404
    assert len(api.client.get("/api/v1/training-runs", headers=headers).json()["items"]) == 2
    with patch.object(api.service, "_check_training", side_effect=AssertionError):
        assert send() == left


def test_training_estimates_match_own_workload_and_exclude_partial_fits(
    administrative_api: AdministrativeAPI, tmp_path: Path
) -> None:
    from test_admin_repository import (
        TRAINING_VERSIONS,
        candidate,
        claim,
        principal,
        training_metrics,
    )
    from test_benchmark_service import references, reserved, training

    from regimex import __version__
    from regimex.training_statistics import TrainingFitStatistics

    api = administrative_api
    repository = api.service.repository
    dataset, _ = reserved(api.benchmark, tmp_path)
    for partition in ("train", "validation"):
        references(api.benchmark, tmp_path, dataset, partition)
    owner = principal()
    api.benchmark.start_selection(owner, "fresh")
    headers = {
        "Authorization": f"Bearer {repository.database.create_token(owner.owner_id, 'admin')}"
    }
    original = training(dataset)
    spec = original.model_copy(
        update={
            "build_id": __version__,
            "training_runtime": original.training_runtime.model_copy(
                update={"time_budget_seconds": 90}
            ),
        }
    )
    for index, seconds in enumerate((5, 50, 8, 1, 120)):
        # A request can wait across a deployment. Only the fitting worker's build counts.
        trial = spec.model_copy(
            update={
                "model_version_id": f"trial-{index}",
                "build_id": "older" if index == 1 else __version__,
            }
        )
        record = repository.submit(owner, trial, idempotency_key=f"fit-{index}")
        repository.complete_training(
            record.run_id,
            claim(repository, record.run_id),
            candidate(trial),
            metrics=training_metrics(trial),
            versions=TRAINING_VERSIONS.model_copy(
                update={"build_id": "older" if index == 4 else __version__}
            ),
            fit_statistics=TrainingFitStatistics(
                fit_seconds=seconds,
                train_rows=100,
                validation_rows=20,
                restored_steps=int(index == 3),
            ),
        )
    run = spec.model_dump(mode="json", exclude={"model_version_id", "build_id", "kind"})
    run["policy"]["seeds"] = [214]
    request = {
        "runs": [
            run,
            {**run, "parameters": {"regularization": [0.1]}},
            {**run, "training_runtime": {**run["training_runtime"], "threads": 2}},
        ]
    }
    path = "/api/v1/training-estimates"
    response = api.client.post(path, headers=headers, json=request)
    assert response.status_code == 200, response.text
    assert response.json()["api_build_id"] == __version__
    estimate, parameters, resources = response.json()["items"]
    assert estimate == {
        "matching_runs": 3,
        "minimum_seconds": 5,
        "median_seconds": 8,
        "maximum_seconds": 50,
    }
    assert parameters == resources
    assert not parameters["matching_runs"] and parameters["median_seconds"] is None
    assert response.json()["other_worker_builds"] == {
        "older": [
            {
                "matching_runs": 1,
                "minimum_seconds": 120,
                "median_seconds": 120,
                "maximum_seconds": 120,
            },
            parameters,
            resources,
        ]
    }
    other = api.client.post(path, headers=api.headers, json=request)
    assert other.json()["items"] == [parameters] * 3
    assert other.json()["other_worker_builds"] == {}
    denied = api.client.post(
        path, headers={"Authorization": f"Bearer {api.user_token}"}, json=request
    )
    assert denied.status_code == 403
    assert len(api.client.get("/api/v1/training-runs", headers=headers).json()["items"]) == 5


def test_training_scores_share_a_verified_summary_without_exposing_the_history(
    administrative_api: AdministrativeAPI, tmp_path: Path
) -> None:
    from test_admin_repository import TRAINING_VERSIONS, candidate, claim, principal
    from test_benchmark_service import references, reserved, training

    from regimex.admin_contracts import TrainingMetrics

    api = administrative_api
    repository = api.service.repository
    dataset, _ = reserved(api.benchmark, tmp_path)
    references(api.benchmark, tmp_path, dataset, "train")
    references(api.benchmark, tmp_path, dataset, "validation")
    owner = principal()
    api.benchmark.start_selection(owner, "fresh")
    token = repository.database.create_token(owner.owner_id, "admin")
    headers = {"Authorization": f"Bearer {token}"}
    spec = training(dataset).model_copy(
        update={
            "architecture_id": "tcn",
            "parameters": {},
            "policy": TrainingPolicy(optimizer="adamw", epochs=1, seeds=(11, 23)),
        }
    )
    run = repository.submit(owner, spec, idempotency_key="repeat")
    path = f"/api/v1/training-runs/{run.run_id}"
    assert api.client.get(path + "/validation-score", headers=headers).status_code == 409
    metrics = TrainingMetrics(
        model_version_id=spec.model_version_id,
        selected_seed=23,
        validation_segment_macro_f1=0.75,
        history={
            "epochs": [
                {"seed": 11, "epoch": 1, "training_loss": 0.9, "validation_segment_macro_f1": 0.25},
                {"seed": 23, "epoch": 1, "training_loss": 0.7, "validation_segment_macro_f1": 0.75},
            ]
        },
    )
    repository.complete_training(
        run.run_id,
        claim(repository, run.run_id),
        candidate(spec),
        metrics=metrics,
        versions=TRAINING_VERSIONS,
    )
    expected = {"count": 2, "minimum": 0.25, "median": 0.5, "maximum": 0.75}
    for endpoint, fields in (
        ("metrics", metrics.model_dump(mode="json")),
        (
            "validation-score",
            {"model_version_id": spec.model_version_id, "validation_segment_macro_f1": 0.75},
        ),
    ):
        url = f"{path}/{endpoint}"
        assert api.client.get(url, headers=api.headers).status_code == 404
        assert api.client.get(url, headers=headers).json() == {**fields, "repeat_summary": expected}
    assert repository.get_training_metrics(owner, run.run_id) == metrics


def test_paired_validation_returns_private_artifact_ids_in_request_order(
    administrative_api: AdministrativeAPI,
    tmp_path: Path,
) -> None:
    from support.evaluation import evaluation
    from test_admin_repository import (
        TRAINING_VERSIONS,
        candidate,
        claim,
        evaluated,
        principal,
        training_metrics,
    )
    from test_benchmark_service import references, reserved, training

    repository = administrative_api.service.repository
    benchmark = administrative_api.benchmark
    dataset, _ = reserved(benchmark, tmp_path)
    references(benchmark, tmp_path, dataset, "train")
    references(benchmark, tmp_path, dataset, "validation")
    original = training(dataset)
    owner = principal()
    benchmark.start_selection(owner, "fresh")
    token = repository.database.create_token(owner.owner_id, "admin")
    other = repository.database.create_token("unrelated-admin", "admin")
    runs, reports = [], []
    for version in ("first", "second"):
        spec = original.model_copy(update={"model_version_id": version})
        run = repository.submit(owner, spec, idempotency_key="train-" + version)
        model = candidate(spec)
        repository.complete_training(
            run.run_id,
            claim(repository, run.run_id),
            model,
            metrics=training_metrics(spec),
            versions=TRAINING_VERSIONS,
        )
        record = evaluated(
            repository,
            dataset,
            model,
            key="evaluate-" + version,
            metrics=evaluation(version),
            reference_set_id=spec.validation_reference_set_id,
        )
        runs.append(str(run.run_id))
        reports.append(str(record.run_id))

    for left, right in ((1, 0), (0, 1)):
        url = f"/api/v1/training-runs/{runs[left]}/validation-comparison?other_run_id={runs[right]}"
        result = administrative_api.client.get(url, headers={"Authorization": f"Bearer {token}"})
        assert result.status_code == 200 and result.json()["status"] == "available"
        assert result.json()["evaluation_ids"] == [reports[left], reports[right]]
        denied = administrative_api.client.get(url, headers={"Authorization": f"Bearer {other}"})
        assert denied.status_code == 404 and all(value not in denied.text for value in reports)


def test_publish_an_evaluated_model_with_a_path_like_version(
    administrative_api: AdministrativeAPI,
) -> None:
    from test_admin_repository import candidate, claim, evaluated, principal, ready_training

    repository = administrative_api.service.repository
    dataset, spec = ready_training(repository)
    owner = principal()
    token = repository.database.create_token(owner.owner_id, "admin")
    version = "../desk/東京 + 1"
    model = candidate(spec).model_copy(update={"model_version_id": version})
    repository.database.register_model(owner, model)
    evaluation = evaluated(repository, dataset, model)
    body = {"evaluation_run_id": str(evaluation.run_id)}
    query = {"model_version_id": version}
    path = "/api/v1/models/publish"
    headers = {"Authorization": f"Bearer {token}", "Idempotency-Key": "publish-by-query"}
    denied = administrative_api.client.post(
        path,
        params=query,
        json=body,
        headers={**headers, "Authorization": f"Bearer {administrative_api.user_token}"},
    )
    assert denied.status_code == 403
    response = administrative_api.client.post(path, params=query, json=body, headers=headers)
    assert response.status_code == 202, response.text
    replay = administrative_api.client.post(path, params=query, json=body, headers=headers)
    assert replay.status_code == 202 and replay.json() == response.json()
    other_owner = administrative_api.client.post(
        path,
        params=query,
        json=body,
        headers={**headers, "Authorization": f"Bearer {administrative_api.token}"},
    )
    assert other_owner.status_code == 404 and response.json()["run_id"] not in other_owner.text
    conflict = administrative_api.client.post(
        path, params={"model_version_id": "different"}, json=body, headers=headers
    )
    assert conflict.status_code == 409
    run = repository.get_run(owner, UUID(response.json()["run_id"]))
    assert isinstance(run.spec, PublicationSpec)
    assert (run.spec.model_version_id, run.spec.evaluation_run_id) == (version, evaluation.run_id)
    repository.complete_publication(run.run_id, claim(repository, run.run_id))
    user = {"Authorization": f"Bearer {administrative_api.user_token}"}
    metrics = administrative_api.client.get("/api/v1/metrics", params=query, headers=user)
    assert metrics.status_code == 200 and metrics.json()["metrics"] == evaluation.metrics
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_evaluation_records SET document=jsonb_set(document::jsonb,"
            "'{metrics,validation_examples}','[\"private-canary\"]')::json WHERE run_id=%s",
            (evaluation.run_id,),
        )
    corrupted = administrative_api.client.get("/api/v1/metrics", params=query, headers=user)
    assert corrupted.status_code == 409 and "private-canary" not in corrupted.text


def test_report_only_evaluation_verifies_private_report_and_pins_public_metrics(
    administrative_api: AdministrativeAPI, tmp_path: Path
) -> None:
    from test_admin_repository import (
        candidate,
        claim,
        evaluated,
        principal,
        ready_training,
        use_report_only_receipt,
    )

    from regimex.service_contracts import Conflict

    service = administrative_api.service
    repository = service.repository
    owner = principal()
    report = {"ratio": 1.0, "offset": -0.0, "count": 2**55 + 1, "validation_examples": ["private"]}
    path = tmp_path / "evaluation.json"
    path.write_bytes(json_bytes(report))
    stored = administrative_api.analysis.store.put(
        "reports/prior.json", path, expected_sha256=content_hash(report)
    )
    dataset, training = ready_training(repository)
    model = candidate(training)
    repository.database.register_model(owner, model)
    evaluation = evaluated(
        repository,
        dataset,
        model,
        report=stored,
        metrics={"ratio": 1.0, "offset": -0.0, "count": 2**55 + 1},
    )
    use_report_only_receipt(repository, evaluation)

    def replace_count(before: int, after: int) -> None:
        with repository.database.connection() as connection:
            connection.execute(
                "UPDATE regimex_evaluation_records SET document=replace(document::text,"
                "%s,%s)::json WHERE run_id=%s",
                (str(before), str(after), evaluation.run_id),
            )

    assert service.read_evaluation_report(owner, evaluation.run_id) == report
    assert service.get_evaluation(owner, evaluation.run_id) == evaluation
    spec = PublicationSpec(
        model_version_id=model.model_version_id, evaluation_run_id=evaluation.run_id
    )
    publication = service.submit_publication(owner, spec, idempotency_key="publish")
    token = claim(repository, publication.run_id)
    replace_count(2**55 + 1, 2**55)
    with pytest.raises(Conflict, match="metrics"):
        service.submit_publication(owner, spec, idempotency_key="recheck")
    with pytest.raises(Conflict, match="approval"):
        repository.complete_publication(publication.run_id, token)
    assert repository.database.get_active_model() is None

    replace_count(2**55, 2**55 + 1)
    repository.complete_publication(publication.run_id, token)
    user = {"Authorization": f"Bearer {administrative_api.user_token}"}
    metrics = administrative_api.client.get("/api/v1/metrics", headers=user)
    assert metrics.status_code == 200 and "private" not in metrics.text
    assert json_bytes(metrics.json()["metrics"]) == json_bytes(evaluation.metrics)
    replace_count(2**55 + 1, 2**55)
    rejected = administrative_api.client.get("/api/v1/metrics", headers=user)
    assert rejected.status_code == 409 and "private" not in rejected.text
    replace_count(2**55, 2**55 + 1)
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_admin_runs SET request=jsonb_set(request::jsonb,"
            "'{approved_metrics_sha256}',to_jsonb(%s::text)) WHERE operation_id=%s",
            ("a" * 64, publication.run_id),
        )
    with pytest.raises(Conflict, match="approved metrics"):
        service.get_metrics(owner)


def test_generation_queues_once_and_uses_server_identity(
    administrative_api: AdministrativeAPI,
) -> None:
    context = administrative_api
    body = {"mode": "generate", "plan": {"seed": 993, "experiment_count": 3, "step_count": 64}}
    headers = context.headers
    first = context.client.post("/api/v1/datasets", json=body, headers=headers)
    assert first.status_code == 202, first.text
    view = AdminRunView.model_validate_json(first.content)
    replay = context.client.post("/api/v1/datasets", json=body, headers=headers)
    assert replay.status_code == 202 and replay.json() == first.json()
    assert view.job.kind == "generation" and view.job.state == "queued"
    assert "attempt_token" not in first.text and "object_key" not in first.text
    polling = context.client.get(view.polling_url, headers=headers)
    assert polling.status_code == 200 and polling.json() == first.json()
    changed = {"mode": "generate", "plan": {"seed": 994, "experiment_count": 3, "step_count": 64}}
    assert context.client.post("/api/v1/datasets", json=changed, headers=headers).status_code == 409
    with context.analysis.repository.connection() as connection:
        assert connection.execute(
            "SELECT task_name,queue_name FROM procrastinate_jobs"
        ).fetchall() == [("regimex.admin", "admin")]


def test_snapshot_dataset_import_binds_the_owner_idempotency_key(
    administrative_api: AdministrativeAPI,
) -> None:
    from test_admin_repository import sources

    context = administrative_api
    snapshots = []
    for item in sources():
        uploaded = context.client.post(
            "/api/v1/snapshots",
            content=item.export.model_dump_json(),
            headers={**context.headers, "Content-Type": "application/json"},
        )
        assert uploaded.status_code == 201, uploaded.text
        snapshots.append(uploaded.json()["snapshot_id"])
    body = {
        "mode": "snapshots",
        "members": [
            {"snapshot_id": snapshot, "partition": partition}
            for snapshot, partition in zip(snapshots, ("train", "validation", "test"), strict=True)
        ],
    }
    headers = context.headers
    created = context.client.post("/api/v1/datasets", json=body, headers=headers)
    assert created.status_code == 201, created.text
    replay = context.client.post("/api/v1/datasets", json=body, headers=headers)
    assert replay.status_code == 201 and replay.json() == created.json()
    changed = {
        "mode": "snapshots",
        "members": [
            {"snapshot_id": snapshot, "partition": partition}
            for snapshot, partition in zip(snapshots, ("validation", "train", "test"), strict=True)
        ],
    }
    conflict = context.client.post("/api/v1/datasets", json=changed, headers=headers)
    assert conflict.status_code == 409, conflict.text
    distinct = context.client.post("/api/v1/datasets", json=changed, headers=context.headers)
    assert distinct.status_code == 201, distinct.text
    assert distinct.json()["dataset_id"] != created.json()["dataset_id"]


def test_cli_seed_groups_survive_snapshot_upload_and_dataset_import(
    administrative_api: AdministrativeAPI, tmp_path: Path
) -> None:
    pytest.importorskip("numpy")
    from typer.testing import CliRunner

    from regimex.cli import app
    from regimex.market_identity import market_seed_group

    context = administrative_api
    snapshots = []
    for seed, steps in ((17, 64), (17, 96), (22, 64), (31, 64)):
        path = tmp_path / f"{seed}-{steps}.json"
        args = ["generate", "--seed", str(seed), "--steps", str(steps), "--instruments", "1"]
        result = CliRunner().invoke(app, [*args, "--output", str(path)])
        assert result.exit_code == 0, result.output
        uploaded = context.client.post(
            "/api/v1/snapshots",
            content=path.read_bytes(),
            headers={**context.headers, "Content-Type": "application/json"},
        )
        assert uploaded.status_code == 201, uploaded.text
        snapshots.append(uploaded.json()["snapshot_id"])
    assert len(set(snapshots)) == 4

    def create(indices: tuple[int, int, int], *, override: bool = False) -> Response:
        members = [
            {"snapshot_id": snapshots[i], "partition": partition}
            for i, partition in zip(indices, ("train", "validation", "test"), strict=True)
        ]
        if override:
            members[1]["split_group"] = market_seed_group(123).model_dump(mode="json")
        return context.client.post(
            "/api/v1/datasets",
            json={"mode": "snapshots", "members": members},
            headers=context.headers,
        )

    assert create((0, 1, 2)).status_code == 422
    assert create((0, 1, 2), override=True).status_code == 422
    for repeated_partition in ("validation", "test"):
        remaining = "test" if repeated_partition == "validation" else "validation"
        rejected = context.client.post(
            "/api/v1/datasets",
            json={
                "mode": "snapshots",
                "members": [
                    {"snapshot_id": snapshot, "partition": partition}
                    for snapshot, partition in zip(
                        snapshots,
                        (repeated_partition, repeated_partition, "train", remaining),
                        strict=True,
                    )
                ],
            },
            headers=context.headers,
        )
        assert rejected.status_code == 422
        assert "one snapshot per independent run" in rejected.text
    distinct = create((0, 2, 3))
    assert distinct.status_code == 201, distinct.text
    detail = context.client.get(distinct.headers["Location"], headers=context.headers)
    assert detail.status_code == 200 and detail.json() == distinct.json()
    manifest = context.client.get(detail.json()["manifest_url"], headers=context.headers)
    assert manifest.status_code == 200, manifest.text
    assert [member["split_group"] for member in manifest.json()["members"]] == [
        market_seed_group(seed).model_dump(mode="json") for seed in (17, 22, 31)
    ]


def test_imported_selection_protocol_is_pinned_before_mixed_evaluation(
    administrative_api: AdministrativeAPI, tmp_path: Path
) -> None:
    from functools import partial

    from test_admin_workflow import completed
    from test_baseline_backend import fit, provenance
    from test_direction_quality import cohort, report

    from regimex.admin_contracts import GenerationSpec, RawGenerationPlan, SplitPolicy
    from regimex.direction_quality import COMPOSITE_REFERENCE_POLICY, GroupCounts
    from regimex.mixed_scores import MIXED_SELECTION_PROTOCOL
    from regimex.model_registry import InferenceRuntime

    api = administrative_api
    service = api.service
    principal = api.analysis.authenticate(api.token)
    generation = GenerationSpec(
        dataset_id="mixed",
        plan=RawGenerationPlan(
            seed=42, population="exchange_and_drift", experiment_count=8, step_count=64
        ),
        splits=SplitPolicy(train_fraction=0.5, validation_fraction=0.25),
    )
    completed(
        service, service.submit_generation(principal, generation, idempotency_key="gen").run_id
    )
    reference = ReferenceGenerationSpec(
        dataset_id="mixed", reference_set_id="val", partition="validation"
    )
    completed(
        service, service.generate_references(principal, reference, idempotency_key="ref").run_id
    )
    backend, result, _ = fit(analysis=AnalysisConfig(), evaluator=lambda _: 0.75)
    origin = provenance(result)
    digests = ["a" * 64, "b" * 64]
    selection = origin.training.validation_references.model_copy(
        update={"content_sha256": content_hash(digests), "policy": COMPOSITE_REFERENCE_POLICY}
    )
    training = origin.training.model_copy(
        update={
            "validation_references": selection,
            "validation_dataset_sha256": service.get_dataset(
                principal, "mixed"
            ).manifest.content_sha256,
        }
    )
    bundle = tmp_path / "import-bundle"
    sha = backend.write_bundle(
        result,
        bundle,
        provenance=origin.model_copy(update={"training": training}),
        analysis=result.predictor.analysis,
    )
    rows = tuple(
        cohort().model_copy(
            update={
                "reference": source,
                "split": "validation",
                "reference_sha256": digest,
                "groups": (GroupCounts(group_sha256=digest, counts=(counts,) * 3),),
            }
        )
        for source, digest, counts in zip(
            ("simulator", "known_direction"), digests, ((1, 0, 0), (1, 1, 1)), strict=True
        )
    )
    quality = report(*rows, bundle=sha).model_copy(
        update={"validation_aggregation": "equal_reference_weight"}
    )
    register = partial(
        api.analysis.register_bundle,
        principal,
        bundle,
        manifest_sha256=sha,
        inference_runtime=InferenceRuntime(),
        record_training=True,
    )
    register()
    (run,) = service.list_runs(principal, kind="training")
    path = f"/api/v1/training-runs/{run.run_id}/validation-score"
    assert "selection_protocol" not in api.client.get(path, headers=api.headers).json()

    def submit() -> UUID:
        submitted = api.client.post(
            "/api/v1/evaluations",
            headers=api.headers,
            json={
                "model_version_id": origin.model_version_id,
                "dataset_id": "mixed",
                "reference_set_id": "val",
            },
        )
        assert submitted.status_code == 202, submitted.text
        return UUID(submitted.json()["run_id"])

    before = submit()
    register(direction_quality=quality.summarize("c" * 64))
    after = submit()
    assert before != after
    score = api.client.get(path, headers=api.headers)
    assert score.json() == {
        "model_version_id": origin.model_version_id,
        "selection_protocol": MIXED_SELECTION_PROTOCOL,
        "validation_segment_macro_f1": 0.75,
    }
    for evaluation_id, metric in ((before, "segment_macro_f1"), (after, "equal_source_macro_f1")):
        completed(service, evaluation_id)
        assert service.get_evaluation(principal, evaluation_id).metrics["primary_metric"] == metric


def test_previously_bound_sample_keeps_its_historical_group(
    administrative_api: AdministrativeAPI,
) -> None:
    pytest.importorskip("numpy")
    from uuid import NAMESPACE_URL, uuid5

    from regimex.admin_contracts import CatalogBinding, DatasetSelection, DatasetSpec
    from regimex.data_catalog import SplitGroup
    from regimex.exports import ExportPayloadV2, seal_export
    from regimex.market_export import sample_snapshot
    from regimex.market_identity import market_seed_group
    from regimex.service_contracts import Conflict

    context = administrative_api
    owner = context.analysis.authenticate(context.token)
    export = sample_snapshot(seed=17, steps=64, instruments=1)
    value = export.model_dump(mode="json", exclude={"content_sha256"})
    run_id = str(uuid5(NAMESPACE_URL, f"regimex:single-market:{export.source.configuration_id}"))
    value["source"].update(run_id=run_id, snapshot_id=run_id)
    old = seal_export(ExportPayloadV2.model_validate_json(json_bytes(value)))
    uploaded = context.client.post(
        "/api/v1/snapshots",
        content=old.model_dump_json(),
        headers={**context.headers, "Content-Type": "application/json"},
    )
    assert uploaded.status_code == 201, uploaded.text
    snapshot_id = UUID(uploaded.json()["snapshot_id"])
    binding = CatalogBinding(
        snapshot_id=snapshot_id,
        source_namespace=content_hash([owner.owner_id, old.source.source_id, run_id]),
        split_group=SplitGroup(
            namespace=content_hash([owner.owner_id, old.source.source_id]), group_id=run_id
        ),
    )
    context.service.repository.add_binding(owner, binding)
    other_snapshots = [
        context.analysis.create_snapshot(owner, sample_snapshot(seed=seed, steps=64, instruments=1))
        for seed in (22, 31)
    ]
    spec = DatasetSpec(
        dataset_id="new-dataset",
        members=(
            DatasetSelection(
                snapshot_id=snapshot_id, partition="train", split_group=market_seed_group(17)
            ),
            DatasetSelection(snapshot_id=other_snapshots[0].snapshot_id, partition="validation"),
            DatasetSelection(snapshot_id=other_snapshots[1].snapshot_id, partition="test"),
        ),
    )
    with pytest.raises(Conflict, match="registered group"):
        context.service.create_dataset(owner, spec)
    assert context.service.repository.get_binding(owner, snapshot_id) == binding
    assert context.analysis.read_snapshot(owner, snapshot_id) == old


def check_discarded_candidate(
    context: AdministrativeAPI, training: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    response = context.client.post("/api/v1/training-runs", json=training, headers=context.headers)
    assert response.status_code == 202, response.text
    run = AdminRunView.model_validate_json(response.content)
    assert run.training is not None
    model_id = run.training.model_version_id
    run_path = f"/api/v1/training-runs/{run.run_id}"
    preview_path = run_path + "/weights/deletion-preview"
    assert context.client.post(preview_path, headers=context.headers).status_code == 409
    finished = context.service.run_admin(run.run_id)
    assert finished is not None and finished.operation.state == "succeeded"
    model = context.analysis.repository.get_model(model_id)
    metrics = context.client.get(run_path + "/metrics", headers=context.headers)
    assert metrics.status_code == 200 and metrics.json()["history"]["candidates"]

    # Recreate a pre-migration run whose metrics only exist in its saved bundle.
    with context.service.repository.database.connection() as connection:
        connection.execute(
            "DELETE FROM regimex_training_metrics WHERE operation_id=%s", (run.run_id,)
        )
    assert (
        context.client.post(
            preview_path, headers={"Authorization": f"Bearer {context.user_token}"}
        ).status_code
        == 403
    )
    response = context.client.post(preview_path, headers=context.headers)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["target_kind"] == "model_weights" and not preview["blockers"]
    assert preview["target_id"] == str(run.run_id)
    weight = model.members["weights.npz"]
    assert preview["size_bytes"] == weight.size_bytes
    assert context.analysis.store.stat_version(weight.key, weight.version_id) == weight

    confirm_path = "/api/v1/deletions/" + preview["plan_id"]
    confirmation = {"sha256": preview["sha256"], "archive_run": True}
    response = context.client.post(confirm_path, json=confirmation, headers=context.headers)
    assert response.status_code == 200, response.text
    assert response.json()["reclaimed_bytes"] == weight.size_bytes
    with pytest.raises(FileNotFoundError):
        context.analysis.store.stat_version(weight.key, weight.version_id)
    saved = context.client.get(run_path, headers=context.headers).json()
    assert saved["weights_deletion_id"] == preview["plan_id"]
    assert saved["output"]["versions"]["feature_version"]
    assert saved["archived_at"] is not None
    restored = context.client.patch(
        "/api/v1/training-runs/archive",
        json={"run_ids": [str(run.run_id)], "archived": False},
        headers=context.headers,
    )
    assert restored.status_code == 204, restored.text
    replay = context.client.post(confirm_path, json=confirmation, headers=context.headers)
    assert replay.status_code == 200, replay.text
    assert context.client.get(run_path, headers=context.headers).json()["archived_at"] is None
    assert (
        context.client.get(
            "/api/v1/model-versions/resolve",
            params={"model_version_id": model_id},
            headers=context.headers,
        ).status_code
        == 404
    )
    with monkeypatch.context() as patch:
        load = Mock(side_effect=AssertionError("Saved metrics must not open the model bundle."))
        patch.setattr("regimex.application.admin_service.read_bundle_manifest", load)
        assert (
            context.client.get(run_path + "/metrics", headers=context.headers).json()
            == metrics.json()
        )
        load.assert_not_called()


@pytest.mark.parametrize("architecture", ["baseline", "tcn"])
def test_http_lifecycle_trains_evaluates_publishes_and_analyzes(
    administrative_api: AdministrativeAPI,
    architecture: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("sklearn") is None:
        pytest.skip("install scientific dependencies")
    if architecture == "tcn" and importlib.util.find_spec("torch") is None:
        pytest.skip("install CPU Torch")
    from test_application_training import source

    context = administrative_api
    headers = context.headers
    snapshots = []
    for index in (0, 1, 2):
        response = context.client.post(
            "/api/v1/snapshots",
            content=source(index).export.model_dump_json(),
            headers={**headers, "Content-Type": "application/json"},
        )
        assert response.status_code == 201, response.text
        snapshots.append(response.json()["snapshot_id"])
    response = context.client.post(
        "/api/v1/datasets",
        json={
            "mode": "snapshots",
            "members": [
                {"snapshot_id": snapshot, "partition": partition}
                for snapshot, partition in zip(
                    snapshots, ("train", "validation", "test"), strict=True
                )
            ],
        },
        headers=context.headers,
    )
    assert response.status_code == 201, response.text
    dataset_id = response.json()["dataset_id"]
    references = {}
    for partition in ("train", "validation", "test"):
        response = context.client.post(
            "/api/v1/reference-sets",
            json={"mode": "automatic", "dataset_id": dataset_id, "partition": partition},
            headers=context.headers,
        )
        assert response.status_code == 202, response.text
        queued = AdminRunView.model_validate_json(response.content)
        assert response.json()["job"]["launch_source"] == {"channel": "api", "command": None}
        result = context.service.run_admin(queued.run_id)
        assert result is not None
        assert result.operation.state == "succeeded", result.operation.model_dump_json()
        assert result.output is not None
        reference_id = result.output["reference_set_id"]
        assert isinstance(reference_id, str)
        references[partition] = reference_id
    assert (
        context.client.get(
            "/api/v1/catalog/reference-sets/annotations",
            params={"reference_set_id": references["test"]},
            headers=headers,
        ).status_code
        == 403
    )
    # A separate, predeclared artificial benchmark exercises the production gate.
    # Its outcomes never select fixture parameters, and establish no model quality.
    final_snapshots = []
    for index in (3, 4, 5):
        uploaded = context.client.post(
            "/api/v1/snapshots",
            content=source(index).export.model_dump_json(),
            headers={**headers, "Content-Type": "application/json"},
        )
        assert uploaded.status_code == 201, uploaded.text
        final_snapshots.append(uploaded.json()["snapshot_id"])
    final_dataset_response = context.client.post(
        "/api/v1/datasets",
        headers=context.headers,
        json={
            "mode": "snapshots",
            "members": [
                {"snapshot_id": snapshot_id, "partition": partition}
                for snapshot_id, partition in zip(
                    final_snapshots, ("train", "validation", "test"), strict=True
                )
            ],
        },
    )
    assert final_dataset_response.status_code == 201, final_dataset_response.text
    final_dataset_id = final_dataset_response.json()["dataset_id"]
    reference_response = context.client.post(
        "/api/v1/reference-sets",
        headers=context.headers,
        json={"mode": "automatic", "dataset_id": final_dataset_id, "partition": "test"},
    )
    assert reference_response.status_code == 202, reference_response.text
    reference_run = AdminRunView.model_validate_json(reference_response.content)
    final_reference = context.service.run_admin(reference_run.run_id)
    assert final_reference is not None
    assert final_reference.operation.state == "succeeded", (
        final_reference.operation.model_dump_json()
    )
    assert final_reference.output is not None
    final_reference_id = final_reference.output["reference_set_id"]
    listed = context.client.get(
        "/api/v1/reference-sets", params={"dataset_id": dataset_id}, headers=headers
    )
    assert listed.status_code == 200
    rows = listed.json()["items"]
    assert {row["reference_set_id"] for row in rows} == {
        references["train"],
        references["validation"],
    }
    assert all(row["current_training_profile"] for row in rows)
    assert (
        context.client.get(
            "/api/v1/reference-sets", params={"dataset_id": final_dataset_id}, headers=headers
        ).json()["items"]
        == []
    )
    history = context.client.post(
        "/api/v1/benchmarks/history/datasets", headers=headers, json={"dataset_id": dataset_id}
    )
    assert history.status_code == 200, history.text
    registered = context.client.get(
        "/api/v1/datasets", params={"development_only": True}, headers=headers
    )
    assert registered.status_code == 200
    assert [item["dataset_id"] for item in registered.json()["items"]] == [dataset_id]
    namespaces = sorted(
        {
            member["source_namespace"]
            for identity in (dataset_id, final_dataset_id)
            for member in context.client.get(
                "/api/v1/catalog/datasets/manifest",
                params={"dataset_id": identity},
                headers=headers,
            ).json()["members"]
        }
    )
    attestation = context.client.post(
        "/api/v1/benchmarks/attest",
        headers=headers,
        json={
            "source_namespaces": namespaces,
            "statement": "Complete declared fixture inventory in this disposable schema.",
        },
    )
    assert attestation.status_code == 200, attestation.text
    benchmark_id = "東京/November + models" if architecture == "tcn" else "registry"
    benchmark_query = {"benchmark_id": benchmark_id}
    reservation = context.client.post(
        "/api/v1/benchmarks",
        headers=headers,
        json={
            "benchmark_id": benchmark_id,
            "dataset_id": final_dataset_id,
            "reference_set_id": final_reference_id,
        },
    )
    assert reservation.status_code == 201, reservation.text
    detail = context.client.get(reservation.headers["Location"], headers=headers)
    assert detail.status_code == 200 and detail.json() == reservation.json()

    def assert_benchmark_options(expected_ids: list[str]) -> None:
        options = context.client.get(
            "/api/v1/training-options/benchmarks",
            params={"dataset_id": dataset_id},
            headers=headers,
        )
        assert options.status_code == 200, options.text
        assert options.json() == {
            "benchmark_ids": expected_ids,
            "analysis_profile_id": DEFAULT_ANALYSIS_PROFILE,
        }

    assert_benchmark_options([])
    started = context.client.post(
        "/api/v1/benchmarks/selection-start", params=benchmark_query, headers=headers
    )
    assert started.status_code == 200, started.text
    assert_benchmark_options([benchmark_id])
    tcn = architecture == "tcn"
    training = {
        "dataset_id": dataset_id,
        "labels_reference_set_id": references["train"],
        "validation_reference_set_id": references["validation"],
        "architecture_id": architecture,
        "parameters": {"channels": 4, "dilations": [1, 2], "dropout": 0.0, "smoothing": 0.0}
        if tcn
        else {"regularization": [1.0], "context_sizes": [4, 16]},
        "policy": {
            "optimizer": "adamw" if tcn else "lbfgs",
            "seeds": [11],
            **(
                {"epochs": 1, "batch_size": 1, "patience": 1, "validation_interval": 1}
                if tcn
                else {}
            ),
        },
        "training_runtime": {"threads": 1, "time_budget_seconds": 90},
        "inference_runtime": {"threads": 1, "max_batch_size": 1},
        "benchmark_selection_id": benchmark_id,
    }
    training_headers = context.headers
    too_small = context.client.post(
        "/api/v1/training-runs",
        json={**training, "training_runtime": {"memory_budget_bytes": 64 * 1024**2}},
        headers=context.headers,
    )
    assert too_small.status_code == 422, too_small.text
    assert too_small.json()["error"]["code"] == "unsupported_configuration"
    assert "128 MiB" in too_small.json()["error"]["message"]
    # A low epoch limit restricts TCN training. The deterministic solver uses no epochs.
    context.service.settings = context.service.settings.model_copy(
        update={"max_training_epochs": 2, "max_training_updates": 8}
    )
    invalid_policies: tuple[dict[str, object], ...]
    if tcn:
        training["display_name"] = "  Short windows  "
        training["measure_warm_inference"] = True
        invalid_policies = (
            {"optimizer": "adamw", "epochs": 3},
            {"budget": "updates", "updates": 9, "validation_updates": [9]},
        )
        error_status, error_code = 429, "capacity_limit"
    else:
        invalid_policies = (
            {"optimizer": "lbfgs", "seeds": [11, 23]},
            {"optimizer": "lbfgs", "epochs": 10},
        )
        error_status, error_code = 422, "unsupported_configuration"
        training["policy"] = {"optimizer": "lbfgs"}
    for policy in invalid_policies:
        rejected = context.client.post(
            "/api/v1/training-runs", json={**training, "policy": policy}, headers=context.headers
        )
        assert rejected.status_code == error_status, rejected.text
        assert rejected.json()["error"]["code"] == error_code
    response = context.client.post(
        "/api/v1/training-runs",
        json=training,
        headers={**training_headers, "X-Regimex-Command": "submit-training"},
    )
    assert response.status_code == 202, response.text
    cli_source = {"channel": "cli", "command": "regimex submit-training"}
    assert response.json()["job"]["launch_source"] == cli_source
    run = AdminRunView.model_validate_json(response.content)
    assert isinstance(run.training, TrainingSpec) and run.training.dataset_id == dataset_id
    assert run.statistics is not None and run.statistics.running_seconds == 0
    assert run.statistics.queued_seconds == run.statistics.elapsed_seconds
    assert run.statistics.fit_seconds is None
    assert run.training.measure_warm_inference is tcn
    assert "warm_inference" not in response.json()["statistics"]
    assert run.training.policy.seeds == (11,)
    assert run.trainable_parameters == (363 if tcn else 867)
    assert (run.display_name, run.name_revision) == ("Short windows" if tcn else None, 0)
    run_path = f"/api/v1/training-runs/{run.run_id}"
    progress = context.client.get(run_path + "/progress", headers=headers)
    assert progress.status_code == 200, progress.text
    assert progress.json() == {"attempt": 0, "cursor": 0, "has_more": False, "history": {}}
    attempts = context.client.get(run_path + "/attempts", headers=headers)
    assert attempts.status_code == 200 and attempts.json() == []
    archive_path = "/api/v1/training-runs/archive"
    archive = {"run_ids": [str(run.run_id)], "archived": True}
    assert context.client.patch(archive_path, json=archive, headers=headers).status_code == 409
    assert context.client.get(run_path + "/metrics", headers=headers).status_code == 409
    completed = context.service.run_admin(run.run_id)
    assert completed is not None
    assert completed.operation.state == "succeeded", completed.operation.model_dump_json()
    assert completed.output is not None
    assert completed.output["trainable_parameters"] == run.trainable_parameters
    renamed = context.client.patch(
        run_path + "/name",
        json={"display_name": "Published candidate", "expected_revision": 0},
        headers=headers,
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json() == {
        "run_id": str(run.run_id),
        "display_name": "Published candidate",
        "revision": 1,
    }
    detail = context.client.get(run_path, headers=headers).json()
    assert detail["display_name"] == "Published candidate" and detail["name_revision"] == 1
    assert detail["training"] == run.training.model_dump(mode="json")
    stats = detail["statistics"]
    assert stats["as_of"] == detail["job"]["updated_at"]
    assert stats["elapsed_seconds"] == pytest.approx(
        stats["queued_seconds"] + stats["running_seconds"]
    )
    assert 0 < stats["fit_seconds"] <= stats["running_seconds"]
    assert 0 < stats["verification_predict_seconds"] <= stats["running_seconds"]
    if tcn:
        warm = stats["warm_inference"]
        assert warm["status"] == "measured" and warm["sample_rows"] == 192
        assert warm["warmup_passes"] == 1 and warm["timed_passes"] == 20
        assert 0 < warm["median_ms"] <= warm["p95_ms"]
    else:
        assert "warm_inference" not in stats
    if sys.platform == "linux":
        assert stats["peak_rss_bytes"] > 0
    assert (stats["train_rows"], stats["validation_rows"]) == (192, 192)
    assert "attempt_token" not in detail["job"] and "fit_statistics" not in detail["output"]
    model_id = completed.output["model_version_id"]
    assert isinstance(model_id, str)
    metrics = context.client.get(run_path + "/metrics", headers=headers)
    assert metrics.status_code == 200, metrics.text
    assert metrics.json()["model_version_id"] == model_id
    assert 0 <= metrics.json()["validation_segment_macro_f1"] <= 1
    assert (
        detail["output"]["validation_segment_macro_f1"]
        == metrics.json()["validation_segment_macro_f1"]
    )
    score = context.client.get(run_path + "/validation-score", headers=headers)
    assert score.json() == {
        "model_version_id": model_id,
        "validation_segment_macro_f1": metrics.json()["validation_segment_macro_f1"],
    }
    assert metrics.json()["history"]["epochs" if tcn else "candidates"]
    assert metrics.json()["repeat_outcomes"] == (
        [{"seed": 11, "step": 1, "reason": "epoch_limit", "best_step": 1}] if tcn else []
    )
    user_headers = {"Authorization": f"Bearer {context.user_token}"}
    for part in ("metrics", "progress", "actions", "validation-score"):
        assert context.client.get(run_path + "/" + part, headers=user_headers).status_code == 403
    assert (
        context.client.get(
            "/api/v1/model-versions/resolve",
            params={"model_version_id": model_id},
            headers=user_headers,
        ).status_code
        == 404
    )
    validation_request = {
        "model_version_id": model_id,
        "dataset_id": dataset_id,
        "reference_set_id": references["validation"],
    }
    response = context.client.post(
        "/api/v1/evaluations", json=validation_request, headers=context.headers
    )
    assert response.status_code == 202, response.text
    evaluation = AdminRunView.model_validate_json(response.content)
    completed_evaluation = context.service.run_admin(evaluation.run_id)
    assert (
        completed_evaluation is not None and completed_evaluation.operation.state == "succeeded"
    ), completed_evaluation
    again_headers = context.headers
    repeated = context.client.post(
        "/api/v1/evaluations", json=validation_request, headers=again_headers
    )
    assert (
        repeated.status_code == 202 and repeated.headers["location"] == response.headers["location"]
    )
    assert repeated.json()["job"]["state"] == "succeeded"
    assert "metrics_sha256" not in repeated.json()["output"]
    conflicting = context.client.post(
        "/api/v1/evaluations",
        json={**validation_request, "reference_set_id": "another-set"},
        headers=again_headers,
    )
    assert conflicting.status_code == 409
    publication_headers = context.headers
    publish_body = {"evaluation_run_id": str(evaluation.run_id)}
    response = context.client.post(
        "/api/v1/models/publish",
        params={"model_version_id": model_id},
        json=publish_body,
        headers=publication_headers,
    )
    assert response.status_code == 202, response.text
    retried = context.client.post(
        "/api/v1/models/publish",
        params={"model_version_id": model_id},
        json=publish_body,
        headers=publication_headers,
    )
    assert retried.status_code == 202 and retried.json() == response.json()
    publication = AdminRunView.model_validate_json(response.content)
    published = context.service.run_admin(publication.run_id)
    assert published is not None and published.operation.state == "succeeded", published
    assert context.client.patch(archive_path, json=archive, headers=user_headers).status_code == 403
    archived = context.client.patch(archive_path, json=archive, headers=headers)
    assert archived.status_code == 204 and not archived.content
    saved_run = context.client.get(run_path, headers=headers).json()
    assert saved_run["archived_at"] is not None and saved_run["output"] == detail["output"]
    assert saved_run["statistics"] == stats
    for query, expected in (
        ("", [saved_run]),
        ("?archive=archived", [saved_run]),
        ("?archive=active", []),
        ("?archive=archived&q=published%20CANDIDATE", [saved_run]),
        ("?archive=archived&q=unrelated", []),
        ("?archive=active&q=published", []),
    ):
        page = context.client.get("/api/v1/training-runs" + query, headers=headers)
        assert page.status_code == 200 and page.json()["items"] == expected
    response = context.client.post(
        "/api/v1/analyses",
        json={"snapshot_id": snapshots[1], "model_version_id": "active"},
        headers=context.headers,
    )
    assert response.status_code == 202, response.text
    analysis_id = UUID(response.json()["analysis_id"])
    analyzed = context.analysis.run_analysis(analysis_id)
    assert analyzed is not None and analyzed.state == "succeeded", analyzed
    prediction_response = context.client.get(
        f"/api/v1/analyses/{analysis_id}/result", headers=headers
    )
    assert prediction_response.status_code == 200
    assert prediction_response.json()["architecture_id"] == architecture
    assert len(prediction_response.json()["sequences"][0]["probabilities"]) == 192
    metrics = context.client.get(
        "/api/v1/metrics", headers={"Authorization": f"Bearer {context.user_token}"}
    )
    assert metrics.status_code == 200 and metrics.json()["quality_status"] == "validation_only"
    assert metrics.json()["evaluation_run_id"] == str(evaluation.run_id)
    assert "validation_examples" not in metrics.json()["metrics"]
    protected = context.client.post(run_path + "/weights/deletion-preview", headers=headers)
    assert protected.status_code == 200, protected.text
    assert "published_model" in {item["code"] for item in protected.json()["blockers"]}
    if not tcn:
        check_discarded_candidate(context, training, monkeypatch)
    frozen = context.client.post(
        "/api/v1/benchmarks/freeze",
        params=benchmark_query,
        headers=headers,
        json={"model_version_id": model_id},
    )
    assert frozen.status_code == 200, frozen.text
    frozen_preview = context.client.post(run_path + "/weights/deletion-preview", headers=headers)
    assert frozen_preview.status_code == 200, frozen_preview.text
    assert "benchmark_choice" in {item["code"] for item in frozen_preview.json()["blockers"]}
    assert_benchmark_options([])
    assert (
        context.client.post(
            "/api/v1/training-runs", json=training, headers=context.headers
        ).status_code
        == 403
    )
    replay = context.client.post("/api/v1/training-runs", json=training, headers=training_headers)
    assert replay.status_code == 202 and replay.json()["run_id"] == str(run.run_id)
    assert replay.json()["display_name"] == "Published candidate"
    assert replay.json()["job"]["launch_source"] == cli_source
    unopened = context.client.post(
        "/api/v1/benchmarks/evaluations",
        params=benchmark_query,
        headers=context.headers,
        json={"model_version_id": model_id},
    )
    assert unopened.status_code == 403, unopened.text
    assert (
        context.client.post(
            "/api/v1/evaluations",
            headers=context.headers,
            json={
                "model_version_id": model_id,
                "dataset_id": final_dataset_id,
                "reference_set_id": final_reference_id,
                "partition": "test",
            },
        ).status_code
        == 422
    )
    opened = context.client.post("/api/v1/benchmarks/open", params=benchmark_query, headers=headers)
    assert opened.status_code == 200, opened.text
    final_evaluation_response = context.client.post(
        "/api/v1/benchmarks/evaluations",
        params=benchmark_query,
        headers=context.headers,
        json={"model_version_id": model_id},
    )
    assert final_evaluation_response.status_code == 202, final_evaluation_response.text
    assert final_evaluation_response.json()["job"]["launch_source"] == {
        "channel": "api",
        "command": None,
    }
    final_evaluation = AdminRunView.model_validate_json(final_evaluation_response.content)
    final_completed = context.service.run_admin(final_evaluation.run_id)
    assert final_completed is not None and final_completed.operation.state == "succeeded", (
        final_completed
    )
    final_report = context.client.get(
        f"/api/v1/evaluations/{final_evaluation.run_id}/result", headers=headers
    )
    assert final_report.status_code == 200, final_report.text
    assert final_report.json()["reference_kind"] == "automatic"
    assert final_report.json()["quality_status"] == "validation_only"
    assert final_report.json()["independent"] is False
    rows = context.client.get(run_path + "/actions", headers=headers).json()["items"]
    assert [row["job"]["kind"] for row in rows] == ["publication", "evaluation"]
    assert rows[1]["run_id"] == str(evaluation.run_id)
    actions = context.client.get(
        run_path + "/actions", params={"include_final": True}, headers=headers
    ).json()["items"]
    assert actions[0]["run_id"] == str(final_evaluation.run_id)
    assert actions[0]["final_benchmark_id"] == benchmark_id
    assert actions[1:] == rows


def test_stored_preparation_checks_both_copies_of_imported_seeds() -> None:
    from regimex.infrastructure.preparation_repository import _stored_plan
    from regimex.service_contracts import Conflict

    fields = {"development": 12, "final": 8, "steps": 64}
    seeds = {"development": 1, "final": 43}
    request = {**fields, "browser_seeds": seeds}
    raw = {"request": request, "development_seed": 1, "final_seed": 43}
    plan = _stored_plan(raw)
    assert plan.request.model_dump() == fields
    assert (plan.development_seed, plan.final_seed) == (1, 43)
    assert request["browser_seeds"] == seeds
    for changed in (
        {**raw, "development_seed": 13},
        {**raw, "final_seed": 31},
        {**raw, "request": {**fields, "browser_seeds": {**seeds, "development": True}}},
        {**raw, "request": {**fields, "browser_seeds": {**seeds, "other": 1}}},
        {**raw, "request": {**request, "unexpected": True}},
    ):
        with pytest.raises(Conflict, match="settings"):
            _stored_plan(changed)


@pytest.mark.parametrize("administrative_api", ["local"], indirect=True)
def test_mixed_preparation_trains_and_publishes_routed_experts(
    administrative_api: AdministrativeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    if any(importlib.util.find_spec(module) is None for module in ("torch", "numpy", "sklearn")):
        pytest.skip("routed expert training requires the ML extra")
    api = administrative_api
    # Keep the same deterministic training and final populations across service runs.
    monkeypatch.setattr(
        "regimex.preparation.secrets",
        SimpleNamespace(randbits=lambda _: 42, randbelow=lambda _: 84),
    )
    preparation_path = f"/api/v1/training-preparations/{uuid4()}"
    profile = "direction-32/2.3"
    queued = api.client.put(
        preparation_path,
        headers=api.headers,
        json={
            "development": 24,
            "final": 8,
            "steps": 128,
            "population": "exchange_and_drift",
            "analysis_profile_id": profile,
        },
    )
    assert queued.status_code == 202, queued.text

    def finish(run_id: str) -> None:
        run = api.service.run_admin(UUID(run_id))
        assert run is not None
        assert run.operation.state == "succeeded", run.operation.failure

    for stage in ("development", "final", "train", "validation", "test"):
        job = api.client.get(preparation_path, headers=api.headers).json()
        assert job["request"]["analysis_profile_id"] == profile
        assert job["stage"] == stage and job["state"] == "queued"
        finish(job["operation_id"])
    outputs = api.client.get(preparation_path, headers=api.headers).json()["outputs"]
    datasets = {"dataset_id": outputs["development"], "final_dataset_id": outputs["final"]}
    inventory = api.client.get(
        "/api/v1/training-options/inventory", params=datasets, headers=api.headers
    )
    assert inventory.status_code == 200, inventory.text
    selection = api.client.post(
        "/api/v1/training-options/selection",
        headers=api.headers,
        json={
            **datasets,
            "final_reference_set_id": outputs["test"],
            "expected_registry_revision": inventory.json()["revision"],
            "inventory_statement": "All snapshots in this disposable workspace are registered.",
        },
    )
    assert selection.status_code == 200, selection.text
    dataset_query = {"dataset_id": outputs["development"]}
    choices = "/api/v1/training-options/benchmarks"
    default = api.client.get(choices, headers=api.headers, params=dataset_query)
    assert default.json()["benchmark_ids"] == []
    exact = api.client.get(
        choices, headers=api.headers, params={**dataset_query, "analysis_profile_id": profile}
    )
    assert exact.json() == {
        "analysis_profile_id": profile,
        "benchmark_ids": [selection.json()["benchmark_id"]],
    }
    refs = api.client.get("/api/v1/reference-sets", headers=api.headers, params=dataset_query)
    assert {row["partition"] for row in refs.json()["items"]} == {"train", "validation"}
    for row in refs.json()["items"]:
        assert not row["current_training_profile"] and row["analysis_profile_id"] == profile
    training = api.client.post(
        "/api/v1/training-runs",
        headers=api.headers,
        json={
            "architecture_id": "routed-experts",
            "analysis_profile_id": profile,
            "dataset_id": outputs["development"],
            "labels_reference_set_id": outputs["train"],
            "validation_reference_set_id": outputs["validation"],
            "benchmark_selection_id": selection.json()["benchmark_id"],
            "parameters": {"trees": 3, "max_depth": 2, "min_samples_leaf": 1},
            "policy": {
                "optimizer": "adamw",
                "seeds": [11],
                "epochs": 1,
                "batch_size": 4,
                "validation_interval": 1,
            },
            "training_runtime": {
                "threads": 1,
                "time_budget_seconds": api.service.settings.admin_time_budget_seconds,
            },
            "inference_runtime": {"threads": 1},
        },
    )
    assert training.status_code == 202, training.text
    candidate = AdminRunView.model_validate_json(training.content)
    assert isinstance(candidate.training, TrainingSpec)
    assert candidate.training.analysis_profile_id == profile
    assert candidate.training.selection_protocol == "equal-source-interval-f1/1.0"
    finish(str(candidate.run_id))
    run = api.client.get(f"/api/v1/training-runs/{candidate.run_id}", headers=api.headers)
    versions = run.json()["output"]["versions"]
    assert versions["feature_version"] == "routed-temporal-segment/1.4"
    assert versions["decoder_version"] == "duration-viterbi/1.1"
    assert (
        versions["training_label_policy"]
        == versions["validation_label_policy"]
        == "exchange-and-drift/2.6"
    )
    result = api.client.get(
        f"/api/v1/training-runs/{candidate.run_id}/metrics", headers=api.headers
    )
    assert result.status_code == 200, result.text
    summary = result.json()["mixed_validation"]
    simulator, drift = summary["simulator"], summary["known_direction"]
    assert simulator["group_count"] == drift["group_count"] == 3
    assert (
        summary["equal_source_macro_f1"]
        == (simulator["interval_macro_f1"] + drift["interval_macro_f1"]) / 2
    )
    assert result.json()["validation_segment_macro_f1"] == summary["equal_source_macro_f1"]
    router = result.json()["history"]["selected_router"]
    assert router["calibration_instruments"] > 0
    assert 0 <= router["trees_with_splits"] <= router["trees"] == 3
    model_id = candidate.training.model_version_id
    evaluation = api.client.post(
        "/api/v1/evaluations",
        headers=api.headers,
        json={
            "model_version_id": model_id,
            "dataset_id": outputs["development"],
            "reference_set_id": outputs["validation"],
        },
    )
    assert evaluation.status_code == 202, evaluation.text
    evaluation_id = evaluation.json()["run_id"]
    finish(evaluation_id)
    report = api.client.get(f"/api/v1/evaluations/{evaluation_id}/result", headers=api.headers)
    assert report.status_code == 200, report.text
    metrics = report.json()
    assert metrics["decoder_version"] == "duration-viterbi/1.1"
    assert metrics["reference_policy"] == "exchange-and-drift/2.6"
    assert metrics["mixed_interval_scores"] == summary
    assert metrics["primary_metric"] == "equal_source_macro_f1"
    assert metrics["segment_macro_f1"] == summary["pooled_macro_f1"]
    assert metrics["confidence_intervals"]["experiment_count"] == 6
    # One exchange experiment is entirely unavailable. Some draws contain
    # only that experiment for the source, so its score has no sampling range.
    assert any(
        row["reference_source"] == "simulator"
        and not any(tp + fn for tp, _, fn in row["segment_counts"])
        for row in metrics["experiment_statistics"]
    )
    assert metrics["confidence_intervals"]["equal_source_macro_f1_percentile_interval"] is None
    assert 0.0 <= metrics["segment_macro_f1"] <= 1.0
    publication = api.client.post(
        "/api/v1/models/publish",
        params={"model_version_id": model_id},
        headers=api.headers,
        json={"evaluation_run_id": evaluation_id},
    )
    assert publication.status_code == 202, publication.text
    finish(publication.json()["run_id"])
    active = api.analysis.repository.get_active_model()
    assert active is not None and active.bundle_sha256 == metrics["bundle_sha256"]


def test_ambiguous_training_json_is_rejected_before_intake(admin_boundary: TestClient) -> None:
    response = admin_boundary.post(
        "/api/v1/training-runs",
        headers={
            "Authorization": "Bearer fixture",
            "Idempotency-Key": "ambiguous-policy",
            "Content-Type": "application/json",
        },
        content=b'{"policy":{"seeds":[1],"seeds":[2]}}',
    )
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["type"] == "json_invalid"


def test_catalog_identifiers_round_trip_and_final_metadata_stays_sealed(
    administrative_api: AdministrativeAPI,
) -> None:
    from test_admin_repository import dataset_records, reference_record

    api = administrative_api
    repository = api.service.repository
    principal = repository.database.authenticate(api.token)
    dataset, snapshots, bindings = dataset_records("../東京/#p?100%", owner=principal.owner_id)
    for snapshot in snapshots:
        repository.database.add_snapshot(snapshot)
    repository.add_dataset(principal, dataset, bindings=bindings)
    validation = reference_record(dataset, "validation", "../labels/?r#")
    final = reference_record(dataset, "test", "./final/labels")
    for record in (validation, final):
        repository.add_reference_set(principal, record)
    for resource, key, identifier in (
        ("datasets", "dataset_id", dataset.dataset_id),
        ("reference-sets", "reference_set_id", validation.references.reference_set_id),
    ):
        listing = api.client.get(f"/api/v1/{resource}", headers=api.headers)
        assert listing.status_code == 200
        link = listing.json()["items"][0]["manifest_url"]
        assert api.client.get(link, headers=api.headers).json()[key] == identifier
        detail = api.client.get(
            f"/api/v1/catalog/{resource}", params={key: identifier}, headers=api.headers
        )
        assert detail.json()["manifest_url"] == link
    page = api.client.get(
        "/api/v1/catalog/reference-sets/annotations",
        params={
            "reference_set_id": validation.references.reference_set_id,
            "limit": 1,
            "offset": 1,
        },
        headers=api.headers,
    )
    assert page.status_code == 200 and page.json() == []
    params = {"reference_set_id": final.references.reference_set_id}
    metadata = api.client.get(
        "/api/v1/benchmarks/reference-sets/metadata", params=params, headers=api.headers
    )
    assert metadata.status_code == 200
    assert metadata.json()["manifest_url"] is None and metadata.json()["annotations_sealed"]
    assert (
        api.client.get(
            "/api/v1/catalog/reference-sets/manifest", params=params, headers=api.headers
        ).status_code
        == 403
    )
