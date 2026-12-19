"""Explicit administrative transitions for final-reference access."""

import hashlib
from collections.abc import Callable
from typing import Annotated, Literal, Protocol
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, Header, Request, Response
from pydantic import Field

from regimex.admin_api import AdminRunView, ReferenceProfileRequest, ReferenceView, _reference, _run
from regimex.admin_contracts import (
    AdminRunRecord,
    FinalReferenceImportSpec,
    HumanAnnotations,
    ImmutableModelVersion,
    ReferenceSetRecord,
    RequestDigest,
    RequestFingerprint,
)
from regimex.api_operations import submission_source
from regimex.benchmark_contracts import (
    BenchmarkView,
    RegistryState,
    TrainingInventorySummary,
    TrainingPreparation,
)
from regimex.benchmarks import DatasetHistory
from regimex.contracts import Identifier, StrictModel
from regimex.directions import DEFAULT_ANALYSIS_PROFILE, TrainingProfileId
from regimex.http_json import json_body, json_body_schema
from regimex.operations import LaunchSource
from regimex.service_contracts import Principal, RegistryIdentifier
from regimex.storage import json_bytes


class BenchmarkAPIService(Protocol):
    def get_registry(self, principal: Principal) -> RegistryState: ...

    def selection_benchmarks(
        self, principal: Principal, dataset_id: str, analysis_profile_id: TrainingProfileId
    ) -> tuple[str, ...]: ...

    def preparation_inventory(
        self, principal: Principal, dataset_id: str, final_dataset_id: str
    ) -> TrainingInventorySummary: ...

    def prepare_selection(
        self, principal: Principal, request: TrainingPreparation
    ) -> BenchmarkView: ...

    def get_benchmark(self, principal: Principal, benchmark_id: str) -> BenchmarkView: ...

    def register_dataset_history(self, principal: Principal, dataset_id: str) -> RegistryState: ...

    def import_history(self, principal: Principal, history: DatasetHistory) -> RegistryState: ...

    def attest(
        self, principal: Principal, source_namespaces: tuple[str, ...], statement: str
    ) -> RegistryState: ...

    def reserve(
        self, principal: Principal, benchmark_id: str, dataset_id: str, reference_set_id: str
    ) -> BenchmarkView: ...

    def start_selection(self, principal: Principal, benchmark_id: str) -> BenchmarkView: ...

    def freeze(
        self, principal: Principal, benchmark_id: str, model_version_id: str
    ) -> BenchmarkView: ...

    def open(self, principal: Principal, benchmark_id: str) -> BenchmarkView: ...


class FinalEvaluationService(Protocol):
    def get_final_reference_metadata(
        self, principal: Principal, reference_set_id: str
    ) -> ReferenceSetRecord: ...

    def import_final_references(
        self,
        principal: Principal,
        spec: FinalReferenceImportSpec,
        *,
        idempotency_key: str | None = None,
        request_sha256: RequestDigest | None = None,
    ) -> ReferenceSetRecord: ...

    def submit_final_evaluation(
        self,
        principal: Principal,
        benchmark_id: str,
        model_version_id: str,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
    ) -> AdminRunRecord: ...


class DatasetHistoryRequest(StrictModel):
    dataset_id: RegistryIdentifier


class SelectionBenchmarks(StrictModel):
    benchmark_ids: tuple[Identifier, ...]
    analysis_profile_id: Identifier = DEFAULT_ANALYSIS_PROFILE


class PreparedSelection(StrictModel):
    benchmark_id: Identifier


class FinalReferenceRequest(ReferenceProfileRequest):
    """Human final annotations enter through a separate sealed access boundary."""

    dataset_id: RegistryIdentifier
    partition: Literal["test"] = "test"
    reviewer: Identifier
    blind_review: bool
    independent: bool
    annotations: HumanAnnotations


class InventoryRequest(StrictModel):
    source_namespaces: Annotated[tuple[Identifier, ...], Field(min_length=1, max_length=10000)]
    statement: Annotated[str, Field(min_length=1, max_length=4096)]


class BenchmarkRequest(StrictModel):
    benchmark_id: RegistryIdentifier
    dataset_id: RegistryIdentifier
    reference_set_id: RegistryIdentifier


class FrozenModelRequest(StrictModel):
    model_version_id: ImmutableModelVersion


def install_benchmark_routes(
    app: FastAPI,
    service: BenchmarkAPIService,
    administration: FinalEvaluationService,
    *,
    authenticate: Callable[..., Principal],
) -> None:
    Identity = Annotated[Principal, Depends(authenticate)]
    Key = Annotated[Identifier, Header(alias="Idempotency-Key")]
    DatasetBody = Annotated[DatasetHistoryRequest, Depends(json_body(DatasetHistoryRequest))]
    HistoryBody = Annotated[DatasetHistory, Depends(json_body(DatasetHistory))]
    InventoryBody = Annotated[InventoryRequest, Depends(json_body(InventoryRequest))]
    ReserveBody = Annotated[BenchmarkRequest, Depends(json_body(BenchmarkRequest))]
    PreparationBody = Annotated[TrainingPreparation, Depends(json_body(TrainingPreparation))]
    ModelBody = Annotated[FrozenModelRequest, Depends(json_body(FrozenModelRequest))]
    ReferenceBody = Annotated[FinalReferenceRequest, Depends(json_body(FinalReferenceRequest))]
    app.state.request_models += (
        DatasetHistoryRequest,
        DatasetHistory,
        InventoryRequest,
        BenchmarkRequest,
        TrainingPreparation,
        FrozenModelRequest,
        FinalReferenceRequest,
    )

    @app.get("/api/v1/benchmarks/registry")
    def registry(identity: Identity) -> RegistryState:
        return service.get_registry(identity)

    @app.get("/api/v1/training-options/benchmarks")
    def selection_benchmarks(
        identity: Identity,
        dataset_id: RegistryIdentifier,
        analysis_profile_id: TrainingProfileId = DEFAULT_ANALYSIS_PROFILE,
    ) -> SelectionBenchmarks:
        return SelectionBenchmarks(
            benchmark_ids=service.selection_benchmarks(identity, dataset_id, analysis_profile_id),
            analysis_profile_id=analysis_profile_id,
        )

    @app.get("/api/v1/training-options/inventory")
    def inventory_summary(
        identity: Identity, dataset_id: RegistryIdentifier, final_dataset_id: RegistryIdentifier
    ) -> TrainingInventorySummary:
        return service.preparation_inventory(identity, dataset_id, final_dataset_id)

    @app.post(
        "/api/v1/training-options/selection", openapi_extra=json_body_schema(TrainingPreparation)
    )
    def prepare_selection(identity: Identity, intake: PreparationBody) -> PreparedSelection:
        view = service.prepare_selection(identity, intake)
        return PreparedSelection(benchmark_id=view.binding.benchmark_id)

    @app.post(
        "/api/v1/benchmarks/reference-sets",
        status_code=201,
        openapi_extra=json_body_schema(FinalReferenceRequest),
    )
    def import_final_references(
        identity: Identity,
        intake: ReferenceBody,
        response: Response,
        idempotency_key: Key,
    ) -> ReferenceView:
        fingerprint = RequestFingerprint.for_profile_request(intake)
        reference_id = (
            "reference-"
            + hashlib.sha256(
                json_bytes({"owner_id": identity.owner_id, "request": fingerprint.sha256})
            ).hexdigest()[:40]
        )
        record = administration.import_final_references(
            identity,
            FinalReferenceImportSpec(**intake.model_dump(), reference_set_id=reference_id),
            idempotency_key=idempotency_key,
            request_sha256=fingerprint,
        )
        query = urlencode({"reference_set_id": record.references.reference_set_id})
        response.headers["Location"] = f"/api/v1/benchmarks/reference-sets/metadata?{query}"
        return _reference(record)

    @app.get("/api/v1/benchmarks/reference-sets/metadata")
    def final_reference_metadata(
        reference_set_id: RegistryIdentifier, identity: Identity
    ) -> ReferenceView:
        return _reference(administration.get_final_reference_metadata(identity, reference_set_id))

    @app.post(
        "/api/v1/benchmarks/history/datasets", openapi_extra=json_body_schema(DatasetHistoryRequest)
    )
    def register_dataset(identity: Identity, intake: DatasetBody) -> RegistryState:
        return service.register_dataset_history(identity, intake.dataset_id)

    @app.post("/api/v1/benchmarks/history/import", openapi_extra=json_body_schema(DatasetHistory))
    def import_history(identity: Identity, intake: HistoryBody) -> RegistryState:
        return service.import_history(identity, intake)

    @app.post("/api/v1/benchmarks/attest", openapi_extra=json_body_schema(InventoryRequest))
    def attest(identity: Identity, intake: InventoryBody) -> RegistryState:
        return service.attest(identity, intake.source_namespaces, intake.statement)

    @app.post(
        "/api/v1/benchmarks", status_code=201, openapi_extra=json_body_schema(BenchmarkRequest)
    )
    def reserve(identity: Identity, intake: ReserveBody, response: Response) -> BenchmarkView:
        benchmark = service.reserve(
            identity, intake.benchmark_id, intake.dataset_id, intake.reference_set_id
        )
        query = urlencode({"benchmark_id": intake.benchmark_id})
        response.headers["Location"] = f"/api/v1/benchmarks?{query}"
        return benchmark

    @app.get("/api/v1/benchmarks")
    @app.get("/api/v1/benchmarks/{benchmark_id}")
    def get_benchmark(benchmark_id: RegistryIdentifier, identity: Identity) -> BenchmarkView:
        return service.get_benchmark(identity, benchmark_id)

    @app.post("/api/v1/benchmarks/selection-start")
    @app.post("/api/v1/benchmarks/{benchmark_id}/selection-start")
    def selection_start(benchmark_id: RegistryIdentifier, identity: Identity) -> BenchmarkView:
        return service.start_selection(identity, benchmark_id)

    @app.post("/api/v1/benchmarks/freeze", openapi_extra=json_body_schema(FrozenModelRequest))
    @app.post(
        "/api/v1/benchmarks/{benchmark_id}/freeze",
        openapi_extra=json_body_schema(FrozenModelRequest),
    )
    def freeze(
        benchmark_id: RegistryIdentifier, identity: Identity, intake: ModelBody
    ) -> BenchmarkView:
        return service.freeze(identity, benchmark_id, intake.model_version_id)

    @app.post("/api/v1/benchmarks/open")
    @app.post("/api/v1/benchmarks/{benchmark_id}/open")
    def open_references(benchmark_id: RegistryIdentifier, identity: Identity) -> BenchmarkView:
        return service.open(identity, benchmark_id)

    @app.post(
        "/api/v1/benchmarks/evaluations",
        status_code=202,
        openapi_extra=json_body_schema(FrozenModelRequest),
    )
    @app.post(
        "/api/v1/benchmarks/{benchmark_id}/evaluations",
        status_code=202,
        openapi_extra=json_body_schema(FrozenModelRequest),
    )
    def evaluate_final(
        benchmark_id: RegistryIdentifier,
        identity: Identity,
        intake: ModelBody,
        idempotency_key: Key,
        http_request: Request,
        response: Response,
    ) -> AdminRunView:
        record = administration.submit_final_evaluation(
            identity,
            benchmark_id,
            intake.model_version_id,
            idempotency_key=idempotency_key,
            launch_source=submission_source(http_request, identity),
        )
        response.headers["Location"] = f"/api/v1/evaluations/{record.run_id}"
        return _run(record)
