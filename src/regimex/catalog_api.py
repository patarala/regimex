"""Create, inspect and import datasets and reference sets."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlencode
from uuid import uuid4

from fastapi import Depends, FastAPI, Query, Request, Response
from pydantic import AfterValidator, AwareDatetime, ConfigDict, Field, RootModel

from regimex.admin_contracts import (
    DatasetRecord,
    DatasetSelection,
    DatasetSpec,
    GenerationSpec,
    HumanAnnotations,
    RawGenerationPlan,
    ReferenceGenerationSpec,
    ReferenceImportSpec,
    ReferenceSetRecord,
    RequestFingerprint,
    SplitPolicy,
    catalog_import_id,
    distinct_snapshot_selections,
)
from regimex.api_operations import IdempotencyKey, submission_source
from regimex.api_pagination import Limit, Offset
from regimex.api_runs import AdminRunView, admin_run_view
from regimex.contracts import Identifier, StrictModel
from regimex.data_catalog import (
    CURRENT_TRAINING_SEMANTICS,
    DatasetManifest,
    ReferenceSet,
    content_hash,
    training_profile_id,
)
from regimex.directions import (
    DEFAULT_ANALYSIS_PROFILE,
    TRAINING_PROFILES,
    AnalysisConfig,
    DirectionAnnotations,
)
from regimex.http_json import json_body
from regimex.service_contracts import Principal, RegistryIdentifier

if TYPE_CHECKING:
    from regimex.application.admin_service import AdminService


class GeneratedDatasetRequest(StrictModel):
    mode: Literal["generate"]
    plan: RawGenerationPlan
    splits: SplitPolicy = Field(default_factory=SplitPolicy)


class SnapshotDatasetRequest(StrictModel):
    mode: Literal["snapshots"]
    members: Annotated[
        tuple[DatasetSelection, ...],
        Field(min_length=3, max_length=1000),
        AfterValidator(distinct_snapshot_selections),
    ]


class DatasetRequest(
    RootModel[
        Annotated[GeneratedDatasetRequest | SnapshotDatasetRequest, Field(discriminator="mode")]
    ]
):
    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)


class ReferenceProfileRequest(StrictModel):
    analysis_profile_id: Identifier = DEFAULT_ANALYSIS_PROFILE
    # Keep explicit settings intact for idempotent retries of historical requests.
    analysis: AnalysisConfig = Field(
        default_factory=lambda fields: TRAINING_PROFILES.get(
            fields["analysis_profile_id"], TRAINING_PROFILES[DEFAULT_ANALYSIS_PROFILE]
        )
    )


class AutomaticReferenceRequest(ReferenceProfileRequest):
    mode: Literal["automatic"]
    dataset_id: RegistryIdentifier
    partition: Literal["train", "validation", "test"]


class HumanReferenceRequest(ReferenceProfileRequest):
    mode: Literal["human_import"]
    dataset_id: RegistryIdentifier
    partition: Literal["train", "validation"]
    reviewer: Identifier
    blind_review: bool
    independent: bool
    annotations: HumanAnnotations


class ReferenceRequest(
    RootModel[
        Annotated[AutomaticReferenceRequest | HumanReferenceRequest, Field(discriminator="mode")]
    ]
):
    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)


class DatasetView(StrictModel):
    dataset_id: str
    content_sha256: str
    split_manifest_sha256: str
    snapshot_count: int
    partitions: dict[str, int]
    created_at: AwareDatetime
    manifest_url: str


class DatasetPage(StrictModel):
    items: tuple[DatasetView, ...]
    limit: int
    offset: int
    max_generation_experiments: int


class ReferenceView(StrictModel):
    reference_set_id: str
    dataset_id: str
    content_sha256: str
    partition: Literal["train", "validation", "test"]
    kind: Literal["automatic", "human"]
    policy: str
    independent: bool
    blind_review: bool
    reviewer: str | None
    created_at: AwareDatetime
    annotations_sealed: bool
    current_training_profile: bool
    analysis_profile_id: Identifier | None
    manifest_url: str | None


class ReferencePage(StrictModel):
    items: tuple[ReferenceView, ...]
    limit: int
    offset: int


def _catalog_url(
    resource: Literal["datasets", "reference-sets"], identifier: str, *, manifest: bool = False
) -> str:
    # ASGI decodes slashes before path matching. Leave opaque IDs in the query.
    key = "dataset_id" if resource == "datasets" else "reference_set_id"
    suffix = "/manifest" if manifest else ""
    return f"/api/v1/catalog/{resource}{suffix}?{urlencode({key: identifier})}"


def _dataset(record: DatasetRecord) -> DatasetView:
    counts = dict.fromkeys(("train", "validation", "test"), 0)
    for member in record.manifest.members:
        counts[member.partition] += 1
    return DatasetView(
        dataset_id=record.dataset_id,
        content_sha256=record.manifest.content_sha256,
        split_manifest_sha256=record.manifest.split_manifest_sha256,
        snapshot_count=len(record.snapshot_ids),
        partitions=counts,
        created_at=record.created_at,
        manifest_url=_catalog_url("datasets", record.dataset_id, manifest=True),
    )


def reference_view(record: ReferenceSetRecord) -> ReferenceView:
    references = record.references
    return ReferenceView(
        reference_set_id=references.reference_set_id,
        dataset_id=record.dataset_id,
        content_sha256=references.content_sha256,
        partition=references.partition,
        kind=references.kind,
        policy=references.policy,
        independent=references.independent,
        blind_review=references.blind_review,
        reviewer=references.reviewer,
        created_at=record.created_at,
        annotations_sealed=references.partition == "test",
        current_training_profile=references.semantics == CURRENT_TRAINING_SEMANTICS,
        analysis_profile_id=training_profile_id(references.semantics),
        manifest_url=_catalog_url("reference-sets", references.reference_set_id, manifest=True)
        if references.partition != "test"
        else None,
    )


def install_catalog_routes(
    app: FastAPI, service: AdminService, *, authenticate: Callable[..., Principal]
) -> None:
    Identity = Annotated[Principal, Depends(authenticate)]
    DatasetBody = Annotated[DatasetRequest, Depends(json_body(DatasetRequest))]
    ReferenceBody = Annotated[ReferenceRequest, Depends(json_body(ReferenceRequest))]

    @app.post(
        "/api/v1/datasets",
        status_code=201,
        response_model=None,
        responses={
            201: {"model": DatasetView, "description": "Dataset created from snapshots"},
            202: {"model": AdminRunView, "description": "Dataset generation queued"},
        },
    )
    def create_dataset(
        identity: Identity,
        intake: DatasetBody,
        http_request: Request,
        response: Response,
        idempotency_key: IdempotencyKey,
    ) -> AdminRunView | DatasetView:
        request = intake.root
        digest = content_hash(request.model_dump(mode="json"))
        if isinstance(request, GeneratedDatasetRequest):
            record = service.submit_generation(
                identity,
                GenerationSpec(
                    dataset_id=f"dataset-{uuid4().hex}", plan=request.plan, splits=request.splits
                ),
                idempotency_key=idempotency_key,
                launch_source=submission_source(http_request, identity),
                request_sha256=digest,
            )
            response.status_code = 202
            response.headers["Location"] = f"/api/v1/admin-runs/{record.run_id}"
            return admin_run_view(record)
        dataset_id = catalog_import_id("dataset", owner_id=identity.owner_id, request_sha256=digest)
        dataset = service.create_dataset(
            identity,
            DatasetSpec(dataset_id=dataset_id, members=request.members),
            idempotency_key=idempotency_key,
            request_sha256=digest,
        )
        response.headers["Location"] = _catalog_url("datasets", dataset.dataset_id)
        return _dataset(dataset)

    @app.get("/api/v1/datasets")
    def list_datasets(
        identity: Identity, limit: Limit = 100, offset: Offset = 0, development_only: bool = False
    ) -> DatasetPage:
        return DatasetPage(
            items=tuple(
                _dataset(item)
                for item in service.iter_datasets(
                    identity, development_only=development_only, limit=limit, offset=offset
                )
            ),
            limit=limit,
            offset=offset,
            max_generation_experiments=service.max_generation_experiments,
        )

    @app.get("/api/v1/catalog/datasets")
    def get_dataset(dataset_id: RegistryIdentifier, identity: Identity) -> DatasetView:
        return _dataset(service.get_dataset(identity, dataset_id))

    @app.get("/api/v1/catalog/datasets/manifest")
    def dataset_manifest(dataset_id: RegistryIdentifier, identity: Identity) -> DatasetManifest:
        return service.get_dataset(identity, dataset_id).manifest

    @app.post(
        "/api/v1/reference-sets",
        status_code=201,
        response_model=None,
        responses={
            201: {"model": ReferenceView, "description": "Human references imported"},
            202: {"model": AdminRunView, "description": "Automatic reference generation queued"},
        },
    )
    def create_references(
        identity: Identity,
        intake: ReferenceBody,
        http_request: Request,
        response: Response,
        idempotency_key: IdempotencyKey,
    ) -> AdminRunView | ReferenceView:
        request = intake.root
        fingerprint = RequestFingerprint.for_profile_request(request)
        if isinstance(request, AutomaticReferenceRequest):
            record = service.generate_references(
                identity,
                ReferenceGenerationSpec(
                    dataset_id=request.dataset_id,
                    reference_set_id=f"reference-{uuid4().hex}",
                    partition=request.partition,
                    analysis=request.analysis,
                    analysis_profile_id=request.analysis_profile_id,
                ),
                idempotency_key=idempotency_key,
                launch_source=submission_source(http_request, identity),
                request_sha256=fingerprint,
            )
            response.status_code = 202
            response.headers["Location"] = f"/api/v1/admin-runs/{record.run_id}"
            return admin_run_view(record)
        reference_id = catalog_import_id(
            "reference", owner_id=identity.owner_id, request_sha256=fingerprint.sha256
        )
        references = service.import_references(
            identity,
            ReferenceImportSpec(
                **request.model_dump(exclude={"mode"}), reference_set_id=reference_id
            ),
            idempotency_key=idempotency_key,
            request_sha256=fingerprint,
        )
        view = reference_view(references)
        response.headers["Location"] = _catalog_url("reference-sets", view.reference_set_id)
        return view

    @app.get("/api/v1/reference-sets")
    def list_references(
        identity: Identity,
        limit: Limit = 100,
        offset: Offset = 0,
        dataset_id: RegistryIdentifier | None = None,
    ) -> ReferencePage:
        return ReferencePage(
            items=tuple(
                reference_view(item)
                for item in service.iter_reference_sets(
                    identity, dataset_id=dataset_id, limit=limit, offset=offset
                )
            ),
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/catalog/reference-sets")
    def get_references(reference_set_id: RegistryIdentifier, identity: Identity) -> ReferenceView:
        return reference_view(service.get_reference_set(identity, reference_set_id))

    @app.get("/api/v1/catalog/reference-sets/manifest")
    def reference_manifest(
        reference_set_id: RegistryIdentifier, identity: Identity
    ) -> ReferenceSet:
        return service.get_reference_set(identity, reference_set_id).references

    @app.get("/api/v1/catalog/reference-sets/annotations")
    def reference_annotations(
        reference_set_id: RegistryIdentifier,
        identity: Identity,
        limit: Annotated[int | None, Query(ge=1, le=100)] = None,
        offset: Offset = 0,
    ) -> tuple[DirectionAnnotations, ...]:
        return service.get_reference_annotations(
            identity, reference_set_id, limit=limit, offset=offset
        )
