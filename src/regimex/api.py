"""Authenticated HTTP intake and reads over the persistent analysis application.

The API validates bounded JSON and exposes committed state. It does not import a
backend, probe computation dependencies, fit a model, or accept local file paths.
"""

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, Protocol
from uuid import UUID

from anyio import CapacityLimiter, to_thread
from fastapi import Depends, FastAPI, Header, Request, Response, Security
from fastapi.openapi.utils import get_openapi
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, JsonValue, TypeAdapter
from starlette.types import Lifespan

from regimex import __version__
from regimex.access_contracts import IntegrationConnectionView
from regimex.analysis_result import AnalysisResult
from regimex.api_operations import OperationView as OperationView
from regimex.api_operations import submission_source
from regimex.api_pagination import Limit, Offset, Search
from regimex.api_workspace import (
    AnalysisIntakeView,
    AnalysisPage,
    ExperimentPage,
    ModelPage,
    ModelView,
    WorkspaceView,
    accepted_analysis,
    analysis_view,
    experiment_view,
    model_view,
    snapshot_view,
    workspace_view,
)
from regimex.api_workspace import (
    AnalysisView as AnalysisView,
)
from regimex.api_workspace import (
    SnapshotView as SnapshotView,
)
from regimex.application.integration_access import authorize_request, required_scopes
from regimex.application.service import snapshot_bytes
from regimex.application.snapshot_upload import SnapshotUpload
from regimex.auth_contracts import ExternalIdentifier
from regimex.contracts import Identifier, StrictModel
from regimex.deletion_api import DeletionAPIService, install_deletion_routes
from regimex.diagnostic_contracts import QueueStatus
from regimex.exports import ExportV2
from regimex.history_contracts import (
    ExperimentName,
    ExperimentNameUpdate,
    ExperimentSummary,
    WorkspaceLimits,
    WorkspaceSummary,
)
from regimex.http_errors import APIErrorResponse, install_error_handlers
from regimex.http_intake import BoundedJSONBody, RequestAdmission
from regimex.http_json import json_body, json_body_schema, parsed_json_body
from regimex.model_registry import ArchitectureInfo
from regimex.operations import (
    LaunchSource,
    Operation,
)
from regimex.service_contracts import (
    AnalysisSummary,
    Forbidden,
    HistoryState,
    ModelRecord,
    NotFound,
    Principal,
    RegistryIdentifier,
    SnapshotRecord,
    Unauthorized,
)
from regimex.service_settings import (
    DEFAULT_HTTP_BODY_TIMEOUT_SECONDS,
    DEFAULT_HTTP_CONCURRENCY_LIMIT,
    DEFAULT_HTTP_QUEUE_LIMIT,
)
from regimex.storage_contracts import StorageUsage
from regimex.web import install_web_routes
from regimex.web.report_runtime import preview_html

if TYPE_CHECKING:
    from regimex.admin_api import AdminAPIService
    from regimex.application.auth import AuthService
    from regimex.benchmark_api import BenchmarkAPIService


class AnalysisAPIService(Protocol):
    """The HTTP boundary depends on application operations, never SQL or models."""

    def authenticate(self, raw_token: str) -> Principal: ...

    def is_ready(self, *, require_model: bool = False) -> bool: ...

    def get_service_status(self, principal: Principal) -> QueueStatus: ...

    def storage_usage(self, principal: Principal) -> StorageUsage: ...

    def workspace(self, principal: Principal, limits: WorkspaceLimits) -> WorkspaceSummary: ...

    def integration_storage_usage(
        self, principal: Principal, integration_id: UUID
    ) -> StorageUsage: ...

    def create_snapshot(self, principal: Principal, export: SnapshotUpload) -> SnapshotRecord: ...

    def get_snapshot(self, principal: Principal, snapshot_id: UUID) -> SnapshotRecord: ...

    def read_snapshot(self, principal: Principal, snapshot_id: UUID) -> ExportV2: ...

    def accept_analysis(
        self,
        principal: Principal,
        snapshot_id: UUID,
        *,
        model_version_id: str = "active",
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        retry_of: UUID | None = None,
    ) -> AnalysisSummary: ...

    def list_analysis_summaries(
        self,
        principal: Principal,
        *,
        limit: int = 100,
        offset: int = 0,
        q: str = "",
        state: HistoryState | None = None,
        snapshot_id: UUID | None = None,
    ) -> tuple[AnalysisSummary, ...]: ...

    def get_analysis_summary(self, principal: Principal, analysis_id: UUID) -> AnalysisSummary: ...

    def read_result(self, principal: Principal, analysis_id: UUID) -> bytes: ...

    def read_report(self, principal: Principal, analysis_id: UUID) -> bytes: ...

    def delivery_documents(
        self, principal: Principal, analysis_id: UUID, *, include_report: bool
    ) -> tuple[AnalysisSummary, Iterator[tuple[str, bytes]]]: ...

    def compare_analyses(self, principal: Principal, first_id: UUID, second_id: UUID) -> bytes: ...

    def list_experiments(
        self,
        principal: Principal,
        *,
        limit: int = 100,
        offset: int = 0,
        q: str = "",
        state: HistoryState | None = None,
    ) -> tuple[ExperimentSummary, ...]: ...

    def rename_experiment(
        self, principal: Principal, snapshot_id: UUID, update: ExperimentNameUpdate
    ) -> ExperimentName: ...

    def get_operation(self, principal: Principal, operation_id: UUID) -> Operation: ...

    def cancel_operation(self, principal: Principal, operation_id: UUID) -> Operation: ...

    def model_catalog(
        self,
        principal: Principal,
        *,
        limit: int,
        offset: int,
        published_only: bool,
    ) -> tuple[tuple[ModelRecord, ...], str | None]: ...

    def get_model(self, principal: Principal, model_version_id: str) -> ModelRecord: ...

    def list_architectures(self, principal: Principal) -> tuple[ArchitectureInfo, ...]: ...


class AnalysisRequest(StrictModel):
    snapshot_id: UUID
    model_version_id: RegistryIdentifier = "active"


class ValidationResult(StrictModel):
    schema_version: str
    content_sha256: str
    source_id: str
    run_id: str
    source_snapshot_id: str
    step_count: int
    instrument_ids: tuple[str, ...]


class ArchitecturePage(StrictModel):
    items: tuple[ArchitectureInfo, ...]
    limit: int
    offset: int
    max_training_group_size: int | None = Field(default=None, exclude_if=lambda size: size is None)
    warm_inference_architectures: tuple[str, ...] = Field(
        default=(), exclude_if=lambda ids: not ids
    )


def _html_report(payload: bytes, *, filename: str | None = None) -> Response:
    headers = {
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
    }
    if filename is not None:
        headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    else:
        # A separate document can use its own embedded CSP; srcdoc would inherit
        # the workspace policy, which intentionally excludes inline scripts.
        headers["Content-Security-Policy"] = (
            "sandbox allow-scripts allow-downloads; frame-ancestors 'self'"
        )
    return Response(payload, media_type="text/html", headers=headers)


def _prefix(identity: Principal) -> str:
    return "/api/v1/integration" if identity.run_scope is not None else "/api/v1"


class _API(FastAPI):
    def openapi(self) -> dict[str, Any]:
        if self.openapi_schema is None:
            schema = get_openapi(
                title=self.title,
                version=self.version,
                description=self.description,
                routes=self.routes,
            )
            schema["info"]["x-regimex-version"] = __version__
            components = schema.setdefault("components", {}).setdefault("schemas", {})
            schema_models: tuple[type[BaseModel], ...] = (
                *self.state.request_models,
                APIErrorResponse,
            )
            for model in schema_models:
                body_schema = model.model_json_schema(ref_template="#/components/schemas/{model}")
                components.update(body_schema.pop("$defs", {}))
                components[model.__name__] = body_schema
            assertion_schema = TypeAdapter(ExternalIdentifier).json_schema()
            for path, methods in schema["paths"].items():
                for operation in methods.values():
                    if path.startswith("/api/v1/integration/"):
                        # Auth reads raw headers to detect duplicates. FastAPI cannot infer them.
                        operation.setdefault("parameters", []).extend(
                            {
                                "name": name,
                                "in": "header",
                                "required": True,
                                "description": description,
                                "schema": assertion_schema,
                            }
                            for name, description in (
                                ("X-Regimex-Subject", "Authenticated simulator user ID."),
                                ("X-Regimex-Run-ID", "Run ID from the completed export."),
                            )
                        )
                    responses = operation["responses"]
                    if "requestBody" in operation or "422" in responses:
                        responses["422"] = {
                            "description": "Invalid request data",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/APIErrorResponse"}
                                }
                            },
                        }
            self.openapi_schema = schema
        return self.openapi_schema


def create_app(
    service: AnalysisAPIService,
    *,
    lifespan: Lifespan[FastAPI] | None = None,
    admin_service: AdminAPIService | None = None,
    benchmark_service: BenchmarkAPIService | None = None,
    auth_service: AuthService | None = None,
    deletion_service: DeletionAPIService | None = None,
    http_concurrency_limit: int = DEFAULT_HTTP_CONCURRENCY_LIMIT,
    http_queue_limit: int = DEFAULT_HTTP_QUEUE_LIMIT,
    body_timeout_seconds: float = DEFAULT_HTTP_BODY_TIMEOUT_SECONDS,
) -> FastAPI:
    """Create an app over configured persistence; startup never auto-migrates."""
    app = _API(
        title="Regimex analysis API",
        version="2.0",
        lifespan=lifespan,
        description=(
            "Upload a completed schema-2.1 snapshot, submit a saved-model analysis with an "
            "Idempotency-Key, and poll its job and committed JSON result. Opaque bearer "
            "credentials are provisioned operationally. The standalone page exchanges a "
            "token for a short-lived session. Dedicated integration routes bind a trusted "
            "backend's subject and run assertions to its configured source scope."
        ),
    )
    # Starlette matches routes in declaration order. A cold browser requests
    # many modules before making its first authenticated API call.
    install_web_routes(app)
    app.add_middleware(BoundedJSONBody, timeout_seconds=body_timeout_seconds)
    app.add_middleware(RequestAdmission, limit=http_concurrency_limit, queue_limit=http_queue_limit)
    app.state.request_models = (
        ExportV2,
        AnalysisRequest,
        ExperimentNameUpdate,
    )

    bearer = HTTPBearer(auto_error=False)
    integration_limits = None if auth_service is None else auth_service.integration_limits

    install_error_handlers(app)

    def principal(
        request: Request,
        response: Response,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
    ) -> Principal:
        response.headers["Cache-Control"] = "private, no-store"
        if auth_service is not None:
            from regimex.auth_api import request_auth

            delegated = request.url.path.startswith("/api/v1/integration/")
            route_path = getattr(request.scope.get("route"), "path", "")
            identity = auth_service.resolve(
                request_auth(request),
                delegated=delegated,
                integration_scopes=required_scopes(request.method, route_path) if delegated else (),
            )
        else:
            if credentials is None or credentials.scheme.lower() != "bearer":
                raise Unauthorized
            token = credentials.credentials.lstrip(" ")
            if len(token) > 1024 or not token or any(character.isspace() for character in token):
                raise Unauthorized
            identity = service.authenticate(token)
            if any(
                name in request.headers
                for name in (
                    "x-external-user-id",
                    "x-external-owner-id",
                    "x-owner-id",
                    "x-source-namespace",
                    "x-regimex-subject",
                    "x-regimex-run-id",
                )
            ):
                raise Forbidden(
                    "External owner or source headers are unsupported by this endpoint."
                )
        request.state.principal = identity
        if identity.role == "integration":
            route = request.scope.get("route")
            authorize_request(identity, request.method, getattr(route, "path", ""))
            if integration_limits is not None and identity.run_scope is None:
                integration_limits.consume(identity)
        return identity

    Identity = Annotated[Principal, Depends(principal)]
    Upload = Annotated[SnapshotUpload, Depends(parsed_json_body(SnapshotUpload))]
    Intake = Annotated[AnalysisRequest, Depends(json_body(AnalysisRequest))]
    NameUpdate = Annotated[ExperimentNameUpdate, Depends(json_body(ExperimentNameUpdate))]

    @app.api_route("/health/live", methods=["GET", "HEAD"], include_in_schema=False)
    async def live(response: Response) -> dict[str, str]:
        response.headers["Cache-Control"] = "no-store"
        return {"status": "alive"}

    # Readiness also needs a database thread when ordinary handlers occupy theirs.
    readiness_worker = CapacityLimiter(1)

    @app.api_route("/health/ready", methods=["GET", "HEAD"], include_in_schema=False)
    async def ready(response: Response) -> dict[str, JsonValue]:
        database = await to_thread.run_sync(service.is_ready, limiter=readiness_worker)
        response.status_code = 200 if database else 503
        response.headers["Cache-Control"] = "no-store"
        return {"status": "ready" if database else "unavailable", "database": database}

    @app.api_route("/health/models", methods=["GET", "HEAD"], include_in_schema=False)
    def model_readiness(response: Response) -> dict[str, JsonValue]:
        configured = service.is_ready(require_model=True)
        response.status_code = 200 if configured else 503
        response.headers["Cache-Control"] = "no-store"
        return {"deployment_configured": configured, "worker_capability": "not_probed"}

    @app.get("/api/v1/connection")
    def integration_connection(request: Request, identity: Identity) -> IntegrationConnectionView:
        if (
            identity.role != "integration"
            or identity.source_namespace is None
            or identity.integration_id is None
            or any(header in request.headers for header in ("origin", "sec-fetch-site", "cookie"))
        ):
            raise Forbidden("Connection diagnostics require an integration backend credential.")
        return IntegrationConnectionView(
            source_namespace=identity.source_namespace,
            scopes=identity.integration_scopes,
        )

    @app.post("/api/v1/validate", openapi_extra=json_body_schema(ExportV2))
    def validate_export(identity: Identity, upload: Upload) -> ValidationResult:
        export = upload.export
        if identity.role == "integration" and export.source.source_id != identity.source_namespace:
            raise Forbidden("The export source is outside this integration credential's scope.")
        if identity.run_scope is not None and export.source.run_id != identity.run_scope:
            raise Forbidden("The export run is outside this integration request's scope.")
        snapshot_bytes(upload)
        return ValidationResult(
            schema_version=export.schema_version,
            content_sha256=export.content_sha256,
            source_id=export.source.source_id,
            run_id=export.source.run_id,
            source_snapshot_id=export.source.snapshot_id,
            step_count=export.time_grid.step_count,
            instrument_ids=tuple(item.instrument_id for item in export.instruments),
        )

    @app.post("/api/v1/snapshots", status_code=201, openapi_extra=json_body_schema(ExportV2))
    def create_snapshot(identity: Identity, export: Upload, response: Response) -> SnapshotView:
        record = service.create_snapshot(identity, export)
        response.headers["Location"] = f"{_prefix(identity)}/snapshots/{record.snapshot_id}"
        return snapshot_view(record, prefix=_prefix(identity))

    @app.get("/api/v1/snapshots/{snapshot_id}")
    def get_snapshot(snapshot_id: UUID, identity: Identity) -> SnapshotView:
        return snapshot_view(service.get_snapshot(identity, snapshot_id), prefix=_prefix(identity))

    @app.get("/api/v1/snapshots/{snapshot_id}/export")
    def download_snapshot(snapshot_id: UUID, identity: Identity, response: Response) -> ExportV2:
        response.headers["Content-Disposition"] = f'attachment; filename="{snapshot_id}.json"'
        return service.read_snapshot(identity, snapshot_id)

    @app.post("/api/v1/analyses", status_code=202, openapi_extra=json_body_schema(AnalysisRequest))
    def submit_analysis(
        identity: Identity,
        intake: Intake,
        request: Request,
        response: Response,
        idempotency_key: Annotated[Identifier, Header(alias="Idempotency-Key")],
    ) -> AnalysisView:
        record = service.accept_analysis(
            identity,
            intake.snapshot_id,
            model_version_id=intake.model_version_id,
            launch_source=submission_source(request, identity, command="regimex analyze"),
            idempotency_key=idempotency_key,
        )
        return accepted_analysis(request, response, record, prefix=_prefix(identity))

    @app.get("/api/v1/analyses")
    def list_analyses(
        identity: Identity,
        limit: Limit = 100,
        offset: Offset = 0,
        q: Search = "",
        state: HistoryState | None = None,
        snapshot_id: UUID | None = None,
    ) -> AnalysisPage:
        return AnalysisPage(
            items=tuple(
                analysis_view(item, prefix=_prefix(identity))
                for item in service.list_analysis_summaries(
                    identity, limit=limit, offset=offset, q=q, state=state, snapshot_id=snapshot_id
                )
            ),
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/experiments")
    def list_experiments(
        identity: Identity,
        limit: Limit = 100,
        offset: Offset = 0,
        q: Search = "",
        state: HistoryState | None = None,
    ) -> ExperimentPage:
        items = service.list_experiments(identity, limit=limit, offset=offset, q=q, state=state)
        return ExperimentPage(
            items=tuple(experiment_view(item, prefix=_prefix(identity)) for item in items),
            limit=limit,
            offset=offset,
        )

    @app.patch(
        "/api/v1/experiments/{snapshot_id}/name",
        openapi_extra=json_body_schema(ExperimentNameUpdate),
    )
    def rename_experiment(
        snapshot_id: UUID, payload: NameUpdate, identity: Identity
    ) -> ExperimentName:
        return service.rename_experiment(identity, snapshot_id, payload)

    @app.get("/api/v1/analyses/{analysis_id}")
    def get_analysis(analysis_id: UUID, identity: Identity) -> AnalysisView:
        return analysis_view(
            service.get_analysis_summary(identity, analysis_id), prefix=_prefix(identity)
        )

    @app.get("/api/v1/analyses/{analysis_id}/result", response_model=AnalysisResult)
    def get_result(analysis_id: UUID, identity: Identity) -> Response:
        return Response(
            service.read_result(identity, analysis_id),
            media_type="application/json",
            headers={
                "Cache-Control": "private, no-store",
                "Content-Disposition": f'attachment; filename="{analysis_id}.json"',
            },
        )

    @app.get("/api/v1/analyses/{analysis_id}/report", response_class=HTMLResponse)
    def get_report(analysis_id: UUID, identity: Identity) -> Response:
        return _html_report(
            service.read_report(identity, analysis_id),
            filename=f"regimex-analysis-{analysis_id}.html",
        )

    @app.get("/api/v1/analyses/{analysis_id}/report/preview", include_in_schema=False)
    def preview_report(analysis_id: UUID, identity: Identity) -> Response:
        return _html_report(preview_html(service.read_report(identity, analysis_id)))

    @app.get("/api/v1/analyses/{analysis_id}/comparison", response_class=HTMLResponse)
    def compare_analyses(analysis_id: UUID, other: UUID, identity: Identity) -> Response:
        return _html_report(
            service.compare_analyses(identity, analysis_id, other),
            filename=f"regimex-comparison-{analysis_id}-{other}.html",
        )

    @app.get("/api/v1/analyses/{analysis_id}/comparison/preview", include_in_schema=False)
    def preview_comparison(analysis_id: UUID, other: UUID, identity: Identity) -> Response:
        return _html_report(service.compare_analyses(identity, analysis_id, other))

    @app.get("/api/v1/jobs/{operation_id}")
    def get_job(operation_id: UUID, identity: Identity) -> OperationView:
        return OperationView.from_operation(
            service.get_operation(identity, operation_id), prefix=_prefix(identity)
        )

    @app.post("/api/v1/jobs/{operation_id}/cancel")
    def cancel_job(operation_id: UUID, identity: Identity) -> OperationView:
        return OperationView.from_operation(
            service.cancel_operation(identity, operation_id), prefix=_prefix(identity)
        )

    @app.get("/api/v1/service-status")
    def service_status(identity: Identity) -> QueueStatus:
        return service.get_service_status(identity)

    @app.get("/api/v1/storage")
    def storage_usage(identity: Identity) -> StorageUsage:
        return service.storage_usage(identity)

    @app.get("/api/v1/admin/integrations/{integration_id}/storage")
    def integration_storage(integration_id: UUID, identity: Identity) -> StorageUsage:
        return service.integration_storage_usage(identity, integration_id)

    @app.get("/api/v1/models")
    def list_models(
        identity: Identity,
        limit: Limit = 100,
        offset: Offset = 0,
        published_only: bool = False,
    ) -> ModelPage:
        items, active = service.model_catalog(
            identity, limit=limit, offset=offset, published_only=published_only
        )
        return ModelPage(
            items=tuple(model_view(item) for item in items),
            limit=limit,
            offset=offset,
            active_model_version_id=active,
        )

    @app.get("/api/v1/model-versions/resolve")
    def get_model(model_version_id: RegistryIdentifier, identity: Identity) -> ModelView:
        return model_view(service.get_model(identity, model_version_id))

    @app.get("/api/v1/architectures")
    def list_architectures(
        identity: Identity, limit: Limit = 100, offset: Offset = 0
    ) -> ArchitecturePage:
        records = service.list_architectures(identity)
        return ArchitecturePage(
            items=records[offset : offset + limit],
            limit=limit,
            offset=offset,
            max_training_group_size=admin_service.max_training_group_size
            if admin_service is not None and identity.role == "admin"
            else None,
            warm_inference_architectures=admin_service.warm_inference_architectures
            if admin_service is not None and identity.role == "admin"
            else (),
        )

    @app.get("/api/v1/architectures/{architecture_id}")
    def get_architecture(architecture_id: str, identity: Identity) -> ArchitectureInfo:
        for item in service.list_architectures(identity):
            if item.architecture_id == architecture_id:
                return item
        raise NotFound

    if deletion_service is not None:
        install_deletion_routes(app, deletion_service, authenticate=principal)

    @app.get("/api/v1/workspace")
    def workspace(identity: Identity) -> WorkspaceView:
        """Load the first Analyses pages together for a user or an administrator."""
        limits = WorkspaceLimits()
        summary = service.workspace(identity, limits)
        if deletion_service is None:
            # A partial application must not expose receipts through the combined read.
            summary = replace(summary, deletions=())
        return workspace_view(summary, limits, prefix=_prefix(identity))

    if auth_service is not None:
        from regimex.auth_api import install_session_routes

        install_session_routes(app, auth_service, workspace=workspace)

    if admin_service is not None:
        from regimex.admin_api import install_admin_routes

        install_admin_routes(app, admin_service, authenticate=principal)
    if benchmark_service is not None:
        from regimex.benchmark_api import install_benchmark_routes

        if admin_service is None:
            raise ValueError("Benchmark routes require the administrative evaluation service")
        install_benchmark_routes(app, benchmark_service, admin_service, authenticate=principal)
    if auth_service is not None:
        from regimex.infrastructure.integration_repository import IntegrationRepository
        from regimex.integration_api import (
            delivery_response,
            install_delegated_routes,
            install_integration_routes,
        )

        @app.post(
            "/api/v1/integration/analysis-intake",
            status_code=202,
            openapi_extra=json_body_schema(ExportV2),
            tags=["Integration backend"],
        )
        def integration_analysis_intake(
            identity: Identity,
            export: Upload,
            request: Request,
            response: Response,
            idempotency_key: Annotated[Identifier, Header(alias="Idempotency-Key")],
            retry_of: UUID | None = None,
        ) -> AnalysisIntakeView:
            snapshot = service.create_snapshot(identity, export)
            record = service.accept_analysis(
                identity,
                snapshot.snapshot_id,
                idempotency_key=idempotency_key,
                retry_of=retry_of,
                launch_source=submission_source(request, identity),
            )
            prefix = _prefix(identity)
            return AnalysisIntakeView(
                snapshot=snapshot_view(snapshot, prefix=prefix),
                analysis=accepted_analysis(request, response, record, prefix=prefix),
            )

        @app.get(
            "/api/v1/integration/analyses/{analysis_id}/delivery",
            response_class=Response,
            responses={
                200: {
                    "content": {
                        "application/zip": {"schema": {"type": "string", "format": "binary"}}
                    }
                }
            },
            tags=["Integration backend"],
        )
        def integration_delivery(
            analysis_id: UUID, identity: Identity, include_report: bool = False
        ) -> Response:
            summary, documents = service.delivery_documents(
                identity, analysis_id, include_report=include_report
            )
            return delivery_response(analysis_view(summary, prefix=_prefix(identity)), documents)

        install_integration_routes(
            app, IntegrationRepository(auth_service.repository.database), authenticate=principal
        )
        install_delegated_routes(app)
    return app
