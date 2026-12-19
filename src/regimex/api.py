"""Authenticated HTTP intake and reads over the persistent analysis application.

The API validates bounded JSON and exposes committed state. It does not import a
backend, probe computation dependencies, fit a model, or accept local file paths.
"""

import asyncio
from collections.abc import Iterator
from io import BytesIO
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, Protocol, TypedDict
from uuid import UUID
from zipfile import ZIP_STORED, ZipFile

from anyio import CapacityLimiter, to_thread
from fastapi import Depends, FastAPI, Header, Query, Request, Response, Security
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import Error as DatabaseError
from pydantic import AwareDatetime, BaseModel, JsonValue, TypeAdapter
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Lifespan, Message, Receive, Scope, Send

from regimex import __version__
from regimex.access_contracts import IntegrationConnectionView
from regimex.analysis_result import AnalysisResult
from regimex.api_operations import OperationView as OperationView
from regimex.api_operations import submission_source
from regimex.application.integration_access import authorize_request, required_scopes
from regimex.application.service import snapshot_bytes
from regimex.application.snapshot_upload import SnapshotUpload
from regimex.auth_contracts import MAX_LOGIN_BYTES, ExternalIdentifier
from regimex.contracts import MAX_INPUT_BYTES, Identifier, StrictModel
from regimex.deletion_api import DeletionAPIService, DeletionPage, install_deletion_routes
from regimex.diagnostic_contracts import QueueStatus
from regimex.exports import ExportV2
from regimex.history_contracts import (
    ExperimentMetadata,
    ExperimentName,
    ExperimentNameUpdate,
    ExperimentSummary,
    WorkspaceLimits,
    WorkspaceSummary,
)
from regimex.http_json import json_body, json_body_schema, parsed_json_body
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.model_registry import ArchitectureInfo, canonical_architecture_id
from regimex.operations import (
    LaunchSource,
    Operation,
    Sha256,
)
from regimex.service_contracts import (
    AnalysisSummary,
    Forbidden,
    HistoryState,
    ModelRecord,
    NotFound,
    Principal,
    RegistryIdentifier,
    ServiceError,
    SnapshotRecord,
    Unauthorized,
)
from regimex.service_settings import DEFAULT_HTTP_QUEUE_LIMIT
from regimex.storage import json_bytes
from regimex.storage_contracts import StorageUsage
from regimex.web import busy_page, install_web_routes, is_workspace_page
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
    ) -> Iterator[tuple[str, bytes]]: ...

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


class SnapshotView(StrictModel):
    snapshot_id: UUID
    source_id: str
    run_id: str
    source_snapshot_id: str
    content_sha256: str
    created_at: AwareDatetime
    export_url: str


class AnalysisView(StrictModel):
    analysis_id: UUID
    snapshot_id: UUID
    snapshot_sha256: Sha256
    source_id: Identifier
    run_id: Identifier
    source_snapshot_id: Identifier
    instrument_ids: tuple[Identifier, ...] = ()
    step_count: int | None = None
    job: OperationView
    result_url: str
    result_available: bool
    report_url: str
    report_available: bool = False
    polling_url: str


class AnalysisIntakeView(StrictModel):
    snapshot: SnapshotView
    analysis: AnalysisView


class AnalysisPage(StrictModel):
    items: tuple[AnalysisView, ...]
    limit: int
    offset: int


class ExperimentView(ExperimentMetadata):
    latest_analysis: AnalysisView | None


class ExperimentPage(StrictModel):
    items: tuple[ExperimentView, ...]
    limit: int
    offset: int


class ModelView(StrictModel):
    model_version_id: str
    architecture_id: str
    bundle_sha256: str
    inference_policy_sha256: str
    quality_status: Literal["validation_only"]
    created_at: AwareDatetime


class ModelPage(StrictModel):
    items: tuple[ModelView, ...]
    limit: int
    offset: int
    active_model_version_id: str | None = None


class WorkspaceView(StrictModel):
    experiments: ExperimentPage
    models: ModelPage
    storage: StorageUsage
    deletions: DeletionPage


class ArchitecturePage(StrictModel):
    items: tuple[ArchitectureInfo, ...]
    limit: int
    offset: int


class ValidationDetail(TypedDict):
    location: list[str]
    type: str
    message: str


class ErrorDescription(TypedDict):
    code: str
    message: str
    details: NotRequired[list[ValidationDetail]]
    detail_count: NotRequired[int]


class APIErrorResponse(StrictModel):
    error: ErrorDescription


def _error(code: str, message: str) -> dict[str, ErrorDescription]:
    return {"error": {"code": code, "message": message}}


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


class RequestAdmission:
    """Share a bounded request queue between readers and submitters."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        limit: int,
        queue_limit: int = DEFAULT_HTTP_QUEUE_LIMIT,
        queue_wait_seconds: float = 2,
    ) -> None:
        if limit < 1:
            raise ValueError("HTTP request concurrency must be positive")
        if queue_limit < 0 or not 0 < queue_wait_seconds < float("inf"):
            raise ValueError("HTTP queue size must be nonnegative and wait must be positive")
        self.app = app
        self.slots = asyncio.Semaphore(limit)
        self.queue_limit = queue_limit
        self.queue_wait_seconds = queue_wait_seconds
        self.waiting = 0
        self.upload_queue_limit = limit
        self.waiting_uploads = 0
        self.extra_readiness_probe = False

    @staticmethod
    def _is_upload(scope: Scope) -> bool:
        # A session exchange or job submission fits within 4 KiB. Bound the number
        # of larger bodies the HTTP transport may buffer while waiting for ASGI.
        headers = Request(scope).headers
        if "transfer-encoding" in headers:
            return True
        lengths = headers.getlist("content-length")
        if not lengths:
            return scope["method"] not in {"GET", "HEAD", "DELETE", "OPTIONS"}
        length = lengths[0]
        return not (
            len(lengths) == 1
            and len(length) <= 4
            and length.isascii()
            and length.isdecimal()
            and int(length) <= 4096
        )

    async def _acquire(self, scope: Scope) -> bool:
        if not self.slots.locked():
            await self.slots.acquire()
            return True
        if self.waiting >= self.queue_limit or scope["path"].startswith("/health/"):
            return False
        upload = self._is_upload(scope)
        if upload:
            if self.waiting_uploads >= self.upload_queue_limit:
                return False
            self.waiting_uploads += 1
        self.waiting += 1
        try:
            async with asyncio.timeout(self.queue_wait_seconds):
                await self.slots.acquire()
            return True
        except TimeoutError:
            return False
        finally:
            self.waiting -= 1
            if upload:
                self.waiting_uploads -= 1

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (
            scope["method"] in {"GET", "HEAD"}
            and (
                scope["path"].startswith("/assets/")
                or scope["path"] == "/health/live"
                or is_workspace_page(scope["path"])
            )
        ):
            await self.app(scope, receive, send)
            return
        # A busy, healthy replica must still be able to answer its load balancer.
        use_probe_slot = (
            scope["method"] in {"GET", "HEAD"}
            and scope["path"] == "/health/ready"
            and self.slots.locked()
            and not self.extra_readiness_probe
        )
        if use_probe_slot:
            self.extra_readiness_probe = True
        elif not await self._acquire(scope):
            headers = {"Retry-After": "1", "Connection": "close", "Cache-Control": "no-store"}
            message = "The service is busy. Try again in a moment."
            if (
                scope["method"] in {"GET", "HEAD"}
                and not scope["path"].startswith(("/api/", "/health/"))
                and "text/html" in Request(scope).headers.get("accept", "")
            ):
                response: Response = busy_page(headers)
            else:
                response = JSONResponse(_error("capacity_limit", message), 503, headers=headers)
            await response(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            if use_probe_slot:
                self.extra_readiness_probe = False
            else:
                self.slots.release()


class BoundedJSONBody:
    """Bound body bytes and total intake time before parsing or storage."""

    def __init__(
        self, app: ASGIApp, *, max_bytes: int = MAX_INPUT_BYTES, timeout_seconds: float = 30
    ) -> None:
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("JSON body capacity must be a positive number of bytes")
        if not 0 < timeout_seconds < float("inf"):
            raise ValueError("HTTP body timeout must be finite and positive")
        self.app = app
        self.max_bytes = max_bytes
        self.timeout_seconds = timeout_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or not scope["path"].startswith("/api/v1/")
            or scope["method"] not in {"POST", "PUT", "PATCH"}
        ):
            await self.app(scope, receive, send)
            return
        limit = self.max_bytes
        if scope["method"] == "POST" and scope["path"] == "/api/v1/session":
            limit = min(limit, MAX_LOGIN_BYTES)
        capacity_error = _error("capacity_limit", f"JSON exceeds the {limit:,}-byte limit.")
        headers = scope.get("headers", [])
        lengths = [value for key, value in headers if key.lower() == b"content-length"]
        try:
            if len(lengths) > 1 or (lengths and not lengths[0].isdigit()):
                raise ValueError
            declared = int(lengths[0]) if lengths else None
        except ValueError:
            await JSONResponse(_error("invalid_request", "Invalid Content-Length."), 400)(
                scope, receive, send
            )
            return
        if declared is not None and declared > limit:
            await JSONResponse(capacity_error, 413, headers={"Connection": "close"})(
                scope, receive, send
            )
            return
        encodings = [value for key, value in headers if key.lower() == b"content-encoding"]
        if encodings and [item.strip().lower() for item in encodings] != [b"identity"]:
            await JSONResponse(
                _error("invalid_request", "Encoded request bodies are unsupported."), 415
            )(scope, receive, send)
            return
        body: bytes | bytearray = b""
        try:
            async with asyncio.timeout(self.timeout_seconds):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    if message["type"] != "http.request":
                        continue
                    chunk = message.get("body", b"")
                    if len(body) + len(chunk) > limit:
                        await JSONResponse(capacity_error, 413, headers={"Connection": "close"})(
                            scope, receive, send
                        )
                        return
                    if declared is not None and len(body) + len(chunk) > declared:
                        await JSONResponse(
                            _error("invalid_request", "Content-Length does not match the body."),
                            400,
                            headers={"Connection": "close"},
                        )(scope, receive, send)
                        return
                    if not body:
                        body = chunk
                    elif chunk:
                        if isinstance(body, bytes):
                            body = bytearray(body)
                        body.extend(chunk)
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            await JSONResponse(
                _error("request_timeout", "Request body was not received in time."),
                408,
                headers={"Connection": "close"},
            )(scope, receive, send)
            return
        del message, chunk
        if declared is not None and declared != len(body):
            await JSONResponse(
                _error("invalid_request", "Content-Length does not match the body."), 400
            )(scope, receive, send)
            return
        delivered = False

        async def replay() -> Message:
            nonlocal body, delivered
            if not delivered:
                delivered = True
                # Release the intake buffer before the handler parses and stores the upload.
                payload = bytes(body)
                body = b""
                return {"type": "http.request", "body": payload, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def _snapshot(record: SnapshotRecord, *, prefix: str = "/api/v1") -> SnapshotView:
    return SnapshotView(
        snapshot_id=record.snapshot_id,
        source_id=record.source_id,
        run_id=record.run_id,
        source_snapshot_id=record.source_snapshot_id,
        content_sha256=record.content_sha256,
        created_at=record.created_at,
        export_url=f"{prefix}/snapshots/{record.snapshot_id}/export",
    )


def _analysis(record: AnalysisSummary, *, prefix: str = "/api/v1") -> AnalysisView:
    return AnalysisView(
        analysis_id=record.analysis_id,
        snapshot_id=record.snapshot_id,
        snapshot_sha256=record.snapshot_sha256,
        source_id=record.source_id,
        run_id=record.run_id,
        source_snapshot_id=record.source_snapshot_id,
        instrument_ids=record.instrument_ids,
        step_count=record.step_count,
        job=OperationView.from_operation(record.operation, prefix=prefix),
        result_url=f"{prefix}/analyses/{record.analysis_id}/result",
        result_available=record.result_available,
        report_url=f"{prefix}/analyses/{record.analysis_id}/report",
        report_available=record.report_available,
        polling_url=f"{prefix}/analyses/{record.analysis_id}",
    )


def _experiment(item: ExperimentSummary, *, prefix: str) -> ExperimentView:
    return ExperimentView.model_validate(
        {
            **item.model_dump(exclude={"latest_analysis"}),
            "latest_analysis": (
                _analysis(item.latest_analysis, prefix=prefix) if item.latest_analysis else None
            ),
        }
    )


def _model(record: ModelRecord) -> ModelView:
    return ModelView(
        model_version_id=record.model_version_id,
        architecture_id=canonical_architecture_id(record.architecture_id),
        bundle_sha256=record.bundle_sha256,
        inference_policy_sha256=record.inference_policy_sha256,
        quality_status=record.quality_status,
        created_at=record.created_at,
    )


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
    http_concurrency_limit: int = 8,
    http_queue_limit: int = DEFAULT_HTTP_QUEUE_LIMIT,
    body_timeout_seconds: float = 30,
) -> FastAPI:
    """Create an app over configured persistence; startup never auto-migrates."""
    app = _API(
        title="Regimex analysis API",
        version="1.1",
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
    if auth_service is not None:
        from regimex.auth_api import install_session_routes

        install_session_routes(app, auth_service)
    bearer = HTTPBearer(auto_error=False)
    integration_limits = None if auth_service is None else auth_service.integration_limits

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, error: ServiceError) -> JSONResponse:
        request.state.integration_id = error.integration_id
        request.state.token_id = error.token_id
        headers = {"Cache-Control": "private, no-store"}
        if error.status_code == 401:
            headers["WWW-Authenticate"] = "Bearer"
        retry_after = getattr(error, "retry_after_seconds", None)
        if isinstance(retry_after, int) and retry_after > 0:
            headers["Retry-After"] = str(retry_after)
        return JSONResponse(_error(error.code, error.message), error.status_code, headers=headers)

    @app.exception_handler(DatabaseError)
    async def database_error(_request: Request, _failure: DatabaseError) -> JSONResponse:
        return JSONResponse(
            _error("infrastructure_failure", "The database is temporarily unavailable."),
            503,
            headers={"Cache-Control": "private, no-store"},
        )

    @app.exception_handler(OSError)
    async def storage_error(_request: Request, _failure: OSError) -> JSONResponse:
        return JSONResponse(
            _error("infrastructure_failure", "Committed storage is temporarily unavailable."),
            503,
            headers={"Cache-Control": "private, no-store"},
        )

    @app.exception_handler(ObjectIntegrityError)
    async def integrity_error(_request: Request, _failure: ObjectIntegrityError) -> JSONResponse:
        return JSONResponse(
            _error("incompatible_artifact", "Committed content failed integrity verification."),
            409,
            headers={"Cache-Control": "private, no-store"},
        )

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, error: HTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(
            error.status_code, "invalid_request"
        )
        return JSONResponse(
            _error(code, str(error.detail)),
            error.status_code,
            headers={"Cache-Control": "private, no-store", **(error.headers or {})},
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        # Pydantic's default errors include submitted values. Never echo tokens,
        # complete exports, or unexpected credential fields into a response.
        # A single bad column may repeat the same diagnostic for every observation.
        # Both interactive clients show the first five and the count of other errors.
        errors = error.errors()
        response = _error("invalid_data", "Request validation failed.")
        response["error"]["details"] = [
            {
                "location": [str(part)[:128] for part in item["loc"][:12]],
                "type": item["type"],
                "message": item["msg"][:512],
            }
            for item in errors[:5]
        ]
        if len(errors) > 5:
            response["error"]["detail_count"] = len(errors)
        return JSONResponse(
            response,
            422,
            headers={"Cache-Control": "private, no-store"},
        )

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
    Limit = Annotated[int, Query(ge=1, le=100)]
    Offset = Annotated[int, Query(ge=0, le=1_000_000)]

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
        return _snapshot(record, prefix=_prefix(identity))

    @app.get("/api/v1/snapshots/{snapshot_id}")
    def get_snapshot(snapshot_id: UUID, identity: Identity) -> SnapshotView:
        return _snapshot(service.get_snapshot(identity, snapshot_id), prefix=_prefix(identity))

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
        request.state.operation_id = record.operation.operation_id
        response.headers["Location"] = f"{_prefix(identity)}/analyses/{record.analysis_id}"
        return _analysis(record, prefix=_prefix(identity))

    @app.get("/api/v1/analyses")
    def list_analyses(
        identity: Identity,
        limit: Limit = 100,
        offset: Offset = 0,
        q: Annotated[str, Query(max_length=128, pattern=r"^[^\x00]*$")] = "",
        state: HistoryState | None = None,
        snapshot_id: UUID | None = None,
    ) -> AnalysisPage:
        return AnalysisPage(
            items=tuple(
                _analysis(item, prefix=_prefix(identity))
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
        q: Annotated[str, Query(max_length=128, pattern=r"^[^\x00]*$")] = "",
        state: HistoryState | None = None,
    ) -> ExperimentPage:
        items = service.list_experiments(identity, limit=limit, offset=offset, q=q, state=state)
        return ExperimentPage(
            items=tuple(_experiment(item, prefix=_prefix(identity)) for item in items),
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
        return _analysis(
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
            items=tuple(_model(item) for item in items),
            limit=limit,
            offset=offset,
            active_model_version_id=active,
        )

    @app.get("/api/v1/model-versions/resolve")
    @app.get("/api/v1/models/{model_version_id}")
    def get_model(model_version_id: RegistryIdentifier, identity: Identity) -> ModelView:
        return _model(service.get_model(identity, model_version_id))

    @app.get("/api/v1/architectures")
    def list_architectures(
        identity: Identity, limit: Limit = 100, offset: Offset = 0
    ) -> ArchitecturePage:
        records = service.list_architectures(identity)
        return ArchitecturePage(items=records[offset : offset + limit], limit=limit, offset=offset)

    @app.get("/api/v1/architectures/{architecture_id}")
    def get_architecture(architecture_id: str, identity: Identity) -> ArchitectureInfo:
        architecture_id = canonical_architecture_id(architecture_id)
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
            return WorkspaceView(
                experiments=ExperimentPage(
                    items=tuple(
                        _experiment(item, prefix=_prefix(identity)) for item in summary.experiments
                    ),
                    limit=limits.experiments,
                    offset=0,
                ),
                models=ModelPage(
                    items=tuple(_model(item) for item in summary.models),
                    active_model_version_id=summary.active_model_version_id,
                    limit=limits.models,
                    offset=0,
                ),
                storage=summary.storage,
                deletions=DeletionPage(items=summary.deletions, limit=limits.deletions, offset=0),
            )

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
        from regimex.integration_api import install_delegated_routes, install_integration_routes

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
            request.state.operation_id = record.operation.operation_id
            prefix = _prefix(identity)
            analysis = _analysis(record, prefix=prefix)
            response.headers["Location"] = analysis.polling_url
            return AnalysisIntakeView(
                snapshot=_snapshot(snapshot, prefix=prefix), analysis=analysis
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
            summary = service.get_analysis_summary(identity, analysis_id)
            if summary.operation.state != "succeeded" or not summary.result_available:
                raise ServiceError(
                    "result_pending", "The analysis has no committed successful result.", 409
                )
            if include_report and not summary.report_available:
                raise ServiceError(
                    "report_unavailable",
                    "This saved analysis has no available offline report.",
                    404,
                )
            analysis = json_bytes(
                _analysis(summary, prefix=_prefix(identity)).model_dump(mode="json")
            )
            if len(analysis) > 128 * 1024:
                raise ObjectIntegrityError("analysis metadata exceeds the delivery limit")
            with BytesIO() as buffer:
                # Finish authorization and integrity checks before sending any response bytes.
                with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
                    archive.writestr("analysis.json", analysis)
                    for name, document in service.delivery_documents(
                        identity, analysis_id, include_report=include_report
                    ):
                        archive.writestr(name, document)
                        del document
                return Response(
                    buffer.getvalue(),
                    media_type="application/zip",
                    headers={
                        "Cache-Control": "private, no-store",
                        "X-Content-Type-Options": "nosniff",
                        "Content-Disposition": f'attachment; filename="regimex-{analysis_id}.zip"',
                    },
                )

        install_integration_routes(
            app, IntegrationRepository(auth_service.repository.database), authenticate=principal
        )
        install_delegated_routes(app)
    return app
