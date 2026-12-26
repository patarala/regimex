"""Platform connections, delegated analysis routes and result downloads."""

from collections.abc import Callable, Iterator
from enum import Enum
from io import BytesIO
from typing import Annotated
from uuid import UUID
from zipfile import ZIP_STORED, ZipFile

from fastapi import Depends, FastAPI, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import Field

from regimex.access_contracts import (
    ACCESS_TOKEN_LENGTH,
    AccessEventView,
    IntegrationCreate,
    IntegrationKeyCreate,
    IntegrationKeyView,
    IntegrationUpdate,
    IntegrationView,
)
from regimex.api_pagination import Limit, Offset, Search
from regimex.api_workspace import AnalysisView
from regimex.application.integration_access import DELEGATED_OPERATIONS
from regimex.contracts import StrictModel
from regimex.http_json import json_body, json_body_schema
from regimex.infrastructure.integration_repository import IntegrationRepository
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.service_contracts import Principal
from regimex.storage import json_bytes

MAX_DELIVERY_METADATA_BYTES = 128 * 1024


def delivery_response(analysis: AnalysisView, documents: Iterator[tuple[str, bytes]]) -> Response:
    """Verify all committed documents before sending the first byte to the simulator."""
    metadata = json_bytes(analysis.model_dump(mode="json"))
    if len(metadata) > MAX_DELIVERY_METADATA_BYTES:
        raise ObjectIntegrityError("analysis metadata exceeds the delivery limit")
    with BytesIO() as buffer:
        with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
            archive.writestr("analysis.json", metadata)
            for name, document in documents:
                archive.writestr(name, document)
                # Release this document before the iterator loads the next one.
                del document
        return Response(
            buffer.getvalue(),
            media_type="application/zip",
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "Content-Disposition": f'attachment; filename="regimex-{analysis.analysis_id}.zip"',
            },
        )


class IntegrationPage(StrictModel):
    items: tuple[IntegrationView, ...]
    limit: int
    offset: int


class IntegrationKeyPage(StrictModel):
    items: tuple[IntegrationKeyView, ...]
    limit: int
    offset: int


class AccessEventPage(StrictModel):
    items: tuple[AccessEventView, ...]
    limit: int
    offset: int


class IntegrationKeyIssued(StrictModel):
    key: IntegrationKeyView
    token: Annotated[
        str, Field(min_length=ACCESS_TOKEN_LENGTH, max_length=ACCESS_TOKEN_LENGTH, repr=False)
    ]


def install_delegated_routes(app: FastAPI) -> None:
    """Expose the method and response contract shared with simulator backends."""
    for route in tuple(app.routes):
        if not isinstance(route, APIRoute) or not route.methods:
            continue
        methods = sorted(
            method for method in route.methods if (method, route.path) in DELEGATED_OPERATIONS
        )
        if methods:
            app.add_api_route(
                "/api/v1/integration" + route.path.removeprefix("/api/v1"),
                route.endpoint,
                methods=methods,
                response_model=route.response_model,
                response_class=route.response_class,
                responses=route.responses,
                status_code=route.status_code,
                openapi_extra=route.openapi_extra,
                include_in_schema=route.include_in_schema,
                tags=["Integration backend"],
                name="integration_" + route.name,
            )


def install_integration_routes(
    app: FastAPI,
    repository: IntegrationRepository,
    *,
    authenticate: Callable[..., Principal],
) -> None:
    Identity = Annotated[Principal, Depends(authenticate)]
    CreateBody = Annotated[IntegrationCreate, Depends(json_body(IntegrationCreate))]
    UpdateBody = Annotated[IntegrationUpdate, Depends(json_body(IntegrationUpdate))]
    KeyBody = Annotated[IntegrationKeyCreate, Depends(json_body(IntegrationKeyCreate))]
    app.state.request_models += (IntegrationCreate, IntegrationUpdate, IntegrationKeyCreate)
    prefix = "/api/v1/admin/integrations"
    tags: list[str | Enum] = ["Integration administration"]

    @app.get(prefix, tags=tags)
    def connections(
        identity: Identity, limit: Limit = 50, offset: Offset = 0, q: Search = ""
    ) -> IntegrationPage:
        return IntegrationPage(
            items=repository.list(identity, q=q, limit=limit, offset=offset),
            limit=limit,
            offset=offset,
        )

    @app.post(prefix, status_code=201, tags=tags, openapi_extra=json_body_schema(IntegrationCreate))
    def create_connection(
        identity: Identity, intake: CreateBody, response: Response
    ) -> IntegrationView:
        record = repository.create(identity, intake)
        response.headers["Location"] = f"{prefix}/{record.integration_id}"
        return record

    @app.get(prefix + "/{integration_id}", tags=tags)
    def connection(integration_id: UUID, identity: Identity) -> IntegrationView:
        return repository.get(identity, integration_id)

    @app.patch(
        prefix + "/{integration_id}", tags=tags, openapi_extra=json_body_schema(IntegrationUpdate)
    )
    def update_connection(
        integration_id: UUID, identity: Identity, intake: UpdateBody
    ) -> IntegrationView:
        return repository.update(identity, integration_id, intake)

    @app.get(prefix + "/{integration_id}/keys", tags=tags)
    def keys(
        integration_id: UUID, identity: Identity, limit: Limit = 50, offset: Offset = 0
    ) -> IntegrationKeyPage:
        return IntegrationKeyPage(
            items=repository.list_keys(identity, integration_id, limit=limit, offset=offset),
            limit=limit,
            offset=offset,
        )

    @app.post(
        prefix + "/{integration_id}/keys",
        status_code=201,
        response_model=IntegrationKeyIssued,
        tags=tags,
        openapi_extra=json_body_schema(IntegrationKeyCreate),
    )
    def issue_key(integration_id: UUID, identity: Identity, intake: KeyBody) -> JSONResponse:
        issued = repository.issue_key(identity, integration_id, intake)
        # The only response containing this secret. Metadata and audit routes
        # never retrieve or reproduce a credential.
        return JSONResponse(
            {"key": issued.key.model_dump(mode="json"), "token": issued.token.get_secret_value()},
            status_code=201,
            headers={"Cache-Control": "private, no-store", "Pragma": "no-cache"},
        )

    @app.post(prefix + "/{integration_id}/keys/{token_id}/revoke", tags=tags, status_code=204)
    def revoke_key(integration_id: UUID, token_id: UUID, identity: Identity) -> Response:
        repository.revoke_key(identity, integration_id, token_id)
        return Response(status_code=204, headers={"Cache-Control": "private, no-store"})

    @app.get(prefix + "/{integration_id}/events", tags=tags)
    def events(
        integration_id: UUID, identity: Identity, limit: Limit = 50, offset: Offset = 0
    ) -> AccessEventPage:
        return AccessEventPage(
            items=repository.events(identity, integration_id, limit=limit, offset=offset),
            limit=limit,
            offset=offset,
        )
