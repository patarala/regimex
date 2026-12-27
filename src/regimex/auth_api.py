"""Optional session routes; no global application mutation on import."""

import logging
from collections.abc import Callable
from datetime import UTC
from typing import Literal

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import Field, SecretStr
from starlette.concurrency import run_in_threadpool

from regimex.access_contracts import ACCESS_TOKEN_LENGTH
from regimex.api_workspace import WorkspaceView
from regimex.application.auth import AuthService
from regimex.auth_contracts import MAX_LOGIN_BYTES, RequestAuth, SessionView
from regimex.contracts import StrictModel
from regimex.http_errors import error_response
from regimex.http_json import has_json_content_type
from regimex.infrastructure.auth_repository import SessionRead
from regimex.json_input import DuplicateJSONField, parse_record
from regimex.service_contracts import ServiceError, Unauthorized

_PRIVATE = {"Cache-Control": "private, no-store", "Pragma": "no-cache"}


class TokenExchange(StrictModel):
    token: SecretStr = Field(min_length=ACCESS_TOKEN_LENGTH, max_length=ACCESS_TOKEN_LENGTH)


class SessionWithWorkspace(SessionView):
    """A null workspace means the optional read failed after authentication."""

    workspace: WorkspaceView | None
    workspace_retry_after_seconds: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )


def request_auth(request: Request) -> RequestAuth:
    return RequestAuth(
        method=request.method,
        scheme=request.url.scheme,
        authority=request.url.netloc,
        headers=tuple(request.headers.raw),
    )


def _clear(response: Response, service: AuthService) -> None:
    response.delete_cookie(
        key=service.cookie_name,
        path="/",
        secure=service.cookie_secure,
        httponly=True,
        samesite="strict",
    )


def _session_response(view: SessionView) -> Response:
    return Response(view.model_dump_json(), media_type="application/json", headers=_PRIVATE)


def _error(error: ServiceError) -> JSONResponse:
    return error_response(error.status_code, error.code, error.message, headers=_PRIVATE)


def _with_workspace(
    view: SessionView, session: SessionRead, load: Callable[[SessionRead], WorkspaceView]
) -> SessionWithWorkspace:
    retry_after = None
    try:
        panels = load(session)
    except Exception as failure:
        # This read is optional. Never clear a verified cookie, expose a database
        # diagnostic or invite an immediate second read of the same panels.
        logging.getLogger(__name__).warning(
            "Could not restore the Analyses panels (%s).", type(failure).__name__
        )
        panels = None
        delay = getattr(failure, "retry_after_seconds", None)
        if type(delay) is int and delay > 0:
            retry_after = delay
    return SessionWithWorkspace(
        principal=view.principal,
        csrf_token=view.csrf_token,
        expires_at=view.expires_at,
        workspace=panels,
        workspace_retry_after_seconds=retry_after,
    )


def install_session_routes(
    app: FastAPI,
    service: AuthService,
    *,
    workspace: Callable[[SessionRead], WorkspaceView] | None = None,
) -> None:
    request_body = {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": TokenExchange.model_json_schema(
                        ref_template="#/components/schemas/{model}"
                    )
                }
            },
        }
    }

    @app.post("/api/v1/session", response_model=SessionView, openapi_extra=request_body)
    async def login(request: Request) -> Response:
        if not has_json_content_type(request):
            return error_response(
                415, "invalid_request", "Login requires application/json.", headers=_PRIVATE
            )
        data = bytearray()
        async for block in request.stream():
            if len(data) + len(block) > MAX_LOGIN_BYTES:
                return error_response(
                    413, "capacity_limit", "Login JSON exceeds its size bound.", headers=_PRIVATE
                )
            data.extend(block)
        try:
            exchange = parse_record(bytes(data), TokenExchange)
        except DuplicateJSONField:
            return error_response(
                400,
                "invalid_request",
                "Ambiguous token exchange fields are unsupported.",
                headers=_PRIVATE,
            )
        except ValueError:
            return error_response(
                422, "invalid_data", "A bounded provisioned token is required.", headers=_PRIVATE
            )
        try:
            issued = await run_in_threadpool(
                service.login, exchange.token.get_secret_value(), request_auth(request)
            )
        except ServiceError as error:
            return _error(error)
        response = _session_response(issued.view)
        response.set_cookie(
            key=service.cookie_name,
            value=issued.cookie_value.get_secret_value(),
            path="/",
            max_age=issued.max_age,
            expires=issued.view.expires_at.astimezone(UTC),
            httponly=True,
            secure=service.cookie_secure,
            samesite="strict",
        )
        return response

    def session_error(request: Request, error: ServiceError) -> Response:
        response = _error(error)
        # A late anonymous response must not erase a login completed in another tab.
        if isinstance(error, Unauthorized) and service.cookie_name in request.cookies:
            _clear(response, service)
        return response

    @app.get("/api/v1/session", response_model=SessionView | SessionWithWorkspace)
    def session(request: Request, include: Literal["workspace"] | None = None) -> Response:
        """Restore the current cookie session and optionally its first Analyses page."""
        try:
            with service.open_session(request_auth(request)) as (view, active):
                if include == "workspace" and workspace is not None:
                    view = _with_workspace(view, active, workspace)
        except ServiceError as error:
            return session_error(request, error)
        return _session_response(view)

    @app.delete("/api/v1/session", status_code=204)
    def logout(request: Request) -> Response:
        try:
            service.logout(request_auth(request))
        except ServiceError as error:
            return session_error(request, error)
        response = Response(status_code=204, headers=_PRIVATE)
        _clear(response, service)
        return response
