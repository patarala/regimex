"""Optional session routes; no global application mutation on import."""

import json
import logging
from collections.abc import Callable
from datetime import UTC
from typing import Literal

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import Field, SecretStr, ValidationError
from starlette.concurrency import run_in_threadpool

from regimex.api_workspace import WorkspaceView
from regimex.application.auth import AuthService
from regimex.auth_contracts import MAX_LOGIN_BYTES, RequestAuth, SessionView
from regimex.contracts import StrictModel
from regimex.http_json import has_json_content_type
from regimex.service_contracts import Principal, ServiceError, Unauthorized

_PRIVATE = {"Cache-Control": "private, no-store", "Pragma": "no-cache"}


class TokenExchange(StrictModel):
    token: SecretStr = Field(min_length=47, max_length=47)


class SessionWithWorkspace(SessionView):
    """A null workspace means the optional read failed after authentication."""

    workspace: WorkspaceView | None
    workspace_retry_after_seconds: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ServiceError(
                "invalid_request", "Ambiguous token exchange fields are unsupported.", 400
            )
        result[key] = value
    return result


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


def _error(error: ServiceError) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": error.code, "message": error.message}},
        status_code=error.status_code,
        headers=_PRIVATE,
    )


def install_session_routes(
    app: FastAPI,
    service: AuthService,
    *,
    workspace: Callable[[Principal], WorkspaceView] | None = None,
) -> None:
    if hasattr(app.state, "request_models"):
        app.state.request_models += (TokenExchange,)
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
            return _error(ServiceError("invalid_request", "Login requires application/json.", 415))
        data = bytearray()
        async for block in request.stream():
            if len(data) + len(block) > MAX_LOGIN_BYTES:
                return _error(
                    ServiceError("capacity_limit", "Login JSON exceeds its size bound.", 413)
                )
            data.extend(block)
        try:
            exchange = TokenExchange.model_validate(
                json.loads(data, object_pairs_hook=_unique_fields), strict=True
            )
            issued = await run_in_threadpool(
                service.login, exchange.token.get_secret_value(), request_auth(request)
            )
        except ValidationError, json.JSONDecodeError, UnicodeDecodeError, RecursionError:
            return _error(
                ServiceError("invalid_data", "A bounded provisioned token is required.", 422)
            )
        except ServiceError as error:
            return _error(error)
        response = JSONResponse(issued.view.model_dump(mode="json"), headers=_PRIVATE)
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
            view, principal = service.session_with_principal(request_auth(request))
        except ServiceError as error:
            return session_error(request, error)
        if include == "workspace" and workspace is not None:
            retry_after = None
            try:
                panels = workspace(principal)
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
            view = SessionWithWorkspace(
                principal=view.principal,
                csrf_token=view.csrf_token,
                expires_at=view.expires_at,
                workspace=panels,
                workspace_retry_after_seconds=retry_after,
            )
        return JSONResponse(view.model_dump(mode="json"), headers=_PRIVATE)

    @app.delete("/api/v1/session", status_code=204)
    def logout(request: Request) -> Response:
        try:
            service.logout(request_auth(request))
        except ServiceError as error:
            return session_error(request, error)
        response = Response(status_code=204, headers=_PRIVATE)
        _clear(response, service)
        return response
