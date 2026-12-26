"""The public error format for both early HTTP rejections and route failures."""

from collections.abc import Mapping
from typing import NotRequired, TypedDict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from psycopg import Error as DatabaseError
from starlette.exceptions import HTTPException

from regimex.contracts import StrictModel
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.service_contracts import ServiceError

# Both clients display the first five diagnostics and the total, even for
# exports with a validation error in every observation.
_DIAGNOSTIC_LIMIT = 5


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


def error_response(
    status: int,
    code: str,
    message: str,
    *,
    headers: Mapping[str, str] | None = None,
    validation: RequestValidationError | None = None,
) -> JSONResponse:
    error = ErrorDescription(code=code, message=message)
    if validation is not None:
        # Never pass the failed input, token or validation context to the client.
        errors = validation.errors()
        error["details"] = [
            {
                "location": [str(part)[:128] for part in item["loc"][:12]],
                "type": item["type"],
                "message": item["msg"][:512],
            }
            for item in errors[:_DIAGNOSTIC_LIMIT]
        ]
        if len(errors) > _DIAGNOSTIC_LIMIT:
            error["detail_count"] = len(errors)
    return JSONResponse(
        {"error": error}, status, headers={"Cache-Control": "private, no-store", **(headers or {})}
    )


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def service_error(request: Request, error: ServiceError) -> JSONResponse:
        request.state.integration_id = error.integration_id
        request.state.token_id = error.token_id
        headers = {"WWW-Authenticate": "Bearer"} if error.status_code == 401 else {}
        retry_after = getattr(error, "retry_after_seconds", None)
        if type(retry_after) is int and retry_after > 0:
            headers["Retry-After"] = str(retry_after)
        return error_response(error.status_code, error.code, error.message, headers=headers)

    @app.exception_handler(DatabaseError)
    async def database_error(_request: Request, _failure: DatabaseError) -> JSONResponse:
        return error_response(
            503, "infrastructure_failure", "The database is temporarily unavailable."
        )

    @app.exception_handler(OSError)
    async def storage_error(_request: Request, _failure: OSError) -> JSONResponse:
        return error_response(
            503, "infrastructure_failure", "Committed storage is temporarily unavailable."
        )

    @app.exception_handler(ObjectIntegrityError)
    async def integrity_error(_request: Request, _failure: ObjectIntegrityError) -> JSONResponse:
        return error_response(
            409, "incompatible_artifact", "Committed content failed integrity verification."
        )

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, error: HTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(
            error.status_code, "invalid_request"
        )
        return error_response(error.status_code, code, str(error.detail), headers=error.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        return error_response(422, "invalid_data", "Request validation failed.", validation=error)
