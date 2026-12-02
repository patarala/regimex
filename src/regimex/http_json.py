"""FastAPI dependencies and OpenAPI declarations for strict JSON request bodies."""

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from regimex.json_input import decode_json


def has_json_content_type(request: Request) -> bool:
    headers = request.headers.getlist("content-type")
    return len(headers) == 1 and headers[0].partition(";")[0].strip().lower() == "application/json"


def json_body[T: BaseModel](
    model: type[T], *, validate: Callable[[bytes], T] | None = None
) -> Callable[[Request], Awaitable[T]]:
    def validate_json(body: bytes) -> T:
        if validate is not None:
            return validate(body)
        try:
            decode_json(body)
        except ValueError as error:
            raise RequestValidationError(
                [{"loc": ("body",), "type": "json_invalid", "msg": "Invalid or ambiguous JSON."}]
            ) from error
        return model.model_validate_json(body)

    async def parse(request: Request) -> T:
        if not has_json_content_type(request):
            raise HTTPException(415, "Content-Type must be application/json.")
        body = await request.body()
        try:
            # Strict tuples and UUIDs use JSON validation rules. Validating an
            # already-decoded dict would reject their ordinary JSON representation.
            return await run_in_threadpool(validate_json, body)
        except ValidationError as exc:
            raise RequestValidationError(
                exc.errors(include_input=False, include_context=False, include_url=False), body=None
            ) from exc

    return parse


def json_body_schema(model: type[BaseModel]) -> dict[str, Any]:
    return {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {"schema": {"$ref": f"#/components/schemas/{model.__name__}"}}
            },
        }
    }
