"""FastAPI dependencies and OpenAPI declarations for strict JSON request bodies."""

from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from regimex.json_input import parse_record


def has_json_content_type(request: Request) -> bool:
    headers = request.headers.getlist("content-type")
    return len(headers) == 1 and headers[0].partition(";")[0].strip().lower() == "application/json"


@dataclass(frozen=True, slots=True, eq=False)
class JSONBody[T]:
    """Associate the wire schema with the parser FastAPI uses for the request."""

    model: type[BaseModel]
    parse: Callable[[bytes], T]

    async def __call__(self, request: Request) -> T:
        if not has_json_content_type(request):
            raise HTTPException(415, "Content-Type must be application/json.")
        body = await request.body()
        try:
            return await run_in_threadpool(self.parse, body)
        except ValidationError as exc:
            raise RequestValidationError(
                exc.errors(include_input=False, include_context=False, include_url=False), body=None
            ) from exc
        except ValueError as error:
            raise RequestValidationError(
                [{"loc": ("body",), "type": "json_invalid", "msg": "Invalid or ambiguous JSON."}]
            ) from error


def json_body[T: BaseModel](model: type[T]) -> JSONBody[T]:
    return JSONBody(model, lambda body: parse_record(body, model))
