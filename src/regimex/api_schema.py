"""Describe the parts of the HTTP contract FastAPI cannot infer from raw requests."""

from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.routing import APIRoute
from pydantic import BaseModel, TypeAdapter

from regimex import __version__
from regimex.auth_contracts import ExternalIdentifier
from regimex.http_errors import APIErrorResponse
from regimex.http_json import JSONBody


def _json_requests(app: FastAPI) -> Iterator[tuple[APIRoute, type[BaseModel]]]:
    # The parser needs original bytes, so it is a dependency rather than a FastAPI
    # body field. Use the same dependency for every path bound to this handler.
    for route in app.routes:
        if not isinstance(route, APIRoute) or not route.include_in_schema:
            continue
        for dependency in route.dependant.dependencies:
            if isinstance(dependency.call, JSONBody):
                yield route, dependency.call.model


def _describe_bodies(
    app: FastAPI, schema: dict[str, Any], models: tuple[type[BaseModel], ...]
) -> None:
    components = schema.setdefault("components", {}).setdefault("schemas", {})
    by_name = {model.__name__: model for model in models}
    for route, model in _json_requests(app):
        name = model.__name__
        if by_name.setdefault(name, model) is not model:
            raise ValueError(f"Different request models use the same schema name: {name}")
        for method in route.methods or ():
            operation = schema["paths"][route.path_format][method.lower()]
            if "requestBody" in operation:
                raise ValueError(f"Multiple request bodies for {method} {route.path_format}")
            operation["requestBody"] = {
                "required": True,
                "content": {
                    "application/json": {"schema": {"$ref": f"#/components/schemas/{name}"}}
                },
            }
    for name, model in by_name.items():
        body = model.model_json_schema(ref_template="#/components/schemas/{model}")
        components.update(body.pop("$defs", {}))
        components[name] = body


def _describe_operations(schema: dict[str, Any]) -> None:
    assertion_schema = TypeAdapter(ExternalIdentifier).json_schema()
    for path, methods in schema["paths"].items():
        for operation in methods.values():
            if path.startswith("/api/v1/integration/"):
                # Auth reads raw headers to detect duplicates.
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


class RegimexAPI(FastAPI):
    extra_schemas: tuple[type[BaseModel], ...] = (APIErrorResponse,)

    def openapi(self) -> dict[str, Any]:
        if self.openapi_schema is None:
            schema = get_openapi(
                title=self.title,
                version=self.version,
                description=self.description,
                routes=self.routes,
            )
            schema["info"]["x-regimex-version"] = __version__
            _describe_bodies(self, schema, self.extra_schemas)
            _describe_operations(schema)
            self.openapi_schema = schema
        return self.openapi_schema
