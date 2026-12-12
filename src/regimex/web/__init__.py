"""Bundled standalone upload page; authentication stays at the API boundary."""

import asyncio
import errno
import hashlib
import os
import re
import stat
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from starlette.routing import Route, compile_path
from starlette.types import Receive, Scope, Send

from regimex.storage import open_binary_input
from regimex.web.report_runtime import plot_runtime

_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "frame-src 'self'; img-src 'self' data:; font-src 'self'; object-src 'none'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
_HEADERS = {
    "Content-Security-Policy": _CSP,
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cache-Control": "no-store",
}
_ASSET_NAME = re.compile(r"[a-z][a-z0-9_-]*\.(js|css)")
_MEDIA_TYPES = {"js": "text/javascript", "css": "text/css"}
_ASSET_CACHE_SIZE = 64
_WORKSPACE_ROUTES = (
    "/",
    "/training",
    "/training/new",
    "/training/compare",
    "/training/{run_id:uuid}",
    "/connections",
    "/connections/{integration_id:uuid}",
)
_WORKSPACE_PATHS = tuple(compile_path(path)[0] for path in _WORKSPACE_ROUTES)


def is_workspace_page(path: str) -> bool:
    return not path.startswith("/api/") and any(route.fullmatch(path) for route in _WORKSPACE_PATHS)


def busy_page(headers: dict[str, str]) -> HTMLResponse:
    """Stay usable during overload, even before the workspace JavaScript loads."""
    return HTMLResponse(
        "<!doctype html><html lang=en><meta charset=utf-8>"
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        "<title>Service busy · Regimex</title><main><h1>Regimex is busy</h1>"
        '<p>Try again in a moment.</p><a href="">Reload page</a></main></html>',
        status_code=503,
        headers={**_HEADERS, **headers},
    )


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=_ASSET_CACHE_SIZE)
def _installed_asset(path: Path, identity: tuple[int, ...]) -> tuple[bytes, str]:
    with open_binary_input(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or _identity(info) != identity:
            raise OSError(errno.ESTALE, "Browser module changed during lookup")
        body = stream.read()
        if _identity(os.fstat(stream.fileno())) != identity:
            raise OSError(errno.ESTALE, "Browser resource changed during read")
    return body, f'"{hashlib.sha256(body).hexdigest()}"'


def _asset_response(
    request: Request, body: bytes, media_type: str, headers: dict[str, str]
) -> Response:
    etag = headers["ETag"]
    for field in request.headers.getlist("if-none-match"):
        if field.strip() == "*" or any(
            tag.strip() in {etag, f"W/{etag}"} for tag in field.split(",")
        ):
            return Response(status_code=304, headers=headers)
    if request.method == "HEAD":
        return Response(
            media_type=media_type, headers={**headers, "Content-Length": str(len(body))}
        )
    return Response(body, media_type=media_type, headers=headers)


def _read_browser_resource(name: str) -> tuple[bytes, str]:
    resource = files("regimex.web").joinpath(name)
    try:
        if isinstance(resource, Path):
            for attempt in range(2):
                info = resource.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise FileNotFoundError(name)
                try:
                    body, etag = _installed_asset(resource, _identity(info))
                    break
                except OSError as error:
                    if error.errno != errno.ESTALE or attempt:
                        raise
        else:
            body = resource.read_bytes()
            etag = f'"{hashlib.sha256(body).hexdigest()}"'
    except OSError as error:
        if error.errno == errno.ESTALE:
            raise HTTPException(
                503, "Browser resource is being updated.", headers={"Retry-After": "1"}
            ) from None
        if error.errno not in (None, errno.ENOENT, errno.EISDIR, errno.ELOOP, errno.ENAMETOOLONG):
            raise
        raise HTTPException(404, "Asset was not found.") from None
    return body, etag


class _PublicFileRoute(Route):
    """Public files need no API dependency resolution or response serialization."""

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Access logs need the route template, including on 404 and 405 responses.
        scope["route"] = self
        await super().handle(scope, receive, send)


def install_web_routes(app: FastAPI) -> None:
    # Concurrent cold starts request the same modules. Share only the in-flight
    # lookup. A later request still sees a file replaced during deployment.
    pending: dict[str, asyncio.Task[tuple[bytes, str]]] = {}
    file_workers = CapacityLimiter(4)

    async def resource(
        request: Request, name: str, media_type: str, cache_control: str
    ) -> Response:
        task = pending.get(name)
        if task is None:
            # Bound distinct lookups, including misses, even if clients disconnect
            # before the file workers finish. Keep the workspace shell available.
            if name != "index.html" and len(pending) >= _ASSET_CACHE_SIZE:
                raise HTTPException(
                    503,
                    "Browser resources are busy. Try again in a moment.",
                    headers={"Retry-After": "1", "Cache-Control": "no-store"},
                )
            task = asyncio.create_task(
                to_thread.run_sync(_read_browser_resource, name, limiter=file_workers)
            )
            pending[name] = task

            def finished(done: asyncio.Task[tuple[bytes, str]]) -> None:
                pending.pop(name, None)
                # The last client may already have disconnected when a lookup fails.
                if not done.cancelled():
                    done.exception()

            task.add_done_callback(finished)
        body, etag = await asyncio.shield(task)
        headers = {**_HEADERS, "Cache-Control": cache_control, "ETag": etag}
        return _asset_response(request, body, media_type, headers)

    async def asset(request: Request) -> Response:
        name = request.path_params["name"]
        match = _ASSET_NAME.fullmatch(name)
        if match is None:
            raise HTTPException(404, "Asset was not found.")
        return await resource(request, name, _MEDIA_TYPES[match[1]], "no-cache")

    async def mixed_market_example(request: Request) -> Response:
        return await resource(request, "mixed-market.json", "application/json", "no-cache")

    def report_plotting_script(request: Request) -> Response:
        digest = request.path_params["digest"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise HTTPException(404, "Plotting runtime was not found.")
        runtime = plot_runtime()
        if runtime is None or digest != runtime.digest:
            raise HTTPException(404, "Plotting runtime was not found.")
        return _asset_response(
            request,
            runtime.script,
            media_type="text/javascript",
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "ETag": f'"{runtime.digest}"',
                "X-Content-Type-Options": "nosniff",
                # The sandboxed preview has an opaque origin. This public file
                # contains only installed JavaScript and needs CORS for SRI.
                "Access-Control-Allow-Origin": "*",
            },
        )

    async def standalone(request: Request) -> Response:
        return await resource(request, "index.html", "text/html", "no-store")

    pages = {
        "/assets/{name}": asset,
        "/examples/mixed-market.json": mixed_market_example,
        "/assets/plotly/{digest}.js": report_plotting_script,
        **dict.fromkeys(_WORKSPACE_ROUTES, standalone),
    }
    for path, endpoint in pages.items():
        app.router.routes.append(
            _PublicFileRoute(path, endpoint, methods=["GET", "HEAD"], include_in_schema=False)
        )
