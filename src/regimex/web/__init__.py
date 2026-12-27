"""Bundled standalone upload page; authentication stays at the API boundary."""

import asyncio
import errno
import os
import re
import stat
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from threading import Lock

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from starlette.routing import Route, compile_path
from starlette.types import Receive, Scope, Send

from regimex.storage import open_binary_input
from regimex.web.browser_asset import BrowserAsset
from regimex.web.report_runtime import available_runtimes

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
_PLOT_LOCK = Lock()
_WORKSPACE_MODULES = {
    "/": "analysis-workspace.js",
    "/training": "training.js",
    "/training/new": "training.js",
    "/training/compare": "training.js",
    "/training/groups/{group_id:uuid}": "training.js",
    "/training/{run_id:uuid}": "training.js",
    "/connections": "integrations.js",
    "/connections/{integration_id:uuid}": "integrations.js",
}
_WORKSPACE_PATHS = tuple(compile_path(path)[0] for path in _WORKSPACE_MODULES)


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
def _installed_asset(path: Path, identity: tuple[int, ...]) -> BrowserAsset:
    with open_binary_input(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or _identity(info) != identity:
            raise OSError(errno.ESTALE, "Browser module changed during lookup")
        body = stream.read()
        if _identity(os.fstat(stream.fileno())) != identity:
            raise OSError(errno.ESTALE, "Browser resource changed during read")
    return BrowserAsset.prepare(body)


@lru_cache(maxsize=2)
def _plot_asset(script: bytes) -> BrowserAsset:
    return BrowserAsset.prepare(script)


def _read_browser_resource(name: str) -> BrowserAsset:
    resource = files("regimex.web").joinpath(name)
    try:
        if isinstance(resource, Path):
            for attempt in range(2):
                info = resource.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise FileNotFoundError(name)
                try:
                    return _installed_asset(resource, _identity(info))
                except OSError as error:
                    if error.errno != errno.ESTALE or attempt:
                        raise
        return BrowserAsset.prepare(resource.read_bytes())
    except OSError as error:
        if error.errno == errno.ESTALE:
            raise HTTPException(
                503, "Browser resource is being updated.", headers={"Retry-After": "1"}
            ) from None
        if error.errno not in (None, errno.ENOENT, errno.EISDIR, errno.ELOOP, errno.ENAMETOOLONG):
            raise
        raise HTTPException(404, "Asset was not found.") from None


class _PublicFileRoute(Route):
    """Public files need no API dependency resolution or response serialization."""

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Access logs need the route template, including on 404 and 405 responses.
        scope["route"] = self
        await super().handle(scope, receive, send)


def install_web_routes(app: FastAPI, *, session_cookie: str | None = None) -> None:
    # Concurrent cold starts request the same modules. Share only the in-flight
    # lookup. A later request still sees a file replaced during deployment.
    pending: dict[str, asyncio.Task[BrowserAsset]] = {}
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

            def finished(done: asyncio.Task[BrowserAsset]) -> None:
                pending.pop(name, None)
                # The last client may already have disconnected when a lookup fails.
                if not done.cancelled():
                    done.exception()

            task.add_done_callback(finished)
        asset = await asyncio.shield(task)
        return asset.response(request, media_type, {**_HEADERS, "Cache-Control": cache_control})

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
        # A concurrent cold open should compress the multi-megabyte script once.
        with _PLOT_LOCK:
            runtime = next((r for r in available_runtimes() if digest == r.digest), None)
            if runtime is None:
                raise HTTPException(404, "Plotting runtime was not found.")
            asset = _plot_asset(runtime.script)
        return asset.response(
            request,
            media_type="text/javascript",
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "X-Content-Type-Options": "nosniff",
                # The sandboxed preview has an opaque origin. This public file
                # contains only installed JavaScript and needs CORS for SRI.
                "Access-Control-Allow-Origin": "*",
            },
        )

    async def standalone(request: Request) -> Response:
        page = await resource(request, "index.html", "text/html", "no-store")
        if session_cookie and page.status_code in (200, 304):
            page.headers.add_vary_header("Cookie")
            # This hint fetches public code while the API verifies the session.
            # Leave first-time visitors on the smaller sign-in page.
            if request.cookies.get(session_cookie):
                module = _WORKSPACE_MODULES[request.scope["route"].path]
                page.headers["Link"] = f"</assets/{module}>; rel=modulepreload"
        return page

    pages = {
        "/assets/{name}": asset,
        "/examples/mixed-market.json": mixed_market_example,
        "/assets/plotly/{digest}.js": report_plotting_script,
        **dict.fromkeys(_WORKSPACE_MODULES, standalone),
    }
    for path, endpoint in pages.items():
        app.router.routes.append(
            _PublicFileRoute(path, endpoint, methods=["GET", "HEAD"], include_in_schema=False)
        )
