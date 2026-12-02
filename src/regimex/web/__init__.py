"""Bundled standalone upload page; authentication stays at the API boundary."""

import errno
import hashlib
import os
import re
import stat
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response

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


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=64)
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


def _browser_resource(request: Request, name: str, media_type: str, cache_control: str) -> Response:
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
        if error.errno not in (None, errno.ENOENT, errno.EISDIR, errno.ELOOP):
            raise
        raise HTTPException(404, "Asset was not found.") from None
    headers = {**_HEADERS, "Cache-Control": cache_control, "ETag": etag}
    return _asset_response(request, body, media_type, headers)


def install_web_routes(app: FastAPI) -> None:
    @app.api_route("/examples/mixed-market.json", methods=["GET", "HEAD"], include_in_schema=False)
    def mixed_market_example(request: Request) -> Response:
        return _browser_resource(request, "mixed-market.json", "application/json", "no-cache")

    @app.api_route("/assets/plotly/{digest}.js", methods=["GET", "HEAD"], include_in_schema=False)
    def report_plotting_script(digest: str, request: Request) -> Response:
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

    def standalone(request: Request) -> Response:
        return _browser_resource(request, "index.html", "text/html", "no-store")

    for path in (
        "/",
        "/training",
        "/training/new",
        "/training/compare",
        "/training/{run_id:uuid}",
        "/connections",
        "/connections/{integration_id:uuid}",
    ):
        app.add_api_route(path, standalone, methods=["GET", "HEAD"], include_in_schema=False)

    @app.api_route("/assets/{name}", methods=["GET", "HEAD"], include_in_schema=False)
    def asset(name: str, request: Request) -> Response:
        match = _ASSET_NAME.fullmatch(name)
        if match is None:
            raise HTTPException(404, "Asset was not found.")
        return _browser_resource(request, name, _MEDIA_TYPES[match[1]], "no-cache")
