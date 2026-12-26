"""Limit concurrent HTTP work and collect a bounded JSON body before routing."""

import asyncio
from collections.abc import Sequence

from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from regimex.auth_contracts import MAX_LOGIN_BYTES
from regimex.contracts import MAX_INPUT_BYTES
from regimex.http_errors import error_response
from regimex.service_settings import DEFAULT_HTTP_BODY_TIMEOUT_SECONDS, DEFAULT_HTTP_QUEUE_LIMIT
from regimex.web import busy_page, is_workspace_page

_SMALL_REQUEST_BYTES = 4 * 1024


def _content_length(headers: Sequence[tuple[bytes, bytes]]) -> int | None:
    length = None
    for name, value in headers:
        if name.lower() != b"content-length":
            continue
        if length is not None or not value.isdigit():
            raise ValueError("Invalid Content-Length.")
        length = int(value)
    return length


class RequestAdmission:
    """Share a bounded request queue between readers and submitters."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        limit: int,
        queue_limit: int = DEFAULT_HTTP_QUEUE_LIMIT,
        queue_wait_seconds: float = 2,
    ) -> None:
        if type(limit) is not int or limit < 1:
            raise ValueError("HTTP request concurrency must be positive")
        if type(queue_limit) is not int or queue_limit < 0:
            raise ValueError("HTTP queue size must be a nonnegative integer")
        if not 0 < queue_wait_seconds < float("inf"):
            raise ValueError("HTTP queue wait must be finite and positive")
        self.app = app
        self.slots = asyncio.Semaphore(limit)
        self.queue_limit = queue_limit
        self.queue_wait_seconds = queue_wait_seconds
        self.waiting = 0
        self.upload_queue_limit = limit
        self.waiting_uploads = 0
        self.extra_readiness_probe = False

    @staticmethod
    def _is_upload(scope: Scope) -> bool:
        # A session exchange or job submission fits within 4 KiB. Bound the number
        # of larger bodies the HTTP transport may buffer while waiting for ASGI.
        headers = scope.get("headers", [])
        if any(name.lower() == b"transfer-encoding" for name, _ in headers):
            return True
        try:
            length = _content_length(headers)
        except ValueError:
            return True
        if length is None:
            return scope["method"] not in {"GET", "HEAD", "DELETE", "OPTIONS"}
        return length > _SMALL_REQUEST_BYTES

    async def _acquire(self, scope: Scope) -> bool:
        if not self.slots.locked():
            await self.slots.acquire()
            return True
        if self.waiting >= self.queue_limit or scope["path"].startswith("/health/"):
            return False
        upload = self._is_upload(scope)
        if upload:
            if self.waiting_uploads >= self.upload_queue_limit:
                return False
            self.waiting_uploads += 1
        self.waiting += 1
        try:
            async with asyncio.timeout(self.queue_wait_seconds):
                await self.slots.acquire()
            return True
        except TimeoutError:
            return False
        finally:
            self.waiting -= 1
            if upload:
                self.waiting_uploads -= 1

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (
            scope["method"] in {"GET", "HEAD"}
            and (
                scope["path"].startswith("/assets/")
                or scope["path"] == "/health/live"
                or is_workspace_page(scope["path"])
            )
        ):
            await self.app(scope, receive, send)
            return
        # A busy, healthy replica must still be able to answer its load balancer.
        use_probe_slot = (
            scope["method"] in {"GET", "HEAD"}
            and scope["path"] == "/health/ready"
            and self.slots.locked()
            and not self.extra_readiness_probe
        )
        if use_probe_slot:
            self.extra_readiness_probe = True
        elif not await self._acquire(scope):
            headers = {"Retry-After": "1", "Connection": "close", "Cache-Control": "no-store"}
            message = "The service is busy. Try again in a moment."
            if (
                scope["method"] in {"GET", "HEAD"}
                and not scope["path"].startswith(("/api/", "/health/"))
                and "text/html" in Request(scope).headers.get("accept", "")
            ):
                response: Response = busy_page(headers)
            else:
                response = error_response(503, "capacity_limit", message, headers=headers)
            await response(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            if use_probe_slot:
                self.extra_readiness_probe = False
            else:
                self.slots.release()


def _reject(status: int, code: str, message: str) -> Response:
    # Some rejections leave unread bytes on the connection.
    return error_response(status, code, message, headers={"Connection": "close"})


async def _read_body(
    headers: Sequence[tuple[bytes, bytes]], receive: Receive, limit: int
) -> bytes | Response | None:
    """Return the payload, a rejection, or None when the client disconnected."""
    try:
        declared = _content_length(headers)
    except ValueError:
        return _reject(400, "invalid_request", "Invalid Content-Length.")
    if declared is not None and declared > limit:
        return _reject(413, "capacity_limit", f"JSON exceeds the {limit:,}-byte limit.")
    encodings = [
        value.strip().lower() for name, value in headers if name.lower() == b"content-encoding"
    ]
    if encodings and encodings != [b"identity"]:
        return _reject(415, "invalid_request", "Encoded request bodies are unsupported.")

    body: bytes | bytearray = b""
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        if message["type"] != "http.request":
            continue
        chunk = message.get("body", b"")
        size = len(body) + len(chunk)
        if size > limit:
            return _reject(413, "capacity_limit", f"JSON exceeds the {limit:,}-byte limit.")
        last = not message.get("more_body", False)
        if declared is not None and (size > declared or (last and size != declared)):
            return _reject(400, "invalid_request", "Content-Length does not match the body.")
        # Retain the original bytes for the common single-chunk case.
        if not body:
            body = chunk
        elif chunk:
            if isinstance(body, bytes):
                body = bytearray(body)
            body.extend(chunk)
        if last:
            return bytes(body)


class BoundedJSONBody:
    """Bound body bytes and total intake time before parsing or storage."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: int = MAX_INPUT_BYTES,
        timeout_seconds: float = DEFAULT_HTTP_BODY_TIMEOUT_SECONDS,
    ) -> None:
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("JSON body capacity must be a positive number of bytes")
        if not 0 < timeout_seconds < float("inf"):
            raise ValueError("HTTP body timeout must be finite and positive")
        self.app = app
        self.max_bytes = max_bytes
        self.timeout_seconds = timeout_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or not scope["path"].startswith("/api/v1/")
            or scope["method"] not in {"POST", "PUT", "PATCH"}
        ):
            await self.app(scope, receive, send)
            return
        limit = self.max_bytes
        if scope["method"] == "POST" and scope["path"] == "/api/v1/session":
            limit = min(limit, MAX_LOGIN_BYTES)
        try:
            async with asyncio.timeout(self.timeout_seconds):
                result = await _read_body(scope.get("headers", []), receive, limit)
        except TimeoutError:
            result = _reject(408, "request_timeout", "Request body was not received in time.")
        if result is None:
            return
        if isinstance(result, Response):
            await result(scope, receive, send)
            return

        async def replay() -> Message:
            nonlocal result
            if result is None:
                return await receive()
            payload, result = result, None
            return {"type": "http.request", "body": payload, "more_body": False}

        await self.app(scope, replay, send)
