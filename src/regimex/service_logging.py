"""Structured operational logs with no request headers, bodies or query strings."""

import json
import logging
import math
import os
import re
import sys
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from typing import TYPE_CHECKING, TextIO
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

if TYPE_CHECKING:
    from fastapi import FastAPI
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from regimex.service_settings import ServiceSettings

# Start at the fixed delimiter. Searching for the scheme first repeatedly
# scans the suffix of a long identifier, even on lines without a URL.
_URL_CREDENTIALS = re.compile(r"://([^\s/]+)@")
_REGIMEX_CREDENTIAL = re.compile(r"rgxs?_[A-Za-z0-9_-]+")
_QUOTED_VALUE = r"(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
_AUTHORIZATION = re.compile(
    r"(?i)(\bauthorization[\"']?\s*[:=]\s*)(" + _QUOTED_VALUE + r"|[^\r\n,;]+)"
)
_ASSIGNED_SECRET = re.compile(
    r"(?i)(\b(?:password|(?:aws_)?secret_access_key|(?:aws_)?access_key_id|"
    r"(?:aws_)?session_token|(?:access|refresh|csrf|id)[_-]token|token|"
    r"api[_-]key|client[_-]secret|regimex_session)[\"']?\s*[:=]\s*)("
    + _QUOTED_VALUE
    + r"|[\"'][^\r\n]*|[^\s,;]+)"
)
_BEARER = re.compile(r"(?i)\b(?:bearer|basic)\s+([^\s,;'\"]+)")


class _ServiceLogHandler(logging.StreamHandler[TextIO]):
    def handleError(self, record: logging.LogRecord) -> None:
        # The default stderr diagnostic includes the original, unredacted args.
        with suppress(Exception):
            sys.stderr.write('{"level":"ERROR","message":"Could not write a log record."}\n')


class RedactingJSONFormatter(logging.Formatter):
    def __init__(self, secrets: tuple[str, ...]) -> None:
        super().__init__()
        variants = set(secrets)
        for value in secrets:
            variants.add(unquote(value))
            if "://" in value:
                try:
                    password = urlsplit(value).password
                except ValueError:
                    password = None
                if password:
                    variants.update((password, unquote(password)))
            for match in _ASSIGNED_SECRET.finditer(value):
                assigned = match[2]
                if len(assigned) > 1 and assigned[0] in {"'", '"'}:
                    assigned = re.sub(r"\\(.)", r"\1", assigned[1:-1])
                variants.add(assigned)
        self.secrets = tuple(value for value in variants if len(value) >= 4)

    def _redact(self, value: str) -> str:
        # Match against the original text. Replacing a token first can leave
        # a fragment of a longer, overlapping password visible.
        spans: list[tuple[int, int]] = []
        for secret in self.secrets:
            start = value.find(secret)
            while start >= 0:
                spans.append((start, start + len(secret)))
                start = value.find(secret, start + 1)
        if "rgx" in value:
            spans.extend(m.span() for m in _REGIMEX_CREDENTIAL.finditer(value))
        if "://" in value:
            spans.extend(m.span(1) for m in _URL_CREDENTIALS.finditer(value))
        if ":" in value or "=" in value:
            spans.extend(m.span(2) for m in _AUTHORIZATION.finditer(value))
            spans.extend(m.span(2) for m in _ASSIGNED_SECRET.finditer(value))
        if "b" in value or "B" in value:
            spans.extend(m.span(1) for m in _BEARER.finditer(value))
        if not spans:
            return value
        parts: list[str] = []
        cursor = 0
        for start, end in sorted(spans):
            if start >= cursor:
                parts.extend((value[cursor:start], "[redacted]"))
            cursor = max(cursor, end)
        parts.append(value[cursor:])
        return "".join(parts)

    def format(self, record: logging.LogRecord) -> str:
        try:
            message = record.getMessage()
        except Exception:
            # A formatting error otherwise makes logging print the original
            # message and unredacted arguments directly to stderr.
            message = "Could not format the log message."
        item: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": self._redact(record.levelname)[:128],
            "logger": self._redact(record.name)[:128],
            "message": self._redact(message)[:4096],
        }
        if type(record.process) is int:
            item["process_id"] = record.process
        # Arbitrary LogRecord extras and tracebacks can contain connection
        # arguments or request payloads. Preserve only implemented public fields.
        for name in (
            "action",
            "queue",
            "worker_id",
            "operation_id",
            "method",
            "route",
            "status",
            "duration_ms",
            "headers_ms",
            "bytes_sent",
            "response_complete",
            "attempt",
            "child_process_ms",
            "predictor_reused",
            "model_load_ms",
            "prediction_ms",
            "backend_predict_ms",
            "report_ms",
            "request_id",
            "integration_id",
            "token_id",
            "resource_id",
        ):
            value = getattr(record, name, None)
            if isinstance(value, float) and not math.isfinite(value):
                continue
            if isinstance(value, (str, int, float, bool)):
                item[name] = self._redact(value)[:1024] if isinstance(value, str) else value
        if record.exc_info and record.exc_info[0] is not None:
            item["exception_type"] = self._redact(record.exc_info[0].__name__)[:128]
        return json.dumps(item, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


@contextmanager
def service_logging(settings: ServiceSettings) -> Iterator[None]:
    """Use redacted service logs for the lifetime of an operator command."""
    secrets = [settings.database_dsn.get_secret_value()]
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        value = os.environ.get(name)
        if value:
            secrets.append(value)
    handler = _ServiceLogHandler()
    handler.setFormatter(RedactingJSONFormatter(tuple(secrets)))
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    access = logging.getLogger("uvicorn.access")
    access_disabled = access.disabled
    showwarning = warnings.showwarning
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    logging.captureWarnings(True)
    captured_here = warnings.showwarning is not showwarning
    # Raw Uvicorn access logs include arbitrary URL queries. Request metadata is
    # recorded by our application middleware using the matched route template.
    access.disabled = True
    try:
        yield
    finally:
        if captured_here:
            logging.captureWarnings(False)
        access.disabled = access_disabled
        root.handlers[:] = handlers
        root.setLevel(level)
        handler.close()


def install_http_logging(app: FastAPI) -> None:
    """Log route templates and timing, never caller-supplied URLs or identities."""
    app.add_middleware(_RequestLog)


class _RequestLog:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from starlette.datastructures import MutableHeaders

        state = scope.setdefault("state", {})
        start = time.monotonic()
        request_id = uuid4().hex
        state["request_id"] = request_id
        status = 500
        sent = 0
        headers_at = finished_at = None
        delegated_file = False

        async def record_response(message: Message) -> None:
            nonlocal status, sent, headers_at, finished_at, delegated_file
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
                status = message["status"]
            await send(message)
            if message["type"] == "http.response.start":
                headers_at = time.monotonic()
            elif message["type"] == "http.response.body":
                sent += len(message.get("body", b""))
                if not message.get("more_body", False):
                    finished_at = time.monotonic()
            elif message["type"] == "http.response.pathsend":
                delegated_file = True
                finished_at = time.monotonic()

        try:
            await self.app(scope, receive, record_response)
        finally:
            route = getattr(scope.get("route"), "path", "[unmatched]")
            method = (
                scope["method"]
                if scope["method"] in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
                else "OTHER"
            )
            fields: dict[str, str | int | float] = {
                "action": "request",
                "method": method,
                "route": route,
                "status": status,
                "response_complete": finished_at is not None,
                "duration_ms": round(((finished_at or time.monotonic()) - start) * 1000, 3),
                "request_id": request_id,
            }
            if not delegated_file:
                fields["bytes_sent"] = sent
            if headers_at is not None:
                fields["headers_ms"] = round((headers_at - start) * 1000, 3)
            principal = state.get("principal")
            if principal is not None and principal.role == "integration":
                fields["token_id"] = str(principal.token_id)
                if principal.integration_id is not None:
                    fields["integration_id"] = str(principal.integration_id)
            for name in ("integration_id", "token_id"):
                identity = state.get(name)
                if isinstance(identity, UUID):
                    fields[name] = str(identity)
            operation_id = state.get("operation_id")
            if isinstance(operation_id, UUID):
                fields["operation_id"] = str(operation_id)
            for name in ("analysis_id", "operation_id", "snapshot_id", "run_id", "benchmark_id"):
                value = scope.get("path_params", {}).get(name)
                if value is not None:
                    with suppress(ValueError):
                        fields["resource_id"] = str(UUID(str(value)))
                    break
            logging.getLogger("regimex.http").info(
                "HTTP request completed"
                if finished_at is not None
                else "HTTP response interrupted",
                extra=fields,
            )
