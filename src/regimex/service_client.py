"""Bounded, authenticated HTTP transport for the terminal clients."""

import asyncio
import ipaddress
import ssl
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from email.message import Message
from email.utils import collapse_rfc2231_value, parsedate_to_datetime
from io import BytesIO
from pathlib import Path
from typing import IO, Literal
from urllib.parse import urlsplit
from uuid import UUID

import httpx2
from pydantic import ValidationError

from regimex.auth_contracts import canonical_origin
from regimex.json_input import check_json, decode_json
from regimex.storage import read_file

_request_deadline = ContextVar[float | None]("regimex_cli_deadline", default=None)
_JSON_LIMIT = 64 * 1024
_TRANSIENT_STATUSES = {408, 429, 502, 503, 504}


def service_origin(value: str) -> str:
    origin = canonical_origin(value)
    parsed = urlsplit(origin)
    if parsed.scheme == "http":
        try:
            if ipaddress.ip_address(parsed.hostname or "").is_loopback:
                return origin
        except ValueError:
            pass
        raise ValueError("Use HTTPS for remote services or a literal loopback address for HTTP.")
    return origin


def read_token(path: Path) -> str:
    return decode_token(read_file(path, 4096))


def decode_token(raw: bytes) -> str:
    token = raw.strip()
    if len(token) > 1024:
        raise ValueError("The bearer token exceeds the service's 1024-character limit.")
    if not token or not all(33 <= byte <= 126 for byte in token):
        raise ValueError("The token file must contain a single ASCII bearer token.")
    return token.decode("ascii")


def display_text(text: str) -> str:
    return "".join(char if char.isprintable() else " " for char in text[:1024])


def _service_error(body: bytes) -> str:
    try:
        error = decode_json(body)["error"]
    except ValueError, KeyError, TypeError, RecursionError:
        return ""
    if not isinstance(error, dict) or not isinstance(error.get("message"), str):
        return ""
    message = display_text(error["message"])
    details = error.get("details")
    if error.get("code") != "invalid_data" or not isinstance(details, list):
        return message
    displayed = 0
    for detail in details:
        if not isinstance(detail, dict) or not isinstance(detail.get("message"), str):
            continue
        location = detail.get("location")
        if not isinstance(location, list) or not all(isinstance(part, str) for part in location):
            continue
        if location[:1] == ["body"]:
            location = location[1:]
        field = display_text(".".join(location))[:200] or "Request"
        message += f"\n  {field}: {display_text(detail['message'])[:300]}"
        displayed += 1
        if displayed == 5:
            break
    total = error.get("detail_count")
    remaining = max(len(details), total if type(total) is int else 0) - displayed
    if remaining > 0:
        message += f"\n  {remaining} more validation error{'s' if remaining != 1 else ''}."
    return message


async def _read_response(response: httpx2.Response, limit: int, stream: IO[bytes]) -> None:
    if "transfer-encoding" in response.headers and "content-length" in response.headers:
        raise ValueError("The response declares conflicting message lengths.")
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise ValueError("The service returned an unsupported content encoding.")
    length = response.headers.get("content-length")
    if length is not None and (not length.isascii() or not length.isdecimal()):
        raise ValueError("The response has an invalid Content-Length.")
    too_large = f"The service returned an oversized response (limit {limit:,} bytes)."
    size = None
    if length is not None:
        digits = length.lstrip("0") or "0"
        if len(digits) > len(str(limit)) or (size := int(digits)) > limit:
            raise ValueError(too_large)
    received = 0
    async for chunk in response.aiter_raw():
        received += len(chunk)
        if received > limit:
            raise ValueError(too_large)
        stream.write(chunk)
    if size is not None and received != size:
        raise ValueError("The service returned an incomplete response.")


def _retry_delay(value: str | None, minimum: float) -> float:
    if value is None:
        return minimum
    if value.isascii() and value.isdecimal():
        return max(minimum, float(value))
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is not None:
            return max(minimum, date.timestamp() - time.time())
    except ValueError, OverflowError:
        pass
    return minimum


def _matches_attachment(response: httpx2.Response, expected: str) -> bool:
    headers = response.headers.get_list("content-disposition")
    if len(headers) != 1:
        return False
    disposition = Message()
    disposition["Content-Disposition"] = headers[0]
    # get_filename() only checks the first name, which can disagree with filename*.
    parameters = disposition.get_params(header="content-disposition") or []
    filenames = {collapse_rfc2231_value(value) for name, value in parameters if name == "filename"}
    return disposition.get_content_disposition() == "attachment" and filenames == {expected}


async def _checked_body(
    response: httpx2.Response,
    expected_status: int,
    media_type: str,
    limit: int,
    attachment: str | None,
    output: IO[bytes] | None = None,
) -> bytes:
    types = response.headers.get_list("content-type")
    actual_type = types[0].partition(";")[0].lower().strip() if len(types) == 1 else ""
    if response.status_code != expected_status:
        message = f"Service returned HTTP {response.status_code}."
        request_id = response.headers.get("x-request-id")
        if request_id:
            try:
                identifier = UUID(request_id)
            except ValueError:
                pass
            else:
                message += f" Request ID: {identifier}."
        if actual_type == "application/json":
            try:
                buffer = BytesIO()
                await _read_response(response, _JSON_LIMIT, buffer)
                body = buffer.getvalue()
            except httpx2.RequestError:
                # The status already decided whether to retry. Losing its optional
                # details must not replay a rejected submission or hide the request ID.
                raise RuntimeError(f"{message} Could not read the error details.") from None
            except ValueError as error:
                raise RuntimeError(f"{message} Could not read the error details. {error}") from None
            detail = _service_error(body)
            if detail:
                message += " " + detail
        raise RuntimeError(message)
    if actual_type != media_type:
        raise ValueError(f"Expected the service to return Content-Type {media_type}.")
    if attachment is not None and not _matches_attachment(response, attachment):
        raise ValueError("The service did not return the requested report attachment.")
    if output is not None:
        # A retry starts the attachment again after an interrupted response body.
        output.seek(0)
        output.truncate()
        await _read_response(response, limit, output)
        return b""
    buffer = BytesIO()
    await _read_response(response, limit, buffer)
    body = buffer.getvalue()
    if media_type == "application/json":
        try:
            check_json(body)
        except ValueError as error:
            raise ValueError("The service returned invalid or ambiguous JSON.") from error
    return body


async def request(
    client: httpx2.AsyncClient,
    path: str,
    *,
    expected_status: int = 200,
    content: bytes | None = None,
    write_method: Literal["POST", "PUT"] = "POST",
    key: UUID | None = None,
    command: Literal["analyze", "submit-training"] | None = None,
    media_type: str = "application/json",
    limit: int = _JSON_LIMIT,
    attachment: str | None = None,
    output: IO[bytes] | None = None,
) -> bytes:
    headers = {"Accept": media_type}
    if content is not None:
        headers["Content-Type"] = "application/json"
    if key is not None:
        headers["Idempotency-Key"] = str(key)
    if command is not None:
        headers["X-Regimex-Command"] = command
    method = "GET" if content is None else write_method
    attempt = 0
    while True:
        attempt += 1
        # Snapshot intake deduplicates the exact export within its owner. Other
        # writes may only be replayed with the original operation key.
        replayable = method in ("GET", "PUT") or key is not None or path == "snapshots"
        may_retry = replayable and attempt < 3
        delay = float(attempt)
        try:
            async with client.stream(method, path, headers=headers, content=content) as response:
                if not may_retry or response.status_code not in _TRANSIENT_STATUSES:
                    return await _checked_body(
                        response, expected_status, media_type, limit, attachment, output
                    )
                delay = _retry_delay(response.headers.get("retry-after"), delay)
                deadline = _request_deadline.get()
                if deadline is not None and asyncio.get_running_loop().time() + delay >= deadline:
                    return await _checked_body(
                        response, expected_status, media_type, limit, attachment, output
                    )
        except httpx2.NetworkError, httpx2.TimeoutException, httpx2.RemoteProtocolError:
            if not may_retry:
                raise
        await asyncio.sleep(delay)


@asynccontextmanager
async def connect(
    origin: str, token_file: Path, *, timeout: int, ca_file: Path | None = None
) -> AsyncIterator[httpx2.AsyncClient]:
    base = service_origin(origin)
    if type(timeout) is not int or timeout < 1:
        raise ValueError("Set a positive service timeout in seconds.")
    if ca_file is not None and not base.startswith("https://"):
        raise ValueError("A CA file requires an HTTPS service origin.")
    token = read_token(token_file)
    deadline = asyncio.get_running_loop().time() + timeout
    context = _request_deadline.set(deadline)
    try:
        async with (
            asyncio.timeout_at(deadline),
            httpx2.AsyncClient(
                base_url=f"{base}/api/v1/",
                headers={"Authorization": "Bearer " + token, "Accept-Encoding": "identity"},
                verify=ssl.create_default_context(cafile=ca_file),
                trust_env=False,
                follow_redirects=False,
                timeout=30,
            ) as client,
        ):
            yield client
    except TimeoutError, httpx2.TimeoutException:
        raise RuntimeError("Timed out waiting for the service.") from None
    except httpx2.RequestError as error:
        raise RuntimeError(
            f"Service request failed ({type(error).__name__}). Check the connection."
        ) from None
    except ValidationError:
        raise ValueError("The service response did not match its schema.") from None
    finally:
        _request_deadline.reset(context)
