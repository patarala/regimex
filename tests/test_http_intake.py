"""ASGI request limits, cancellation and body replay before any route runs."""

import asyncio
from typing import Never

import pytest

pytest.importorskip("fastapi", reason="install the service extra")
pytest.importorskip("psycopg", reason="install the service extra")

from starlette.types import Message, Receive, Scope, Send

from regimex.http_intake import BoundedJSONBody, RequestAdmission


def test_single_chunk_json_reaches_the_handler_without_a_copy() -> None:
    payload = b"x" * (512 * 1024)

    async def receive() -> Message:
        return {"type": "http.request", "body": payload}

    async def send(message: Message) -> None:
        pytest.fail(f"unexpected response {message}")

    async def application(_scope: Scope, read: Receive, _send: Send) -> None:
        assert (await read())["body"] is payload

    asyncio.run(
        BoundedJSONBody(application)(
            {
                "type": "http",
                "method": "POST",
                "path": "/api/v1/snapshots",
                "headers": [(b"content-encoding", b"Identity")],
            },
            receive,
            send,
        )
    )


@pytest.mark.parametrize(("declared", "status"), [(None, 413), ("6", 400)])
def test_chunked_limit_is_enforced_before_forwarding_or_reading_remaining_chunks(
    declared: str | None, status: int
) -> None:
    async def exercise() -> None:
        forwarded = False
        messages: list[Message] = [
            {"type": "http.request", "body": b"1234", "more_body": True},
            {"type": "http.request", "body": b"56789", "more_body": True},
            {"type": "http.request", "body": b"must-not-be-read", "more_body": False},
        ]
        sent: list[Message] = []

        async def receive() -> Message:
            return messages.pop(0)

        async def send(message: Message) -> None:
            sent.append(message)

        async def application(_scope: Scope, _receive: object, _send: object) -> None:
            nonlocal forwarded
            forwarded = True

        middleware = BoundedJSONBody(application, max_bytes=8 if declared is None else 1024)
        await middleware(
            {
                "type": "http",
                "path": "/api/v1/snapshots",
                "method": "POST",
                "headers": [] if declared is None else [(b"content-length", declared.encode())],
            },
            receive,
            send,
        )
        assert not forwarded
        assert len(messages) == 1
        assert sent[0]["status"] == status

    asyncio.run(exercise())


def test_body_deadline_rejects_partial_request_before_application() -> None:
    async def exercise() -> None:
        sent: list[Message] = []
        calls = 0

        async def receive() -> Message:
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"type": "http.request", "body": b"{", "more_body": True}
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        async def send(message: Message) -> None:
            sent.append(message)

        async def application(_scope: Scope, _receive: Receive, _send: Send) -> None:
            raise AssertionError("incomplete body reached application")

        middleware = BoundedJSONBody(application, timeout_seconds=0.01)
        await asyncio.wait_for(
            middleware(
                {"type": "http", "path": "/api/v1/snapshots", "method": "POST", "headers": []},
                receive,
                send,
            ),
            timeout=1,
        )
        assert sent[0]["status"] == 408
        assert (b"connection", b"close") in sent[0]["headers"]
        assert b"request_timeout" in sent[1]["body"]

    asyncio.run(exercise())


def test_login_body_limit_is_applied_before_collecting_the_request() -> None:
    async def unreachable(*args: object) -> Never:
        pytest.fail("A login above its own limit must be rejected before buffering.")

    async def exercise() -> None:
        sent: list[Message] = []

        async def send(message: Message) -> None:
            sent.append(message)

        await BoundedJSONBody(unreachable)(
            {
                "type": "http",
                "method": "POST",
                "path": "/api/v1/session",
                "headers": [(b"content-length", b"1025")],
            },
            unreachable,
            send,
        )
        assert sent[0]["status"] == 413
        assert b"1,024-byte limit" in sent[1]["body"]

    asyncio.run(exercise())


async def unexpected(*_args: object) -> Never:
    pytest.fail("The rejected request reached the application or read past its boundary.")


def test_response_timeout_cannot_turn_a_started_rejection_into_a_second_response() -> None:
    sent: list[int] = []

    async def receive() -> Message:
        return {"type": "http.request", "body": b"oversized"}

    async def send(message: Message) -> None:
        sent.append(message["status"])
        raise TimeoutError("write deadline")

    app = BoundedJSONBody(unexpected, max_bytes=4)
    scope: Scope = {"type": "http", "method": "POST", "path": "/api/v1/snapshots"}
    with pytest.raises(TimeoutError, match="write deadline"):
        asyncio.run(app(scope, receive, send))
    assert sent == [413]


def test_disconnect_discards_partial_body_and_frees_the_request_slot() -> None:
    chunks: list[Message] = [
        {"type": "http.request", "body": b"{", "more_body": True},
        {"type": "http.disconnect"},
    ]

    async def receive() -> Message:
        return chunks.pop(0)

    app = RequestAdmission(BoundedJSONBody(unexpected), limit=1)
    scope: Scope = {"type": "http", "method": "POST", "path": "/api/v1/snapshots"}
    asyncio.run(app(scope, receive, unexpected))
    assert not app.slots.locked()


def test_repeated_length_is_rejected_before_receiving_the_body() -> None:
    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/snapshots",
        "headers": [(b"content-length", b"2"), (b"Content-Length", b"2")],
    }
    asyncio.run(BoundedJSONBody(unexpected)(scope, unexpected, send))
    assert sent[0]["status"] == 400
    assert (b"connection", b"close") in sent[0]["headers"]
    assert (b"cache-control", b"private, no-store") in sent[0]["headers"]


@pytest.mark.parametrize("value", [True, 1.5])
def test_admission_slots_require_integer_capacities(value: object) -> None:
    with pytest.raises(ValueError, match="concurrency"):
        RequestAdmission(unexpected, limit=value)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="queue size"):
        RequestAdmission(unexpected, limit=1, queue_limit=value)  # type: ignore[arg-type]
