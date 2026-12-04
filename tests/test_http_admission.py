"""Exercise request admission on one worker event loop, independently of transport keep-alive."""

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from regimex.api import AnalysisAPIService


def test_overload_precedes_body_reads_and_keeps_static_assets_available() -> None:
    httpx = pytest.importorskip("httpx2")
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    from regimex.api import create_app

    class Readiness:
        def is_ready(self, *, require_model: bool = False) -> bool:
            probe_entered.set()
            return finish_probe.wait(5)

    probe_entered, finish_probe = threading.Event(), threading.Event()

    async def exercise() -> None:
        app = create_app(
            cast("AnalysisAPIService", Readiness()), http_concurrency_limit=2, http_queue_limit=0
        )
        finish = asyncio.Event()

        async def upload(started: asyncio.Event) -> AsyncIterator[bytes]:
            started.set()
            yield b"{"
            await finish.wait()
            yield b"}"

        third_body_read = asyncio.Event()

        async def third_upload() -> AsyncIterator[bytes]:
            third_body_read.set()
            yield b"{}"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            started = [asyncio.Event(), asyncio.Event()]
            uploads = [
                asyncio.create_task(client.post("/api/v1/snapshots", content=upload(event)))
                for event in started
            ]
            try:
                await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)), 2)
                refused = await client.post("/api/v1/snapshots", content=third_upload())
                assert refused.status_code == 503
                assert not third_body_read.is_set()
                assert refused.json()["error"]["code"] == "capacity_limit"
                assert refused.headers["retry-after"] == "1"
                assert refused.headers["connection"] == "close"
                assert refused.headers["cache-control"] == "no-store"
                for path in ("/api/v1/jobs", "/health/models"):
                    assert (await client.get(path)).status_code == 503
                page = await client.get("/docs", headers={"Accept": "text/html"})
                assert page.status_code == 503 and "Reload page" in page.text
                assert page.headers["retry-after"] == "1"
                probe = asyncio.create_task(client.get("/health/ready"))
                assert await asyncio.to_thread(probe_entered.wait, 2)
                assert (await client.get("/health/ready")).status_code == 503
                finish_probe.set()
                assert (await probe).status_code == 200
                for path in ("/", "/training", "/health/live", "/assets/ui.js"):
                    assert (await client.get(path)).status_code == 200
                assert (await client.post("/assets/ui.js")).status_code == 503
            finally:
                finish_probe.set()
                finish.set()
                await asyncio.gather(*uploads)
            assert (await client.get("/health/ready")).status_code == 200

    asyncio.run(exercise())


def test_stream_holds_slot_until_completion_or_cancellation_and_errors_release_it() -> None:
    httpx = pytest.importorskip("httpx2")
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    from starlette.types import Receive, Scope, Send

    from regimex.api import RequestAdmission

    async def exercise() -> None:
        streaming, finish = asyncio.Event(), asyncio.Event()

        async def application(scope: Scope, receive: Receive, send: Send) -> None:
            if scope["path"] == "/fail":
                raise RuntimeError("handler failed")
            await send({"type": "http.response.start", "status": 200, "headers": []})
            if scope["path"] == "/stream":
                await send({"type": "http.response.body", "body": b"part", "more_body": True})
                streaming.set()
                await finish.wait()
            await send({"type": "http.response.body", "body": b"end"})

        admitted = RequestAdmission(application, limit=1, queue_limit=0)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=admitted), base_url="http://test"
        ) as client:
            for cancelled in (False, True):
                streaming.clear()
                finish.clear()
                pending = asyncio.create_task(client.get("/stream"))
                try:
                    await asyncio.wait_for(streaming.wait(), 2)
                    assert (await client.get("/other")).status_code == 503
                    assert (await client.head("/assets/ui.js")).status_code == 200
                    if cancelled:
                        pending.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await pending
                    else:
                        finish.set()
                        assert (await pending).content == b"partend"
                finally:
                    finish.set()
                    await asyncio.gather(pending, return_exceptions=True)
                assert (await client.get("/other")).status_code == 200
            with pytest.raises(RuntimeError, match="handler failed"):
                await client.get("/fail")
            assert (await client.get("/other")).status_code == 200

    asyncio.run(exercise())


def test_health_probes_remain_available_when_the_sync_request_pool_is_busy() -> None:
    httpx = pytest.importorskip("httpx2")
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    from anyio.to_thread import current_default_thread_limiter

    from regimex.api import create_app

    class Readiness:
        def is_ready(self, *, require_model: bool = False) -> bool:
            return True

    async def exercise() -> None:
        app = create_app(cast("AnalysisAPIService", Readiness()))
        limiter = current_default_thread_limiter()
        original = limiter.total_tokens
        limiter.total_tokens = 1
        try:
            async with (
                limiter,
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client,
            ):
                live = await asyncio.wait_for(client.get("/health/live"), 1)
                assert live.status_code == 200
                probe = asyncio.create_task(client.get("/health/ready"))
                ready = await asyncio.wait_for(probe, 1)
                assert ready.status_code == 200 and ready.json()["database"] is True
        finally:
            limiter.total_tokens = original

    asyncio.run(exercise())


def test_read_queue_bounds_waiters_and_recovers_after_timeout_and_cancellation() -> None:
    httpx = pytest.importorskip("httpx2")
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    from starlette.types import Receive, Scope, Send

    from regimex.api import RequestAdmission

    async def exercise() -> None:
        started, finish = asyncio.Event(), asyncio.Event()
        visited: list[str] = []

        async def handler(scope: Scope, receive: Receive, send: Send) -> None:
            path = scope["path"]
            visited.append(path)
            if path == "/stream":
                started.set()
                await finish.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        admitted = RequestAdmission(handler, limit=1, queue_limit=1, queue_wait_seconds=0.1)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=admitted), base_url="http://test"
        ) as client:

            async def wait_for_queue() -> None:
                async with asyncio.timeout(1):
                    while admitted.waiting != 1:
                        await asyncio.sleep(0)

            active = asyncio.create_task(client.get("/stream"))
            await asyncio.wait_for(started.wait(), 1)
            try:
                waiting = asyncio.create_task(client.get("/api/v1/first"))
                await wait_for_queue()
                assert (await client.get("/api/v1/overflow")).status_code == 503
                assert (await client.get("/health/ready")).status_code == 200
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting
                assert (await client.get("/api/v1/timeout")).status_code == 503
                last = asyncio.create_task(client.get("/api/v1/last"))
                await wait_for_queue()
                finish.set()
                assert (await last).status_code == 200
            finally:
                finish.set()
                await active
            assert visited == ["/stream", "/health/ready", "/api/v1/last"]
            assert (await client.get("/api/v1/next")).status_code == 200

    asyncio.run(exercise())


def test_upload_backlog_leaves_room_for_submissions_and_reads_in_arrival_order() -> None:
    httpx = pytest.importorskip("httpx2")
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    from starlette.types import Receive, Scope, Send

    from regimex.api import RequestAdmission

    async def exercise() -> None:
        started, finish = asyncio.Event(), asyncio.Event()
        visited: list[str] = []
        body_reads: list[str] = []

        async def handler(scope: Scope, receive: Receive, send: Send) -> None:
            path = scope["path"]
            visited.append(path)
            if path == "/stream":
                started.set()
                await finish.wait()
            elif scope["method"] == "POST":
                await receive()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        async def upload(name: str) -> AsyncIterator[bytes]:
            body_reads.append(name)
            yield b"payload"

        admitted = RequestAdmission(handler, limit=1, queue_limit=3)

        async def wait_for_count(count: int) -> None:
            async with asyncio.timeout(1):
                while admitted.waiting != count:
                    await asyncio.sleep(0)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=admitted), base_url="http://test"
        ) as client:
            active = asyncio.create_task(client.get("/stream"))
            await asyncio.wait_for(started.wait(), 1)
            waiting = [asyncio.create_task(client.post("/upload", content=upload("first")))]
            try:
                await wait_for_count(1)
                assert (await client.post("/excess", content=upload("second"))).status_code == 503
                waiting.append(asyncio.create_task(client.post("/submit", json={})))
                await wait_for_count(2)
                waiting.append(asyncio.create_task(client.get("/status")))
                await wait_for_count(3)
                assert body_reads == []
            finally:
                finish.set()
                responses = await asyncio.gather(active, *waiting)
            assert all(response.status_code == 200 for response in responses)
            assert visited == ["/stream", "/upload", "/submit", "/status"]
            assert body_reads == ["first"]

    asyncio.run(exercise())
