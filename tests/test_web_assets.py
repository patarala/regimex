"""The browser can fetch every packaged module through the real asset routes."""

import asyncio
import gzip
import hashlib
import logging
import threading
from importlib.resources import files
from pathlib import Path
from typing import BinaryIO

import pytest

pytest.importorskip("fastapi", reason="install the service extra")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from regimex import plotly_assets
from regimex.service_logging import install_http_logging
from regimex.storage import open_binary_input
from regimex.web import install_web_routes, report_runtime
from regimex.web.browser_asset import BrowserAsset


def test_public_files_use_route_templates_even_on_errors(caplog: pytest.LogCaptureFixture) -> None:
    app = FastAPI()
    install_web_routes(app)
    install_http_logging(app)
    assert app.openapi()["paths"] == {}
    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="regimex.http"):
        assert client.head("/assets/app.js").status_code == 200
        assert client.get("/assets/private-file.js").status_code == 404
        rejected = client.post("/assets/app.js")
        assert rejected.status_code == 405
        assert set(rejected.headers["allow"].split(", ")) == {"GET", "HEAD"}
        assert client.get("/training/00000000-0000-0000-0000-000000000001").status_code == 200
    records = [record for record in caplog.records if record.name == "regimex.http"]
    assert [vars(record)["route"] for record in records] == [
        "/assets/{name}",
        "/assets/{name}",
        "/assets/{name}",
        "/training/{run_id:uuid}",
    ]


def test_packaged_browser_assets_are_available_without_authentication() -> None:
    app = FastAPI()
    install_web_routes(app)
    assets = {
        entry.name: entry
        for entry in files("regimex.web").iterdir()
        if entry.name.endswith((".js", ".css"))
    }
    assert "app.js" in assets and "app.css" in assets
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert 'src="/assets/app.js"' in page.text
        assert 'rel="modulepreload" href="/assets/ui.js"' in page.text
        for name, resource in assets.items():
            response = client.get("/assets/" + name)
            assert response.status_code == 200, f"Browser asset is unavailable: {name}"
            media_type = "text/javascript" if name.endswith(".js") else "text/css"
            assert response.headers["content-type"].startswith(media_type)
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.content == resource.read_bytes()
        assert client.get("/assets/__init__.py").status_code == 404
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/assets/" + "a" * 256 + ".js").status_code == 404


def test_mixed_market_example_is_a_valid_snapshot() -> None:
    from regimex.exports import parse_export_v2

    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        response = client.get("/examples/mixed-market.json")
        response.raise_for_status()
        head = client.head("/examples/mixed-market.json")
        assert head.status_code == 200 and head.content == b""
        assert head.headers["content-length"] == response.headers["content-length"]
        unchanged = client.get(
            "/examples/mixed-market.json", headers={"If-None-Match": head.headers["etag"]}
        )
        assert unchanged.status_code == 304 and unchanged.content == b""
        assert response.headers["content-type"] == "application/json"
        snapshot = parse_export_v2(response.content)
        assert snapshot.time_grid.step_count == 256
        assert [item.instrument_id for item in snapshot.instruments] == ["ADA/USD"]


@pytest.mark.parametrize(
    "path", ["/", "/training", "/assets/app.js", "/assets/app.css", "/examples/mixed-market.json"]
)
def test_compressed_assets_have_distinct_validators_and_lengths(path: str) -> None:
    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        raw = client.get(path, headers={"Accept-Encoding": "identity"})
        assert "content-encoding" not in raw.headers
        assert raw.headers["vary"] == "Accept-Encoding"
        assert raw.headers["etag"] == f'"{hashlib.sha256(raw.content).hexdigest()}"'
        assert raw.headers["content-length"] == str(len(raw.content))

        headers = {"Accept-Encoding": "gzip", "If-None-Match": raw.headers["etag"]}
        with client.stream("GET", path, headers=headers) as response:
            assert response.status_code == 200
            assert response.headers["content-encoding"] == "gzip"
            body = b"".join(response.iter_raw())
        assert gzip.decompress(body) == raw.content
        assert len(body) < len(raw.content)
        assert response.headers["content-length"] == str(len(body))
        etag = response.headers["etag"]
        assert etag == f'"{hashlib.sha256(body).hexdigest()}"'
        head = client.head(path, headers=headers)
        assert head.status_code == 200 and not head.content
        for name in ("content-length", "content-encoding", "etag", "vary", "cache-control"):
            assert head.headers[name] == response.headers[name]

        headers["If-None-Match"] = f"W/{etag}"
        fresh = client.get(path, headers=headers)
        assert fresh.status_code == 304 and not fresh.content
        for name in ("etag", "vary", "cache-control"):
            assert fresh.headers[name] == response.headers[name]
        headers["Accept-Encoding"] = "identity"
        changed = client.get(path, headers=headers)
        assert changed.status_code == 200 and changed.content == raw.content


@pytest.mark.parametrize(
    "accept,expected",
    [
        ("", "identity"),
        ("br, deflate", "identity"),
        ("br, GZIP", "gzip"),
        ("identity;q=0.5, gzip;q=1.0", "gzip"),
        ("identity, gzip;q=0.8", "identity"),
        ("gzip;q=0, *", "identity"),
        ("gzip; q=0.001, *;q=0", "gzip"),
        ("identity;q=0, *", "gzip"),
        ("br, *;q=0", None),
        ("gzip;q=0, identity;q=0", None),
        ("gzip;q=NaN", "identity"),
        ("gzip;q=0.0001", "identity"),
    ],
)
def test_asset_coding_respects_acceptable_encodings(accept: str, expected: str | None) -> None:
    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        response = client.get("/assets/app.js", headers={"Accept-Encoding": accept})
    if expected is None:
        assert response.status_code == 406 and not response.content
        assert response.headers["cache-control"] == "no-store"
    else:
        assert response.status_code == 200
        assert response.headers.get("content-encoding", "identity") == expected


def test_compressed_modules_follow_replacements_and_repeated_encoding_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("regimex.web.files", lambda package: tmp_path)
    app = FastAPI()
    install_web_routes(app)
    module = tmp_path / "panel.js"
    module.write_bytes(b"// previous\n" * 50)
    headers = [("Accept-Encoding", "br"), ("Accept-Encoding", "gzip")]
    with TestClient(app) as client:
        previous = client.get("/assets/panel.js", headers=headers)
        assert previous.headers["content-encoding"] == "gzip"
        assert previous.content == module.read_bytes()
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"// released\n" * 50)
        replacement.replace(module)
        headers.append(("If-None-Match", previous.headers["etag"]))
        current = client.get("/assets/panel.js", headers=headers)
        assert current.status_code == 200 and current.content == module.read_bytes()
        assert current.headers["content-encoding"] == "gzip"
        assert current.headers["etag"] != previous.headers["etag"]


def test_concurrent_asset_requests_share_io_and_keep_their_own_response_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx2

    import regimex.web as web

    entered, finish = threading.Event(), threading.Event()
    reads: list[str] = []

    content = BrowserAsset.prepare(b"content")

    def read(name: str) -> BrowserAsset:
        reads.append(name)
        if name == "theme.js":
            entered.set()
            assert finish.wait(3)
        return content

    monkeypatch.setattr(web, "_read_browser_resource", read)
    monkeypatch.setattr(web, "_ASSET_CACHE_SIZE", 1)
    app = FastAPI()
    install_web_routes(app)

    async def exercise() -> None:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://test"
        ) as client:
            path = "/assets/theme.js"
            cancelled = asyncio.create_task(client.get(path))
            fresh = asyncio.create_task(client.get(path))
            cached = asyncio.create_task(client.get(path, headers={"If-None-Match": content.etag}))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                cancelled.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled
                busy = await client.get("/assets/other.js")
                assert busy.status_code == 503 and busy.headers["retry-after"] == "1"
                assert (await client.get("/")).status_code == 200
            finally:
                finish.set()
            assert (await fresh).content == b"content"
            assert (await cached).status_code == 304
            assert reads == ["theme.js", "index.html"]
            assert (await client.head(path)).headers["content-length"] == "7"
            assert (await client.get("/assets/other.js")).status_code == 200
            assert reads == ["theme.js", "index.html", "theme.js", "other.js"]

    asyncio.run(exercise())


def test_running_app_can_serve_a_new_browser_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("regimex.web.files", lambda package: tmp_path)
    app = FastAPI()
    install_web_routes(app)
    module = tmp_path / "new-panel.js"

    with TestClient(app) as client:
        route = "/assets/new-panel.js"
        assert client.get(route).status_code == 404
        previous = '"unknown"'
        for version in (b"export const version = 1;", b"export const version = 2;"):
            module.write_bytes(version)
            response = client.get(route, headers={"If-None-Match": previous})
            assert response.status_code == 200
            assert response.content == version
            assert response.headers["etag"] == f'"{hashlib.sha256(version).hexdigest()}"'
            previous = response.headers["etag"]
            assert response.headers["cache-control"] == "no-cache"
            assert (
                client.get(route, headers={"If-None-Match": '"unrelated,*,opaque"'}).status_code
                == 200
            )
            for validator in (previous, f'"older", W/{previous}', "*"):
                unchanged = client.get(route, headers={"If-None-Match": validator})
                assert unchanged.status_code == 304 and unchanged.content == b""
                assert unchanged.headers["etag"] == previous
        module.unlink()
        assert client.get(route, headers={"If-None-Match": previous}).status_code == 404


def test_only_direct_browser_resources_are_public(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    monkeypatch.setattr("regimex.web.files", lambda name: package)
    outside = tmp_path / "outside.js"
    outside.write_text("export default 0", encoding="utf-8")
    (package / "linked.js").symlink_to(outside)
    (package / "folder.css").mkdir()
    for name in ("app.js.map", "notes.txt", "draft.tmp.js", "témoin.js"):
        (package / name).touch()
    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        for resource in package.iterdir():
            assert client.get(f"/assets/{resource.name}").status_code == 404, resource.name


def test_workspace_hint_depends_only_on_the_route_and_presence_of_a_session_cookie() -> None:
    app = FastAPI()
    install_web_routes(app, session_cookie="test_session")
    with TestClient(app) as client:
        client.cookies.set("unrelated", "value")
        home = client.get("/")
        assert "link" not in home.headers
        assert "Cookie" in home.headers["vary"]
        client.cookies.set("test_session", "unverified")
        for path, module in (
            ("/?analysis=any", "analysis-workspace.js"),
            ("/connections", "integrations.js"),
            ("/training/groups/00000000-0000-0000-0000-000000000001", "training.js"),
        ):
            page = client.get(path)
            assert page.headers["link"] == f"</assets/{module}>; rel=modulepreload"
            assert page.headers["cache-control"] == "no-store"
            assert page.headers["vary"] == home.headers["vary"]
            assert page.content == home.content
            assert client.head(path).headers["link"] == page.headers["link"]
        assert "link" not in client.get("/assets/ui.js").headers
        assert "link" not in client.get("/training/missing").headers
        refused = client.get("/", headers={"Accept-Encoding": "*;q=0"})
        assert refused.status_code == 406
        assert "link" not in refused.headers


def test_workspace_deep_links_serve_the_app_shell_only_on_known_routes() -> None:
    app = FastAPI()
    install_web_routes(app)
    resource_id = "12345678-1234-1234-1234-123456789abc"
    with TestClient(app) as client:
        home = client.get("/")
        policy = home.headers["content-security-policy"]
        for path in (
            "/training",
            "/training/new",
            f"/training/compare?left={resource_id}&right=00000000-0000-0000-0000-000000000001",
            f"/training/groups/{resource_id}?view=all",
            f"/training/{resource_id}?view=archived",
            "/connections",
            f"/connections/{resource_id}",
        ):
            page = client.get(path, follow_redirects=False)
            assert page.status_code == 200, path
            assert page.content == home.content
            head = client.head(path)
            assert head.status_code == 200 and head.content == b""
            assert head.headers["content-length"] == home.headers["content-length"]
            assert head.headers["etag"] == home.headers["etag"]
            assert page.headers["content-security-policy"] == policy
        for path in (
            "/training/not-a-run",
            "/connections/new",
            "/activity",
            f"/activity/{resource_id}",
            "/missing",
            "/api/v1/missing",
        ):
            assert client.get(path).status_code == 404, path


def test_plotting_asset_only_serves_an_installed_digest() -> None:
    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        assert (
            client.get("/assets/plotly/unknown.js", headers={"If-None-Match": "*"}).status_code
            == 404
        )
        runtime = plotly_assets.plot_runtime()
        if runtime is not None:
            route = f"/assets/plotly/{runtime.digest}.js"
            response = client.get(
                route, headers={"If-None-Match": '"older"', "Accept-Encoding": "gzip"}
            )
            assert response.status_code == 200 and response.content == runtime.script
            assert response.headers["content-encoding"] == "gzip"
            assert response.headers["vary"] == "Accept-Encoding"
            assert "immutable" in response.headers["cache-control"]
            assert response.headers["access-control-allow-origin"] == "*"
            etag = response.headers["etag"]
            unchanged = client.get(
                route, headers={"If-None-Match": f"W/{etag}", "Accept-Encoding": "gzip"}
            )
            assert unchanged.status_code == 304 and unchanged.content == b""
            for name in ("etag", "cache-control", "access-control-allow-origin"):
                assert unchanged.headers[name] == response.headers[name]


def test_preview_preserves_documents_with_other_or_unavailable_runtimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = plotly_assets.PlotRuntime(b"local", "1")
    monkeypatch.setattr(plotly_assets, "plot_runtime", lambda: runtime)
    for document in (b"no chart", b"\n<script>older</script>", b"\n<script>local-extra</script>"):
        assert report_runtime.preview_html(document) is document
    document = b"\n<script>local</script>"
    tag = (
        f'<script src="/assets/plotly/{runtime.digest}.js" integrity="{runtime.integrity}" '
        'crossorigin="anonymous"></script>'
    ).encode()
    assert report_runtime.preview_html(document) == b"\n" + tag
    shared = b'\n<script id="plotly-runtime">local</script><script>report()</script>'
    assert report_runtime.preview_html(shared) == (
        b'\n<template id="plotly-runtime">' + tag + b"</template><script>report()</script>"
    )
    for different in (b"other", b"local-extra"):
        changed = shared.replace(b"local", different)
        assert report_runtime.preview_html(changed) is changed
    monkeypatch.setattr(plotly_assets, "plot_runtime", lambda: None)
    assert report_runtime.preview_html(document) is document
    assert report_runtime.preview_html(shared) is shared


def test_current_and_earlier_plotting_scripts_each_keep_their_own_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    earlier = plotly_assets.PlotRuntime(b"earlier", "1")
    current = plotly_assets.PlotRuntime(b"current", "2")
    monkeypatch.setattr(plotly_assets, "plot_runtime", lambda: current)
    monkeypatch.setattr(plotly_assets, "full_runtime", lambda: earlier)
    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        for runtime in (earlier, current, earlier):
            payload = b'\n<script id="plotly-runtime">' + runtime.script + b"</script>"
            path = f"/assets/plotly/{runtime.digest}.js"
            preview = report_runtime.preview_html(payload)
            assert path.encode() in preview and runtime.integrity.encode() in preview
            assert client.get(path).content == runtime.script
        assert client.get("/assets/plotly/" + "f" * 64 + ".js").status_code == 404


@pytest.mark.parametrize("broken_asset", ["metadata", "license"])
def test_incomplete_basic_runtime_cannot_break_existing_previews(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken_asset: str
) -> None:
    metadata = tmp_path / "package.json"
    metadata.write_text(
        "[]"
        if broken_asset == "metadata"
        else '{"name":"plotly.js-basic-dist-min","version":"1.0.0"}'
    )
    (tmp_path / "plotly-basic.min.js").write_bytes(b"partial")
    monkeypatch.setattr(
        plotly_assets, "plot_runtime", lambda: plotly_assets.basic_runtime(tmp_path)
    )
    with pytest.raises((ValueError, FileNotFoundError)):
        plotly_assets.plot_runtime()

    earlier = plotly_assets.PlotRuntime(b"earlier", "1")
    monkeypatch.setattr(plotly_assets, "full_runtime", lambda: earlier)
    app = FastAPI()
    install_web_routes(app)
    document = b'\n<script id="plotly-runtime">earlier</script>'
    path = f"/assets/plotly/{earlier.digest}.js"
    with TestClient(app) as client:
        assert path.encode() in report_runtime.preview_html(document)
        assert client.get(path).content == earlier.script
        monkeypatch.setattr(plotly_assets, "full_runtime", lambda: None)
        assert report_runtime.preview_html(document) is document
        assert client.get(path).status_code == 404


def test_unchanged_browser_module_revalidation_reuses_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import regimex.web as web

    monkeypatch.setattr(web, "files", lambda package: tmp_path)
    (tmp_path / "panel.js").write_bytes(b"export default 1")
    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        response = client.get("/assets/panel.js")
        assert response.status_code == 200

        def unexpected(*args: object, **kwargs: object) -> None:
            pytest.fail("The unchanged file must not be read again")

        monkeypatch.setattr(web, "open_binary_input", unexpected)
        assert (
            client.get(
                "/assets/panel.js", headers={"If-None-Match": response.headers["etag"]}
            ).status_code
            == 304
        )
        head = client.head("/assets/panel.js")
        assert head.status_code == 200 and not head.content
        assert head.headers["content-length"] == str(len(response.content))


def test_typo_in_plotting_asset_url_does_not_load_the_plotting_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import regimex.web as web

    def unexpected() -> None:
        pytest.fail("Invalid asset names do not need the plotting library")

    monkeypatch.setattr(web, "available_runtimes", unexpected)
    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        assert client.get("/assets/plotly/missing.js").status_code == 404


def test_atomic_module_replacement_during_lookup_returns_the_new_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import regimex.web as web

    monkeypatch.setattr(web, "files", lambda package: tmp_path)
    asset = tmp_path / "panel.js"
    asset.write_bytes(b"old")
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"updated")

    def replace_before_open(path: Path) -> BinaryIO:
        if replacement.exists():
            replacement.replace(path)
        return open_binary_input(path)

    monkeypatch.setattr(web, "open_binary_input", replace_before_open)
    app = FastAPI()
    install_web_routes(app)
    with TestClient(app) as client:
        response = client.get("/assets/panel.js")
        assert response.status_code == 200 and response.content == b"updated"
