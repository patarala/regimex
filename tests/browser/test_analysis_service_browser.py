"""Use the browser, live API and a real worker on the same saved experiment."""

import hashlib
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest
from pydantic import SecretStr
from support.browser import browser as browser
from support.tcp_server import tcp_server
from test_service_workflow import published_model
from test_service_workflow import repository as repository
from test_service_workflow import service as service

from regimex.application.service import AnalysisService
from regimex.service_bootstrap import create_app
from regimex.service_settings import ServiceSettings


def test_analyze_example_download_and_reopen_from_history(
    browser: Any, service: AnalysisService, tmp_path: Path
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    published_model(service, tmp_path)
    token = service.repository.create_token("workspace", "user")
    owner = service.repository.authenticate(token)

    def app(origin: str) -> Any:
        settings = ServiceSettings(
            database_dsn=SecretStr(service.repository._dsn),
            database_schema=service.repository.schema,
            object_root=tmp_path / "objects",
            work_root=tmp_path / "work",
            public_origin=origin,
            allow_loopback_http=True,
        )
        return create_app(settings=settings)

    with tcp_server(app) as server:
        page = browser.new_page(viewport={"width": 375, "height": 812})

        def jump(name: str) -> None:
            page.get_by_role("button", name="Go to", exact=True).click()
            menu = page.get_by_role("dialog", name="Go to")
            search = menu.get_by_role("searchbox")
            search.fill(name)
            search.press("Enter")
            expect(menu).to_be_hidden()

        try:
            page.goto(server.origin)
            page.get_by_label("Access token").fill(token)
            with page.expect_response("**/api/v1/workspace") as workspace:
                page.get_by_role("button", name="Sign in", exact=True).click()
            assert workspace.value.ok
            page.get_by_role("button", name="Try an example").click()
            page.get_by_role("button", name="Analyze", exact=True).click()
            expect(page).to_have_url(re.compile(r"\?analysis=[0-9a-f-]+"))
            selected = page.url
            analysis_id = UUID(parse_qs(urlsplit(selected).query)["analysis"][0])
            completed = service.run_analysis(analysis_id)
            assert completed is not None and completed.state == "succeeded"

            download = page.get_by_role("link", name="Download report", exact=True)
            expect(download).to_be_visible(timeout=15_000)
            report = page.frame_locator('iframe[title="Analysis report"]')
            expect(report.get_by_role("combobox", name="Instrument")).to_have_value("ADA/USD")
            report.locator("#observation-values summary").click()
            expect(report.locator("#observation-values tbody tr")).to_have_count(50)
            with page.expect_download() as html:
                download.click()
            assert html.value.path().read_bytes() == service.read_report(owner, analysis_id)
            with page.expect_download() as result:
                page.get_by_role("button", name="Download JSON").click()
            assert (
                hashlib.sha256(result.value.path().read_bytes()).hexdigest()
                == completed.result_sha256
            )

            jump("New analysis")
            expect(page.get_by_role("heading", name="New analysis")).to_be_focused()
            jump("Search experiments")
            field = page.get_by_role("searchbox", name="Search experiments")
            expect(field).to_be_focused()
            field.fill("ada/usd")
            expect(page.get_by_role("status").filter(has_text="1 match")).to_have_count(1)
            row = page.locator('#history-list a[href*="analysis="]')
            row.press("Enter")
            expect(page).to_have_url(selected)
            expect(download).to_be_visible()
            page.go_back()
            expect(row).to_be_focused()

            # A reload restores the cookie and the first page in one request. The
            # selected analysis still loads separately through its owner-scoped URL.
            page.go_forward()
            expect(page).to_have_url(selected)
            expect(download).to_be_visible()
            reads: list[str] = []
            page.on("request", lambda request: reads.append(urlsplit(request.url).path))
            with page.expect_response("**/api/v1/session?include=workspace") as restored:
                page.reload()
            assert restored.value.ok
            expect(page).to_have_url(selected)
            expect(row).to_be_visible()
            expect(download).to_be_visible()
            assert reads.count("/api/v1/session") == 1
            assert not {
                "/api/v1/workspace",
                "/api/v1/experiments",
                "/api/v1/models",
                "/api/v1/storage",
                "/api/v1/deletions",
            }.intersection(reads)
        finally:
            page.close()
