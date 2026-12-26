"""Navigate training, switch accounts and complete a run using the keyboard."""

import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import (
    ASSETS,
    CANDIDATE,
    EVALUATION_ID,
    ORIGIN,
    PREVIOUS,
    RUN_ID,
    SPEC,
    TRAINING_POLL_MS,
    LiveWorkspace,
    TrainingAPI,
    completed_run,
    evaluation_report,
    pause_workspace_clock,
)
from support.workspace import live_workspace as live_workspace


@pytest.mark.parametrize("width", [320, 1280], ids=["phone", "desktop"])
def test_admin_trains_evaluates_and_publishes_with_keyboard(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.drop_first_training_response = True
    page = browser.new_page(viewport={"width": width, "height": 900})
    script_errors: list[str] = []
    page.on("pageerror", lambda error: script_errors.append(str(error)))
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN)
        page.get_by_role("link", name="Training", exact=True).press("Enter")
        expect(page.get_by_text("No current runs.")).to_be_visible()
        page.get_by_role("link", name="New run", exact=True).press("Enter")
        expect(page.get_by_label("Training labels")).to_have_value("training-labels")
        expect(page.get_by_label("Training labels").locator("option")).to_have_count(1)
        expect(page.get_by_label("Validation labels")).to_have_value("validation-labels")
        expect(page.get_by_label("Validation labels").locator("option")).to_have_count(1)
        expect(page.get_by_label("Development dataset").locator("option")).to_have_count(1)
        expect(page.get_by_label("Architecture").locator("option")).to_have_text(
            [
                "Temporal convolutional network (TCN)",
                "Logistic baseline",
                "Segment MoE",
                "worker-verified",
            ]
        )
        expect(page.get_by_role("option", name="Segment MoE")).to_have_attribute(
            "value", "segment-moe"
        )
        start = page.get_by_role("button", name="Start training")
        expect(page.get_by_label("Reserved benchmark")).to_have_value("selection-v1")
        expect(start).to_be_enabled()
        expected_intake = SPEC.copy()
        title = "TCN · development"
        if width == 1280:
            title = "Morning volatility"
            page.get_by_label("Run name (optional)").fill(title)
            expected_intake["display_name"] = title
            page.get_by_text("Advanced settings", exact=True).click()
            runtime = page.get_by_label("Training resources")
            runtime.fill("[]")
            start.press("Enter")
            expect(runtime).to_be_focused()
            expect(page.locator("#training-submit-status")).to_contain_text("Enter a JSON object")
            assert not api.posts
            runtime.fill('{"time_budget_seconds": 60}')
            expected_intake["training_runtime"] = {"time_budget_seconds": 60}
        start.press("Enter")
        expect(page.locator("#training-submit-status")).to_contain_text("Could not connect")
        expect(page.locator("#training-submit-status")).to_be_in_viewport()
        if width == 1280:
            page.get_by_role("button", name="Edit JSON").press("Enter")
            expect(page.get_by_label("Run configuration (JSON)")).to_be_visible()
        start.press("Enter")
        expect(page.get_by_role("heading", name=title)).to_be_visible()
        page.get_by_text("Run details and settings").click()
        expect(page.get_by_text("Started via", exact=True).locator("+ dd")).to_have_text(
            "Web interface"
        )
        page.get_by_text("Run details and settings").click()
        assert api.posts[0] == api.posts[1]
        assert api.posts[0][:2] == ("training-runs", expected_intake)

        expect(page.locator("#training-score")).to_contain_text("0.72")
        expect(page.get_by_role("link", name="Download metric data")).to_have_attribute(
            "href", f"/api/v1/training-runs/{RUN_ID}/metrics"
        )
        seed = page.get_by_label("Training repeat")
        expect(seed).to_have_value("23")
        expect(seed.locator("option:checked")).to_have_text("Seed 23 (used for this model)")
        loss = page.get_by_role("img", name="Training loss by epoch")
        expect(loss.locator("circle title")).to_have_text("Epoch 1: 0.56")
        seed.select_option("11")
        expect(seed.locator("option:checked")).to_have_text("Seed 11")
        expect(loss.locator("circle title")).to_have_text("Epoch 1: 0.91")
        expect(
            page.get_by_role("img", name="Validation interval macro-F1 by epoch")
        ).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        publish = page.get_by_role("button", name="Use as default")
        expect(publish).to_be_hidden()
        page.get_by_role("button", name="Evaluate model").press("Enter")
        results = page.locator(".evaluation-result")
        path = f"evaluations/{EVALUATION_ID}/result"
        expect(page.get_by_role("button", name="Evaluate model")).to_be_hidden()
        expect(results.get_by_role("link", name="Download JSON")).to_have_attribute(
            "href", f"/api/v1/{path}"
        )
        expect(results).to_contain_text("3 validation experiments")
        expect(results.locator("dt")).to_have_text(["Interval macro-F1", "Per-step macro-F1"])
        expect(results.locator("dd")).to_have_text(["0.6", "0.8"])
        intervals = results.get_by_role("table", name="Intervals by direction")
        expect(intervals.get_by_role("columnheader")).to_have_text(
            ["Metric", "Sideways", "Growth", "Decline"]
        )
        expect(intervals.get_by_role("rowheader")).to_have_text(
            ["F1", "Reference", "Predicted", "Matched"]
        )
        for label, values in [
            ("F1", ["0.8", "1", "0"]),
            ("Reference", ["3", "1", "1"]),
            ("Predicted", ["2", "1", "0"]),
            ("Matched", ["2", "1", "0"]),
        ]:
            row = intervals.get_by_role("row").filter(
                has=page.get_by_role("rowheader", name=label, exact=True)
            )
            expect(row.get_by_role("cell")).to_have_text(values)
        assert intervals.evaluate("table => table.offsetWidth <= table.parentElement.clientWidth")
        results.get_by_text("All fields", exact=True).press("Enter")
        expect(results.locator("pre")).to_contain_text('"segment_macro_f1": 0.6')
        results.get_by_text("All fields", exact=True).press("Enter")
        expect(intervals).to_be_visible()
        assert api.pages.count(path) == 1
        assert api.posts[2][:2] == (
            "evaluations",
            {
                "model_version_id": CANDIDATE,
                "dataset_id": "development",
                "reference_set_id": "validation-labels",
                "partition": "validation",
            },
        )
        detail_reads = api.pages.count(f"training-runs/{RUN_ID}")
        page.once("dialog", lambda dialog: dialog.dismiss())
        publish.press("Enter")
        expect(publish).to_be_enabled()
        assert api.pages.count(f"training-runs/{RUN_ID}") == detail_reads
        assert len(api.posts) == 3
        page.once("dialog", lambda dialog: dialog.accept())
        publish.press("Enter")
        expect(page.get_by_text("New analyses use this model by default.")).to_be_visible()
        expect(intervals).to_be_visible()
        assert api.pages.count(path) == 1
        assert api.posts[3][:2] == (
            "models/publish",
            {
                "evaluation_run_id": EVALUATION_ID,
                "expected_previous": PREVIOUS,
            },
        )
        page.get_by_role("link", name="Analyses", exact=True).press("Enter")
        expect(page.locator("#workspace")).to_be_visible()
        page.get_by_role("link", name="Training", exact=True).press("Enter")
        expect(page.get_by_text("New analyses use this model by default.")).to_be_visible()
        assert len(api.posts) == 4
        assert script_errors == []
    finally:
        page.close()


def test_training_entry_uses_newest_list_record_and_rechecks_later_selections(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs.append(api.run)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training")
        expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.get_by_role("button", name="Evaluate model")).to_be_enabled()
        assert api.pages.count(f"training-runs/{RUN_ID}") == 0

        page.get_by_role("link", name="New run", exact=True).click()
        api.run.update(display_name="Updated in another tab", name_revision=1)
        page.locator(f'[data-run-id="{RUN_ID}"]').click()
        expect(page.locator("#training-detail-title")).to_have_text("Updated in another tab")
        assert api.pages.count(f"training-runs/{RUN_ID}") == 1
    finally:
        page.close()


def test_history_links_keep_the_filter_and_support_native_browser_navigation(
    browser: Any, live_workspace: LiveWorkspace
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    origin = live_workspace.origin
    api = live_workspace.api
    api.run["display_name"] = "Evening fit"
    api.runs = [api.run]
    context = browser.new_context()
    writes: list[str] = []
    context.on("request", lambda r: writes.append(r.url) if r.method != "GET" else None)
    page = context.new_page()
    try:
        page.goto(origin + "/training/new")
        link = page.get_by_role("link", name="Evening fit")
        expect(link).to_have_attribute("href", f"/training/{RUN_ID}")
        page.get_by_role("combobox", name="Run history view").select_option("all")
        path = f"/training/{RUN_ID}?view=all"
        expect(link).to_have_attribute("href", path)
        form_url = origin + "/training/new?view=all"

        with context.expect_page() as tab:
            link.click(modifiers=["ControlOrMeta"])
        expect(tab.value).to_have_url(origin + path)
        tab.value.bring_to_front()
        expect(tab.value.locator("#training-detail-title")).to_have_text("Evening fit")
        tab.value.close()
        expect(page).to_have_url(form_url)

        page.evaluate("window.originalWorkspace = true")
        link.press("Enter")
        expect(page).to_have_url(origin + path)
        expect(link).to_have_attribute("aria-current", "page")
        expect(page.locator("#training-detail-title")).to_have_text("Evening fit")
        with context.expect_page() as tab:
            link.click(button="middle")
        expect(tab.value).to_have_url(origin + path)
        tab.value.bring_to_front()
        expect(tab.value.locator("#training-detail-title")).to_have_text("Evening fit")
        tab.value.close()

        page.go_back()
        expect(page).to_have_url(form_url)
        page.go_forward()
        expect(page.locator("#training-detail-title")).to_have_text("Evening fit")
        assert page.evaluate("window.originalWorkspace")
        assert not writes
    finally:
        context.close()


@pytest.mark.parametrize("width", [320, 390])
def test_phone_run_history_collapses_on_selection_and_preserves_keyboard_access(
    browser: Any, width: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    for index in range(13):
        row = completed_run(str(UUID(int=100 + index)), "training")
        row["job"]["state"] = "failed"
        api.runs.append(row)
    page = browser.new_page(viewport={"width": width, "height": 800})
    page.route(ORIGIN + "/**", api.dispatch)
    toggle = page.get_by_role("button", name="Run history", exact=True)
    new = page.get_by_role("link", name="New run", exact=True)
    rows = page.locator("#training-runs a[data-run-id]")
    try:
        page.goto(ORIGIN + "/training/new")
        expect(page.get_by_role("heading", name="New training run")).to_be_in_viewport()
        expect(toggle).to_have_attribute("aria-expanded", "false")
        expect(page.locator("#training-history")).to_be_hidden()
        expect(new).to_be_hidden()
        toggle.press("Space")
        expect(rows).to_have_count(12)
        expect(toggle).to_have_attribute("aria-expanded", "true")
        page.keyboard.press("Tab")
        expect(page.get_by_role("searchbox", name="Search runs")).to_be_focused()
        page.keyboard.press("Tab")
        expect(page.get_by_role("combobox", name="Run history view")).to_be_focused()
        page.keyboard.press("Tab")
        expect(page.get_by_role("button", name="Select runs")).to_be_focused()
        page.keyboard.press("Tab")
        expect(rows.first).to_be_focused()
        page.get_by_role("button", name="Older").press("Enter")
        expect(rows).to_have_count(1)
        rows.first.press("Enter")
        heading = page.get_by_role("heading", name="TCN · development")
        expect(heading).to_be_focused()
        expect(toggle).to_have_attribute("aria-expanded", "false")
        expect(page.locator("#training-history")).to_be_hidden()
        expect(page).to_have_url(ORIGIN + "/training/" + api.runs[-1]["run_id"])
        page.set_viewport_size({"width": 1280, "height": 800})
        expect(toggle).to_be_hidden()
        expect(rows.first).to_be_visible()
        page.set_viewport_size({"width": width, "height": 800})
        toggle.press("Enter")
        rows.first.press("Enter")
        expect(heading).to_be_focused()
        expect(toggle).to_have_attribute("aria-expanded", "false")
        new.press("Enter")
        expect(page.get_by_role("heading", name="New training run")).to_be_focused()
    finally:
        page.close()


@pytest.mark.parametrize("open_list", [True, False], ids=["run-list", "run-detail"])
def test_delayed_run_load_preserves_the_keyboard_position(browser: Any, open_list: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    pending: list[Any] = []
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    path = "/training" if open_list else f"/training/{RUN_ID}"
    request_url = f"{ORIGIN}/api/v1/training-runs" + ("?*" if open_list else f"/{RUN_ID}")
    page.route(request_url, lambda route: pending.append(route))
    try:
        with page.expect_request(request_url):
            page.goto(ORIGIN + path)
        new = page.get_by_role("link", name="New run", exact=True)
        new.focus()
        if open_list:
            loading = page.get_by_text("Loading run history…", exact=True)
            expect(loading).to_be_visible()
            pending[0].fulfill(json={"items": [api.run]})
            expect(page.locator("#training-runs [data-run-id]")).to_have_count(1)
        else:
            loading = page.get_by_text("Loading training run…", exact=True)
            expect(loading).to_be_visible()
            pending[0].fulfill(json=api.run)
            expect(page.locator("#training-detail-title")).to_be_visible()
        expect(loading).to_be_hidden()
        expect(new).to_be_focused()
        expect(page).to_have_url(ORIGIN + path)
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 1280])
def test_selecting_the_same_run_retries_a_failed_bookmark_read(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = "Morning fit"
    api.runs = [api.run]
    reads: list[Any] = []

    def detail(route: Any) -> None:
        reads.append(route)
        if len(reads) == 1:
            route.fulfill(status=404, json={"error": {"message": "Run unavailable."}})

    page = browser.new_page(viewport={"width": width, "height": 720})
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(f"{ORIGIN}/api/v1/training-runs/{RUN_ID}", detail)
    try:
        url = f"{ORIGIN}/training/{RUN_ID}"
        page.goto(url)
        notice = page.locator("#training-notice")
        expect(notice).to_have_text("Run unavailable.")
        for _ in range(2):
            if width == 320:
                page.get_by_role("button", name="Run history", exact=True).press("Enter")
            page.get_by_role("link", name="Morning fit").press("Enter")
            expect(notice).to_have_text("Loading training run…")
            expect(page.locator("#training-title")).to_be_focused()
        reads[1].fulfill(json={**api.run, "display_name": "Updated fit", "name_revision": 1})
        expect(page.get_by_role("heading", name="Updated fit")).to_be_focused()
        expect(page.locator("#training-runs [aria-current=page] strong")).to_have_text(
            "Updated fit"
        )
        expect(notice).to_be_hidden()
        expect(page).to_have_url(url)
        assert [route.request.method for route in reads] == ["GET", "GET"]
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize("path", ["/", f"/training/{RUN_ID}?view=all", f"/connections/{RUN_ID}"])
def test_analysis_user_has_no_administrative_controls(browser: Any, path: str) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI(role="user")
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + path)
        expect(page.locator("#workspace")).to_be_visible()
        expect(page).to_have_url(ORIGIN + "/")
        expect(page.get_by_role("link", name="Training", exact=True)).to_be_hidden()
        expect(page.get_by_role("link", name="Connections", exact=True)).to_be_hidden()
        assert not any(p.startswith(("training-runs", "admin/integrations")) for p in api.pages)
    finally:
        page.close()


def test_training_bookmark_restores_session_and_defers_analysis_requests(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        ORIGIN + "/api/v1/session",
        lambda route: route.fulfill(
            status=503,
            json={"error": {"code": "capacity_limit", "message": "Too many active requests."}},
            headers={"Retry-After": "1"},
        ),
        times=1,
    )
    try:
        page.goto(ORIGIN + "/training")
        expect(
            page.get_by_text(
                "The service is busy handling other requests. "
                "Waiting at least 1 second before retrying."
            )
        ).to_be_visible()
        expect(page.get_by_role("heading", name="Sign in")).to_be_hidden()
        expect(page.get_by_text("No current runs.")).to_be_visible()
        panels = {"storage", "deletions", "experiments", "models"}
        analysis_requests = panels | {"workspace"}
        assert analysis_requests.isdisjoint(api.pages)
        with page.expect_response("**/api/v1/workspace"):
            page.get_by_role("link", name="Analyses").click()
        expect(page.locator("#history-empty")).to_be_visible()
        expect(page.locator("#storage-usage")).to_be_visible()
        assert [path for path in api.pages if path in analysis_requests] == ["workspace"]
        page.clock.set_fixed_time(page.evaluate("new Date().toISOString()"))
        page.go_back()
        expect(page.get_by_text("No current runs.")).to_be_visible()
        page.go_forward()
        expect(page.locator("#history-empty")).to_be_visible()
        assert [path for path in api.pages if path in analysis_requests] == ["workspace"]
        page.go_back()
        expect(page.get_by_text("No current runs.")).to_be_visible()
        page.clock.set_fixed_time(page.evaluate("new Date(Date.now() + 6000).toISOString()"))
        with (
            page.expect_response("**/api/v1/experiments?*"),
            page.expect_response("**/api/v1/models?*"),
            page.expect_response("**/api/v1/storage"),
            page.expect_response("**/api/v1/deletions?*"),
        ):
            page.go_forward()
        expect(page.locator("#history-empty")).to_be_visible()
        assert all(api.pages.count(path) == 1 for path in analysis_requests)
    finally:
        page.close()


@pytest.mark.parametrize("leave", [False, True], ids=["reconnect", "navigate-away"])
def test_training_bookmark_survives_an_interrupted_first_read(browser: Any, leave: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.clock.install()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"{ORIGIN}/api/v1/training-runs/{RUN_ID}",
        lambda route: route.fulfill(
            status=503, headers={"Retry-After": "10"}, json={"error": {"message": "Restarting"}}
        ),
        times=1,
    )
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-sync")).to_be_visible()
        with page.expect_response(lambda response: "/api/v1/training-runs?" in response.url):
            page.locator("#training-refresh").click()
        page.clock.fast_forward(3000)
        expect(page.locator("#training-sync")).to_be_visible()
        assert f"training-runs/{RUN_ID}" not in api.pages
        if leave:
            page.get_by_role("link", name="New run", exact=True).click()
            expect(page).to_have_url(f"{ORIGIN}/training/new")
        page.clock.fast_forward(10000)
        if leave:
            assert f"training-runs/{RUN_ID}" not in api.pages
        else:
            expect(page.get_by_role("link", name="Download metric data")).to_be_visible()
            assert api.pages.count(f"training-runs/{RUN_ID}") == 1
        expect(page.locator("#training-sync")).to_be_hidden()
        assert not api.posts
    finally:
        page.close()


def test_training_fragment_bookmark_replaces_its_history_entry(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        previous = ORIGIN + "/training/new"
        canonical = f"{ORIGIN}/training/{RUN_ID}?view=archived"
        page.goto(previous)
        expect(page.get_by_role("heading", name="New training run")).to_be_visible()
        length = page.evaluate("history.length")
        page.goto(f"{ORIGIN}/#training/{RUN_ID}?view=archived")
        expect(page).to_have_url(canonical)
        expect(page.get_by_role("combobox", name="Run history view")).to_have_value("archived")
        expect(page.locator("#training-state")).to_have_text("Complete")
        assert page.evaluate("history.length") == length + 1
        page.go_back()
        expect(page).to_have_url(previous)
        page.go_forward()
        expect(page).to_have_url(canonical)
    finally:
        page.close()


def test_opening_training_preserves_report_and_comparison_history(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    first, second = str(UUID(int=31)), str(UUID(int=32))
    analyses = {
        analysis_id: {
            "analysis_id": analysis_id,
            "snapshot_id": "shared-snapshot",
            "job": {
                "state": "succeeded",
                "created_at": "2026-01-01T12:00:00Z",
                "model": {"model_version_id": "tcn"},
            },
            "instrument_ids": ["ETH/USD"],
            "step_count": 12,
            "result_available": True,
            "report_available": True,
        }
        for analysis_id in (first, second)
    }

    report_requests: list[str] = []

    def analysis_response(route: Any) -> None:
        url = urlsplit(route.request.url)
        if url.path.endswith("/report/preview"):
            report_requests.append(url.path)
            route.fulfill(content_type="text/html", body="<p>Price chart</p>")
        elif url.path.endswith("/comparison/preview"):
            assert parse_qs(url.query)["other"] == [second]
            route.fulfill(content_type="text/html", body="<p>Interval comparison</p>")
        elif url.path.endswith("/analyses"):
            route.fulfill(json={"items": list(analyses.values())})
        else:
            route.fulfill(json=analyses[url.path.rsplit("/", 1)[-1]])

    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/analyses**", analysis_response)
    try:
        report_url = f"{ORIGIN}/?analysis={first}"
        comparison_url = f"{report_url}&compare={second}"
        page.goto(report_url)
        report = page.frame_locator("#report-preview").get_by_text("Price chart")
        comparison = page.frame_locator("#comparison-preview").get_by_text("Interval comparison")
        expect(report).to_be_visible()
        page.get_by_text("Compare with another analysis", exact=True).click()
        page.get_by_role("button", name="Compare", exact=True).click()
        expect(comparison).to_be_visible()
        expect(page).to_have_url(comparison_url)
        page.get_by_role("link", name="Training", exact=True).click()
        expect(page.get_by_role("heading", name="Training", exact=True)).to_be_visible()
        expect(page).to_have_url(ORIGIN + "/training")
        page.reload()
        expect(page.get_by_role("heading", name="Training", exact=True)).to_be_visible()
        expect(page.get_by_role("link", name="Analyses")).to_have_js_property(
            "href", comparison_url
        )

        page.go_back()
        expect(comparison).to_be_visible()
        page.go_back()
        expect(report).to_be_visible()
        expect(page).to_have_url(report_url)
        page.go_forward()
        expect(comparison).to_be_visible()
        expect(page).to_have_url(comparison_url)
        report_requests.clear()
        page.reload()
        expect(comparison).to_be_visible()
        assert report_requests == []
        assert page.locator("#report-preview").get_attribute("src") is None
        page.get_by_role("button", name="Back to analysis", exact=True).click()
        expect(report).to_be_visible()
        assert report_requests == [f"/api/v1/analyses/{first}/report/preview"]
    finally:
        page.close()


def test_training_bookmark_retries_a_misdirected_detail_response(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"**/training-runs/{RUN_ID}",
        lambda route: route.fulfill(
            json={**api.run, "run_id": EVALUATION_ID, "display_name": "Other run"}
        ),
        times=1,
    )
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-sync")).to_contain_text("Retrying automatically")
        expect(page.locator("#training-detail-title")).not_to_have_text("Other run")
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(page.locator("#training-score")).to_contain_text("0.72")
    finally:
        page.close()


def test_conflicting_training_job_identity_is_rechecked_once_before_manual_refresh(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    reads = 0

    def conflict(route: Any) -> None:
        nonlocal reads
        reads += 1
        if reads > 2:
            api.dispatch(route)
            return
        job = {**api.run["job"], "resource_id": EVALUATION_ID}
        route.fulfill(json={**api.run, "job": job, "display_name": "Misdirected"})

    page.route(f"**/training-runs/{RUN_ID}", conflict)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-sync")).to_contain_text("Retrying automatically")
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(page.locator("#training-notice")).to_contain_text("different training run")
        expect(page.locator("#training-sync")).to_be_hidden()
        page.clock.fast_forward(60000)
        assert reads == 2
        expect(page.locator("#training-detail")).to_be_hidden()
        assert not any(path.endswith("/metrics") for path in api.pages)
        page.locator("#training-refresh").click()
        expect(page.locator("#training-score")).to_contain_text("0.72")
        assert reads == 3
        assert not api.posts
    finally:
        page.close()


def test_training_history_rejects_a_run_that_points_to_a_different_job(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["job"]["operation_id"] = EVALUATION_ID
    api.runs = [api.run]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training")
        expect(page.locator("#training-empty")).to_contain_text("inconsistent run history")
        expect(page.locator("#training-runs a")).to_have_count(0)
        expect(page.locator("#training-detail")).to_be_hidden()
        api.run["job"]["operation_id"] = RUN_ID
        page.locator("#training-refresh").click()
        expect(page.locator("#training-runs a")).to_have_count(1)
    finally:
        page.close()


def test_open_tab_can_enter_lazy_sections_with_previous_module_exports(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    report = evaluation_report()
    report["provenance_counter"] = 9007199254740993
    example = ASSETS / "mixed-market.json"
    export = json.loads(example.read_bytes())
    receipt = {
        "schema_version": export["schema_version"],
        "content_sha256": export["content_sha256"],
        "source_id": export["source"]["source_id"],
        "run_id": export["source"]["run_id"],
        "source_snapshot_id": export["source"]["snapshot_id"],
        "step_count": export["time_grid"]["step_count"],
        "instrument_ids": [item["instrument_id"] for item in export["instruments"]],
    }
    exports = {
        "display-name.js": "displayName",
        "record-id.js": "shortRecordId",
        "ui.js": "$ isPlainLinkClick shortDate notice "
        "element option bindTooltip addFieldHelp setPreview",
        "session.js": "createSession",
        "uploads.js": "createBatch",
        "training-json.js": "readTrainingRequest integerParameterKeys readTrainingRuns "
        "renamedConfiguration differentSettings trainingFieldsBody setParameterOverrides "
        "parseTrainingJSON trainingRequestKey",
    }
    page = browser.new_page()
    loaded: list[str] = []

    def dispatch(route: Any) -> None:
        url = urlsplit(route.request.url)
        name = Path(url.path).name
        if url.path.startswith("/assets/") and not url.query and name in exports:
            # Restrict lazy imports to named exports shared with the previous release.
            names = ", ".join(exports[name].split())
            route.fulfill(
                body=f'export {{{names}}} from "./{name}?implementation";',
                content_type="text/javascript",
            )
        else:
            loaded.append(name)
            api.dispatch(route)

    page.route(ORIGIN + "/**", dispatch)
    page.route("**/api/v1/admin/integrations?*", lambda route: route.fulfill(json={"items": []}))
    page.route("**/api/v1/validate", lambda route: route.fulfill(json=receipt))
    page.route(
        "**/api/v1/validate",
        lambda route: route.fulfill(json={**receipt, "source_snapshot_id": "different"}),
        times=1,
    )
    page.route(f"**/evaluations/{EVALUATION_ID}/result", lambda route: route.fulfill(json=report))
    try:
        page.goto(ORIGIN)
        expect(page.locator("#history-empty")).to_be_visible()
        page.locator("#export-file").set_input_files(example)
        expect(page.locator("#file-summary")).to_contain_text("a different experiment")
        expect(page.locator("#classify")).to_be_disabled()
        page.locator("#export-file").set_input_files(example)
        expect(page.locator("#classify")).to_be_enabled()
        assert "training.js" not in loaded
        page.evaluate("window.originalDocument = document")
        page.get_by_role("link", name="Training", exact=True).click()
        expect(page.get_by_text("No current runs.")).to_be_visible()
        page.get_by_role("link", name="New run", exact=True).click()
        expect(page.get_by_role("button", name="Start training")).to_be_enabled()
        expect(page.get_by_role("button", name="Add another run")).to_be_enabled()
        expect(page.get_by_role("button", name="Estimate fit time")).to_be_enabled()
        page.get_by_text("Prepare training data", exact=True).click()
        profile = page.locator("#preparation-profile")
        expect(profile).to_have_value("direction-32/2.2")
        profile.select_option("direction-32/2.3")
        page.get_by_role("link", name="Connections", exact=True).click()
        expect(page.locator("#connections-title")).to_be_visible()
        page.get_by_role("link", name="Analyses", exact=True).click()
        expect(page.locator("#file-name")).to_have_text("mixed-market.json")
        expect(page.locator("#classify")).to_be_enabled()
        assert page.evaluate("document === window.originalDocument")
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        fields = page.locator(".evaluation-fields")
        fields.locator("summary").click()
        expect(fields.locator("pre")).to_contain_text("9007199254740993")
    finally:
        page.close()


def test_expired_access_removes_open_run_and_model_controls(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = "Previously accessible run"
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-detail-title")).to_have_text("Previously accessible run")
        api.runs.clear()
        page.route(
            f"**/training-runs/{RUN_ID}",
            lambda route: route.fulfill(status=403, json={"error": {"message": "Access changed"}}),
        )
        page.locator("#training-refresh").click()
        expect(page.locator("#training-notice")).to_have_text("Access changed")
        expect(page.locator("#training-detail")).to_be_hidden()
        expect(page.locator("#training-runs")).to_be_empty()
    finally:
        page.close()
