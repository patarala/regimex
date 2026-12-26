"""Find records outside the first page without losing the open workspace."""

from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import ORIGIN, RUN_ID, TrainingAPI, completed_run, copy_run
from test_connection_workspace_browser import market_connection

from regimex.infrastructure.history_search import (
    matching_architectures,
    search_query,
    training_identifiers,
)
from regimex.model_registry import ArchitectureRegistry


def test_architecture_picker_names_remain_searchable(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    descriptors = ArchitectureRegistry.discover().descriptors
    assert descriptors
    options = [d.describe().model_dump(mode="json") for d in descriptors]
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/architectures*", lambda r: r.fulfill(json={"items": options}))
    try:
        page.goto(ORIGIN + "/training/new")
        picker = page.get_by_label("Architecture", exact=True)
        choices = picker.locator("option")
        expect(choices).to_have_count(len(options))
        for choice in choices.all():
            architecture = choice.get_attribute("value")
            assert architecture
            query = search_query(choice.inner_text())
            keys = training_identifiers(architecture, "", None)
            assert query in keys or architecture in matching_architectures(query)
    finally:
        page.close()


def test_search_experiments_clears_text_without_losing_status(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    experiment = {
        "snapshot_id": RUN_ID,
        "run_id": "morning",
        "display_name": "Morning session",
        "instrument_ids": ["BTC/USD"],
        "created_at": "2026-03-03T08:13:27Z",
        "analysis_count": 1,
        "matching_analysis_count": 1,
    }
    queries: list[dict[str, list[str]]] = []

    def history(route: Any) -> None:
        params = parse_qs(urlsplit(route.request.url).query)
        queries.append(params)
        items = [experiment] if "q" not in params else []
        route.fulfill(json={"items": items, "limit": 21, "offset": 0})

    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI(role="user", experiments=[experiment]).dispatch)
    page.route("**/api/v1/experiments?*", history)
    try:
        page.goto(ORIGIN)
        row = page.get_by_text("Morning session", exact=True)
        expect(row).to_be_visible()
        assert queries == []
        search = page.get_by_role("searchbox", name="Search experiments")
        status = page.get_by_role("combobox", name="Status", exact=True)
        status.select_option("failed")
        search.fill("Evening")
        search.press("Enter")
        empty = page.get_by_text("No experiments match these filters.")
        expect(empty).to_be_visible()
        assert queries[-1]["q"] == ["Evening"]
        search.press("Escape")
        expect(row).to_be_visible()
        expect(search).to_be_focused()
        expect(search).to_have_value("")
        expect(status).to_have_value("failed")
        expect(page.get_by_role("status").filter(has_text="1 match")).to_have_count(1)
        assert "q" not in queries[-1] and queries[-1]["state"] == ["failed"]

        search.fill("東京")
        expect(empty).to_be_visible()
        assert queries[-1]["q"] == ["東京"]
        search.clear()
        expect(row).to_be_visible()
        page.get_by_role("button", name="Clear", exact=True).click()
        expect(search).to_be_focused()
        expect(status).to_have_value("")
        expect(page.get_by_role("status").filter(has_text="1 match")).to_have_count(0)
        expect(page.get_by_role("button", name="Clear", exact=True)).to_be_hidden()
    finally:
        page.close()


def test_search_runs_across_pages_while_composing_a_new_run(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [completed_run(str(UUID(int=100 + n)), "training") for n in range(13)]
    for i, row in enumerate(api.runs):
        row["display_name"] = f"Morning {i}"
    api.run["display_name"] = "Evening & 東京"
    api.runs.append(api.run)
    queries: list[dict[str, list[str]]] = []

    def history(route: Any) -> None:
        params = parse_qs(urlsplit(route.request.url).query)
        queries.append(params)
        if "q" not in params:
            return api.dispatch(route)
        items = [api.run] if params["q"] == ["& 東京"] and params["archive"] != ["archived"] else []
        route.fulfill(json={"items": items, "offset": 0})

    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/training-runs?*", history)
    try:
        url = ORIGIN + "/training/new"
        page.goto(url)
        name = page.get_by_role("textbox", name="Run name")
        name.fill("Unsubmitted draft")
        result = page.get_by_role("link", name="Evening & 東京")
        page.get_by_role("button", name="Older").click()
        expect(result).to_be_visible()
        search = page.get_by_role("searchbox", name="Search runs")
        search.fill("& 東京")
        search.press("Enter")
        expect(page.get_by_role("link", name="Morning 12")).to_be_hidden()
        expect(result).to_have_attribute("href", f"/training/{RUN_ID}")
        expect(search).to_be_focused()
        page.set_viewport_size({"width": 750, "height": 700})
        expect(page.get_by_role("button", name="Run history")).to_have_attribute(
            "aria-expanded", "true"
        )
        expect(search).to_be_focused()
        page.set_viewport_size({"width": 1280, "height": 720})
        assert queries[-1]["q"] == ["& 東京"]
        assert queries[-1]["offset"] == ["0"]
        expect(page).to_have_url(url)
        view = page.get_by_role("combobox", name="Run history view")
        view.select_option("archived")
        expect(page.get_by_text("No matching runs.", exact=True)).to_be_visible()
        expect(name).to_have_value("Unsubmitted draft")
        page.go_back()
        expect(result).to_be_visible()
        expect(search).to_have_value("& 東京")
        page.get_by_role("button", name="Clear run search").click()
        expect(search).to_be_focused()
        expect(search).to_have_value("")
        expect(page.get_by_role("link", name="Morning 0")).to_be_visible()
        expect(name).to_have_value("Unsubmitted draft")
        assert not api.posts
    finally:
        page.close()


def test_compare_runs_found_with_different_queries(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = "Control"
    other_id = str(UUID(int=999))
    api.runs = [api.run, copy_run(api.run, other_id, display_name="Candidate")]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/validation-score", lambda r: r.fulfill(json={}))
    try:
        page.goto(ORIGIN + "/training/new")
        search = page.get_by_role("searchbox", name="Search runs")
        search.fill("Control")
        search.press("Enter")
        expect(page.get_by_role("link", name="Candidate")).to_have_count(0)
        page.get_by_role("button", name="Select runs").click()
        page.get_by_role("checkbox", name="Select Control").check()
        search.fill("Candidate")
        search.press("Enter")
        expect(page.get_by_role("checkbox", name="Select Control")).to_have_count(0)
        page.get_by_role("checkbox", name="Select Candidate").check()
        expect(page.get_by_text("2 selected", exact=True)).to_be_visible()
        page.get_by_role("button", name="Compare", exact=True).click()
        expect(page).to_have_url(f"{ORIGIN}/training/compare?left={RUN_ID}&right={other_id}")
        expect(page.get_by_role("table", name="Run results")).to_be_visible()
        expect(search).to_have_value("Candidate")
        assert not api.posts
    finally:
        page.close()


def test_a_late_search_cannot_replace_the_latest_runs(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 720})
    api = TrainingAPI()
    api.run["display_name"] = "Latest run"
    api.runs.append(api.run)
    held: list[Any] = []
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/training-runs?*q=first", lambda r: held.append(r))
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_role("button", name="Run history").click()
        row = page.get_by_role("link", name="Latest run")
        expect(row).to_be_visible()
        search = page.get_by_role("searchbox", name="Search runs")
        with page.expect_request("**/training-runs?*q=first"):
            search.fill("first")
        expect(row).to_have_count(0)
        search.fill("latest")
        search.press("Enter")
        expect(row).to_be_visible()
        held.pop().fulfill(json={"items": []})
        page.get_by_role("button", name="Select runs").click()
        expect(page.get_by_role("checkbox", name="Select Latest run")).to_be_visible()
        expect(page.get_by_text("No matching runs.")).to_be_hidden()
        expect(search).to_have_value("latest")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 1280])
def test_search_connections_keeps_the_query_on_return_and_clears_on_logout(
    browser: Any, width: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": width, "height": 780})
    root = ORIGIN + "/api/v1/admin/integrations"
    target = market_connection(str(UUID(int=123)))
    target["display_name"] = "After hours"
    other = market_connection(str(UUID(int=124)))
    detail = root + "/" + target["integration_id"]
    queries: list[str] = []

    def connections(route: Any) -> None:
        params = parse_qs(urlsplit(route.request.url).query)
        query = params.get("q", [""])[0]
        queries.append(query)
        items = [r for r in (target, other) if query in r["display_name"]]
        route.fulfill(json={"items": items})

    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(root + "?*", connections)
    page.route(detail, lambda r: r.fulfill(json=target))
    page.route(detail + "/*?*", lambda r: r.fulfill(json={"items": []}))
    usage = {"used_bytes": 0, "reserved_bytes": 0, "limit_bytes": 1024, "available_bytes": 1024}
    page.route(detail + "/storage", lambda r: r.fulfill(json=usage))
    try:
        page.goto(ORIGIN + "/connections")
        search = page.get_by_role("searchbox", name="Search connections")
        other_link = page.get_by_role("link", name="Morning market")
        expect(other_link).to_be_visible()
        search.fill("After hours")
        search.press("Enter")
        expect(other_link).to_be_hidden()
        result = page.get_by_role("link", name="After hours")
        result.press("Enter")
        expect(page.get_by_role("heading", name="After hours")).to_be_focused()
        assert "After" not in page.url
        page.go_back()
        expect(result).to_be_focused()
        expect(search).to_have_value("After hours")
        expect(page.get_by_role("search", name="Connections").get_by_role("status")).to_have_text(
            "1 match"
        )
        search.fill("No match")
        expect(page.get_by_text("No matching connections.")).to_be_visible()
        search.press("Escape")
        expect(search).to_have_value("")
        expect(other_link).to_be_visible()
        assert queries[-1] == ""
        search.fill("After")
        search.press("Enter")
        expect(other_link).to_be_hidden()
        page.get_by_role("button", name="Sign out").click()
        expect(page.get_by_role("heading", name="Sign in")).to_be_visible()
        expect(page.locator("#connections-search")).to_have_value("")
    finally:
        page.close()


def test_inconsistent_connection_results_allow_retrying_the_same_search(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    root = ORIGIN + "/api/v1/admin/integrations"
    old = market_connection(str(UUID(int=100)))
    target = {**market_connection(str(UUID(int=101))), "display_name": "Evening"}
    replies = iter(
        [
            {"items": [old]},
            {"items": [target], "offset": 20},
            {"items": [target, target]},
            {"items": [target], "offset": 0},
        ]
    )
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(root + "?*", lambda route: route.fulfill(json=next(replies)))
    try:
        page.goto(ORIGIN + "/connections")
        previous = page.get_by_role("link", name="Morning market")
        expect(previous).to_be_visible()
        search = page.get_by_role("searchbox", name="Search connections")
        error = page.get_by_text("Could not load connections.", exact=False)
        result = page.get_by_role("link", name="Evening")
        for first in (True, False):
            with page.expect_response(root + "?*q=Evening"):
                if first:
                    search.fill("Evening")
                else:
                    search.press("Enter")
            expect(error).to_be_visible()
            expect(previous).to_have_count(0)
            expect(result).to_have_count(0)
            expect(search).to_be_focused()
        search.press("Enter")
        expect(result).to_have_count(1)
        expect(error).to_be_hidden()
    finally:
        page.close()
