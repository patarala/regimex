"""Move through the workspace by accessible names without submitting a job."""

from typing import Any

import pytest
from support.browser import browser as browser
from support.workspace import ORIGIN, RUN_ID, TrainingAPI


@pytest.mark.parametrize("width", [320, 1280])
def test_jump_to_form_controls_and_collapsed_history(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": width, "height": 700})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        draft = page.get_by_role("textbox", name="Run name")
        draft.fill("Keep these settings")
        menu = page.get_by_role("dialog", name="Go to")
        field = menu.get_by_role("searchbox", name="Filter destinations")
        page.get_by_role("link", name="Regimex home").focus()
        page.keyboard.press("Control+k")
        expect(field).to_be_focused()
        field.press_sequentially("ar")
        field.press("Enter")
        expect(page.get_by_role("combobox", name="Architecture", exact=True)).to_be_focused()
        expect(menu).to_be_hidden()

        trigger = page.get_by_role("button", name="Go to", exact=True)
        trigger.click()
        expect(field).to_have_value("")
        expect(page.get_by_role("link", name="Connections")).to_have_count(1)
        expect(page.get_by_role("main")).to_have_count(0)
        menu.get_by_role("button", name="Training policy", exact=True).click()
        expect(page.get_by_role("main")).to_be_visible()
        policy = page.get_by_role("group", name="Training policy", exact=True)
        expect(policy).to_have_attribute("open", "")
        expect(policy.locator("summary")).to_be_focused()
        trigger.click()
        menu.get_by_role("button", name="Search runs").click()
        expect(page.get_by_role("searchbox", name="Search runs")).to_be_focused()
        expect(draft).to_have_value("Keep these settings")
        expect(page).to_have_url(ORIGIN + "/training/new")
        assert not api.posts
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


def test_jump_to_model_evaluation_and_run_details_only_moves_focus(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        evaluation = page.get_by_role("heading", name="Model evaluation")
        expect(evaluation).to_be_visible()
        menu = page.get_by_role("dialog", name="Go to")
        field = menu.get_by_role("searchbox")
        page.keyboard.press("Control+k")
        field.fill("eval")
        field.press("Enter")
        expect(evaluation).to_be_focused()
        page.keyboard.press("Control+k")
        field.fill("settings run")
        field.press("ArrowDown")
        details = menu.get_by_role("button", name="Run details and settings")
        expect(details).to_be_focused()
        details.press("Enter")
        expect(page.get_by_role("group", name="Run details and settings")).to_have_attribute(
            "open", ""
        )
        expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
        assert not api.posts
    finally:
        page.close()


def test_touch_menu_keeps_the_keyboard_closed_and_preserves_a_draft(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": 320, "height": 580}, has_touch=True, is_mobile=True)
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        draft = page.get_by_role("textbox", name="Run name")
        draft.fill("Keep me")
        trigger = page.get_by_role("button", name="Go to", exact=True)
        trigger.tap()
        menu = page.get_by_role("dialog", name="Go to")
        expect(menu).to_be_in_viewport()
        expect(menu.get_by_role("searchbox")).not_to_be_focused()
        analyses = menu.get_by_role("link", name="Analyses", exact=True)
        expect(analyses).to_have_attribute("href", ORIGIN + "/")
        analyses.tap()
        expect(page.get_by_role("heading", name="Analyses")).to_be_focused()
        expect(menu).to_be_hidden()
        trigger.tap()
        resume = menu.get_by_role("link", name="Training", exact=True)
        expect(resume).to_have_attribute("href", ORIGIN + "/training/new")
        resume.tap()
        expect(draft).to_have_value("Keep me")
        trigger.tap()
        page.go_back()
        expect(menu).to_be_hidden()
        expect(page.get_by_role("heading", name="Analyses")).to_be_visible()
        assert not api.posts
    finally:
        page.close()


def test_user_destinations_and_escape_restore_the_starting_point(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI(role="user")
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    experiment = {
        "snapshot_id": RUN_ID,
        "run_id": "morning",
        "display_name": "Morning session",
        "instrument_ids": ["BTC/USD"],
        "created_at": "2026-03-03T08:13:27Z",
        "analysis_count": 0,
        "matching_analysis_count": 0,
    }
    page.route("**/experiments?*", lambda r: r.fulfill(json={"items": [experiment]}))
    try:
        page.goto(ORIGIN)
        search = page.get_by_role("searchbox", name="Search experiments")
        expect(search).to_be_visible()
        start = page.get_by_role("heading", name="Analyses")
        start.focus()
        page.keyboard.press("Meta+k")
        menu = page.get_by_role("dialog", name="Go to")
        field = menu.get_by_role("searchbox")
        expect(field).to_be_focused()
        expect(menu.get_by_role("link")).to_have_count(0)
        expect(menu).not_to_contain_text("Training")
        expect(menu).not_to_contain_text("Connections")
        field.fill("invalid destination")
        expect(menu.get_by_text("No matching destinations.")).to_be_visible()
        field.press("Enter")
        expect(field).to_be_focused()
        field.press("Escape")
        expect(start).to_be_focused()

        trigger = page.get_by_role("button", name="Go to", exact=True)
        trigger.click()
        menu.get_by_role("button", name="Search experiments").click()
        expect(search).to_be_focused()
        page.get_by_role("button", name="Sign out").click()
        expect(page.get_by_role("heading", name="Sign in")).to_be_visible()
        expect(trigger).to_have_count(0)
        page.keyboard.press("Control+k")
        expect(menu).to_be_hidden()
    finally:
        page.close()
