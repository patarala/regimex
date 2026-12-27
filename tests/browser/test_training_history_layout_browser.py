"""Run history remains readable at the narrowest sidebar and phone layouts."""

import re
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import (
    ORIGIN,
    RUN_ID,
    TrainingAPI,
    completed_run,
)


def test_refresh_of_a_neighbour_does_not_interrupt_a_run_click(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    neighbour = completed_run(str(UUID(int=81)), "training")
    neighbour["job"]["state"] = "running"
    api.runs = [api.run, neighbour]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        links = page.locator("#training-runs a")
        expect(links.last).to_contain_text("Running")
        links.first.hover()
        page.mouse.down()
        neighbour["job"]["state"] = "succeeded"
        with page.expect_response("**/api/v1/training-runs?*"):
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(links.last).to_contain_text("Complete")
        page.mouse.up()
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
    finally:
        page.close()


@pytest.mark.parametrize("width", [821, 1280])
def test_preview_keeps_wheel_and_clicks_on_the_run_list(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [completed_run(str(UUID(int=i)), "training") for i in range(10, 20)]
    api.run["display_name"] = "Morning session"
    api.runs[2] = api.run
    page = browser.new_page(viewport={"width": width, "height": 800})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        history = page.locator("#training-runs")
        row = page.locator(f'a[data-run-id="{RUN_ID}"]')
        row.hover()
        tip = page.get_by_role("tooltip")
        expect(tip).to_be_visible()
        bounds = history.bounding_box()
        preview = tip.bounding_box()
        assert bounds and preview
        assert bounds["x"] + bounds["width"] <= preview["x"]
        assert preview["x"] + preview["width"] <= width
        page.mouse.wheel(0, 100)
        page.wait_for_function("document.querySelector('#training-runs').scrollTop > 0 || scrollY")
        assert page.evaluate("scrollY") == 0
        assert history.evaluate("list => list.scrollTop") > 0
        expect(history).to_have_css("overscroll-behavior-y", "contain")
        page.clock.install()
        page.clock.run_for(600)
        expect(tip).to_be_hidden()

        # A raw click must land on the link even if the pointer has been idle
        # long enough to show the preview. Locator.click would retry a blocked hit.
        status = row.locator("[data-state]")
        status.hover()
        expect(tip).to_contain_text("development")
        point = status.bounding_box()
        assert point
        page.mouse.click(point["x"] + point["width"] / 2, point["y"] + point["height"] / 2)
        expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
        expect(tip).to_be_hidden()

        search = page.get_by_role("searchbox", name="Search runs")
        search.fill("Morning")
        search.press("Enter")
        expect(history.locator("a")).to_have_count(1)
        expect(history).to_have_css("overscroll-behavior-y", "auto")
    finally:
        page.close()


def test_history_stays_usable_at_the_end_of_a_long_training_form(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [completed_run(str(UUID(int=i)), "training") for i in range(10, 22)]
    page = browser.new_page(viewport={"width": 821, "height": 700})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        expect(page.locator("#training-submit")).to_be_enabled()
        page.get_by_text("Training policy", exact=True).click()
        page.get_by_role("button", name="Select runs").click()
        page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
        assert page.evaluate("scrollY") > 0
        expect(page.locator("#training-submit")).to_be_in_viewport()
        for selector in ("#training-search", "#training-runs", "#training-refresh"):
            expect(page.locator(selector)).to_be_in_viewport(ratio=1)
        search = page.get_by_role("searchbox", name="Search runs")
        assert search.evaluate("""node => {
            const box = node.getBoundingClientRect();
            return document.elementFromPoint(box.x + 8, box.y + 8) === node;
        }""")
    finally:
        page.close()


def test_tabbing_past_the_visible_runs_keeps_the_focused_preview(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [completed_run(str(UUID(int=i)), "training") for i in range(10, 22)]
    page = browser.new_page(viewport={"width": 821, "height": 700})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.clock.install()
        page.goto(ORIGIN + "/training/new")
        history = page.locator("#training-runs")
        rows = history.locator("a")
        expect(rows).to_have_count(len(api.runs))
        # A pending hover on a different row must not replace the first Tab stop.
        rows.nth(1).hover()
        page.locator("#training-select-runs").focus()
        for index in range(8):
            page.keyboard.press("Tab")
            row = rows.nth(index)
            expect(row).to_be_focused()
            page.clock.run_for(450)
            expect(page.get_by_role("tooltip")).to_have_attribute(
                "id", str(row.get_attribute("aria-describedby"))
            )
            page.keyboard.press("Tab")
        assert history.evaluate("list => list.scrollTop") > 0
    finally:
        page.close()


def test_failed_refresh_stays_next_to_the_pager_and_preserves_a_phone_draft(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [completed_run(str(UUID(int=i)), "training") for i in range(10, 20)]
    page = browser.new_page(viewport={"width": 320, "height": 580})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        draft = page.get_by_role("textbox", name="Run name")
        draft.fill("Keep me")
        page.get_by_role("button", name="Run history", exact=True).click()
        rows = page.locator("#training-runs a")
        expect(rows).to_have_count(len(api.runs))
        message = "Could not read dataset " + "m" * 88
        page.route(
            "**/training-runs?*",
            lambda route: route.fulfill(status=503, json={"error": {"message": message}}),
            times=1,
        )
        refresh = page.locator("#training-refresh")
        refresh.click()
        error = page.locator("#training-empty")
        expect(error).to_contain_text(message)
        expect(error).to_be_in_viewport()
        expect(rows).to_have_count(len(api.runs))
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        refresh.click()
        expect(error).to_be_hidden()
        expect(draft).to_have_value("Keep me")
    finally:
        page.close()


def test_single_column_history_leaves_rows_clear_until_details_are_requested(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [api.run]
    page = browser.new_page(viewport={"width": 390, "height": 740})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.clock.install()
        page.goto(ORIGIN + "/training/new")
        page.get_by_role("button", name="Run history", exact=True).click()
        row = page.locator(f'a[data-run-id="{RUN_ID}"]')
        row.hover()
        page.clock.run_for(500)
        tip = page.get_by_role("tooltip")
        expect(tip).to_be_hidden()
        page.locator(f'[data-run-info="{RUN_ID}"]').click()
        expect(tip).to_contain_text("development")
        page.keyboard.press("Escape")
        expect(tip).to_be_hidden()
        row.press("Enter")
        expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
    finally:
        page.close()


@pytest.mark.parametrize("width", [821, 320])
def test_run_history_shows_full_labels_and_keeps_time_together(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    name = "سوق العملات " + "W" * 84
    dataset = "market_" + "momentum" * 12
    api.runs = [api.run, completed_run("00000000-0000-0000-0000-000000000002", "training")]
    for run in api.runs:
        run["display_name"] = name
        run["training"]["dataset_id"] = dataset
        run["trainable_parameters"] = 120000
        run["job"]["created_at"] = "2026-09-30T23:59:00Z"
        run["job"]["state"] = "cancelled"
        run["archived_at"] = "2026-10-01T12:00:00Z"
    short = completed_run("00000000-0000-0000-0000-000000000003", "training")
    short["display_name"] = "Trial"
    short["job"].update(state="queued", created_at="2027-01-01T01:00:00Z")
    api.runs.append(short)

    page = browser.new_page(
        viewport={"width": width, "height": 900}, locale="en-US", timezone_id="UTC"
    )
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        # Older dates include the year even in the narrowest selection layout.
        page.clock.set_fixed_time("2027-01-01T13:00:00Z")
        page.goto(f"{ORIGIN}/training/{RUN_ID}?view=all")
        expect(page.locator("#training-state")).to_have_text("Cancelled")
        expect(page.locator("#training-archived")).to_be_visible()
        if width == 320:
            created = page.locator("#training-created time")
            expect(page.locator("#training-created")).not_to_contain_text("· Created")
            assert created.evaluate("""time => {
                const range = document.createRange();
                range.selectNodeContents(time);
                return range.getClientRects().length === 1;
            }""")
            page.get_by_role("button", name="Run history", exact=True).click()
        row = page.locator(f'#training-runs a[data-run-id="{RUN_ID}"]')
        expect(row.locator("strong")).to_have_text(name)
        expect(row.locator("strong")).to_have_css("direction", "rtl")
        expect(row.locator("[data-state]")).to_have_text("Cancelled")
        expect(row).to_have_accessible_name(re.compile(r"\bArchived\b"))
        expect(row.get_by_role("img", name="Archived")).to_be_visible()
        expect(row.locator(".training-run-id")).to_have_text("#00000001")
        expect(row.locator("time")).to_contain_text("PM")
        expect(row.locator("time")).to_contain_text("2026")
        page.locator(f'[data-run-info="{RUN_ID}"]').click()
        expect(page.get_by_role("tooltip")).to_contain_text("Archived Oct 1, 2026")
        page.keyboard.press("Escape")
        for selecting in (False, True):
            if selecting:
                page.get_by_role("button", name="Select runs", exact=True).click()
                page.locator(f'#training-runs input[data-select-run="{RUN_ID}"]').check()
            layout = row.evaluate(
                """button => {
                  const bounds = button.getBoundingClientRect();
                  return ['strong', 'time', '[data-state]'].map(selector => {
                    const element = button.querySelector(selector);
                    const range = document.createRange();
                    range.selectNodeContents(element);
                    const lines = [...range.getClientRects()].filter(rect => rect.width);
                    const box = element.getBoundingClientRect();
                    return {
                      lines: new Set(lines.map(rect => rect.top)).size,
                      fits: lines.every(rect =>
                        rect.left >= bounds.left && rect.right <= bounds.right &&
                        rect.top >= box.top - 1 && rect.bottom <= box.bottom + 1)
                    };
                  });
                }"""
            )
            assert all(item["fits"] for item in layout), layout
            title, timestamp, state = layout
            assert title["lines"] > 2
            assert timestamp["lines"] == state["lines"] == 1
            for run_id in (RUN_ID, short["run_id"]):
                control = page.locator(f'a[data-run-id="{run_id}"]')
                alignment = control.evaluate(
                    """button => {
                      const row = button.parentElement;
                      const box = selector => row.querySelector(selector)?.getBoundingClientRect();
                      const meta = box(".training-run-meta"), info = box("[data-run-info]");
                      const suffix = box(".training-run-id");
                      function textBox(selector) {
                        const range = document.createRange();
                        range.selectNodeContents(button.querySelector(selector));
                        return range.getBoundingClientRect();
                      }
                      const time = textBox("time"), state = textBox("[data-state]");
                      return {
                        timeInset: time.left - meta.left, stateInset: meta.right - state.right,
                        wrapped: state.top >= time.bottom,
                        clearsInfo: state.top >= info.bottom || state.right <= info.left,
                        clearsSuffix: !suffix || suffix.top >= Math.max(time.bottom, state.bottom)
                      };
                    }"""
                )
                assert abs(alignment["timeInset"]) <= 1 and abs(alignment["stateInset"]) <= 1
                assert alignment["clearsInfo"] and alignment["clearsSuffix"]
                if width == 320:
                    assert not alignment["wrapped"]
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


def word_bounds(element: Any, word: str) -> dict[str, float]:
    return dict(
        element.evaluate(
            """(element, word) => {
        const nodes = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
        while (nodes.nextNode()) {
            const node = nodes.currentNode, start = node.textContent.indexOf(word);
            if (start < 0) continue;
            const range = document.createRange();
            range.setStart(node, start);
            range.setEnd(node, start + word.length);
            if (range.getClientRects().length !== 1) throw Error(word + " wraps");
            return range.getBoundingClientRect().toJSON();
        }
        throw Error(word + " is missing");
    }""",
            word,
        )
    )


@pytest.mark.parametrize(("width", "id_length"), [(320, 40), (821, 32), (1280, 40)])
def test_unnamed_archived_baseline_keeps_its_dataset_id_with_its_name(
    browser: Any, width: int, id_length: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    prefix = "f6805c13"
    dataset = "dataset-" + prefix.ljust(id_length, "0")
    api.run.update(display_name=None, archived_at="2026-10-01T12:00:00Z", trainable_parameters=9315)
    api.run["training"].update(architecture_id="baseline", dataset_id=dataset)
    api.run["job"]["state"] = "cancelled"
    api.runs.append(api.run)
    page = browser.new_page(viewport={"width": width, "height": 900})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}?view=all")
        heading = page.locator("#training-detail-title")
        expect(heading).to_contain_text("Dataset\u00a0" + prefix)
        assert word_bounds(heading, "Dataset")["top"] == word_bounds(heading, prefix)["top"]
        if width == 320:
            page.get_by_role("button", name="Run history", exact=True).click()
        row = page.locator(f'a[data-run-id="{RUN_ID}"]')
        info = page.locator(f'[data-run-info="{RUN_ID}"]')
        expect(row.locator("[data-state]")).to_have_text("Cancelled")
        for selecting in (False, True):
            if selecting:
                page.get_by_role("button", name="Select runs", exact=True).click()
                page.locator(f'input[data-select-run="{RUN_ID}"]').check()
            name = word_bounds(row.locator("strong"), "Baseline")
            identifier = word_bounds(row.locator("strong"), prefix)
            archive = row.get_by_role("img", name="Archived").bounding_box()
            details = info.bounding_box()
            assert archive and details
            assert name["top"] < (identifier["top"] + identifier["bottom"]) / 2 < name["bottom"]
            assert archive["x"] + archive["width"] <= name["left"]
            assert name["right"] <= identifier["left"] < identifier["right"] <= details["x"]
        info.click()
        expect(page.get_by_role("tooltip").locator(".run-info-dataset")).to_have_text(dataset)
    finally:
        page.close()


@pytest.mark.parametrize("width", [1280, 375, 320])
def test_history_tooltip_keeps_parameter_counts_and_dataset_ids_readable(
    browser: Any, width: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    canonical = "dataset-12345678abcdef0012345678abcdef00"
    long_id = "dataset-" + "WideIdentifier" * 8
    api.runs = [api.run, completed_run("00000000-0000-0000-0000-000000000002", "training")]
    for run, dataset in zip(api.runs, (canonical, long_id), strict=True):
        run.update(display_name=dataset[:18], trainable_parameters=135555)
        run["training"]["dataset_id"] = dataset
    page = browser.new_page(viewport={"width": width, "height": 800}, locale="en-US")
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/new")
        if width < 821:
            page.get_by_role("button", name="Run history", exact=True).click()
        for run in api.runs:
            dataset = run["training"]["dataset_id"]
            page.locator(f'[data-run-info="{run["run_id"]}"]').click()
            tooltip = page.get_by_role("tooltip")
            expect(tooltip.locator(".run-info-size")).to_have_text("135,555 parameters")
            expect(tooltip.locator(".run-info-dataset")).to_have_text(dataset)
            layout = tooltip.evaluate(
                """tip => {
                  function fragments(selector, end) {
                    const node = tip.querySelector(selector).firstChild;
                    const range = document.createRange();
                    range.setStart(node, 0);
                    range.setEnd(node, end ?? node.length);
                    return [...range.getClientRects()];
                  }
                  const id = fragments('.run-info-dataset');
                  const prefix = fragments('.run-info-dataset', 'dataset-'.length + 1);
                  const size = fragments('.run-info-size');
                  const bounds = tip.getBoundingClientRect();
                  return {
                    sizeLines: size.length,
                    idLines: id.length,
                    prefixTogether: prefix.length === 1,
                    inBounds: bounds.left >= 0 && bounds.right <= innerWidth &&
                      tip.scrollWidth <= tip.clientWidth &&
                      [...id, ...size].every(r => r.left >= bounds.left && r.right <= bounds.right)
                  };
                }"""
            )
            assert layout["inBounds"] and layout["sizeLines"] == 1, layout
            assert layout["prefixTogether"], layout
            if dataset == long_id:
                assert layout["idLines"] > 1, layout
            else:
                assert layout["idLines"] == 1, layout
            page.keyboard.press("Escape")
    finally:
        page.close()


@pytest.mark.parametrize(
    "other_id",
    ["00000002-0000-0000-0000-000000000001", "00000000-0001-0000-0000-000000000001"],
    ids=["matching-suffixes", "matching-prefixes-and-suffixes"],
)
def test_selecting_namesake_runs_identifies_timestamps_and_conflicting_short_ids(
    browser: Any, other_id: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    ids = [RUN_ID, other_id, "00000003-0000-0000-0000-000000000003"]
    api.runs = [completed_run(run_id, "training") for run_id in ids]
    api.run = api.runs[0]
    for run in api.runs:
        run["display_name"] = "Validation"
    api.runs[2]["job"]["created_at"] = "2026-01-02T12:00:00Z"
    page = browser.new_page(viewport={"width": 821, "height": 720})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training")
        page.get_by_role("button", name="Select runs").click()
        selectors = page.locator("#training-runs input[type=checkbox]")
        expect(selectors).to_have_count(3)
        labels = [box.get_attribute("aria-label") for box in selectors.all()]
        assert len(set(labels)) == 3
        expected = ["#00000000…", "#00000002…"]
        if other_id.startswith("00000000"):
            expected = ["#" + RUN_ID, "#" + other_id]
        suffixes = page.locator(".training-run-id")
        expect(suffixes).to_have_text(expected)
        assert suffixes.evaluate_all("""nodes => nodes.every(node =>
            node.scrollWidth <= node.clientWidth &&
            node.getBoundingClientRect().right <= node.closest("a").getBoundingClientRect().right
        )""")
        selectors.nth(0).press("Space")
        selectors.nth(1).press("Space")
        page.get_by_role("button", name="Compare", exact=True).press("Enter")
        headings = page.get_by_role("table", name="Run results").get_by_role("link")
        expect(headings).to_have_text(
            [f"A · Validation {expected[0]}", f"B · Validation {expected[1]}"]
        )
    finally:
        page.close()


def test_history_preview_exposes_full_metadata_on_hover_and_keyboard_focus(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    dataset = "dataset-12345678abcdef0012345678abcdef00"
    api.run.update(display_name="Morning session", trainable_parameters=135555)
    api.run["training"]["dataset_id"] = dataset
    unnamed = completed_run(str(UUID(int=99)), "training")
    unnamed.update(trainable_parameters=9315)
    api.runs = [api.run, unnamed]
    page = browser.new_page(viewport={"width": 1280, "height": 900}, locale="en-US")
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        new_url = ORIGIN + "/training/new"
        page.goto(new_url)
        named = page.locator(f'a[data-run-id="{RUN_ID}"]')
        fallback = page.locator(f'a[data-run-id="{unnamed["run_id"]}"]')
        expect(named.locator("strong")).to_have_text("Morning session")
        expect(named.locator("time")).to_be_visible()
        expect(named.locator("[data-state]")).to_have_text("Complete")
        expect(named).not_to_contain_text("parameters")
        expect(named).not_to_contain_text(dataset)
        expect(fallback.locator("strong")).to_have_text("TCN · development")
        expect(fallback).not_to_contain_text("9,315")

        note = page.get_by_role("tooltip")
        named.hover()
        expect(note).to_be_visible()
        expect(note).to_contain_text("Temporal convolutional network")
        expect(note).to_contain_text(dataset)
        expect(note).to_contain_text("135,555")
        page.clock.install()
        note.hover()
        page.keyboard.press("Escape")
        # Dismissing the overlay can uncover another row beneath a stationary pointer.
        page.clock.run_for(600)
        expect(note).to_be_hidden()
        fallback.hover(position={"x": 8, "y": 8})
        page.clock.run_for(600)
        expect(note).to_contain_text("9,315")

        select = page.get_by_role("button", name="Select runs", exact=True)
        select.hover()
        select.focus()
        page.keyboard.press("Tab")
        expect(named).to_be_focused()
        expect(note).to_be_visible()
        expect(named).to_have_attribute("aria-describedby", str(note.get_attribute("id")))
        page.keyboard.press("Escape")
        expect(note).to_be_hidden()
        expect(named).to_be_focused()
        expect(page).to_have_url(new_url)
        assert f"training-runs/{RUN_ID}" not in api.pages
    finally:
        page.close()


def test_touch_history_preview_and_bulk_selection_leave_first_tap_navigation_intact(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = "Evening session"
    api.runs.append(api.run)
    page = browser.new_page(viewport={"width": 390, "height": 800}, has_touch=True)
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        new_url = ORIGIN + "/training/new"
        page.goto(new_url)
        page.get_by_role("button", name="Run history", exact=True).tap()
        page.get_by_role("button", name="Select runs", exact=True).tap()
        checkbox = page.get_by_role("checkbox", name="Select Evening session", exact=True)
        checkbox.tap()
        expect(checkbox).to_be_checked()

        note = page.get_by_role("tooltip")
        expect(note).to_be_hidden()
        details = page.get_by_role("button", name="Details for Evening session", exact=True)
        details.tap()
        expect(note).to_be_visible()
        expect(note).to_contain_text("development")
        expect(note).not_to_contain_text("parameters")
        expect(page).to_have_url(new_url)
        page.get_by_text("1 selected", exact=True).tap()
        expect(note).to_be_hidden()
        expect(checkbox).to_be_checked()
        assert not api.archive_requests

        page.locator(f'a[data-run-id="{RUN_ID}"]').tap()
        expect(page.get_by_role("heading", name="Evening session")).to_be_focused()
        expect(page.locator("#training-history")).to_be_hidden()
        expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
    finally:
        page.close()


@pytest.mark.parametrize("name", ["W" * 120, "سوق" * 40])
def test_long_run_names_fit_phone_history_and_detail(browser: Any, name: str) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = name
    api.runs.append(api.run)
    page = browser.new_page(viewport={"width": 320, "height": 820})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        title = page.get_by_role("heading", name=name)
        expect(title).to_be_visible()
        assert title.evaluate("el => el.clientWidth >= el.scrollWidth")
        page.get_by_role("button", name="Run history").click()
        row = page.locator("#training-runs a[data-run-id]")
        expect(row.locator("strong")).to_have_text(name)
        assert row.evaluate("el => el.clientWidth >= el.scrollWidth")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


def test_run_names_survive_conflicts_and_older_list_responses(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    dataset_id = "dataset-12345678abcdef0012345678abcdef00"
    default_title = "TCN · Dataset 12345678"
    api.run["training"]["dataset_id"] = dataset_id
    api.runs.append(api.run)
    old_row = api.run.copy()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    received: list[dict[str, Any]] = []

    def rename(route: Any) -> None:
        request = route.request
        assert request.method == "PATCH"
        assert request.headers["x-csrf-token"] == "test"
        update = request.post_data_json
        received.append(update)
        if update["expected_revision"] != api.run["name_revision"]:
            route.fulfill(status=409, json={"error": {"message": "The name was changed."}})
            return
        name = update["display_name"]
        api.run["display_name"] = name.strip() if name else None
        api.run["name_revision"] += 1
        route.fulfill(
            json={
                "run_id": RUN_ID,
                "display_name": api.run["display_name"],
                "revision": api.run["name_revision"],
            }
        )

    page.route(f"**/training-runs/{RUN_ID}/name", rename)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        heading = page.locator("#training-detail-title")
        row = page.locator("#training-runs a[data-run-id][aria-current=page]")
        expect(heading).to_have_text(default_title)
        expect(row.locator("strong")).to_have_text(default_title)
        page.get_by_text("Run details and settings").click()
        expect(page.locator("#training-facts")).to_contain_text(dataset_id)
        expect(page.get_by_text("Started via", exact=True).locator("+ dd")).to_have_text(
            "Not recorded"
        )

        held: list[Any] = []
        page.route("**/training-runs?*", lambda route: held.append(route), times=1)
        with page.expect_request(lambda req: urlsplit(req.url).path.endswith("/training-runs")):
            page.get_by_role("button", name="Refresh", exact=True).click()
        rename_button = page.get_by_role("button", name="Rename", exact=True)
        archive = page.locator("#training-archive-run")
        rename_button.scroll_into_view_if_needed()
        before = archive.bounding_box()
        rename_button.click()
        expect(rename_button).to_be_disabled()
        assert before and archive.bounding_box() == before
        field = page.get_by_label("Run name", exact=True)
        save = page.get_by_role("button", name="Save name")
        field.fill("Discard this change")
        field.press("Escape")
        expect(field).to_be_hidden()
        assert received == []
        page.get_by_role("button", name="Rename", exact=True).press("Enter")
        draft = "  Opening Δ  "
        field.fill(draft)
        api.run.update(display_name="Another desk", name_revision=1)
        save.press("Enter")
        expect(heading).to_have_text("Another desk")
        expect(field).to_have_value(draft)
        expect(page.locator("#training-name-status")).to_contain_text("name changed elsewhere")
        save.press("Enter")
        expect(heading).to_have_text("Opening Δ")
        expect(row.locator("strong")).to_have_text("Opening Δ")
        expect(page.get_by_role("button", name="Details for Opening Δ")).to_be_visible()
        expect(page.get_by_role("button", name="Rename", exact=True)).to_be_focused()

        with page.expect_request_finished(
            lambda req: urlsplit(req.url).path.endswith("/training-runs")
        ):
            held[0].fulfill(json={"items": [old_row]})
        expect(row.locator("strong")).to_have_text("Opening Δ")
        expect(heading).to_have_text("Opening Δ")
        page.get_by_role("button", name="Rename", exact=True).click()
        field.fill("")
        save.press("Enter")
        expect(heading).to_have_text(default_title)
        expect(row.locator("strong")).to_have_text(default_title)
        expect(page.get_by_role("button", name=f"Details for {default_title}")).to_be_visible()
        assert received == [
            {"display_name": draft.strip(), "expected_revision": 0},
            {"display_name": draft.strip(), "expected_revision": 1},
            {"display_name": None, "expected_revision": 2},
        ]
    finally:
        page.close()


@pytest.mark.parametrize("total", [12, 13])
def test_training_history_only_offers_another_page_when_one_exists(
    browser: Any, total: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    for index in range(total):
        row = completed_run(str(UUID(int=100 + index)), "training")
        row["job"]["state"] = "failed"
        api.runs.append(row)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN)
        page.get_by_role("link", name="Training", exact=True).click()
        rows = page.locator("#training-runs li")
        older = page.get_by_role("button", name="Older")
        newer = page.get_by_role("button", name="Newer")
        expect(rows).to_have_count(12)
        expect(newer).to_be_hidden()
        if total == 13:
            older.click()
            expect(rows).to_have_count(1)
            expect(rows.locator("a[data-run-id]")).to_have_attribute(
                "data-run-id", api.runs[-1]["run_id"]
            )
            expect(older).to_be_hidden()
            newer.click()
            expect(rows).to_have_count(12)
            expect(older).to_be_visible()
        else:
            expect(older).to_be_hidden()
    finally:
        page.close()


def test_training_history_bounds_recovery_after_bulk_archiving(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [completed_run(str(UUID(int=100 + i)), "training") for i in range(49)]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    offsets: list[int] = []

    def history(route: Any) -> None:
        offsets.append(int(parse_qs(urlsplit(route.request.url).query)["offset"][0]))
        api.dispatch(route)

    page.route("**/api/v1/training-runs?*", history)
    try:
        page.goto(ORIGIN + "/training/new")
        for _ in range(4):
            page.get_by_role("button", name="Older", exact=True).click()
        expect(page.locator("#training-runs li")).to_have_count(1)
        api.runs = api.runs[:2]
        offsets.clear()
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.locator("#training-runs li")).to_have_count(2)
        assert offsets == [48, 36, 0]
    finally:
        page.close()


@pytest.mark.parametrize("conflict", [False, True])
def test_rename_keeps_focus_where_the_reader_moved(browser: Any, conflict: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    held: list[Any] = []
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(f"**/training-runs/{RUN_ID}/name", lambda route: held.append(route))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        page.get_by_role("button", name="Rename", exact=True).click()
        page.get_by_label("Run name", exact=True).fill("A new name")
        with page.expect_request(f"**/training-runs/{RUN_ID}/name"):
            page.get_by_role("button", name="Save name").click()
        editor = page.get_by_role("form", name="Rename run")
        expect(editor).to_be_focused()
        expect(editor.get_by_role("button", name="Cancel", exact=True)).to_be_disabled()
        refresh = page.get_by_role("button", name="Refresh", exact=True)
        refresh.focus()
        api.run.update(display_name="A new name", name_revision=1)
        if conflict:
            held[0].fulfill(status=409, json={"error": {"message": "Revision changed"}})
        else:
            held[0].fulfill(json={"run_id": RUN_ID, "display_name": "A new name", "revision": 1})
        expect(page.locator("#training-detail-title")).to_have_text("A new name")
        expect(page.locator("#training-name-editor")).to_be_hidden()
        expect(refresh).to_be_focused()
    finally:
        page.close()
