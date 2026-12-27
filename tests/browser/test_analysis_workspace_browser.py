"""Open market analyses from experiment history with keyboard or touch-sized layouts."""

from typing import Any
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import ORIGIN, PREVIOUS, RUN_ID, TrainingAPI, browser_session


def test_phone_model_choices_identify_architecture_and_reveal_the_pinned_version(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 780}, has_touch=True)
    first, second = ("model-" + "a" * 31 + digit for digit in "12")
    models = {
        "active_model_version_id": first,
        "items": [
            {"model_version_id": version, "architecture_id": "segment-moe"}
            for version in (first, second)
        ],
    }
    page.route(ORIGIN + "/**", TrainingAPI(role="user", models=models).dispatch)
    try:
        page.goto(ORIGIN)
        picker = page.locator("#upload-model")
        expect(picker).to_have_value("active")
        labels = picker.locator("option").all_text_contents()[1:]
        assert len({name[:12] for name in labels}) == 3
        assert all("Segment MoE" in name for name in labels)
        picker.select_option(second)
        page.get_by_role("button", name="Help for Model", exact=True).tap()
        note = page.locator("#upload-model-help")
        expect(note).to_be_visible()
        expect(note).to_contain_text(second)
        expect(note).not_to_contain_text(first)
        assert note.evaluate("el => el.scrollWidth <= el.clientWidth")
        page.keyboard.press("Escape")
        expect(note).to_be_hidden()
        expect(picker).to_have_value(second)
        picker.select_option("active")
        picker.press("Shift+Tab")
        expect(page.get_by_role("button", name="Help for Model", exact=True)).to_be_focused()
        expect(note).to_be_visible()
        expect(note).to_contain_text(first)
        expect(note).not_to_contain_text(second)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


@pytest.mark.parametrize("status", [200, 404])
def test_workspace_opens_from_one_snapshot_and_refreshes_panels_independently(
    browser: Any, status: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    api = TrainingAPI(role="user")
    page.route(ORIGIN + "/**", api.dispatch)
    experiment = {
        "snapshot_id": str(UUID(int=81)),
        "run_id": "morning",
        "display_name": "Morning session",
        "instrument_ids": ["BTC/USD"],
        "created_at": "2026-03-03T08:13:27Z",
        "analysis_count": 0,
        "matching_analysis_count": 0,
    }
    summary = {
        "experiments": {"items": [experiment], "offset": 0},
        "models": {
            "items": [{"model_version_id": "new-model"}],
            "active_model_version_id": "new-model",
        },
        "storage": {
            "used_bytes": 2048,
            "limit_bytes": 4096,
            "available_bytes": 2048,
            "reserved_bytes": 0,
        },
        "deletions": {"items": []},
    }
    # A sign-in response can omit the snapshot. Exercise the separate read.
    page.route(
        "**/api/v1/session?include=workspace", lambda r: r.fulfill(json=api.read("session", ""))
    )
    response = summary if status == 200 else {"error": {"message": "Unknown route."}}
    page.route("**/api/v1/workspace", lambda r: r.fulfill(json=response, status=status))
    try:
        with page.expect_response("**/api/v1/workspace"):
            page.goto(ORIGIN)
        if status == 200:
            expect(page.locator("#history-list")).to_contain_text("Morning session")
            expect(page.locator("#upload-model")).to_contain_text("new-model")
            expect(page.locator("#storage-usage")).to_contain_text("2 KiB")
        else:
            expect(page.locator("#history-error")).to_contain_text("Use Refresh")
            expect(page.locator("#login-panel")).to_be_hidden()
        panels = {"experiments", "models", "storage", "deletions"}
        assert panels.isdisjoint(api.pages)
        with (
            page.expect_response("**/api/v1/experiments?*"),
            page.expect_response("**/api/v1/storage"),
            page.expect_response("**/api/v1/deletions?*"),
            page.expect_response("**/api/v1/models?*"),
        ):
            page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.locator("#history-empty")).to_be_visible()
        expect(page.locator("#history-error")).to_be_hidden()
        expect(page.locator("#upload-model")).to_be_enabled()
        expect(page.locator("#pending-deletions")).to_be_hidden()
        expect(page.locator("#storage-usage")).to_contain_text("0 B")
        expect(page.locator("#storage-usage")).not_to_contain_text("2 KiB")
        assert all(api.pages.count(panel) == 1 for panel in panels)
    finally:
        page.close()


def test_tab_order_follows_the_analysis_layout_after_resize(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    experiment = {
        "snapshot_id": str(UUID(int=81)),
        "run_id": "morning",
        "instrument_ids": ["BTC/USD"],
        "created_at": "2026-03-03T08:13:27Z",
        "analysis_count": 0,
        "matching_analysis_count": 0,
    }
    page.route(ORIGIN + "/**", TrainingAPI(role="user", experiments=[experiment]).dispatch)
    try:
        page.goto(ORIGIN)
        expect(page.locator("#upload-model")).to_be_enabled()
        refresh = page.get_by_role("button", name="Refresh", exact=True)
        search = page.get_by_role("searchbox", name="Search experiments")
        refresh.press("Tab")
        expect(search).to_be_focused()
        page.set_viewport_size({"width": 320, "height": 720})
        refresh.press("Tab")
        expect(page.locator("#export-file")).to_be_focused()
        page.keyboard.press("Shift+Tab")
        expect(refresh).to_be_focused()
        page.get_by_role("button", name="Try an example").press("Tab")
        expect(search).to_be_focused()
        page.get_by_role("button", name="Experiments", exact=True).press("Enter")
        expect(page.locator("#history-title")).to_be_focused()
        page.keyboard.press("Tab")
        expect(search).to_be_focused()
    finally:
        page.close()


def test_drop_replaces_the_file_picker_and_clearing_releases_both(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI(role="user").dispatch)
    page.route(
        ORIGIN + "/api/v1/validate",
        lambda route: route.fulfill(json={"step_count": 12, "instrument_ids": ["EUR/USD"]}),
    )
    try:
        page.goto(ORIGIN)
        picker = page.locator("#export-file")
        expect(picker).to_be_enabled()
        market = {
            "name": "market.json",
            "mimeType": "application/json",
            "buffer": b'{"schema_version":"2.1"}',
        }
        picker.set_input_files(market)
        expect(page.locator("#classify")).to_be_enabled()
        assert picker.evaluate("input => input.files[0].name") == "market.json"
        page.locator("#drop-zone").evaluate("""zone => {
            const dataTransfer = new DataTransfer();
            const picked = zone.querySelector("input").files[0];
            dataTransfer.items.add(new File([picked], "W".repeat(90) + ".json"));
            zone.dispatchEvent(new DragEvent("drop", {dataTransfer}));
        }""")
        expect(page.locator("#file-name")).to_have_text("W" * 90 + ".json")
        expect(page.locator("#classify")).to_be_enabled()
        assert picker.evaluate("input => input.files.length") == 0
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        clear = page.get_by_role("button", name="Clear input")
        clear.click()
        expect(picker).to_be_focused()
        expect(page.locator("#classify")).to_be_disabled()
        picker.set_input_files(market)
        expect(page.locator("#file-name")).to_have_text("market.json")
        expect(page.locator("#classify")).to_be_enabled()
        clear.click()
        assert picker.evaluate("input => input.files.length") == 0
    finally:
        page.close()


def test_retry_validation_from_the_file_status(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI(role="user").dispatch)
    checks: list[Any] = []

    def validate(route: Any) -> None:
        checks.append(route)
        if len(checks) == 1:
            route.fulfill(status=503, json={"error": {"message": "Service restarting."}})

    page.route(ORIGIN + "/api/v1/validate", validate)
    try:
        page.goto(ORIGIN)
        expect(page.get_by_role("heading", name="New analysis")).to_be_visible()
        file = page.locator("#export-file")
        expect(file).to_be_enabled()
        file.set_input_files(
            {
                "name": "market.json",
                "mimeType": "application/json",
                "buffer": b'{"schema_version":"2.1"}',
            }
        )
        feedback = page.get_by_role("status").filter(has=page.locator("#file-summary"))
        expect(feedback).to_contain_text("Service restarting.")
        with page.expect_request(ORIGIN + "/api/v1/validate"):
            page.get_by_role("button", name="Retry validation").press("Enter")
        expect(feedback).to_contain_text("Checking export…")
        expect(page.locator("#file-name")).to_be_focused()
        expect(page.locator("#classify")).to_be_disabled()
        checks[1].fulfill(
            json={"run_id": "morning", "step_count": 12, "instrument_ids": ["EUR/USD"]}
        )
        expect(feedback).to_contain_text("Ready to analyze morning")
        expect(page.locator("#classify")).to_be_enabled()
        assert len(checks) == 2

        clear = page.get_by_role("button", name="Clear input", exact=True)
        expect(clear).to_be_visible()
        clear.press("Enter")
        expect(file).to_be_focused()
        assert file.evaluate("picker => picker.files.length") == 0
        expect(page.locator("#file-details")).to_be_hidden()
        expect(page.locator("#classify")).to_be_disabled()
        expect(clear).to_be_hidden()
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 1280])
def test_set_up_saved_experiment_and_open_its_result(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    snapshot_id, analysis_id = (str(UUID(int=value)) for value in (11, 12))
    created = "2026-01-01T12:00:00Z"
    experiment = {
        "snapshot_id": snapshot_id,
        "run_id": "morning",
        "display_name": "Morning market",
        "name_revision": 1,
        "instrument_ids": ["ETH/USD"],
        "step_count": 12,
        "created_at": created,
    }
    analysis = {
        **experiment,
        "analysis_id": analysis_id,
        "job": {
            "created_at": created,
            "state": "succeeded",
            "model": {"model_version_id": "new-default"},
            "launch_source": {"channel": "web"},
        },
        "result_available": True,
        "report_available": False,
    }
    posts: list[dict[str, str]] = []
    runs: list[dict[str, Any]] = []
    status_reads: list[str] = []

    saved = {
        **experiment,
        "analysis_count": 0,
        "successful_analysis_count": 0,
        "matching_analysis_count": 0,
        "latest_analysis": None,
    }
    evening = {**saved, "snapshot_id": str(UUID(int=14)), "display_name": "Evening market"}

    def add_analysis(row: dict[str, Any]) -> None:
        runs.insert(0, row)
        saved.update(
            analysis_count=len(runs),
            successful_analysis_count=len(runs),
            matching_analysis_count=len(runs),
            latest_analysis=runs[0],
        )

    def start(route: Any) -> None:
        posts.append(route.request.post_data_json)
        add_analysis(analysis)
        assert route.request.headers["x-csrf-token"] == "test"
        assert route.request.headers["idempotency-key"]
        route.fulfill(status=202, json=analysis)

    def status(route: Any) -> None:
        status_reads.append(route.request.method)
        route.fulfill(json=analysis)

    page = browser.new_page(viewport={"width": width, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI(role="user", experiments=[saved, evening]).dispatch)
    page.route("**/api/v1/analyses", start)
    page.route("**/api/v1/analyses?*", lambda route: route.fulfill(json={"items": runs}))
    page.route(f"**/api/v1/analyses/{analysis_id}", status)
    try:
        page.goto(ORIGIN)
        setup = page.get_by_role("button", name="Set up analysis of Morning market")
        setup.focus()
        setup.press("Enter")
        chosen = page.locator("#file-name")
        expect(chosen).to_be_focused()
        expect(chosen).to_be_in_viewport()
        expect(page.locator("#file-summary")).to_have_text(
            "Saved experiment morning\n12 steps, ETH/USD"
        )
        expect(page.locator("#upload-model option:checked")).to_have_text("Default · " + PREVIOUS)
        expect(page.locator("#upload-model")).to_have_value("active")
        page.get_by_role("button", name="Clear input").click()
        expect(page.locator("#classify")).to_be_disabled()
        expect(page.locator("#upload-model")).to_have_value("active")
        expect(chosen).to_be_hidden()
        setup.click()
        expect(chosen).to_be_focused()
        assert not posts
        page.get_by_role("button", name="Analyze", exact=True).click()
        title = page.get_by_role("heading", name="ETH/USD")
        expect(title).to_be_focused()
        expect(title).to_be_in_viewport()
        expect(page).to_have_url(f"{ORIGIN}/?analysis={analysis_id}")
        summary = page.locator("#result-summary")
        expect(summary).to_be_visible()
        expect(summary).to_contain_text("new-default")
        page.get_by_role("button", name="Clear input").click()
        expect(page.locator("#classify")).to_be_disabled()
        expect(page).to_have_url(f"{ORIGIN}/?analysis={analysis_id}")
        expect(summary).to_be_visible()
        page.locator("#rerun-model").select_option(PREVIOUS)
        expect(summary).to_contain_text("new-default")
        expect(summary).not_to_contain_text(PREVIOUS)
        assert page.locator("#rerun-controls").evaluate(
            """controls => document.getElementById("result-summary").getBoundingClientRect().top
                - controls.getBoundingClientRect().bottom >= 12"""
        )
        page.get_by_text("Details", exact=True).click()
        expect(page.locator("#analysis-identity")).to_contain_text("Launch source: Web interface")
        expect(page.locator("#analysis-identity")).to_contain_text("Model new-default")
        menu = page.get_by_role("dialog", name="Go to")
        for label, destination in (
            ("Model for rerun", "#rerun-model"),
            ("Model for new analysis", "#upload-model"),
        ):
            page.get_by_role("button", name="Go to", exact=True).click()
            choices = menu.get_by_role("navigation", name="Destinations")
            names = choices.locator("a,button").all_text_contents()
            assert len(names) == len(set(names))
            expect(choices.get_by_role("link", name="New analysis", exact=True)).to_be_visible()
            choices.get_by_role("button", name=label, exact=True).click()
            expect(page.locator(destination)).to_be_focused()
        assert posts == [{"snapshot_id": snapshot_id, "model_version_id": "active"}]
        assert status_reads == []
        latest = page.get_by_role("link", name="Open latest analysis of Morning market")
        expect(latest).to_be_visible()
        expect(latest).to_have_attribute("href", f"/?analysis={analysis_id}")
        page.go_back()
        expect(page.locator("#analysis-panel")).to_be_hidden()
        expect(latest).to_be_focused()
        expect(latest).to_be_in_viewport()
        latest.press("Enter")
        expect(title).to_be_focused()
        expect(title).to_be_in_viewport()
        assert status_reads == ["GET"]
        page.get_by_role("button", name="Show 1 analysis").click()
        selected = page.locator(f'.experiment-run a[data-analysis-id="{analysis_id}"]')
        expect(selected).to_have_attribute("href", f"/?analysis={analysis_id}")
        page.go_back()
        expect(latest).to_be_focused()
        selected.press("Enter")
        expect(title).to_be_focused()
        page.go_back()
        expect(selected).to_be_focused()
        page.go_forward()
        expect(title).to_be_focused()
        selected.focus()
        other = str(UUID(int=13))
        add_analysis({**analysis, "analysis_id": other})
        with page.expect_response("**/api/v1/experiments?*"):
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.get_by_role("button", name="Hide 2 analyses")).to_be_visible()
        expect(latest).to_have_attribute("href", f"/?analysis={other}")
        expect(page.locator(f'.experiment-run a[data-analysis-id="{other}"]')).to_be_visible()
        expect(selected).to_be_focused()
        expect(page).to_have_url(f"{ORIGIN}/?analysis={analysis_id}")
        page.get_by_role("button", name="Set up analysis of Evening market").click()
        expect(page).to_have_url(ORIGIN + "/")
        expect(chosen).to_have_text("Evening market")
        expect(chosen).to_be_focused()
        expect(page.locator("#analysis-panel")).to_be_hidden()
        page.go_back()
        expect(title).to_be_visible()
        expect(page).to_have_url(f"{ORIGIN}/?analysis={analysis_id}")
        expect(title).to_be_focused()
        new = page.get_by_role("link", name="New analysis", exact=True)
        expect(new).to_have_attribute("href", "/")
        new.press("Enter")
        expect(page.get_by_role("heading", name="New analysis")).to_be_focused()
        page.go_back()
        expect(title).to_be_focused()
        page.go_forward()
        expect(page.get_by_role("heading", name="New analysis")).to_be_focused()
        selected.press("Enter")
        expect(title).to_be_focused()
        page.go_back()
        expect(selected).to_be_focused()
        expect(selected).to_be_in_viewport()
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 375])
def test_identical_experiments_remain_distinct_through_deletion_review(
    browser: Any, width: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    first, second = str(UUID(int=80)), "abcd1234-0000-0000-0000-000000000050"
    experiments = [
        {
            "snapshot_id": snapshot,
            "run_id": "morning",
            "instrument_ids": ["BTC/USD"],
            "created_at": "2026-03-03T08:13:27Z",
            "analysis_count": 0,
            "matching_analysis_count": 0,
        }
        for snapshot in (first, second)
    ]
    page = browser.new_page(viewport={"width": width, "height": 720})
    api = TrainingAPI(role="user", experiments=experiments)
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"**/api/v1/experiments/{second}/deletion-preview",
        lambda r: r.fulfill(
            json={
                "target_kind": "experiment",
                "target_id": second,
                "plan_id": str(UUID(int=81)),
                "sha256": "a" * 64,
                "expires_at": "2099-01-01T00:00:00Z",
                "experiment_count": 1,
                "analysis_count": 0,
                "object_count": 1,
                "size_bytes": 100,
                "blockers": [],
            }
        ),
    )
    try:
        page.goto(ORIGIN)
        cards = page.locator(".experiment-open")
        expect(cards).to_have_count(2)
        assert len(set(cards.all_inner_texts())) == 2
        setup = page.get_by_role("button", name="Set up analysis of BTC/USD")
        context = "BTC/USD · Run morning · #abcd1234…"
        expect(setup.last).to_have_accessible_name(f"Set up analysis of {context}")
        setup.last.press("Enter")
        expect(page.locator("#file-summary")).to_contain_text("#abcd1234…")
        manage = page.locator(".experiment-management > summary").last
        expect(manage).to_have_accessible_name(f"Manage {context}")
        manage.press("Enter")
        delete = page.get_by_role("button", name="Delete experiment")
        expect(delete).to_have_accessible_name(f"Delete experiment {context}")
        delete.press("Enter")
        dialog = page.get_by_role("dialog")
        expect(dialog.get_by_role("button", name="Delete", exact=True)).to_be_enabled()
        expect(dialog).to_contain_text(second)
        expect(dialog).not_to_contain_text(first)
        expect(dialog.get_by_role("button", name="Cancel")).to_be_focused()
        assert dialog.evaluate("node => node.scrollWidth <= node.clientWidth")
        assert dialog.evaluate(
            """node => node.querySelector('#deletion-warning').getBoundingClientRect().top
                - node.querySelector('#deletion-storage').getBoundingClientRect().bottom >= 8"""
        )
        page.keyboard.press("Escape")
        expect(delete).to_be_focused()
        api.experiments.pop(0)
        with page.expect_response("**/api/v1/experiments?*"):
            page.locator("#refresh-analyses").press("Enter")
        expect(cards).to_have_count(1)
        expect(page.locator(".history-experiment")).to_have_attribute("data-snapshot-id", second)
        expect(setup).to_have_accessible_name("Set up analysis of BTC/USD")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


@pytest.mark.parametrize("action", ["cancel", "escape", "save", "move", "edit", "filtered"])
def test_experiment_rename_keeps_draft_and_keyboard_position(browser: Any, action: str) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    experiment = {
        "snapshot_id": RUN_ID,
        "display_name": "Morning session",
        "run_id": "morning",
        "instrument_ids": ["BTC/USD"],
        "created_at": "2026-03-03T08:13:27Z",
        "name_revision": 0,
        "analysis_count": 0,
        "matching_analysis_count": 0,
    }
    held: list[Any] = []
    path = f"**/experiments/{RUN_ID}/name"
    page = browser.new_page(viewport={"width": 375, "height": 740})
    page.route(ORIGIN + "/**", TrainingAPI(role="user", experiments=[experiment]).dispatch)

    def history(route: Any) -> None:
        filtered = "q=Morning" in route.request.url and experiment["name_revision"] == 1
        route.fulfill(json={"items": [] if filtered else [experiment]})

    page.route("**/api/v1/experiments?*", history)
    page.route(path, lambda r: held.append(r))
    try:
        page.goto(ORIGIN)
        search = page.get_by_role("searchbox", name="Search experiments")
        if action == "filtered":
            search.fill("Morning")
            search.press("Enter")
            expect(page.get_by_role("status").filter(has_text="1 match")).to_have_count(1)
        manage = page.locator(".experiment-management > summary")
        manage.press("Enter")
        rename = page.get_by_role("button", name="Rename Morning session")
        rename.press("Enter")
        editor = page.get_by_role("form", name="Rename Morning session")
        draft = editor.get_by_role("textbox", name="Experiment name")
        draft.fill("Closing session")
        if action == "edit":
            rename.press("Enter")
            expect(draft).to_have_value("Closing session")
            expect(draft).to_be_focused()
            return
        manage.press("Enter")
        cancel = page.get_by_role("button", name="Cancel", exact=True)
        if action in ("cancel", "escape"):
            if action == "cancel":
                cancel.press("Enter")
            else:
                draft.press("Escape")
            expect(editor).to_be_hidden()
            assert not held
            expect(manage).to_be_focused()
            return
        with page.expect_request(path):
            draft.press("Enter")
        expect(editor).to_be_focused()
        expect(cancel).to_be_disabled()
        if action == "move":
            search.focus()
        experiment.update(display_name="Closing session", name_revision=1)
        held.pop().fulfill(
            json={"snapshot_id": RUN_ID, "display_name": "Closing session", "revision": 1}
        )
        if action == "filtered":
            expect(page.get_by_text("No experiments match these filters.")).to_be_visible()
            expect(search).to_be_focused()
            return
        expect(manage).to_have_accessible_name("Manage Closing session")
        expect(page.get_by_role("textbox", name="Experiment name")).to_be_hidden()
        expect(search if action == "move" else manage).to_be_focused()
    finally:
        page.close()


def test_unconfirmed_analyses_stay_identifiable_on_a_phone(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    first, second, result = (str(UUID(int=n)) for n in range(90, 93))
    snapshots = {
        first: str(UUID(int=93)),
        second: "abcd1234-0000-0000-0000-00000000005d",
    }
    posts: list[tuple[str, str]] = []
    title = "run-" + "z" * 116

    def metadata(route: Any) -> None:
        analysis = route.request.url.rsplit("/", 1)[1]
        route.fulfill(
            json={
                "analysis_id": analysis,
                "snapshot_id": snapshots.get(analysis, snapshots[second]),
                "run_id": title,
                "instrument_ids": [title],
                "step_count": 12,
                "job": {
                    "state": "failed",
                    "model": {"model_version_id": PREVIOUS},
                    "failure": {"message": f"Could not process {title}"},
                },
            }
        )

    def submit(route: Any) -> None:
        posts.append((route.request.headers["idempotency-key"], route.request.post_data))
        if len(posts) <= 2:
            route.abort()
        else:
            route.fulfill(status=202, json={"analysis_id": result})

    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI(role="user").dispatch)
    page.route("**/api/v1/analyses/*", metadata)
    page.route("**/api/v1/analyses", submit)
    try:
        for analysis in (first, second):
            page.goto(f"{ORIGIN}/?analysis={analysis}")
            rerun = page.get_by_role("button", name="Run again")
            expect(rerun).to_be_enabled()
            expect(page.locator("#job-detail")).to_contain_text(title)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert page.locator("#analysis-panel").evaluate(
                """panel => panel.querySelector('#analysis-title').getBoundingClientRect().bottom
                    <= panel.querySelector('#analysis-new').getBoundingClientRect().top"""
            )
            rerun.press("Enter")
            expect(page.locator("#job-guidance")).to_contain_text("Could not connect")
        page.goto(ORIGIN)
        resume = page.get_by_role("button", name="Resume analysis")
        forget = page.get_by_role("button", name="Forget request")
        expect(resume).to_have_count(2)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert len(set(resume.all_inner_texts())) == 2
        expect(resume.last).to_contain_text("Experiment #abcd1234…")
        expect(forget.last).to_have_accessible_name(
            f"Forget request for {title} · {PREVIOUS} · Experiment #abcd1234…"
        )
        resume.last.focus()
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        expect(resume.last).to_be_focused()
        resume.last.press("Enter")
        expect(page).to_have_url(f"{ORIGIN}/?analysis={result}")
        assert len(posts) == 3 and posts[0] != posts[1] == posts[2]
        expect(resume).to_have_count(1)
        page.once("dialog", lambda dialog: dialog.accept())
        forget.press("Enter")
        expect(resume).to_have_count(0)
        expect(page.locator("#upload-title")).to_be_focused()
        expect(page).to_have_url(f"{ORIGIN}/?analysis={result}")
    finally:
        page.close()


def test_reload_recovers_only_the_owners_original_analysis(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    snapshot, previous, first, second = (str(UUID(int=n)) for n in range(31, 35))
    owner = "desk-a"
    api = TrainingAPI(role="user")
    models = {previous: PREVIOUS}
    posts: list[tuple[str, str]] = []
    accepted: dict[str, str] = {}

    def metadata(analysis_id: str) -> dict[str, Any]:
        return {
            "analysis_id": analysis_id,
            "snapshot_id": snapshot,
            "run_id": "Morning market",
            "instrument_ids": ["ETH/USD"],
            "step_count": 12,
            "job": {"state": "failed", "model": {"model_version_id": models[analysis_id]}},
            "result_available": False,
            "report_available": False,
        }

    def submit(route: Any) -> None:
        key = route.request.headers["idempotency-key"]
        assert route.request.post_data_json == {
            "snapshot_id": snapshot,
            "model_version_id": "active",
        }
        posts.append((key, route.request.post_data))
        if key not in accepted:
            analysis_id = first if not accepted else second
            accepted[key] = analysis_id
            models[analysis_id] = api.active_model
        if len(posts) == 1:
            route.abort()
        else:
            route.fulfill(status=202, json=metadata(accepted[key]))

    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        "**/api/v1/session*",
        lambda r: r.fulfill(json=browser_session(owner, "user")),
    )
    page.route("**/api/v1/analyses", submit)
    for analysis_id in (previous, first, second):
        page.route(
            "**/api/v1/analyses/" + analysis_id,
            lambda r: r.fulfill(json=metadata(r.request.url.rsplit("/", 1)[1])),
        )
    try:
        page.goto(f"{ORIGIN}/?analysis={previous}")
        rerun = page.get_by_role("button", name="Run again")
        model = page.locator("#rerun-model")
        model.select_option("active")
        rerun.click()
        resume = page.get_by_role("button", name="Resume analysis · Morning market · Active model")
        expect(resume).to_be_visible()
        owner = "desk-b"
        api.active_model = "new-default"
        page.goto(ORIGIN)
        expect(page.locator("#owner")).to_have_text(owner)
        expect(resume).to_have_count(0)
        owner = "desk-a"
        page.reload()
        expect(resume).to_be_visible()
        assert len(posts) == 1
        resume.click()
        expect(page).to_have_url(f"{ORIGIN}/?analysis={first}")
        expect(page.locator("#analysis-identity")).to_contain_text("Model " + PREVIOUS)
        expect(model).to_have_value(PREVIOUS)
        expect(resume).to_have_count(0)
        assert posts[0] == posts[1] and len(accepted) == 1
        model.select_option("active")
        rerun.click()
        expect(page).to_have_url(f"{ORIGIN}/?analysis={second}")
        expect(model).to_have_value("new-default")
        assert posts[2][0] != posts[0][0] and len(accepted) == 2
    finally:
        page.close()


@pytest.mark.parametrize(
    ("return_before_ack", "status"), [(False, 202), (True, 202), (False, 409), (False, 503)]
)
def test_rerun_survives_a_visit_to_training_during_submission(
    browser: Any, return_before_ack: bool, status: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    snapshot, first, second = (str(UUID(int=n)) for n in (35, 36, 37))
    metadata = {
        "snapshot_id": snapshot,
        "instrument_ids": ["BTC/USD"],
        "step_count": 12,
        "job": {"state": "succeeded", "model": {"model_version_id": PREVIOUS}},
        "result_available": True,
        "report_available": False,
    }
    api = TrainingAPI()
    api.runs.append(api.run)
    posts: list[Any] = []
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        "**/api/v1/analyses/*",
        lambda r: r.fulfill(json={**metadata, "analysis_id": r.request.url.rsplit("/", 1)[1]}),
    )
    page.route("**/api/v1/analyses", lambda r: posts.append(r))
    page.route("**/weights/deletion-preview", lambda r: r.fulfill(status=409, json={}))
    try:
        page.goto(f"{ORIGIN}/?analysis={first}")
        rerun = page.get_by_role("button", name="Run again")
        expect(rerun).to_be_enabled()
        with page.expect_request(ORIGIN + "/api/v1/analyses"):
            rerun.press("Enter")
        page.get_by_role("link", name="Training", exact=True).press("Enter")
        expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
        if return_before_ack:
            page.go_back()
            expect(page.locator("#job-detail")).to_contain_text("Starting a new analysis")
        else:
            page.get_by_text("Run details and settings", exact=True).press("Enter")
            page.get_by_role("button", name="Delete model weights").press("Enter")
            expect(page.get_by_role("dialog")).to_be_visible()
        with page.expect_request("**/api/v1/storage"):
            if status == 202:
                posts[0].fulfill(status=status, json={**metadata, "analysis_id": second})
            else:
                posts[0].fulfill(status=status, json={"error": {"message": "Run unavailable."}})
        if not return_before_ack:
            expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
            expect(page.locator("#notice")).to_be_hidden()
            linked = second if status == 202 else first
            expect(page.locator("#open-analyses")).to_have_js_property(
                "href", f"{ORIGIN}/?analysis={linked}"
            )
            cancel = page.get_by_role("dialog").get_by_role("button", name="Cancel")
            expect(cancel).to_be_focused()
            cancel.press("Enter")
            page.go_back()
        if status == 503:
            expect(page.locator("#job-guidance")).to_have_text("Run unavailable.")
            expect(page.get_by_role("button", name="Retry request")).to_be_enabled()
        else:
            expected = second if status == 202 else first
            expect(page).to_have_url(f"{ORIGIN}/?analysis={expected}")
            expect(page.locator("#analysis-identity")).to_contain_text(expected)
            expect(page.get_by_role("button", name="Download JSON")).to_be_visible()
            if status == 409:
                expect(page.locator("#notice")).to_have_text("Run unavailable.")
                expect(page.get_by_role("button", name="Run again")).to_be_enabled()
        if not return_before_ack:
            page.go_forward()
            expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
            if status == 202:
                page.reload()
                expect(page.get_by_role("link", name="Analyses")).to_have_js_property(
                    "href", f"{ORIGIN}/?analysis={second}"
                )
        assert len(posts) == 1
    finally:
        page.close()


def test_status_resumes_after_leaving_analyses_during_a_temporary_error(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    analysis_id = str(UUID(int=41))
    path = f"/api/v1/analyses/{analysis_id}"
    attempts: list[str] = []
    state = "running"

    def status(route: Any) -> None:
        attempts.append(route.request.method)
        if len(attempts) == 1:
            route.fulfill(status=503, json={"error": {"message": "Service restarting."}})
            return
        route.fulfill(
            json={
                "analysis_id": analysis_id,
                "instrument_ids": ["BTC/USD"],
                "step_count": 12,
                "job": {
                    "state": state,
                    "stage": "predicting",
                    "operation_id": analysis_id,
                    "model": {"model_version_id": PREVIOUS},
                    "launch_source": {"channel": "cli", "command": "regimex analyze"},
                },
                "result_available": state == "succeeded",
                "report_available": False,
            }
        )

    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(ORIGIN + path, status)
    try:
        page.clock.install()
        page.goto(f"{ORIGIN}/?analysis={analysis_id}")
        expect(page.locator("#job-guidance")).to_contain_text("Retrying automatically")
        page.get_by_role("link", name="Training", exact=True).click()
        expect(page.get_by_role("heading", name="Training", exact=True)).to_be_visible()
        reads = len(attempts)
        page.clock.fast_forward(60_000)
        assert len(attempts) == reads
        page.go_back()
        expect(page.locator("#job-state")).to_have_text("Running")
        page.get_by_text("Details", exact=True).click()
        expect(page.locator("#analysis-identity")).to_contain_text("Launch source: regimex analyze")
        expect(page.locator("#job-guidance")).to_be_hidden()
        state = "succeeded"
        page.clock.fast_forward(1500)
        expect(page.get_by_role("button", name="Download JSON")).to_be_visible()
        assert set(attempts) == {"GET"}
    finally:
        page.close()


@pytest.mark.parametrize(
    ("first_status", "view"),
    [
        (503, "comparison"),
        (403, "comparison"),
        (404, "comparison"),
        (503, "training"),
        (503, "report"),
        (503, "background"),
    ],
)
def test_bookmarked_comparison_retries_only_an_active_interrupted_read(
    browser: Any, first_status: int, view: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    first, other, following = (str(UUID(int=value)) for value in (51, 52, 53))
    metadata = {
        "snapshot_id": str(UUID(int=50)),
        "instrument_ids": ["BTC/USD"],
        "step_count": 768,
        "job": {"state": "succeeded", "model": {"model_version_id": PREVIOUS}},
        "result_available": True,
        "report_available": False,
    }
    target = f"{ORIGIN}/api/v1/analyses/{other}"
    reads: list[str] = []

    def read_other(route: Any) -> None:
        reads.append(route.request.method)
        if len(reads) <= 2:
            route.fulfill(status=first_status, json={"error": {"message": "Target unavailable"}})
        else:
            route.fulfill(json={**metadata, "analysis_id": other})

    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(
        f"**/api/v1/analyses/{first}", lambda r: r.fulfill(json={**metadata, "analysis_id": first})
    )
    page.route(
        f"**/api/v1/analyses/{following}",
        lambda r: r.fulfill(json={**metadata, "analysis_id": following}),
    )
    page.route(target, read_other)
    page.route("**/comparison/preview?*", lambda r: r.fulfill(content_type="text/html", body="OK"))
    try:
        page.clock.install()
        with page.expect_response(target):
            page.goto(f"{ORIGIN}/?analysis={first}&compare={other}")
        if first_status == 503:
            expect(page.locator("#notice")).to_have_text("Reconnecting to the comparison…")
        if view == "training":
            page.get_by_role("link", name="Training", exact=True).click()
            expect(page.get_by_role("heading", name="Training", exact=True)).to_be_visible()
        elif view == "report":
            page.evaluate(
                """url => {
                    history.pushState(null, '', url);
                    dispatchEvent(new PopStateEvent('popstate'));
                }""",
                f"/?analysis={following}",
            )
            expect(page.locator("#analysis-identity")).to_contain_text(following)
        elif view == "background":
            page.evaluate("""() => {
                Object.defineProperty(document, 'hidden', {value: true, configurable: true});
                document.dispatchEvent(new Event('visibilitychange'));
            }""")
        elif first_status in (403, 404):
            expect(page.locator("#notice")).to_have_text("Target unavailable")
        if first_status == 503 and view == "comparison":
            with page.expect_response(target):
                page.clock.fast_forward(1000)
            page.clock.fast_forward(2000)
            expect(page.frame_locator("#comparison-preview").get_by_text("OK")).to_be_visible()
            expect(page.locator("#notice")).to_be_hidden()
            assert reads == ["GET", "GET", "GET"]
        else:
            page.clock.fast_forward(60_000)
            expect(page.locator("#comparison-preview")).to_be_hidden()
            if view != "comparison":
                expect(page.locator("#notice")).to_be_hidden()
            assert reads == ["GET"]
            if view == "background":
                with page.expect_response(target):
                    page.evaluate("""() => {
                        delete document.hidden;
                        document.dispatchEvent(new Event('visibilitychange'));
                    }""")
                expect(page.locator("#notice")).to_have_text("Reconnecting to the comparison…")
                page.clock.fast_forward(1000)
                expect(page.frame_locator("#comparison-preview").get_by_text("OK")).to_be_visible()
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 1280])
def test_comparison_choices_stay_under_the_pointer_on_refresh(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    experiment = {
        "snapshot_id": str(UUID(int=81)),
        "run_id": "morning",
        "instrument_ids": ["BTC/USD"],
        "created_at": "2026-03-03T08:13:27Z",
        "analysis_count": 3,
        "matching_analysis_count": 3,
    }
    runs: list[dict[str, Any]] = [
        {
            **experiment,
            "analysis_id": str(UUID(int=i)),
            "step_count": 12,
            "result_available": True,
            "report_available": False,
            "job": {
                "state": "succeeded",
                "model": {"model_version_id": f"model-{i:032d}"},
                "created_at": experiment["created_at"],
            },
        }
        for i in range(1, 4)
    ]
    history = {"items": [{**experiment, "latest_analysis": runs[0]}]}
    page = browser.new_page(viewport={"width": width, "height": 720}, has_touch=width == 320)
    page.route(ORIGIN + "/**", TrainingAPI(role="user", experiments=history["items"]).dispatch)
    page.route("**/api/v1/analyses?*", lambda r: r.fulfill(json={"items": runs}))
    page.route("**/api/v1/analyses/" + runs[0]["analysis_id"], lambda r: r.fulfill(json=runs[0]))
    try:
        page.goto(ORIGIN)
        page.get_by_role("button", name="Show 3 analyses").click()
        choices = page.get_by_role("checkbox", name="Select model-")
        expect(choices).to_have_count(3)
        choices.first.evaluate("el => el.scrollIntoView({block: 'center'})")
        initial = choices.first.bounding_box()
        assert min(initial["width"], initial["height"]) >= 24
        pending: list[Any] = []
        page.route("**/api/v1/experiments?*", lambda r: pending.append(r), times=1)
        pending_runs: list[Any] = []
        page.route("**/api/v1/analyses?*", lambda r: pending_runs.append(r), times=1)
        choices.first.hover()
        page.mouse.down()
        with page.expect_request("**/api/v1/analyses?*"):
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        listing = page.locator(".experiment-run-list")
        expect(listing).to_have_attribute("aria-busy", "true")
        expect(page.locator(".experiment-runs [role=status]")).to_be_empty()
        pending_runs.pop().fulfill(
            json={"items": [*runs[:2], {**runs[2], "result_available": "false"}]}
        )
        expect(listing).to_have_attribute("aria-busy", "false")
        expect(choices.last).to_be_disabled()
        expect(page.locator(".experiment-runs [role=status]")).to_be_empty()
        expect(page.locator("#history-list")).to_have_attribute("aria-busy", "true")
        assert choices.first.bounding_box() == initial
        page.mouse.up()
        expect(choices.first).to_be_checked()
        pending.pop().fulfill(json=history)
        expect(page.locator("#history-list")).to_have_attribute("aria-busy", "false")
        assert choices.first.bounding_box() == initial
        choices.nth(1).check()
        assert choices.first.bounding_box() == initial
        expect(choices.nth(1)).to_be_in_viewport(ratio=1)
        expect(page.locator(".comparison-count")).to_have_text("2 of 2 selected")
        details = page.locator(".comparison-selection")
        expect(details).to_be_visible()
        for run in runs[:2]:
            expect(details).to_contain_text(run["job"]["model"]["model_version_id"])
        entry = page.locator(".experiment-run a").first
        entry.hover()
        page.mouse.down()
        with page.expect_response("**/api/v1/analyses?*"):
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.locator(".experiment-runs [role=status]")).to_be_empty()
        page.mouse.up()
        expect(page).to_have_url(ORIGIN + "/?analysis=" + runs[0]["analysis_id"])
    finally:
        page.close()


def test_repeated_analyses_have_distinct_history_and_comparison_labels(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    experiment = {
        "snapshot_id": str(UUID(int=70)),
        "display_name": "Morning market",
        "run_id": "morning",
        "instrument_ids": ["BTC/USD"],
        "step_count": 12,
        "created_at": "2026-01-01T12:00:00Z",
    }
    ids = [
        str(UUID(int=1)),
        "00000002-0000-0000-0000-000000000001",
        "00000003-0000-0000-0000-000000000003",
    ]
    runs = [
        {
            **experiment,
            "analysis_id": run_id,
            "job": {
                "state": "succeeded",
                "model": {"model_version_id": PREVIOUS},
                "created_at": experiment["created_at"],
            },
            "result_available": True,
            "report_available": False,
        }
        for run_id in ids
    ]
    experiment.update(analysis_count=3, matching_analysis_count=3, latest_analysis=runs[2])
    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI(role="user", experiments=[experiment]).dispatch)
    page.route("**/api/v1/analyses?*", lambda r: r.fulfill(json={"items": runs}))
    page.route("**/api/v1/analyses/" + ids[2], lambda r: r.fulfill(json=runs[2]))
    try:
        page.goto(ORIGIN)
        page.get_by_role("button", name="Show 3 analyses").press("Enter")
        rows = page.locator(".experiment-run")
        expect(rows).to_have_count(3)
        assert len(set(rows.all_inner_texts())) == 3
        for label in ("#00000000…", "#00000002…"):
            choice = page.get_by_role("checkbox", name=label)
            expect(choice).to_be_enabled()
            choice.press("Space")
            expect(page.locator(".comparison-selection")).to_contain_text(label)
        compare = page.get_by_role("button", name="Compare selected")
        expect(compare).to_be_enabled()
        analyses = page.get_by_role("group", name="Analyses of Morning market")
        reload = analyses.get_by_role("button", name="Refresh analyses of Morning market")
        page.route(
            "**/api/v1/analyses?*",
            lambda r: r.fulfill(json={"items": [runs[0], runs[0]]}),
            times=1,
        )
        reload.press("Enter")
        expect(page.locator(".experiment-runs [role=status]")).to_contain_text("inconsistent")
        expect(rows).to_have_count(3)
        expect(compare).to_be_enabled()
        page.route("**/api/v1/analyses?*", lambda r: r.fulfill(json={}, status=403), times=1)
        reload.press("Enter")
        expect(rows).to_have_count(0)
        expect(compare).to_be_disabled()
        reload.press("Enter")
        expect(rows).to_have_count(3)
        expect(page.locator(".experiment-run input:checked")).to_have_count(0)
        rows.last.get_by_role("link").press("Enter")
        expect(page).to_have_url(f"{ORIGIN}/?analysis={ids[2]}")
        summary = page.get_by_text("Compare with another analysis", exact=True)
        expect(summary).to_be_visible()
        summary.press("Enter")
        options = page.locator("#comparison-target option[value]:not([value=''])")
        expect(options).to_have_count(2)
        assert len(set(options.all_text_contents())) == 2
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


def test_compare_selected_keeps_both_runs_through_a_status_retry(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    snapshot, first, other = (str(UUID(int=n)) for n in (61, 62, 63))
    experiment = {
        "snapshot_id": snapshot,
        "display_name": "Morning market",
        "run_id": "morning",
        "instrument_ids": ["BTC/USD"],
        "name_revision": 0,
        "created_at": "2026-01-01T12:00:00Z",
        "step_count": 12,
    }
    runs = [
        {
            **experiment,
            "analysis_id": run,
            "job": {
                "state": "succeeded",
                "model": {"model_version_id": model},
                "created_at": experiment["created_at"],
            },
            "report_available": False,
            "result_available": True,
        }
        for run, model in ((first, "model-a"), (other, "model-b"))
    ]
    reads = 0

    def first_status(route: Any) -> None:
        nonlocal reads
        reads += 1
        if reads == 1:
            route.fulfill(status=503, json={"error": {"message": "Service restarting."}})
        else:
            route.fulfill(json=runs[0])

    page = browser.new_page()
    saved = {
        **experiment,
        "analysis_count": 2,
        "matching_analysis_count": 2,
        "latest_analysis": runs[0],
    }
    page.route(ORIGIN + "/**", TrainingAPI(role="user", experiments=[saved]).dispatch)
    page.route("**/api/v1/analyses?*", lambda r: r.fulfill(json={"items": runs}))
    page.route("**/api/v1/analyses/" + first, first_status)
    page.route("**/api/v1/analyses/" + other, lambda r: r.fulfill(json=runs[1]))
    page.route(
        "**/comparison/preview?*", lambda r: r.fulfill(content_type="text/html", body="Pair")
    )
    try:
        page.clock.install()
        page.goto(ORIGIN)
        page.get_by_role("button", name="Show 2 analyses").click()
        page.get_by_role("checkbox", name="Select model-a,").check()
        page.get_by_role("checkbox", name="Select model-b,").check()
        page.get_by_role("button", name="Compare selected").click()
        expect(page.locator("#job-guidance")).to_contain_text("Retrying automatically")
        page.clock.fast_forward(1500)
        expect(page.frame_locator("#comparison-preview").get_by_text("Pair")).to_be_visible()
        expect(page).to_have_url(f"{ORIGIN}/?analysis={first}&compare={other}")
    finally:
        page.close()
