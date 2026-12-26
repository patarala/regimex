"""Compose, retry and inspect a group through the production browser controls."""

import json
from typing import Any
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import (
    ORIGIN,
    RUN_ID,
    SPEC,
    TRAINING_POLL_MS,
    TrainingAPI,
    completed_run,
    pause_workspace_clock,
)


def saved_rows(
    api: TrainingAPI, group: str, requests: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for position, body in enumerate(requests, 1):
        row = completed_run(str(UUID(int=position)), "training")
        row["training"].update(body)
        row["display_name"] = row["training"].pop("display_name", None)
        row["training"]["group"] = {"group_id": group, "size": len(requests), "position": position}
        row["training"]["model_version_id"] = "fit-" + str(position)
        row["output"] = {"validation_segment_macro_f1": 0.93 + 0.001 * position}
        row["statistics"] = {
            "fit_seconds": 18 + position,
            "elapsed_seconds": 21 + position,
            "verification_predict_seconds": position / 10,
            "validation_rows": 50000,
            "peak_rss_bytes": (200 + 50 * position) * 1024**2,
        }
        rows.append(row)
    api.run, api.runs = rows[0], rows
    api.metrics["model_version_id"] = api.run["training"]["model_version_id"]
    return rows


@pytest.mark.parametrize("width", (320, 1280))
def test_group_editor_replays_the_same_body_and_opens_runs(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    submissions: list[tuple[str, str]] = []
    estimated: list[str] = []
    page = browser.new_page(viewport={"width": width, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))

    def group(route: Any) -> None:
        request = route.request
        identity = request.url.split("/")[-1]
        if request.method == "PUT":
            assert request.headers["x-csrf-token"] == "test"
            submissions.append((identity, request.post_data))
            if len(submissions) == 1:
                saved_rows(api, identity, request.post_data_json["runs"])
                route.abort()
                return
            if len(submissions) == 2:
                # The group ID and positions agree, but a job belongs to another run.
                a, b = api.runs
                wrong = {**b, "job": {**b["job"], "operation_id": a["run_id"]}}
                route.fulfill(json={"group_id": identity, "items": [a, wrong]})
                return
        route.fulfill(json={"group_id": identity, "items": api.runs})

    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/api/v1/training-groups/*", group)

    def estimate(route: Any) -> None:
        estimated.append(route.request.post_data)
        assert [x["display_name"] for x in route.request.post_data_json["runs"]] == [
            "Morning",
            "Afternoon",
        ]
        if len(estimated) > 1:
            route.fulfill(
                json={
                    "api_build_id": "0.10.0",
                    "items": [{"matching_runs": 1, "median_seconds": 55}, {"matching_runs": 0}],
                    "other_worker_builds": {
                        "0.10.1": [
                            {"matching_runs": 1, "median_seconds": 8},
                            {"matching_runs": 1, "median_seconds": 3},
                        ]
                    },
                }
            )
            return
        # A newer tab can still reach an API that only returns the original items.
        route.fulfill(
            json={
                "items": [
                    {
                        "matching_runs": 3,
                        "median_seconds": 20,
                        "minimum_seconds": 19,
                        "maximum_seconds": 30,
                    },
                    {"matching_runs": 0},
                ]
            }
        )

    page.route("**/api/v1/training-estimates", estimate)
    try:
        page.goto(ORIGIN + "/training/new")
        name = page.locator("#training-name")
        name.fill("Morning")
        add = page.get_by_role("button", name="Add another run")
        add.click()
        expect(page.get_by_text("Editing run 2")).to_be_visible()
        start = page.get_by_role("button", name="Start 2 runs")
        start.click()
        expect(page.locator("#training-submit-status")).to_contain_text("identical")
        assert not submissions
        name.fill("Afternoon")
        page.get_by_label("Architecture", exact=True).select_option("baseline")
        page.get_by_role("button", name="Edit run 1").click()
        expect(name).to_have_value("Morning")
        page.get_by_role("button", name="Estimate fit time").click()
        estimates = page.locator("#training-estimate-result")
        expect(estimates).to_contain_text("Run 1 · Median fit time 20 s across 3 matching runs")
        expect(estimates).to_contain_text("Run 2 · No matching completed runs.")
        expect(estimates).to_contain_text("only reports fits from workers on its own build")
        page.get_by_role("button", name="Edit JSON").click()
        expect(estimates).to_be_hidden()
        editor = page.locator("#training-json")
        page.get_by_role("button", name="Edit run 2").click()
        assert json.loads(editor.input_value())["display_name"] == "Afternoon"
        editor.fill("{}")
        page.get_by_role("button", name="Discard JSON edits").click()
        page.get_by_role("button", name="Use form").click()
        expect(name).to_have_value("Afternoon")
        page.get_by_role("button", name="Edit run 1").click()
        expect(name).to_have_value("Morning")
        page.get_by_role("button", name="Edit JSON").click()
        first = json.loads(editor.input_value())
        first["inference_runtime"] = {"model_cache_budget_bytes": 9007199254740993}
        editor.fill(json.dumps(first))
        page.get_by_role("button", name="Estimate fit time").click()
        expect(estimates.locator("p")).to_have_text(
            [
                "Run 1 · Worker build 0.10.0 · One matching fit took 55 s.",
                "Run 1 · Worker build 0.10.1 · One matching fit took 8 s.",
                "Run 2 · Worker build 0.10.1 · One matching fit took 3 s.",
                "The API runs 0.10.0. The next worker build may differ.",
            ]
        )
        assert not submissions
        start.click()
        expect(page.locator("#training-submit-status")).to_contain_text("Could not connect")
        page.reload()
        resume = page.get_by_role("button", name="Resume submission · Group of 2 runs")
        resume.click()
        expect(page.locator("#training-submit-status")).to_contain_text("did not confirm")
        page.reload()
        resume.click()
        plot = page.locator("#training-group-plot")
        expect(plot.locator("circle")).to_have_count(2)
        assert len(submissions) == 3 and submissions[0] == submissions[1] == submissions[2]
        group_id, raw = submissions[0]
        assert raw == estimated[-1]
        assert "9007199254740993" in raw
        assert [row["display_name"] for row in api.runs] == ["Morning", "Afternoon"]
        assert [row["training"]["architecture_id"] for row in api.runs] == ["tcn", "baseline"]
        url = ORIGIN + "/training/groups/" + group_id
        expect(page).to_have_url(url)
        results = page.locator("#training-group-runs")
        expect(results).to_contain_text("250 MiB")
        expect(results).to_contain_text("2 ms")
        if width == 1280:
            assert results.locator("tbody tr").evaluate_all("""rows => rows.every(row => {
                const [name, status] = row.cells;
                return Math.abs(name.getBoundingClientRect().bottom -
                    status.getBoundingClientRect().bottom) < .5;
            })""")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        results.get_by_role("link", name="1. Morning").click()
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
        page.get_by_role("link", name="View group · Run 1 of 2").click()
        expect(page).to_have_url(url)
        page.get_by_role("link", name="Compare runs").click()
        expect(page.locator("#training-comparison")).to_be_visible()
        page.go_back()
        expect(results.get_by_role("link", name="2. Afternoon")).to_be_visible()
        assert not errors
    finally:
        page.close()


def test_fit_estimate_with_only_other_worker_builds(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": 320, "height": 900})
    builds: dict[str, list[dict[str, int]]] = {"0.10.1": []}

    def estimate(route: Any) -> None:
        assert len(route.request.post_data_json["runs"]) == 1
        route.fulfill(
            json={
                "api_build_id": "0.10.0",
                "items": [{"matching_runs": 0}],
                "other_worker_builds": builds,
            }
        )

    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/api/v1/training-estimates", estimate)
    try:
        page.goto(ORIGIN + "/training/new")
        button = page.get_by_role("button", name="Estimate fit time")
        result = page.locator("#training-estimate-result")
        button.click()
        expect(result).to_contain_text("incomplete estimate")
        expect(page.locator("#training-submit-status")).to_be_hidden()
        builds["0.10.1"] = [{"matching_runs": 1, "median_seconds": 8}]
        button.click()
        expect(result.locator("p")).to_have_text(
            [
                "Worker build 0.10.1 · One matching fit took 8 s.",
                "The API runs 0.10.0. The next worker build may differ.",
            ]
        )
        builds["0.9.1"] = [{"matching_runs": 1, "median_seconds": 13}]
        builds["x" * 128] = [{"matching_runs": 1, "median_seconds": 23}]
        button.click()
        hidden = result.get_by_text("One matching fit took 23 s.")
        expect(result.locator("summary")).to_have_text("More worker builds (1)")
        expect(hidden).to_be_hidden()
        result.locator("summary").click()
        expect(hidden).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not api.posts
    finally:
        page.close()


def test_group_poll_keeps_the_selected_pair_and_stops_after_completion(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    group_id = str(UUID(int=7))
    rows = saved_rows(api, group_id, [{**SPEC, "display_name": label} for label in ("A", "B", "C")])
    final = rows[-1]
    final["job"]["state"] = "running"
    reads = 0

    def group(route: Any) -> None:
        nonlocal reads
        reads += 1
        route.fulfill(json={"group_id": group_id, "items": rows})

    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/api/v1/training-groups/*", group)
    try:
        pause_workspace_clock(page)
        page.goto(ORIGIN + "/training/groups/" + group_id)
        boxes = page.locator("#training-group-runs input")
        expect(boxes).to_have_count(3)
        boxes.first.check()
        boxes.last.check()
        expect(boxes.nth(1)).to_be_disabled()
        final["job"]["state"] = "succeeded"
        page.clock.fast_forward(TRAINING_POLL_MS + 100)
        expect(page.locator("#training-group-context")).to_contain_text("3 of 3 finished")
        expect(boxes.last).to_be_checked()
        page.clock.fast_forward(30000)
        assert reads == 2
        link = page.get_by_role("link", name="Compare runs")
        expect(link).to_have_attribute(
            "href", f"/training/compare?left={RUN_ID}&right={final['run_id']}"
        )
    finally:
        page.close()
