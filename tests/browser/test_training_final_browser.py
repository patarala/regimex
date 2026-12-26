"""Exercise the final reference gate from a saved training run."""

from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import (
    CANDIDATE,
    EVALUATION_ID,
    ORIGIN,
    RUN_ID,
    TRAINING_POLL_MS,
    TrainingAPI,
    completed_run,
    copy_run,
    evaluation_report,
    pause_workspace_clock,
)

BENCHMARK = "market/held out + 1"
FINAL_ID = str(UUID(int=191))


def test_freeze_open_evaluate_and_publish_with_validation_evidence(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"]["benchmark_selection_id"] = BENCHMARK
    api.runs.append(api.run)
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    view: dict[str, Any] = {
        "binding": {"benchmark_id": BENCHMARK, "owner_id": "operator", "partition": "test"},
        "frozen_choice": None,
        "reservation": {
            "benchmark_id": BENCHMARK,
            "selection_started_at": "2026-01-01",
            "opened_at": None,
        },
    }
    mutations: list[str] = []
    page = browser.new_page(viewport={"width": 390, "height": 844})
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)

    def benchmark(route: Any) -> None:
        request = route.request
        url = urlsplit(request.url)
        assert parse_qs(url.query) == {"benchmark_id": [BENCHMARK]}
        if request.method == "GET":
            route.fulfill(json=view)
            return
        assert request.headers["x-csrf-token"] == "test"
        operation = url.path.rsplit("/", 1)[-1]
        mutations.append(operation)
        if operation == "freeze":
            assert request.post_data_json == {"model_version_id": CANDIDATE}
            view["frozen_choice"] = {**view["binding"], "model_version_id": CANDIDATE}
        elif operation == "open":
            assert request.post_data is None
            assert view["frozen_choice"]
            view["reservation"]["opened_at"] = "2026-01-02"
        else:
            assert operation == "evaluations" and view["reservation"]["opened_at"]
            assert request.post_data_json == {"model_version_id": CANDIDATE}
            attempt = completed_run(FINAL_ID, "evaluation")
            attempt["final_benchmark_id"] = BENCHMARK
            attempt["job"]["state"] = "queued"
            api.actions.insert(0, attempt)
            # The worker accepted the job before the client lost its connection.
            route.abort("connectionreset")
            return
        route.fulfill(json=view)

    page.route("**/benchmarks?*", benchmark)
    page.route("**/benchmarks/*?*", benchmark)
    validation_report = {
        **evaluation_report(),
        "confidence_intervals": {
            "confidence_level": 0.95,
            "experiment_count": 3,
            "repetitions": 1000,
            "segment_macro_f1_percentile_interval": [0.53, 0.72],
            "point_macro_f1_percentile_interval": [0.76, 0.86],
        },
    }
    page.route(
        f"**/evaluations/{EVALUATION_ID}/result",
        lambda route: route.fulfill(json=validation_report),
    )
    report = {
        **evaluation_report(),
        "scope": "controlled_final_benchmark",
        "benchmark_id": BENCHMARK,
        "experiment_count": 15,
        "segment_macro_f1": 0.45,
        "independent": False,
        "confidence_intervals": {
            "confidence_level": 0.95,
            "experiment_count": 15,
            "repetitions": 1000,
            "segment_macro_f1_percentile_interval": [0.38, 0.49],
            "point_macro_f1_percentile_interval": [0.79, 0.83],
        },
    }
    page.route(f"**/evaluations/{FINAL_ID}/result", lambda route: route.fulfill(json=report))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        final = page.get_by_role("region", name="Final benchmark")
        freeze = final.get_by_role("button", name="Freeze this model")
        expect(freeze).to_be_enabled()
        status = final.get_by_role("status").bounding_box()
        action = freeze.bounding_box()
        assert action and status and action["y"] - (status["y"] + status["height"]) >= 8
        detail_reads = api.pages.count(f"training-runs/{RUN_ID}")
        page.once("dialog", lambda dialog: dialog.dismiss())
        freeze.click()
        expect(freeze).to_be_enabled()
        assert api.pages.count(f"training-runs/{RUN_ID}") == detail_reads
        assert not mutations
        page.once("dialog", lambda dialog: dialog.accept())
        freeze.click()
        unseal = final.get_by_role("button", name="Open held-out test")
        expect(unseal).to_be_enabled()
        assert mutations == ["freeze"]
        page.reload()
        expect(unseal).to_be_enabled()
        detail_reads = api.pages.count(f"training-runs/{RUN_ID}")
        page.once("dialog", lambda dialog: dialog.dismiss())
        unseal.click()
        expect(unseal).to_be_enabled()
        assert api.pages.count(f"training-runs/{RUN_ID}") == detail_reads
        assert mutations == ["freeze"]
        page.once("dialog", lambda dialog: dialog.accept())
        unseal.click()
        final.get_by_role("button", name="Evaluate frozen model").click()
        expect(final).to_contain_text("Queued")
        page.reload()
        expect(final).to_contain_text("Queued")
        expect(final.get_by_role("button", name="Evaluate frozen model")).to_be_hidden()
        api.actions[0]["job"]["state"] = "succeeded"
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(final).to_contain_text("15 held-out experiments")
        expect(final).to_contain_text("Automatic references")
        expect(final).to_contain_text("0.45")
        validation = page.locator("#training-actions")
        expect(validation).to_contain_text("3 validation experiments")
        for panel, interval, point in [
            (validation, "95% CI · 0.53\u20130.72", "95% CI · 0.76\u20130.86"),
            (final, "95% CI · 0.38\u20130.49", "95% CI · 0.79\u20130.83"),
        ]:
            for label, bounds in [("Interval macro-F1", interval), ("Per-step macro-F1", point)]:
                metric = panel.get_by_text(label, exact=True).locator("+ dd")
                expect(metric.locator(".evaluation-score-interval")).to_have_text(bounds)
        expect(final.get_by_role("link", name="Download JSON")).to_have_attribute(
            "href", f"/api/v1/evaluations/{FINAL_ID}/result"
        )
        page.once("dialog", lambda dialog: dialog.accept())
        page.get_by_role("button", name="Use as default").click()
        expect(page.get_by_text("New analyses use this model by default.")).to_be_visible()
        assert api.posts[-1][1]["evaluation_run_id"] == EVALUATION_ID
        assert mutations == ["freeze", "open", "evaluations"]
    finally:
        page.close()


def test_final_result_alone_does_not_enable_publication(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    final = completed_run(FINAL_ID, "evaluation")
    final["final_benchmark_id"] = api.run["training"]["benchmark_selection_id"]
    api.actions = [final]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"**/evaluations/{FINAL_ID}/result",
        lambda r: r.fulfill(json={**evaluation_report(), "scope": "controlled_final_benchmark"}),
    )
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-final")).to_contain_text("Interval macro-F1")
        expect(page.get_by_role("button", name="Use as default")).to_be_hidden()
        expect(page.get_by_role("button", name="Evaluate model")).to_be_enabled()
    finally:
        page.close()


def test_benchmark_frozen_for_another_model_is_read_only(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs.append(api.run)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        "**/benchmarks?*",
        lambda route: route.fulfill(
            json={
                "binding": {
                    "owner_id": "operator",
                    "partition": "test",
                    "benchmark_id": api.run["training"]["benchmark_selection_id"],
                },
                "frozen_choice": {
                    "owner_id": "operator",
                    "model_version_id": "model-other",
                    "benchmark_id": api.run["training"]["benchmark_selection_id"],
                },
                "reservation": {
                    "benchmark_id": api.run["training"]["benchmark_selection_id"],
                    "opened_at": "2026-01-02",
                    "selection_started_at": "2026-01-01",
                },
            }
        ),
    )
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        final = page.get_by_role("region", name="Final benchmark")
        expect(final).to_contain_text("frozen model model-other")
        expect(final.get_by_role("button")).to_have_count(0)
        expect(page.get_by_role("button", name="Evaluate model")).to_be_enabled()
    finally:
        page.close()


def test_final_retry_key_survives_reloading_after_lost_response(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    final = completed_run(FINAL_ID, "evaluation")
    final["final_benchmark_id"] = api.run["training"]["benchmark_selection_id"]
    final["job"]["state"] = "failed"
    api.actions.append(final)
    keys: list[str] = []
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)

    def reject(route: Any) -> None:
        keys.append(route.request.headers["idempotency-key"])
        route.abort("connectionreset")

    page.route("**/benchmarks/evaluations?*", reject)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        retry = page.get_by_role("button", name="Retry final evaluation")
        for _ in range(2):
            retry.click()
            expect(page.locator("#training-notice")).to_contain_text("Could not connect")
            page.reload()
        assert len(keys) == 2 and keys[0] == keys[1]
        api.actions[0] = copy_run(final, str(UUID(int=192)))
        page.reload()
        retry.click()
        expect(page.locator("#training-notice")).to_contain_text("Could not connect")
        assert keys[-1] != keys[0]
    finally:
        page.close()
