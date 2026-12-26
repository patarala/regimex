"""Exercise run accounting and independent result panels in the training workspace."""

import json
from typing import Any

import pytest
from support.browser import browser as browser
from support.workspace import (
    ORIGIN,
    RUN_ID,
    TCN,
    TRAINING_POLL_MS,
    TrainingAPI,
    pause_workspace_clock,
)


def test_timing_updates_preserve_selected_settings_and_freeze_at_completion(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"]["measure_warm_inference"] = True
    api.run["job"].update(state="queued", stage="recovery_pending", attempt=1, max_attempts=3)
    api.run["statistics"] = dict(elapsed_seconds=60, queued_seconds=59, running_seconds=1)
    page = browser.new_page(viewport={"width": 320, "height": 700})
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-elapsed")).to_have_text("1 min 0 s")
        expect(page.locator("#training-stage")).to_have_text(
            "Waiting to restart after a worker interruption."
        )
        page.get_by_text("Run details and settings", exact=True).click()
        expect(page.locator("#training-facts")).not_to_contain_text("Warm inference")
        settings = page.locator("#training-settings")
        settings.evaluate(
            "(node) => getSelection().setBaseAndExtent(node.firstChild, 0, node.firstChild, 8)"
        )
        selected = page.evaluate("getSelection().toString()")
        api.run["job"].update(state="running", stage="loading", attempt=2)
        api.run["statistics"].update(elapsed_seconds=66, running_seconds=7)
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(page.locator("#training-running")).to_have_text("7 s")
        expect(page.locator("#training-stage")).to_have_text(
            "Loading training data. Attempt 2 of 3."
        )
        assert selected and page.evaluate("getSelection().toString()") == selected

        facts = page.locator("#training-facts")
        run_id = facts.get_by_text("Run", exact=True).locator("+ dd")
        run_id.evaluate("(node) => getSelection().selectAllChildren(node)")
        assert page.evaluate("getSelection().toString()") == RUN_ID
        api.run["job"]["state"] = "succeeded"
        api.run["output"] = {
            "versions": {
                "feature_version": "temporal/1.0",
                "training_label_policy": "exchange-and-drift/2.5",
                "validation_label_policy": "exchange-and-drift/2.5",
            }
        }
        api.run["statistics"].update(
            elapsed_seconds=68,
            running_seconds=9,
            fit_seconds=0.5,
            restored_steps=2,
            train_rows=72,
            validation_rows=24,
            verification_predict_seconds=0.00024,
            warm_inference={
                "status": "measured",
                "sample_rows": 12,
                "timed_passes": 20,
                "warmup_passes": 1,
                "median_ms": 0.125,
                "p95_ms": 0.25,
            },
        )
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(page.locator("#training-elapsed")).to_have_text("1 min 8 s")
        expect(page.locator("#training-queued")).to_have_text("59 s")
        assert page.evaluate("getSelection().toString()") == RUN_ID
        for label, value in [
            ("Feature set", "temporal/1.0"),
            ("Label policy", "exchange-and-drift/2.5"),
            ("Attempts", "2"),
            ("Restored progress", "2 epochs"),
            ("Final attempt fit time", "<1 s"),
            ("Training rows", "72"),
            ("Validation rows", "24"),
            ("Prediction per 1,000 validation steps", "10 ms"),
            (
                "Warm inference",
                "Median 0.125 ms · p95 0.25 ms · 20 passes after 1 warm-up "
                "on the first validation instrument (12 steps)",
            ),
        ]:
            expect(facts.get_by_text(label, exact=True).locator("+ dd")).to_have_text(value)
        # A long label can leave a zero-width value without making the page scroll.
        assert facts.evaluate("""list => [...list.querySelectorAll("dd")].every(value =>
            value.clientWidth >= list.clientWidth / 2 && value.scrollWidth <= value.clientWidth
            && value.getBoundingClientRect().right <= list.getBoundingClientRect().right + 1)""")
        assert page.locator("#training-timing").evaluate("n => n.scrollWidth <= n.clientWidth")
        page.clock.fast_forward(60_000)
        expect(page.locator("#training-elapsed")).to_have_text("1 min 8 s")
    finally:
        page.close()


def test_warm_timing_reuse_and_json_edits_keep_exact_limits(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"].update(
        measure_warm_inference=True,
        inference_runtime={"model_cache_budget_bytes": 9007199254740993},
    )
    api.run["statistics"] = {"elapsed_seconds": 10, "warm_inference": {"status": "time_budget"}}
    api.runs.append(api.run)
    page = browser.new_page(viewport={"width": 320, "height": 800})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        page.get_by_text("Run details and settings", exact=True).click()
        expect(page.locator("#training-facts")).to_contain_text("Insufficient time remaining")
        saved = json.loads(page.locator("#training-settings").inner_text())
        assert saved["measure_warm_inference"] is True
        assert saved["inference_runtime"]["model_cache_budget_bytes"] == 9007199254740993
        page.get_by_role("button", name="Reuse settings").click()
        page.get_by_text("Advanced settings", exact=True).click()
        timing = page.get_by_role("checkbox", name="Measure warm inference")
        expect(timing).to_be_checked()
        architecture = page.get_by_label("Architecture")
        architecture.select_option("worker-verified")
        expect(timing).to_be_hidden()
        architecture.select_option("tcn")
        expect(timing).to_be_checked()
        timing.uncheck()
        edit = page.get_by_role("button", name="Edit JSON")
        edit.click()
        editor = page.get_by_label("Run configuration (JSON)")
        assert "measure_warm_inference" not in json.loads(editor.input_value())
        use_form = page.get_by_role("button", name="Use form")
        editor.fill(json.dumps({**saved, "measure_warm_inference": "false"}))
        use_form.click()
        expect(page.locator("#training-prerequisite")).to_contain_text("Use true or false")
        editor.fill(json.dumps({**saved, "measure_warm_inference": False}))
        use_form.click()
        expect(timing).not_to_be_checked()
        timing.check()
        edit.click()
        assert json.loads(editor.input_value()) == saved
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-detail")).to_be_visible()
        assert api.posts[0][1] == saved
    finally:
        page.close()


def test_old_service_suppresses_timing_and_blocks_unsupported_json(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [TCN]}))
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_text("Advanced settings", exact=True).click()
        expect(page.locator("#training-warm-inference")).to_be_hidden()
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.get_by_label("Run configuration (JSON)")
        original = json.loads(editor.input_value())
        assert "measure_warm_inference" not in original
        editor.fill(json.dumps({**original, "measure_warm_inference": True}))
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-submit-status")).to_contain_text("timing is unavailable")
        assert not api.posts
    finally:
        page.close()


def test_historical_run_shows_elapsed_and_actions_when_metrics_are_unavailable(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["statistics"] = dict(elapsed_seconds=3605, queued_seconds=None, running_seconds=None)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"**/training-runs/{RUN_ID}/metrics",
        lambda route: route.fulfill(status=404, json={"error": {"message": "Missing metrics."}}),
        times=1,
    )
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-elapsed")).to_have_text("1 h 0 min")
        expect(page.locator("#training-queued")).to_be_hidden()
        expect(page.locator("#training-running")).to_be_hidden()
        expect(page.locator("#training-metric-error")).to_contain_text("Missing metrics.")
        expect(page.get_by_role("button", name="Evaluate model")).to_be_enabled()
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.get_by_role("img", name="Training loss by epoch")).to_be_visible()
        expect(page.locator("#training-metric-error")).to_be_hidden()
    finally:
        page.close()
