"""Inspect saved training results across model families and screen sizes."""

from typing import Any

import pytest
from support.browser import browser as browser
from support.workspace import (
    EVALUATION_ID,
    ORIGIN,
    RUN_ID,
    TRAINING_POLL_MS,
    TrainingAPI,
    completed_run,
    evaluation_report,
    pause_workspace_clock,
)


@pytest.mark.parametrize("interval", ["available", "small", "unlabeled", "legacy"])
def test_mixed_fit_shows_selection_and_fixed_weight_scores_by_source(
    browser: Any, interval: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    mixed = {
        "protocol": "equal-source-interval-f1/1.0",
        "equal_source_macro_f1": 0.6,
        "pooled_macro_f1": 0.72,
        "simulator": {"group_count": 1 if interval == "small" else 4, "interval_macro_f1": 0.8},
        "known_direction": {"group_count": 4, "interval_macro_f1": 0.4},
    }
    api.run["training"]["selection_protocol"] = "equal-source-interval-f1/1.0"
    api.metrics.update(mixed_validation=mixed, validation_segment_macro_f1=0.6)
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    report = evaluation_report()
    report.update(
        primary_metric="equal_source_macro_f1",
        segment_macro_f1=0.72,
        mixed_interval_scores=mixed,
        experiment_count=5 if interval == "small" else 8,
        confidence_intervals={
            "confidence_level": 0.95,
            "equal_source_macro_f1_percentile_interval": [0.46, 0.81],
            "segment_macro_f1_percentile_interval": [0.58, 0.93],
        },
    )
    if interval == "legacy":
        del report["confidence_intervals"]["equal_source_macro_f1_percentile_interval"]
    elif interval != "available":
        report["confidence_intervals"]["equal_source_macro_f1_percentile_interval"] = None
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(f"**/evaluations/{EVALUATION_ID}/result", lambda route: route.fulfill(json=report))
    try:
        api.run["job"].update(state="running", stage="training", attempt=1)
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-selection-protocol")).to_be_visible()
        api.run["job"]["state"] = "succeeded"
        page.reload()
        expect(page.locator("#training-selection-protocol")).to_be_hidden()
        expect(page.locator("#training-score")).to_contain_text(
            "0.6 equal-source validation interval macro-F1"
        )
        quality = page.locator("#training-direction-quality")
        expect(quality.get_by_role("row", name="Simulator agreement", exact=False)).to_contain_text(
            "0.8"
        )
        expect(quality.get_by_role("row", name="Known direction", exact=False)).to_contain_text(
            "0.4"
        )
        expect(quality).to_contain_text("Pooled interval macro-F1: 0.72")
        summary = page.locator("#training-actions .evaluation-summary")
        for label, score in (
            ("Equal-source", "0.6"),
            ("Pooled", "0.72"),
            ("Exchange", "0.8"),
            ("Controlled drift", "0.4"),
        ):
            value = summary.get_by_text(label + " interval macro-F1", exact=True).locator("+ dd")
            expect(value).to_contain_text(score)
            if label == "Equal-source":
                if interval == "legacy":
                    expect(value.locator("small")).to_have_count(0)
                else:
                    message = {
                        "available": "95% CI · 0.46\u20130.81",
                        "small": "two experiments per source",
                        "unlabeled": "lacked labeled intervals",
                    }[interval]
                    expect(value.locator("small")).to_contain_text(message)
            elif label == "Pooled":
                expect(value.locator("small")).to_have_text("95% CI · 0.58\u20130.93")
    finally:
        page.close()


def test_routed_run_explains_the_blend_saved_with_its_weights(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"]["architecture_id"] = "routed-experts"
    router: dict[str, int | float | None] = {
        "calibration_instruments": 7,
        "trees": 96,
        "trees_with_splits": 0,
        "min_samples_leaf": 8,
        "constant_temporal_weight": 0.25,
    }
    api.metrics["history"]["selected_router"] = router
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        summary = page.locator("#training-router-summary")
        expect(summary).to_contain_text("25% TCN and 75% Segment MoE for every instrument")
        expect(summary).to_contain_text(
            "at least 16 labeled calibration instruments. This run had 7."
        )
        router.update(calibration_instruments=56)
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(summary).to_contain_text(
            "learned no splits from the 56 labeled calibration instruments"
        )
        router.update(trees_with_splits=77, constant_temporal_weight=None)
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(summary).to_have_text(
            "The saved router split the 56 labeled calibration instruments into groups "
            "in 77 of 96 trees."
        )
        del api.metrics["history"]["selected_router"]
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(summary).to_be_hidden()
    finally:
        page.close()


def test_failed_fit_displays_recorded_attempts_and_failure_reason(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["job"].update(state="failed", attempt=2)
    api.attempts = [
        {
            "attempt": attempt,
            "outcome": outcome,
            "ended_at": "2026-03-01T10:00:00Z",
            "failure": {"message": reason},
            "recorded_points": 2,
            "history": api.metrics["history"],
        }
        for attempt, outcome, reason in [
            (2, "failed", "Scratch limit reached."),
            (1, "retry", "Worker unavailable."),
        ]
    ]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/" + RUN_ID)
        expect(page.locator("#training-attempt-summary")).to_contain_text("Scratch limit reached")
        expect(page.locator("#training-charts figure").first).to_be_visible()
        page.get_by_label("Attempt history").select_option("1")
        expect(page.locator("#training-attempt-summary")).to_contain_text("Worker unavailable")
    finally:
        page.close()


def test_sparse_charts_align_and_all_values_are_keyboard_accessible_on_a_phone(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs.append(api.run)
    api.metrics["history"] = {
        "updates": [
            {
                "update": update,
                "training_loss": 0.0001034 / update,
                "validation_segment_macro_f1": 0.72 if update == 23 else None,
            }
            for update in range(1, 24)
        ]
    }
    page = browser.new_page(viewport={"width": 320, "height": 800})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN)
        page.get_by_role("link", name="Training", exact=True).click()
        loss = page.get_by_role("img", name="Training loss by update")
        validation = page.get_by_role("img", name="Validation interval macro-F1 by update")
        # Both curves must use the full update range, even with a single validation checkpoint.
        expect(validation.locator("[data-last]")).to_be_visible()
        last_loss = loss.locator(".training-point[data-last]").bounding_box()
        last_validation = validation.locator(".training-point[data-last]").bounding_box()
        assert last_loss and last_validation
        loss_x = last_loss["x"] + last_loss["width"] / 2
        validation_x = last_validation["x"] + last_validation["width"] / 2
        assert loss_x == pytest.approx(validation_x, abs=1)
        curve = loss.locator("polyline").bounding_box()
        assert curve and curve["width"] > 100
        label = loss.locator("text").first.bounding_box()
        assert label and label["height"] >= 11
        assert loss.evaluate("""svg => {
            const area = svg.getBoundingClientRect();
            return [...svg.querySelectorAll('text')].every(label => {
                const box = label.getBoundingClientRect();
                return box.left >= area.left && box.right <= area.right;
            });
        }""")
        expect(page.get_by_text("1 of 23 updates evaluated")).to_be_visible()
        page.locator('summary[aria-label="Validation interval macro-F1 values"]').press("Enter")
        scores = page.get_by_role("table", name="Validation interval macro-F1 by update")
        expect(scores.get_by_role("rowheader")).to_have_text(["23"])
        expect(scores.get_by_role("cell")).to_have_text(["0.72"])
        page.locator('summary[aria-label="Training loss values"]').press("Enter")
        losses = page.get_by_role("table", name="Training loss by update")
        expect(losses.get_by_role("row")).to_have_count(21)
        page.get_by_role("button", name="Next values").press("Enter")
        expect(page.get_by_role("button", name="Previous values")).to_be_focused()
        expect(losses.get_by_role("rowheader")).to_have_text(["21", "22", "23"])
        expect(scores.get_by_role("rowheader")).to_have_text(["23"])
        page.get_by_role("button", name="Previous values").press("Enter")
        expect(losses.get_by_role("rowheader").first).to_have_text("1")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


def test_saved_baseline_link_reopens_the_regularization_chart(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"]["architecture_id"] = "baseline"
    api.runs.append(api.run)
    api.metrics["history"] = {
        "candidates": [
            {"regularization": x, "validation_segment_macro_f1": y}
            for x, y in [(0.001, 0.2), (0.1, 0.72), (10, 0.5)]
        ],
    }
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        heading = page.get_by_role("heading", name="Baseline · development")
        expect(heading).to_be_visible()
        chart = page.get_by_role("img", name="Validation interval macro-F1 by regularization")
        expect(chart).to_be_visible()
        expect(chart.locator(".training-point")).to_have_count(2)
        best = chart.locator(".training-point[data-best]")
        latest = chart.locator(".training-point[data-last]")
        expect(best.locator("title")).to_contain_text("0.1")
        expect(latest.locator("title")).to_contain_text("10")
        assert float(best.get_attribute("cx").removesuffix("%")) == pytest.approx(50)
        assert float(latest.get_attribute("cx").removesuffix("%")) == pytest.approx(100)
        expect(chart.get_by_text("Regularization (log scale)", exact=True)).to_be_visible()
        expect(page.get_by_label("Training repeat")).to_be_hidden()
        expect(page.get_by_role("img", name="Training loss")).to_be_hidden()
        page.reload()
        expect(heading).to_be_visible()
        expect(chart).to_be_visible()
        page.get_by_role("link", name="New run", exact=True).click()
        expect(page.get_by_role("heading", name="New training run")).to_be_visible()
        page.go_back()
        expect(heading).to_be_visible()
        expect(chart).to_be_visible()
    finally:
        page.close()


def test_adaptive_single_validation_is_visible_while_running_and_after_completion(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"].update(
        architecture_id="adaptive",
        policy={"budget": "fit", "optimizer": "extra_trees", "seeds": [173]},
    )
    api.run["job"].update(state="running", stage="training", attempt=1)
    api.progress_kind = "fits"
    api.progress_rows = [
        {
            "seed": 173,
            "trees": 40,
            "max_depth": 12,
            "validation_segment_macro_f1": 0.75,
            "validation_interval_agreement": 0.61,
        }
    ]
    api.metrics.update(
        selected_seed=173, validation_segment_macro_f1=0.75, history={"fits": api.progress_rows}
    )
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        score = page.locator("#training-score")
        expected = (
            "0.75 validation interval macro-F1 · 40 trees · 0.61 validation interval agreement"
        )
        expect(score).to_have_text(expected)
        expect(page.locator("#training-charts")).to_be_empty()
        api.run["job"]["state"] = "succeeded"
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.locator("#training-state")).to_have_text("Complete")
        expect(score).to_have_text(expected)
        expect(page.locator("#training-charts")).to_be_empty()
    finally:
        page.close()


@pytest.mark.parametrize("supplemental", [False, True], ids=["training", "saved-weights"])
def test_forest_curve_uses_real_prefix_counts_and_keeps_the_full_model_score(
    browser: Any,
    supplemental: bool,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"].update(
        architecture_id="adaptive",
        policy={"budget": "fit", "optimizer": "extra_trees", "seeds": [173]},
    )
    points = [
        {"trees": trees, "validation_segment_macro_f1": score}
        for trees, score in [(1, 0.89), (5, 0.97), (40, 0.95)]
    ]
    fits = [{**row, "seed": 173, "max_depth": 12} for row in points]
    api.metrics.update(
        selected_seed=173,
        validation_segment_macro_f1=0.95,
        history={"fits": fits[-1:] if supplemental else fits},
    )
    page = browser.new_page(viewport={"width": 320, "height": 800}, locale="en-US")
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        if not supplemental:
            pause_workspace_clock(page)
            api.run["job"].update(state="running", stage="training", attempt=1)
            api.progress_kind = "fits"
            api.progress_rows = fits[:2]
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        chart = page.get_by_role("img", name="Validation interval macro-F1 by trees used")
        score = page.locator("#training-score")
        if supplemental:
            expect(score).to_contain_text("0.95")
            expect(chart).to_have_count(0)
            api.metrics["forest_validation_curve"] = {"points": points}
            page.evaluate("window.dispatchEvent(new Event('focus'))")
            expect(page.get_by_text("Measured from saved weights", exact=False)).to_be_visible()
        else:
            expect(score).to_contain_text("0.97 validation interval macro-F1 · 5 trees")
            expect(chart.locator("[data-last] title")).to_have_text("5 trees: 0.97")
            api.metrics["forest_validation_curve"] = {"points": points}
            api.run["job"]["state"] = "succeeded"
            page.clock.fast_forward(TRAINING_POLL_MS)
            expect(page.locator("#training-state")).to_have_text("Complete")
            expect(page.get_by_text("Measured from saved weights", exact=False)).to_have_count(0)
        expect(score).to_have_text("0.95 validation interval macro-F1 · 40 trees")
        selection = score.get_by_text("· 40 trees", exact=True)
        for width in (320, 360):
            page.set_viewport_size({"width": width, "height": 800})
            assert selection.evaluate("item => item.getClientRects().length") == 1
        expect(chart).to_have_count(1)
        expect(chart.locator(".training-point")).to_have_count(1)
        expect(chart.locator("[data-last] title")).to_have_text("40 trees: 0.95")
        expect(chart.locator("[data-best]")).to_have_count(0)
        expect(page.get_by_label("Training repeat")).to_be_hidden()
        inspect = page.get_by_role(
            "slider", name="Inspect validation interval macro-f1 by trees used"
        )
        inspect.press("Home")
        expect(inspect).to_have_attribute("aria-valuenow", "1")
        expect(page.locator(".training-chart-tooltip")).to_have_text("0.891 tree")
        inspect.press("ArrowRight")
        expect(inspect).to_have_attribute("aria-valuenow", "5")
        inspect.press("End")
        expect(inspect).to_have_attribute("aria-valuenow", "40")
        inspect.press("Escape")
        page.locator('summary[aria-label="Validation interval macro-F1 values"]').press("Enter")
        table = page.get_by_role("table", name="Validation interval macro-F1 by trees used")
        expect(table.get_by_role("rowheader")).to_have_text(["1", "5", "40"])
        expect(table.get_by_role("cell")).to_have_text(["0.89", "0.97", "0.95"])
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()
