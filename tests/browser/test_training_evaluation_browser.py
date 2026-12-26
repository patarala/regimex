"""Review validation intervals, retry evaluations and publish the selected model."""

from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import pytest
from support.browser import allow_late_response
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


def test_evaluation_progress_and_results_do_not_wait_for_the_default_model(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    evaluation = completed_run(EVALUATION_ID, "evaluation")
    evaluation["job"]["state"] = "queued"
    api.actions.append(evaluation)
    held: list[Any] = []
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/api/v1/models?*", lambda route: held.append(route))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        actions = page.locator("#training-actions")
        expect(actions).to_contain_text("Queued")
        evaluation["job"]["state"] = "running"
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(actions).to_contain_text("Running")
        assert not held
        assert "benchmarks" not in api.pages
        evaluation["job"]["state"] = "succeeded"
        with page.expect_request("**/api/v1/models?*"):
            page.clock.fast_forward(TRAINING_POLL_MS)
        expect(actions).to_contain_text("3 validation experiments")
        expect(page.get_by_role("button", name="Freeze this model")).to_be_enabled()
        expect(page.locator("#training-publish")).to_be_hidden()
        page.locator("#training-details-label").press("Enter")
        expect(page.locator("#training-delete-weights")).to_be_hidden()
        [catalog] = held
        api.dispatch(catalog)
        expect(page.get_by_role("button", name="Use as default")).to_be_enabled()
        assert api.pages.count("benchmarks") == api.pages.count("models") == 1
        assert not api.posts
    finally:
        page.close()


def test_misdirected_evaluations_do_not_enable_publication(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs.append(api.run)
    good = completed_run(EVALUATION_ID, "evaluation")
    api.actions.append(good)
    wrong = completed_run(EVALUATION_ID, "evaluation")
    wrong["job"]["model"] = {"model_version_id": "unrelated-model"}
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"**/training-runs/{RUN_ID}/actions?*",
        lambda route: route.fulfill(json={"items": [wrong]}),
        times=1,
    )
    try:
        page.goto(ORIGIN + "/training/" + RUN_ID)
        expect(page.locator("#training-notice")).to_contain_text("Refresh to try again.")
        publish = page.get_by_role("button", name="Use as default")
        expect(publish).to_be_hidden()
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(publish).to_be_enabled()
        assert api.posts == []
    finally:
        page.close()


def test_validation_and_publication_stay_locked_until_their_status_arrives(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs.append(api.run)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN)
        page.get_by_role("link", name="Training", exact=True).click()
        evaluate = page.get_by_role("button", name="Evaluate model")
        publish = page.get_by_role("button", name="Use as default")
        expect(evaluate).to_be_enabled()
        pattern = f"**/training-runs/{RUN_ID}/actions?*"
        held: list[Any] = []

        def hold_status(route: Any) -> None:
            held.append(route)

        for button, kind in [(evaluate, "evaluation"), (publish, "publication")]:
            page.route(pattern, hold_status)
            if kind == "publication":
                page.once("dialog", lambda dialog: dialog.accept())
            with page.expect_request(
                lambda request: urlsplit(request.url).path.endswith("/actions")
            ):
                button.click()
            # The mutation returned 202, and the follow-up status request is still pending.
            if kind == "evaluation":
                expect(evaluate).to_be_disabled()
            else:
                expect(evaluate).to_be_hidden()
                expect(publish).to_be_disabled()
            pending_action = {
                **api.actions[-1],
                "job": {**api.actions[-1]["job"], "state": "running"},
            }
            assert len(held) == 1
            page.unroute(pattern)
            held.pop().fulfill(json={"items": [*api.actions[:-1], pending_action]})
            expect(page.locator("#training-downstream")).to_contain_text("Running")
            expect(page.locator("#training-evaluate")).to_be_hidden()
            page.get_by_role("button", name="Refresh", exact=True).click()
            if kind == "evaluation":
                expect(publish).to_be_enabled()
            else:
                expect(page.get_by_text("New analyses use this model by default.")).to_be_visible()
        assert [path for path, _, _ in api.posts] == ["evaluations", "models/publish"]
    finally:
        page.close()


def test_evaluation_retries_without_resubmitting_and_ignores_old_responses(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs.append(api.run)
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    path = f"/api/v1/evaluations/{EVALUATION_ID}/result"
    requests: list[Any] = []

    def send_report(route: Any) -> None:
        requests.append(route)
        if len(requests) == 2:
            route.fulfill(status=503, json={"error": {"message": "Storage unavailable."}})
        elif len(requests) == 3:
            route.fulfill(json=evaluation_report())

    allow_late_response(page, "/result")
    page.route("**" + path, send_report)
    results = page.locator(".evaluation-result")
    try:
        with page.expect_request(lambda request: urlsplit(request.url).path == path):
            page.goto(ORIGIN + "/training/" + RUN_ID)
        expect(results.get_by_role("status")).to_have_text("Loading evaluation…")
        page.get_by_role("link", name="New run", exact=True).click()
        with page.expect_request(lambda request: urlsplit(request.url).path == path):
            page.go_back()
        expect(results.get_by_role("status")).to_have_text("Storage unavailable.")
        with page.expect_request_finished(lambda request: urlsplit(request.url).path == path):
            requests[0].fulfill(json=evaluation_report())
        expect(results.get_by_role("table", include_hidden=True)).to_have_count(0)
        expect(results.get_by_role("link", name="Download JSON")).to_be_visible()
        expect(page.locator("#training-evaluate")).to_be_hidden()
        with page.expect_request(lambda request: urlsplit(request.url).path == path):
            results.get_by_role("button", name="Retry loading").press("Enter")
        expect(results.get_by_role("table", name="Intervals by direction")).to_be_visible()
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_unsuccessful_evaluation_can_be_retried(browser: Any, state: str) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    attempt = completed_run(str(UUID(int=4)), "evaluation")
    attempt["job"]["state"] = state
    attempt["job"]["launch_source"] = {"channel": "api"}
    if state == "failed":
        attempt["job"]["failure"] = {"message": "Worker timed out."}
    api.actions.append(attempt)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        actions = page.locator("#training-actions")
        expect(actions).to_contain_text(state.capitalize())
        expect(actions).to_contain_text("Launch source: API")
        if state == "failed":
            expect(actions).to_contain_text("Worker timed out.")
        page.get_by_role("button", name="Retry evaluation").press("Enter")
        expect(actions.get_by_role("table", name="Intervals by direction")).to_be_visible()
        expect(page.locator("#training-evaluate")).to_be_hidden()
        expect(actions).not_to_contain_text(state.capitalize())
        assert [path for path, _, _ in api.posts] == ["evaluations"]
    finally:
        page.close()


def test_duplicate_evaluations_use_one_report_for_display_and_publication(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    # The actions API orders ties by descending ID.
    api.actions = [completed_run(str(UUID(int=i)), "evaluation") for i in (5, 4, 2)]
    api.actions[0]["job"]["state"] = "running"
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        actions = page.locator("#training-actions")
        expect(actions.get_by_role("table", name="Intervals by direction")).to_be_visible()
        expect(actions.locator("li")).to_have_count(1)
        expect(page.locator("#training-evaluate")).to_be_hidden()
        publish = page.get_by_role("button", name="Use as default")
        expect(publish).to_be_enabled()
        expect(page.get_by_role("button", name="Freeze this model")).to_be_enabled()
        page.locator("#training-details-label").press("Enter")
        remove = page.locator("#training-delete-weights")
        expect(remove).to_be_hidden()
        api.actions[0]["job"]["state"] = "failed"
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(remove).to_be_visible()
        expect(publish).to_be_enabled()
        page.once("dialog", lambda dialog: dialog.accept())
        publish.press("Enter")
        expect(page.get_by_text("New analyses use this model by default.")).to_be_visible()
        assert [path for path in api.pages if path.startswith("evaluations/")] == [
            f"evaluations/{EVALUATION_ID}/result"
        ]
        assert api.posts[0][1]["evaluation_run_id"] == EVALUATION_ID
    finally:
        page.close()


@pytest.mark.parametrize(
    ("experiment_count", "bounds", "point_defined", "interval_text"),
    [
        (3, None, True, None),
        (1, (None, None), True, None),
        (1, ([0.6, 0.6], [0.8, 0.8]), True, None),
        (3, ([0.7, 0.5], None), True, None),
        (3, ([0.5, 0.7], [0.0, 0.0]), False, "95% CI · 0.5\u20130.7"),
        (3, ([0.0, 0.0], None), True, "95% CI · 0\u20130"),
        (3, ([0.000001, 0.7], None), True, "95% CI · 1E-6\u20130.7"),
    ],
    ids=[
        "no-bootstrap",
        "null-bounds",
        "one-experiment",
        "reversed",
        "no-labeled-steps",
        "zero",
        "small-bound",
    ],
)
def test_evaluation_only_displays_intervals_for_defined_scores(
    browser: Any,
    experiment_count: int,
    bounds: tuple[list[float] | None, list[float] | None] | None,
    point_defined: bool,
    interval_text: str | None,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    report = evaluation_report()
    report["experiment_count"] = experiment_count
    report["point_metrics"]["defined"] = point_defined
    if not point_defined:
        report["point_macro_f1"] = 0.0
    if bounds is not None:
        if bounds[0] == [0, 0]:
            report["segment_macro_f1"] = 0
        report["confidence_intervals"] = {
            "confidence_level": 0.95,
            "repetitions": 1000,
            "experiment_count": report["experiment_count"],
            "segment_macro_f1_percentile_interval": bounds[0],
            "point_macro_f1_percentile_interval": bounds[1],
        }
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(f"**/evaluations/{EVALUATION_ID}/result", lambda route: route.fulfill(json=report))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        scores = page.locator("#training-actions .evaluation-summary")
        segment = scores.get_by_text("Interval macro-F1", exact=True).locator("+ dd")
        point = scores.get_by_text("Per-step macro-F1", exact=True).locator("+ dd")
        expect(point).to_have_text("0.8" if point_defined else "No labeled steps")
        if interval_text is None:
            expect(segment).to_have_text("0.6")
        else:
            expect(segment.locator(".evaluation-score-interval")).to_have_text(interval_text)
        expect(point.locator(".evaluation-score-interval")).to_have_count(0)
    finally:
        page.close()


def test_narrow_evaluation_interval_retains_distinct_endpoints(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    report = evaluation_report()
    report["confidence_intervals"] = {
        "confidence_level": 0.95,
        "experiment_count": 3,
        "segment_macro_f1_percentile_interval": [0.600001, 0.600002],
    }
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(f"**/evaluations/{EVALUATION_ID}/result", lambda r: r.fulfill(json=report))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator(".evaluation-score-interval")).to_contain_text(
            "0.600001\N{EN DASH}0.600002"
        )
    finally:
        page.close()


def test_inspect_a_missed_validation_interval_on_its_price_grid(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    report = evaluation_report()
    report["strict_segment_metrics"] = {"iou_threshold": 0.75, "macro_f1": 0.25}
    report["interval_agreement"] = {
        "defined": True,
        "macro": 0.48,
        "per_class": {"sideways": 0.25, "growth": 0.69, "decline": 0.50},
    }
    report["validation_examples"] = {
        "sideways": {
            "experiment_id": "validation-003",
            "instrument_id": "BTC/USD",
            "price_unit": "USD / BTC",
            "missed_start": 2,
            "missed_stop": 5,
            "window_start": 1,
            "prices": [101.0, 102.0, None, 102.0, 103.0],
            "reference": [
                {"start": 0, "stop": 2, "label": "growth"},
                {"start": 2, "stop": 5, "label": "sideways"},
                {"start": 5, "stop": 8, "label": "growth"},
            ],
            "prediction": [{"start": 0, "stop": 8, "label": "growth"}],
        }
    }
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(f"**/evaluations/{EVALUATION_ID}/result", lambda route: route.fulfill(json=report))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        scores = page.locator("#training-actions .evaluation-summary")
        expect(scores.locator("dt")).to_have_text(
            [
                "Interval macro-F1 · 50% overlap",
                "Interval macro-F1 · 75% overlap",
                "Interval agreement",
                "Per-step macro-F1",
            ]
        )
        expect(scores.locator("dd")).to_have_text(
            [
                "0.6",
                "0.25",
                "0.48Partial credit for overlap. Missed and extra intervals score zero.",
                "0.8",
            ]
        )
        overlap_row = page.get_by_role("row", name="Interval agreement 0.25 0.69 0.5")
        expect(overlap_row).to_be_visible()
        button = page.get_by_role("button", name="Inspect a missed sideways interval (1 missed)")
        button.press("Enter")
        expect(button).to_have_attribute("aria-expanded", "true")
        figure = page.locator("figure.validation-example")
        expect(figure.locator("figcaption")).to_have_text(
            "BTC/USD · Missed sideways interval [2, 5)"
        )
        # Two separate lines leave the unknown price at step 3 as a gap.
        path = (
            figure.locator(".validation-example-grid svg").first.locator("path").get_attribute("d")
        )
        assert path and path.count("M") == 2
        figure.get_by_text("Price at a step").click()
        step = figure.get_by_role("spinbutton", name="Step")
        expect(step).to_have_value("2")
        expect(figure.locator("output")).to_have_text("102 USD / BTC")
        step.fill("3")
        expect(figure.locator("output")).to_have_text("Unavailable")
        step.fill("6")
        expect(figure.locator("output")).to_have_text("Choose a step from 1 to 5.")
        figure.get_by_text("Interval boundaries").click()
        expect(figure).to_contain_text("Prediction · Growth [0, 8)")
        expect(figure).to_contain_text(
            "Auto labels · Growth [0, 2), Sideways [2, 5), Growth [5, 8)"
        )
        button.click()
        expect(figure).to_have_count(0)
    finally:
        page.close()


def test_evaluation_fields_preserve_saved_digits_and_near_perfect_scores(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    report = evaluation_report()
    report.update(segment_macro_f1=0.9999999, provenance_counter=9007199254740993, offset=-0.0)
    page = browser.new_page(locale="en-US")
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(f"**/evaluations/{EVALUATION_ID}/result", lambda route: route.fulfill(json=report))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        result = page.locator("#training-actions")
        expect(result.get_by_text("Interval macro-F1", exact=True).locator("+ dd")).to_have_text(
            "0.9999999"
        )
        result.get_by_text("All fields", exact=True).click()
        expect(result.locator("pre")).to_contain_text('"provenance_counter": 9007199254740993')
        expect(result.locator("pre")).to_contain_text('"offset": -0.0')
    finally:
        page.close()


def test_leaving_a_training_run_aborts_its_pending_evaluation_download(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs.append(api.run)
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.add_init_script("""(() => {
        const original = window.fetch;
        window.fetch = function(path, options) {
            if (String(path).endsWith("/result")) {
                window.evaluationSignal = options.signal;
                return new Promise((resolve, reject) => {
                    options.signal.addEventListener("abort", () => reject(options.signal.reason));
                });
            }
            return original.apply(this, arguments);
        };
    })();""")
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.get_by_text("Loading evaluation…", exact=True)).to_be_visible()
        page.get_by_role("link", name="New run", exact=True).click()
        expect(page.get_by_role("heading", name="New training run")).to_be_visible()
        assert page.evaluate("window.evaluationSignal.aborted")
    finally:
        page.close()


def test_unconfirmed_evaluation_keeps_its_request_key(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    keys: list[str] = []

    def queue(route: Any) -> None:
        keys.append(route.request.headers["idempotency-key"])
        if len(keys) == 1:
            route.fulfill(json=completed_run(EVALUATION_ID, "publication"))
        elif len(keys) == 2:
            result = completed_run(EVALUATION_ID, "evaluation")
            result["job"]["operation_id"] = RUN_ID
            route.fulfill(json=result)
        else:
            api.post(route, "evaluations")

    page.route("**/api/v1/evaluations", queue)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        evaluate = page.get_by_role("button", name="Evaluate model")
        evaluate.click()
        expect(page.locator("#training-notice")).to_contain_text("did not confirm")
        evaluate.click()
        expect(page.locator("#training-notice")).to_contain_text("did not confirm")
        evaluate.click()
        expect(page.locator("#training-actions table")).to_be_visible()
        assert len(keys) == 3 and len(set(keys)) == 1
    finally:
        page.close()
