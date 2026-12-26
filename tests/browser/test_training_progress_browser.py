"""Follow training and cancellation across visibility, access and connectivity changes."""

from typing import Any
from uuid import UUID

import pytest
from support.browser import allow_late_response
from support.browser import browser as browser
from support.workspace import (
    CANDIDATE,
    EVALUATION_ID,
    ORIGIN,
    POLICY,
    RUN_ID,
    TRAINING_POLL_MS,
    TrainingAPI,
    completed_run,
    pause_workspace_clock,
)


def test_slow_training_metrics_leave_evaluation_polling_running(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"].pop("benchmark_selection_id")
    evaluation = completed_run(EVALUATION_ID, "evaluation")
    evaluation["job"]["state"] = "running"
    api.actions.append(evaluation)
    held: list[Any] = []
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    path = f"training-runs/{RUN_ID}"
    page.route(f"**/{path}/metrics", lambda route: held.append(route))
    try:
        with page.expect_request(f"**/{path}/metrics"):
            page.goto(f"{ORIGIN}/training/{RUN_ID}")
        actions = page.locator("#training-actions")
        expect(actions).to_contain_text("Running")
        evaluation["job"]["state"] = "succeeded"
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(actions).to_contain_text("3 validation experiments")
        publish = page.get_by_role("button", name="Use as default")
        expect(publish).to_be_enabled()
        publish.focus()
        assert api.pages.count(path + "/actions") == 2
        # The poll must neither restart the slow read nor invalidate its eventual response.
        [request] = held
        request.fulfill(json=api.metrics)
        expect(page.locator("#training-score")).to_contain_text("0.72")
        expect(publish).to_be_focused()
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize("arrival", ["hidden", "focus", "checking", "denied"])
def test_slow_training_metrics_wait_for_access_on_return(browser: Any, arrival: str) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"].pop("benchmark_selection_id")
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    path = f"**/training-runs/{RUN_ID}"
    metrics: list[Any] = []
    checks: list[Any] = []
    page.route(path + "/metrics", lambda route: metrics.append(route))
    try:
        with page.expect_request(path + "/metrics"):
            page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.get_by_role("button", name="Evaluate model")).to_be_visible()
        score = page.locator("#training-score")
        download = page.locator("#training-metric-data")
        # A first return must not cancel the original read, even if it is still
        # pending when the user switches windows a second time.
        with page.expect_response(path + "/actions?*"):
            page.evaluate("window.dispatchEvent(new Event('focus'))")
            page.clock.fast_forward(100)
        page.route(path + "/actions?*", lambda route: checks.append(route))
        if arrival == "hidden":
            page.evaluate("""() => {
                Object.defineProperty(document, 'hidden', {value: true, configurable: true});
                document.dispatchEvent(new Event('visibilitychange'));
            }""")
        else:
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        if arrival in {"checking", "denied"}:
            with page.expect_request(path + "/actions?*"):
                page.clock.fast_forward(100)
        [request] = metrics
        with page.expect_request_finished(lambda request: request.url.endswith("/metrics")):
            request.fulfill(json=api.metrics)
        expect(score).to_have_text("")
        assert download.get_attribute("href") is None
        if arrival == "hidden":
            page.evaluate("""() => {
                delete document.hidden;
                document.dispatchEvent(new Event('visibilitychange'));
            }""")
        if arrival in {"hidden", "focus"}:
            with page.expect_request(path + "/actions?*"):
                page.clock.fast_forward(100)
        expect(score).to_have_text("")
        [check] = checks
        if arrival == "denied":
            check.fulfill(status=403, json={"error": {"message": "Access changed"}})
            expect(page.locator("#training-notice")).to_have_text("Access changed")
            expect(score).to_have_text("")
            assert download.get_attribute("href") is None
        else:
            api.dispatch(check)
            expect(score).to_contain_text("0.72")
            expect(download).to_be_visible()
        assert len(metrics) == 1
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize("change", ["run", "account"])
def test_slow_training_metrics_cannot_follow_a_change_of_run_or_account(
    browser: Any, change: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    other_id = str(UUID(int=81))
    api.runs = [api.run, completed_run(other_id, "training")]
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    held: list[Any] = []
    path = "**/training-runs/*/metrics"
    page.route(path, lambda route: held.append(route))
    try:
        with page.expect_request(path):
            page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.get_by_role("button", name="Evaluate model")).to_be_visible()
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        # The old response has already arrived when the selection changes.
        with page.expect_request_finished(lambda request: request.url.endswith("/metrics")):
            held.pop().fulfill(json=api.metrics)
        score = page.locator("#training-score")
        expect(score).to_have_text("")
        with page.expect_request(path):
            if change == "run":
                page.locator(f'a[data-run-id="{other_id}"]').click()
            else:
                page.route(
                    "**/api/v1/session*",
                    lambda route: route.fulfill(
                        json={
                            "principal": {"owner_id": "new-owner", "role": "admin"},
                            "csrf_token": "new",
                        }
                    ),
                )
                page.evaluate("""window.dispatchEvent(new StorageEvent("storage", {
                    key: "regimex.session-change",
                }))""")
                expect(page.locator("#owner")).to_have_text("new-owner")
        expect(score).to_have_text("")
        assert page.locator("#training-metric-data").get_attribute("href") is None
        [current] = held
        current.fulfill(json={**api.metrics, "validation_segment_macro_f1": 0.41})
        expect(score).to_contain_text("0.41")
    finally:
        page.close()


@pytest.mark.parametrize("denied", ["", "/actions?*"], ids=["detail", "actions"])
def test_access_loss_during_polling_discards_late_training_metrics(
    browser: Any, denied: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"].pop("benchmark_selection_id")
    evaluation = completed_run(EVALUATION_ID, "evaluation")
    evaluation["job"]["state"] = "running"
    api.actions.append(evaluation)
    held: list[Any] = []
    page = browser.new_page()
    pause_workspace_clock(page)
    allow_late_response(page, "/metrics")
    page.route(ORIGIN + "/**", api.dispatch)
    path = f"**/training-runs/{RUN_ID}"
    page.route(path + "/metrics", lambda route: held.append(route))
    try:
        with page.expect_request(path + "/metrics"):
            page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-actions")).to_contain_text("Running")
        page.route(
            path + denied,
            lambda route: route.fulfill(status=403, json={"error": {"message": "Access changed"}}),
        )
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(page.locator("#training-notice")).to_have_text("Access changed")
        expect(page.locator("#training-detail")).to_be_hidden()
        assert page.evaluate("window.lateRequestSignal.aborted")
        with page.expect_request_finished(lambda request: request.url.endswith("/metrics")):
            held.pop().fulfill(json=api.metrics)
        expect(page.locator("#training-score")).to_have_text("")
        assert page.locator("#training-metric-data").get_attribute("href") is None
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize(("status", "wait_ms"), [(408, TRAINING_POLL_MS), (503, 7000)])
def test_training_metrics_retry_an_interrupted_read(
    browser: Any, status: int, wait_ms: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    path = f"training-runs/{RUN_ID}"
    page.route(
        f"**/{path}/metrics",
        lambda route: route.fulfill(
            status=status,
            headers={"Retry-After": "7"} if status == 503 else {},
            json={"error": {"message": "Metrics interrupted."}},
        ),
        times=1,
    )
    try:
        page.goto(ORIGIN + f"/training/{RUN_ID}")
        notice = page.locator("#training-metric-error")
        expect(notice).to_contain_text("Metrics interrupted.")
        expect(page.get_by_role("button", name="Evaluate model")).to_be_enabled()
        expect(page.locator("#training-sync")).to_be_hidden()
        reads = {
            endpoint: api.pages.count(endpoint) for endpoint in (path, path + "/actions", "models")
        }
        page.clock.fast_forward(wait_ms - 1)
        assert path + "/metrics" not in api.pages
        page.clock.fast_forward(1)
        expect(page.get_by_role("link", name="Download metric data")).to_be_visible()
        expect(notice).to_be_hidden()
        assert api.pages.count(path + "/metrics") == 1
        assert all(api.pages.count(endpoint) == count for endpoint, count in reads.items())
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize("model_id", [None, "another-model"])
def test_conflicting_metrics_clear_the_chart_until_an_explicit_refresh(
    browser: Any, model_id: str | None
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    path = f"training-runs/{RUN_ID}/metrics"
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        download = page.get_by_role("link", name="Download metric data")
        expect(download).to_be_visible()
        api.metrics["model_version_id"] = model_id
        page.locator("#training-refresh").click()
        notice = page.locator("#training-metric-error")
        expect(notice).to_contain_text("do not identify this model")
        expect(notice).not_to_contain_text("Retrying automatically")
        expect(download).to_be_hidden()
        expect(page.locator("#training-charts")).to_be_hidden()
        assert page.locator("#training-metric-data").get_attribute("href") is None
        page.clock.fast_forward(30000)
        assert api.pages.count(path) == 2

        api.metrics["model_version_id"] = CANDIDATE
        page.locator("#training-refresh").click()
        expect(download).to_be_visible()
        expect(notice).to_be_hidden()
        assert api.pages.count(path) == 3
    finally:
        page.close()


def test_cancelling_running_training_updates_the_selected_run(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["job"].update(state="running", stage="training", attempt=1, max_attempts=2)
    api.runs.append(api.run)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN)
        page.get_by_role("link", name="Training", exact=True).click()
        cancel = page.get_by_role("button", name="Cancel training")
        cancel.click()
        expect(page.locator("#training-state")).to_have_text("Cancelled")
        expect(cancel).to_be_hidden()
        expect(page.locator("#training-metrics")).to_be_hidden()
        assert api.cancellations == [f"jobs/{RUN_ID}/cancel"]
    finally:
        page.close()


def test_metrics_appear_when_training_finishes_and_seed_changes_stay_local(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["job"].update(state="queued", stage="queued", attempt=0, max_attempts=2)
    api.runs.append(api.run)
    metrics_path = f"training-runs/{RUN_ID}/metrics"
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    navigations: list[str] = []
    page.on("domcontentloaded", lambda: navigations.append(page.url))
    try:
        page.goto(ORIGIN)
        page.get_by_role("link", name="Training", exact=True).click()
        state = page.locator("#training-state")
        expect(state).to_have_text("Queued")
        expect(page.get_by_role("heading", name="Training metrics")).to_be_hidden()
        assert metrics_path not in api.pages

        api.run["job"].update(state="running", stage="training", attempt=1)
        run_path = f"training-runs/{RUN_ID}"
        initial_reads = api.pages.count(run_path)
        page.clock.fast_forward(TRAINING_POLL_MS - 1)
        expect(state).to_have_text("Queued")
        assert api.pages.count(run_path) == initial_reads
        page.clock.fast_forward(1)
        expect(state).to_have_text("Running")
        assert api.pages.count(run_path) == initial_reads + 1
        assert metrics_path not in api.pages

        page.route(
            f"**/{metrics_path}",
            lambda route: route.fulfill(status=503, json={"detail": "temporarily unavailable"}),
            times=1,
        )
        api.run["job"]["state"] = "succeeded"
        loss = page.get_by_role("img", name="Training loss by epoch")
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(page.locator("#training-metric-error")).to_contain_text("Retrying automatically")
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(loss).to_be_visible()
        expect(loss.locator("circle title")).to_have_text("Epoch 1: 0.56")
        page.locator('summary[aria-label="Training loss values"]').press("Enter")
        page.get_by_label("Training repeat").select_option("11")
        expect(loss.locator("circle title")).to_have_text("Epoch 1: 0.91")
        table = page.get_by_role("table", name="Training loss by epoch")
        expect(table.get_by_role("cell")).to_have_text("0.91")
        expect(
            page.get_by_role("table", name="Validation interval macro-F1 by epoch")
        ).to_be_hidden()
        expect(page.locator("#training-score")).to_contain_text("seed 23")
        assert api.pages.count(metrics_path) == 1
        assert len(navigations) == 1
    finally:
        page.close()


def test_training_repeat_explains_early_stopping_live_and_after_completion(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"]["policy"] = {**POLICY, "epochs": 3, "patience": 1, "validation_interval": 1}
    api.run["job"].update(state="running", stage="training", attempt=1)
    first = {"seed": 11, "epoch": 1, "training_loss": 0.4, "validation_segment_macro_f1": 0.6}
    api.progress_rows = [first]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        ending = page.locator("#training-repeat-end")
        expect(page.get_by_role("img", name="Training loss by epoch")).to_be_visible()
        expect(ending).to_be_hidden()
        api.progress_rows.append(
            {**first, "epoch": 2, "stop_reason": "early_stopping", "best_step": 1}
        )
        refresh = page.get_by_role("button", name="Refresh", exact=True)
        refresh.click()
        expect(ending).to_contain_text("Stopped early at epoch 2 of 3")
        expect(ending).to_contain_text("Interval macro-F1 did not improve for 1 validation check.")
        expect(ending).to_contain_text("Best validation score at epoch 1.")
        expect(page.locator("#training-state")).to_have_text("Running")

        # Published TCN histories omit live-only messages, including existing bundles.
        api.metrics["history"] = {
            "epochs": [
                first,
                {**first, "epoch": 2},
                *[
                    {
                        **first,
                        "seed": 23,
                        "epoch": epoch,
                        "validation_segment_macro_f1": 0.6 + 0.02 * epoch,
                    }
                    for epoch in range(1, 4)
                ],
            ]
        }
        api.metrics["repeat_outcomes"] = [
            {"seed": 11, "step": 2, "reason": "early_stopping", "best_step": 1},
            {"seed": 23, "step": 3, "reason": "epoch_limit"},
        ]
        api.run["job"]["state"] = "succeeded"
        refresh.click()
        expect(page.locator("#training-state")).to_have_text("Complete")
        expect(ending).to_have_text("Completed all 3 epochs.")
        page.get_by_label("Training repeat").select_option("11")
        expect(ending).to_contain_text("Stopped early at epoch 2 of 3")
        expect(ending).to_contain_text("Best validation score at epoch 1.")

        # A plugin can report repeat outcomes even when it uses a different chart format.
        api.metrics["history"] = {"custom": []}
        page.reload()
        expect(ending).to_have_text("Completed all 3 epochs.")
        page.get_by_label("Training repeat").select_option("11")
        expect(ending).to_contain_text("Best validation score at epoch 1.")
    finally:
        page.close()


def test_hidden_training_tab_waits_to_read_new_measurements(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["job"].update(state="running", stage="training", attempt=1)
    api.progress_rows = [{"epoch": 1, "training_loss": 0.8}]
    path = f"training-runs/{RUN_ID}"
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.clock.install()
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        latest = page.get_by_role("img", name="Training loss by epoch").locator("[data-last] title")
        expect(latest).to_have_text("Epoch 1: 0.8")

        page.evaluate("""() => {
            Object.defineProperty(document, 'hidden', {value: true, configurable: true});
            document.dispatchEvent(new Event('visibilitychange'));
        }""")
        before = (api.pages.count(path), api.pages.count(path + "/progress"))
        api.progress_rows.append({"epoch": 2, "training_loss": 0.6})
        page.clock.fast_forward(30_000)
        page.wait_for_load_state("networkidle")
        assert (api.pages.count(path), api.pages.count(path + "/progress")) == before

        with page.expect_response(lambda r: "/progress?attempt=1&after=1" in r.url):
            page.evaluate("""() => {
                delete document.hidden;
                document.dispatchEvent(new Event('visibilitychange'));
            }""")
            page.clock.fast_forward(100)
        expect(latest).to_have_text("Epoch 2: 0.6")
    finally:
        page.close()


def test_live_updates_preserve_the_selected_repeat_and_open_table(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["job"].update(state="running", stage="training", attempt=1)
    api.progress_kind = "updates"
    api.progress_page_size = 10

    def point(seed: int, update: int) -> dict[str, Any]:
        return {
            "seed": seed,
            "update": update,
            "training_loss": 1 / update,
            "validation_segment_macro_f1": 0.0 if update == 20 else None,
        }

    api.progress_rows = [point(11, update) for update in range(1, 22)]
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.get_by_text("1 of 21 updates evaluated")).to_be_visible()
        expect(page.locator("#training-score")).to_be_hidden()
        expect(page.get_by_role("link", name="Download metric data")).to_be_hidden()
        loss = page.get_by_role("img", name="Training loss by update")
        page.locator('summary[aria-label="Training loss values"]').press("Enter")
        page.get_by_role("button", name="Next values").press("Enter")
        previous = page.get_by_role("button", name="Previous values")
        expect(previous).to_be_focused()
        table = page.get_by_role("table", name="Training loss by update")
        expect(table.get_by_role("rowheader")).to_have_text(["21"])
        existing_value = table.get_by_role("rowheader").first.element_handle()

        api.progress_rows.append(point(11, 22))
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(table.get_by_role("rowheader")).to_have_text(["21", "22"])
        assert existing_value and existing_value.evaluate("node => node.isConnected")
        expect(previous).to_be_focused()
        expect(
            page.get_by_role("img", name="Validation interval macro-F1 by update").locator(
                "circle title"
            )
        ).to_have_text("Update 20: 0")

        api.progress_rows.append(point(23, 1))
        repeat = page.get_by_label("Training repeat")
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(repeat).to_have_value("23")
        repeat.select_option("11")
        expect(table.get_by_role("rowheader").first).to_have_text("1")
        svg = loss.element_handle()
        assert svg
        api.progress_rows.append(point(23, 2))
        refresh = page.get_by_role("button", name="Refresh", exact=True)
        with page.expect_response(lambda r: "/progress?" in r.url):
            refresh.click()
        with page.expect_response(lambda r: "after=24" in r.url):
            refresh.click()
        expect(repeat).to_have_value("11")
        assert svg.evaluate("node => node.isConnected")

        api.metrics["history"] = {"updates": api.progress_rows}
        api.run["job"]["state"] = "succeeded"
        refresh.click()
        expect(page.locator("#training-score")).to_have_text(
            "0.72 validation interval macro-F1 · seed 23"
        )
        expect(repeat).to_have_value("11")
        expect(table).to_be_visible()
        expect(page.get_by_role("link", name="Download metric data")).to_be_visible()
    finally:
        page.close()


def test_live_candidate_chart_recovers_from_errors_and_ignores_a_stale_attempt(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["job"].update(state="running", stage="training", attempt=1, max_attempts=2)
    api.run["training"]["architecture_id"] = "baseline"
    api.progress_kind = "candidates"
    api.progress_rows = [{"regularization": 1.0, "validation_segment_macro_f1": 0.5}]
    page = browser.new_page()
    pause_workspace_clock(page)
    page.route(ORIGIN + "/**", api.dispatch)
    progress_url = f"**/training-runs/{RUN_ID}/progress?*"
    page.route(progress_url, lambda route: route.fulfill(status=503, json={}), times=1)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-progress-notice")).to_be_visible()
        chart = page.get_by_role("img", name="Validation interval macro-F1 by regularization")
        page.clock.fast_forward(TRAINING_POLL_MS)
        expect(chart.locator("circle title")).to_have_text("Regularization 1: 0.5")
        expect(page.locator("#training-progress-notice")).to_be_hidden()
        held: list[Any] = []
        page.route(progress_url, lambda route: held.append(route), times=1)
        refresh = page.get_by_role("button", name="Refresh", exact=True)
        with page.expect_request(lambda req: "/progress?" in req.url):
            refresh.click()
        api.run["job"].update(state="queued", stage="retry_wait")
        refresh.click()
        expect(chart).to_be_hidden()
        api.run["job"].update(state="running", stage="training", attempt=2)
        api.progress_rows = [{"regularization": 0.1, "validation_segment_macro_f1": 0.8}]
        refresh.click()
        expect(chart.locator("circle title")).to_have_text("Regularization 0.1: 0.8")
        assert len(held) == 1
        held[0].fulfill(
            json={
                "attempt": 1,
                "cursor": 2,
                "has_more": False,
                "history": {
                    "candidates": [{"regularization": 10, "validation_segment_macro_f1": 0.9}]
                },
            }
        )
        expect(chart.locator("circle title")).to_have_text("Regularization 0.1: 0.8")
        api.run["job"]["state"] = "cancelled"
        refresh.click()
        expect(page.locator("#training-metrics")).to_be_hidden()
    finally:
        page.close()
