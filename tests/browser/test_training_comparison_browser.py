"""Repeat and compare training runs from the shipped workspace."""

from copy import deepcopy
from typing import Any
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import ORIGIN, POLICY, RUN_ID, TrainingAPI

from regimex.directions import DEFAULT_ANALYSIS_PROFILE

OTHER_ID = str(UUID(int=15))


@pytest.mark.parametrize(
    "closed", [False, True], ids=["original-reservation", "closed-reservation"]
)
def test_copy_training_into_an_editable_draft(browser: Any, closed: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = "Morning"
    source = api.run["training"]
    source.update(
        parameters={"sequence_key": 9007199254740993},
        training_runtime={"threads": 2},
        inference_runtime={"max_batch_size": 8},
        analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
    )
    if closed:
        api.benchmarks["development"] = ["replacement"]
        source["analysis_profile_id"] = "direction-32/2.1"
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        "**/training-options/benchmarks?*",
        lambda route: route.fulfill(
            json={
                "benchmark_ids": api.benchmarks["development"],
                "analysis_profile_id": DEFAULT_ANALYSIS_PROFILE,
            }
        ),
    )
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        page.get_by_text("Run details and settings", exact=True).click()
        expect(page.locator("#training-facts")).to_contain_text(source["analysis_profile_id"])
        settings = page.locator("#training-settings")
        expect(settings).to_contain_text("9007199254740993")
        expect(settings).to_contain_text('"architecture_id": "tcn"')
        expect(settings).not_to_contain_text("model_version_id")
        held: list[Any] = []
        page.route("**/training-options/benchmarks?*", lambda r: held.append(r), times=1)
        with page.expect_request("**/training-options/benchmarks?*"):
            page.get_by_role("button", name="Reuse settings").click()
        expect(page).to_have_url(f"{ORIGIN}/training/new")
        name = page.get_by_role("textbox", name="Run name (optional)")
        expect(name).to_be_disabled()
        expect(page.get_by_label("Development dataset")).to_be_disabled()
        held.pop().fallback()
        expect(name).to_have_value("Morning")
        benchmark = page.get_by_label("Reserved benchmark", exact=True)
        start = page.get_by_role("button", name="Start training")
        if closed:
            expect(start).to_be_disabled()
            expect(benchmark).to_have_value("")
            expect(page.locator("#training-prerequisite")).to_contain_text("Choose the missing")
            benchmark.select_option("replacement")
        expect(start).to_be_enabled()
        page.go_back()
        expect(page.locator("#training-detail-title")).to_have_text("Morning")
        page.go_forward()
        expect(benchmark).to_have_value("replacement" if closed else "selection-v1")
        name.fill("Afternoon")
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.get_by_label("Run configuration (JSON)")
        assert "9007199254740993" in editor.input_value()
        assert not api.posts
        start.click()
        expect(page.locator("#training-detail-title")).to_have_text("Afternoon")
        [(path, submitted, _)] = api.posts
        assert path == "training-runs"
        assert submitted["parameters"] == {"sequence_key": 9007199254740993}
        assert submitted["policy"] == source["policy"]
        assert submitted["training_runtime"] == {"threads": 2}
        assert submitted["inference_runtime"] == {"max_batch_size": 8}
        assert submitted["benchmark_selection_id"] == ("replacement" if closed else "selection-v1")
        assert submitted["analysis_profile_id"] == DEFAULT_ANALYSIS_PROFILE
        assert "model_version_id" not in submitted
    finally:
        page.close()


@pytest.mark.parametrize("matched", [True, False], ids=["matched-profiles", "different-profiles"])
def test_compare_two_finished_runs_from_history_and_bookmark(browser: Any, matched: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = "Control"
    api.run["trainable_parameters"] = 35011
    api.run["statistics"] = {"elapsed_seconds": 90, "fit_seconds": 80}
    api.run["training"].update(
        architecture_id="persistence",
        policy={**POLICY, "seeds": [11]},
        build_id="regimex-0.9.0",
        analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
        parameters={"hash": 9007199254740992},
    )
    challenger = deepcopy(api.run)
    challenger.update(run_id=OTHER_ID, display_name="Candidate", trainable_parameters=77091)
    challenger["training"]["architecture_id"] = "segment-moe"
    challenger["training"]["build_id"] = "regimex-0.10.0"
    challenger["training"]["parameters"]["hash"] = 9007199254740993
    if matched:
        api.run["output"] = {
            "versions": {"feature_version": "segment-moe/1.6", "build_id": "regimex-0.9.1"}
        }
    challenger["output"] = {
        "validation_segment_macro_f1": 0.745,
        "versions": {"feature_version": "segment-moe/1.7", "build_id": "regimex-0.10.0"},
    }
    if not matched:
        challenger["training"]["analysis_profile_id"] = "direction-32/2.1"
    api.runs = [api.run, challenger]
    calls: list[str] = []
    page = browser.new_page(
        viewport={"width": 320, "height": 720}, locale="en-US", timezone_id="UTC"
    )
    page.route(ORIGIN + "/**", api.dispatch)

    def score(route: Any) -> None:
        calls.append(route.request.url)
        route.fulfill(json={"model_version_id": "control", "validation_segment_macro_f1": 0.625})

    page.route("**/validation-score", score)
    if matched:
        page.route(
            "**/validation-comparison?*",
            lambda route: route.fulfill(
                json={
                    "status": "available",
                    "delta": 0.12,
                    "scores": [0.625, 0.745],
                    "experiment_count": 24,
                    "percentile_interval": [-0.012, 0.218],
                }
            ),
        )
    try:
        page.goto(f"{ORIGIN}/training/new")
        page.get_by_role("button", name="Run history", exact=True).click()
        page.get_by_role("button", name="Select runs").click()
        compare = page.get_by_role("button", name="Compare", exact=True)
        expect(compare).to_be_disabled()
        page.get_by_role("checkbox", name="Select Control").check()
        page.get_by_role("checkbox", name="Select Candidate").check()
        compare.click()
        url = f"{ORIGIN}/training/compare?left={RUN_ID}&right={OTHER_ID}"
        expect(page).to_have_url(url)
        expect(page.get_by_role("heading", name="Compare runs")).to_be_focused()
        results = page.get_by_role("table", name="Run results")
        profiles = results.get_by_role("row", name="Analysis profile").get_by_role("cell")
        expect(profiles).to_have_text(
            [DEFAULT_ANALYSIS_PROFILE, DEFAULT_ANALYSIS_PROFILE if matched else "direction-32/2.1"]
        )
        expect(results.get_by_role("row", name="Architecture").get_by_role("cell")).to_have_text(
            ["Segment MoE", "Segment MoE"]
        )
        expect(results.get_by_role("row", name="Feature set").get_by_role("cell")).to_have_text(
            ["segment-moe/1.6" if matched else "—", "segment-moe/1.7"]
        )
        expect(results.get_by_role("row", name="Training build").get_by_role("cell")).to_have_text(
            ["regimex-0.9.1" if matched else "—", "regimex-0.10.0"]
        )
        created = results.get_by_role("row", name="Created").get_by_role("cell").first
        assert created.evaluate("""cell => {
            const text = cell.firstChild;
            const range = document.createRange();
            range.setStart(text, text.data.indexOf("12:00"));
            range.setEnd(text, text.length);
            return text.data.endsWith("PM") && range.getClientRects().length === 1;
        }""")
        expect(results.get_by_role("row", name="Model fit time")).to_contain_text("1 min 20 s")
        expect(results.get_by_role("rowheader", name="In queue", exact=True)).to_have_count(0)
        diff = page.get_by_role("table", name="Settings that differ")
        expect(diff.get_by_role("row", name="architecture_id")).to_have_count(0)
        expect(diff.get_by_role("row", name="parameters.hash").get_by_role("cell")).to_have_text(
            ["9007199254740992", "9007199254740993"]
        )
        for table in (results, diff):
            assert table.evaluate("""table => [...table.tBodies[0].rows].every(row => {
                const [label, left, right] = Array.from(
                    row.cells, cell => cell.getBoundingClientRect()
                );
                return label.width >= table.clientWidth * .9 && label.bottom <= left.top + 1
                    && Math.abs(left.top - right.top) < 1 && left.right <= right.left + 1;
            })""")
        note = page.locator("#training-comparison-status")
        if matched:
            expect(note).to_contain_text("B · Candidate scores higher than A · Control (+0.1200)")
            expect(note).to_contain_text(
                "95% paired interval [-0.0120, +0.2180] across 24 experiments"
            )
            expect(results.get_by_role("rowheader").first).to_have_text(
                "Validation interval macro-F1 (fixed weights)"
            )
            expect(results.get_by_role("row", name="Validation interval macro-F1")).to_contain_text(
                "0.7450"
            )
            assert not calls
        else:
            expect(note).to_contain_text(
                "requires the same dataset, validation labels and analysis profile"
            )
            expect(results.get_by_role("row", name="Validation interval macro-F1")).to_have_count(0)
            assert not calls
            assert not any(path.endswith("/metrics") for path in api.pages)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        results.get_by_role("link", name="A · Control").click()
        expect(page.locator("#training-detail-title")).to_have_text("Control")
        page.go_back()
        expect(page).to_have_url(url)
        page.reload()
        expect(diff).to_be_visible()
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize(
    ("delta", "difference"),
    [(0, "equal for both runs"), (-0.000001, "scores lower than A · First (-0.0000010)")],
)
def test_comparison_explains_ties_and_small_differences(
    browser: Any, delta: float, difference: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = "First"
    other = deepcopy(api.run)
    other.update(run_id=OTHER_ID, display_name="Second")
    api.runs = [api.run, other]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        "**/validation-comparison?*",
        lambda r: r.fulfill(
            json={
                "status": "available",
                "scores": [0.8, 0.8 + delta],
                "delta": delta,
                "experiment_count": 1,
                "percentile_interval": None,
            }
        ),
    )
    try:
        page.goto(f"{ORIGIN}/training/compare?left={RUN_ID}&right={OTHER_ID}")
        expect(page.locator("#training-comparison-status")).to_contain_text(difference)
        if delta:
            cells = page.get_by_role("row", name="Validation interval macro-F1").get_by_role("cell")
            left, right = map(float, cells.all_text_contents())
            assert right < left
    finally:
        page.close()


def test_comparison_identifies_checkpoint_scores_until_paired_evidence_arrives(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["training"]["analysis_profile_id"] = DEFAULT_ANALYSIS_PROFILE
    api.run["training"]["policy"] = {**POLICY, "epochs": 1}
    api.run.update(display_name="First", output={"validation_segment_macro_f1": 0.72})
    other = deepcopy(api.run)
    other.update(
        run_id=OTHER_ID, display_name="Second", output={"validation_segment_macro_f1": 0.65}
    )
    other["training"]["policy"]["seeds"] = [11]
    api.runs = [api.run, other]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    score = f"**/training-runs/{RUN_ID}/validation-score"
    held: list[Any] = []
    page.route(
        score,
        lambda route: route.fulfill(
            json={
                **api.run["output"],
                "model_version_id": api.run["training"]["model_version_id"],
                "repeat_summary": {"count": 2, "minimum": 0.65, "median": 0.685, "maximum": 0.72},
            }
        ),
    )
    page.route(score, lambda route: held.append(route), times=1)
    try:
        # A pending optional read must leave the selection visible and allow a fresh comparison.
        with page.expect_request(score):
            page.goto(f"{ORIGIN}/training/compare?left={RUN_ID}&right={OTHER_ID}")
        table = page.get_by_role("table", name="Run results")
        heading = table.get_by_role("rowheader").first
        expect(heading).to_have_text("Validation interval macro-F1 (checkpoint selection)")
        first = table.get_by_role("link", name="A · First")
        first.focus()
        page.route(
            "**/validation-comparison?*",
            lambda r: r.fulfill(
                json={
                    "status": "available",
                    "delta": 0.05,
                    "scores": [0.62, 0.67],
                    "experiment_count": 8,
                    "percentile_interval": [0.049991, 0.050009],
                }
            ),
        )
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(heading).to_have_text("Validation interval macro-F1 (fixed weights)")
        expect(table.get_by_role("row").nth(1).get_by_role("cell")).to_have_text(
            ["0.6200", "0.6700"]
        )
        expect(page.locator("#training-comparison-status")).to_contain_text(
            "95% paired interval [+0.049991, +0.050009] across 8 experiments"
        )
        expect(table.get_by_role("row", name="per training seed").get_by_role("cell")).to_have_text(
            ["2 seeds · median 0.6850 · range 0.6500 to 0.7200", "—"]
        )
        assert f"training-runs/{OTHER_ID}/validation-score" not in api.pages
        assert not any(path.endswith("/metrics") for path in api.pages)
        expect(first).to_be_focused()
        assert not api.posts
    finally:
        page.close()


def test_seed_ranges_stay_separate_from_paired_evaluation_and_follow_the_run(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    protocol = "equal-source-interval-f1/1.0"
    api.run["training"].update(
        analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
        selection_protocol=protocol,
        policy={**POLICY, "epochs": 1, "seeds": [11, 23, 47]},
    )
    api.run.update(display_name="First", output={"validation_segment_macro_f1": 0.8})
    other = deepcopy(api.run)
    other.update(
        run_id=OTHER_ID, display_name="Second", output={"validation_segment_macro_f1": 0.7}
    )
    other["training"].update(
        architecture_id="routed-experts",
        model_version_id="routed",
        policy={**POLICY, "epochs": 1},
    )
    api.runs = [api.run, other]
    reads: list[str] = []
    scores = [0.8, 0.3, 0.6]
    first = {
        **api.run["output"],
        "model_version_id": api.run["training"]["model_version_id"],
        "selection_protocol": protocol,
        "repeat_summary": {"count": 3, "minimum": 0.3, "median": 0.6, "maximum": 0.8},
    }
    second = {
        **other["output"],
        "model_version_id": "routed",
        "selection_protocol": protocol,
        "repeat_summary": {"count": 2, "minimum": 0.5, "median": 0.6, "maximum": 0.7},
    }
    # The first receipt predates inline scores. One response must supply the score and range.
    api.run["output"] = {}
    api.metrics = {
        **first,
        "selected_seed": 11,
        "mixed_validation": {
            "protocol": protocol,
            "simulator": {"group_count": 5, "interval_macro_f1": scores[0]},
            "known_direction": {"group_count": 3, "interval_macro_f1": scores[0]},
            "equal_source_macro_f1": scores[0],
            "pooled_macro_f1": 0.65,
        },
        "history": {
            "epochs": [
                {"seed": seed, "epoch": 1, "validation_segment_macro_f1": value}
                for seed, value in zip(api.run["training"]["policy"]["seeds"], scores, strict=True)
            ]
        },
    }

    def score(route: Any) -> None:
        reads.append(route.request.url)
        route.fulfill(json=first if RUN_ID in reads[-1] else second)

    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/training-runs/*/validation-score", score)
    try:
        page.goto(f"{ORIGIN}/training/compare?left={RUN_ID}&right={OTHER_ID}")
        table = page.get_by_role("table", name="Run results")
        heading = table.get_by_role("rowheader").first
        expect(heading).to_have_text(
            "Equal-source validation interval macro-F1 (checkpoint selection)"
        )
        row = table.get_by_role("row", name="Best equal-source validation interval macro-F1")
        labels = [
            "3 seeds · median 0.6000 · range 0.3000 to 0.8000",
            "2 seeds · median 0.6000 · range 0.5000 to 0.7000",
        ]
        expect(row.get_by_role("cell")).to_have_text(labels)
        page.route(
            "**/validation-comparison?*",
            lambda r: r.fulfill(
                json={
                    "status": "available",
                    "delta": 0.05,
                    "scores": [0.62, 0.67],
                    "experiment_count": 8,
                    "percentile_interval": [-0.01, 0.12],
                }
            ),
        )
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(heading).to_have_text("Pooled validation interval macro-F1 (fixed weights)")
        expect(page.locator("#training-comparison-status")).to_contain_text(
            "95% paired interval [-0.0100, +0.1200] across 8 experiments"
        )
        expect(row.get_by_role("cell")).to_have_text(labels)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert len(reads) == 2
        assert not any(path.endswith("/metrics") for path in api.pages)
        table.get_by_role("link", name="A · First").click()
        expect(page.locator("#training-score")).to_contain_text(labels[0])
        page.get_by_label("Training repeat").select_option("23")
        expect(page.locator("#training-score")).to_contain_text(labels[0])
        assert not api.posts
    finally:
        page.close()


def test_comparison_links_follow_the_history_filter(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run.update(display_name="Control", output={"validation_segment_macro_f1": 0.7})
    second = deepcopy(api.run)
    second.update(run_id=OTHER_ID, display_name="Candidate")
    second["training"]["parameters"] = {"channels": 32}
    api.runs = [api.run, second]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        pair = f"left={RUN_ID}&right={OTHER_ID}"
        page.goto(f"{ORIGIN}/training/compare?{pair}")
        results = page.get_by_role("table", name="Run results")
        settings = page.get_by_role("table", name="Settings that differ")
        expect(settings).to_be_visible()
        history = page.get_by_role("combobox", name="Run history view")
        history.select_option("archived")
        for table in (results, settings):
            for label, run_id in (("A · Control", RUN_ID), ("B · Candidate", OTHER_ID)):
                expect(table.get_by_role("link", name=label)).to_have_attribute(
                    "href", f"/training/{run_id}?view=archived"
                )
        assert api.pages.count(f"training-runs/{RUN_ID}") == 1
        assert api.pages.count(f"training-runs/{OTHER_ID}") == 1
        settings.get_by_role("link", name="A · Control").click()
        expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}?view=archived")
        expect(history).to_have_value("archived")
        page.go_back()
        expect(page).to_have_url(f"{ORIGIN}/training/compare?view=archived&{pair}")
        page.go_back()
        expect(results.get_by_role("link", name="B · Candidate")).to_have_attribute(
            "href", f"/training/{OTHER_ID}"
        )
    finally:
        page.close()


def test_pending_runs_can_be_compared_without_archiving_or_reading_scores(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["job"]["state"] = "queued"
    api.run["display_name"] = "Pending"
    second = deepcopy(api.run)
    second.update(run_id=OTHER_ID, display_name="Interrupted")
    second["job"]["state"] = "cancelled"
    api.runs = [api.run, second]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.clock.install()
        page.goto(f"{ORIGIN}/training/new")
        page.get_by_role("button", name="Select runs").click()
        page.get_by_role("checkbox", name="Select Pending").check()
        expect(page.get_by_role("button", name="Archive selected")).to_be_disabled()
        page.get_by_role("checkbox", name="Select Interrupted").check()
        expect(page.get_by_role("button", name="Archive selected (1 run)")).to_be_enabled()
        page.get_by_role("button", name="Compare", exact=True).click()
        expect(page.get_by_role("row", name="Status")).to_contain_text("Cancelled")
        expect(page.locator("#training-comparison-status")).to_contain_text(
            "Both runs must succeed"
        )
        api.run["job"]["state"] = "failed"
        page.clock.fast_forward(3000)
        expect(page.get_by_role("row", name="Status")).to_contain_text("Failed")
        reads = api.pages.count(f"training-runs/{RUN_ID}")
        page.clock.fast_forward(30_000)
        page.wait_for_load_state("networkidle")
        assert reads == api.pages.count(f"training-runs/{RUN_ID}")
        assert not any(path.endswith("/validation-score") for path in api.pages)
        assert not any(path.endswith("/metrics") for path in api.pages)
        assert not api.archive_requests
    finally:
        page.close()


def test_comparison_polls_active_run_and_refreshes_on_return(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run.update(display_name="Control", output={"validation_segment_macro_f1": 0.7})
    api.run["training"]["analysis_profile_id"] = DEFAULT_ANALYSIS_PROFILE
    other = deepcopy(api.run)
    other.update(
        run_id=OTHER_ID, display_name="Candidate", output={"validation_segment_macro_f1": 0.8}
    )
    api.run["job"]["state"] = "queued"
    api.runs = [api.run, other]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    first_path, second_path = (f"training-runs/{id_}" for id_ in (RUN_ID, OTHER_ID))
    try:
        page.clock.install()
        page.goto(f"{ORIGIN}/training/compare?left={RUN_ID}&right={OTHER_ID}")
        table = page.get_by_role("table", name="Run results")
        state = table.get_by_role("row", name="Status")
        link = table.get_by_role("link", name="A · Control")
        expect(state).to_contain_text("Queued")
        link.focus()
        completed_reads = api.pages.count(second_path)
        page.route(f"**/{first_path}", lambda r: r.fulfill(status=503, json={}), times=1)
        page.clock.fast_forward(3000)
        expect(page.locator("#training-comparison-retry")).to_be_visible()
        expect(state).to_contain_text("Queued")
        api.run["job"]["state"] = "running"
        page.clock.fast_forward(3000)
        expect(state).to_contain_text("Running")
        expect(link).to_be_focused()
        expect(page.locator("#training-comparison-retry")).to_be_hidden()
        assert api.pages.count(second_path) == completed_reads

        page.evaluate("""() => {
            Object.defineProperty(document, 'hidden', {value: true, configurable: true});
            document.dispatchEvent(new Event('visibilitychange'));
        }""")
        api.run["job"]["state"] = "succeeded"
        reads = api.pages.count(first_path)
        page.clock.fast_forward(30_000)
        page.wait_for_load_state("networkidle")
        assert api.pages.count(first_path) == reads
        page.evaluate("""() => {
            delete document.hidden;
            document.dispatchEvent(new Event('visibilitychange'));
        }""")
        page.clock.fast_forward(100)
        expect(page.locator("#training-comparison-status")).to_contain_text("+0.1000")
        expect(link).to_be_focused()
        final_reads = api.pages.count(first_path), api.pages.count(second_path)
        page.clock.fast_forward(30_000)
        page.wait_for_load_state("networkidle")
        assert final_reads == (api.pages.count(first_path), api.pages.count(second_path))
    finally:
        page.close()


def test_copy_keeps_an_edited_draft_when_replacement_is_dismissed(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs.append(api.run)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/new")
        name = page.get_by_role("textbox", name="Run name (optional)")
        expect(page.get_by_role("button", name="Start training")).to_be_enabled()
        name.fill("Keep this draft")
        page.locator(f"a[data-run-id='{RUN_ID}']").click()
        seen: list[str] = []

        def dismiss(dialog: Any) -> None:
            seen.append(dialog.message)
            dialog.dismiss()

        page.once("dialog", dismiss)
        page.get_by_role("button", name="Reuse settings").click()
        expect(page).to_have_url(f"{ORIGIN}/training/{RUN_ID}")
        page.go_back()
        expect(name).to_have_value("Keep this draft")
        assert len(seen) == 1 and not api.posts
    finally:
        page.close()
