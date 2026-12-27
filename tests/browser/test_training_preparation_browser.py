"""Prepare the first training dataset through the live browser, API and worker."""

import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import pytest
from support.browser import browser as browser
from support.tcp_server import tcp_server
from support.workspace import ORIGIN, TrainingAPI, browser_session
from test_admin_api import AdministrativeAPI
from test_admin_api import administrative_api as administrative_api

from regimex.admin_contracts import GenerationSpec, ReferenceGenerationSpec, admin_request_hash
from regimex.api import create_app
from regimex.application.auth import AuthService
from regimex.auth_contracts import AuthPolicy
from regimex.directions import DIRECTION_POLICY, PREVIOUS_DIRECTION_POLICY, ReferencePolicy
from regimex.infrastructure.auth_repository import AuthRepository
from regimex.market_config import GENERATOR_VERSION
from regimex.model_registry import RoutedExpertsParameters
from regimex.preparation import STAGES, PreparationPlan, PreparationRequest, Stage


def test_training_selectors_keep_full_ids_available_on_a_small_screen(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 840})
    api = TrainingAPI()
    dataset = "dataset-" + "1" * 32
    selection = "selection-" + "2" * 32
    api.benchmarks = {dataset: [selection]}
    page.route(ORIGIN + "/**", api.dispatch)
    refs = ["reference-" + digit * 40 for digit in "345"]
    references = [
        {
            "reference_set_id": ref,
            "dataset_id": dataset,
            "partition": "validation" if index == 2 else "train",
            "current_training_profile": True,
            "kind": "automatic",
            "policy": "exchange-and-drift/2.3",
        }
        for index, ref in enumerate(refs)
    ]
    page.route("**/api/v1/reference-sets?*", lambda r: r.fulfill(json={"items": references}))
    try:
        page.goto(ORIGIN + "/training/new")
        expect(page.locator("#training-benchmark")).to_have_value(selection)
        labels = page.locator("#training-labels")
        names = labels.locator("option").all_text_contents()
        assert len(names) == 2 and names[0][:12] != names[1][:12]
        labels.select_option(refs[1])
        for field, value in (
            ("dataset", dataset),
            ("labels", refs[1]),
            ("validation", refs[2]),
            ("benchmark", selection),
        ):
            picker = page.locator(f"#training-{field}")
            expect(picker).to_have_value(value)
            button = page.locator(f'[aria-controls="training-{field}-help"]')
            button.focus()
            note = page.locator(f"#training-{field}-help")
            expect(note).to_be_visible()
            expect(note).to_contain_text(value)
            if field in ("labels", "validation"):
                expect(note).to_contain_text("exchange-and-drift/2.3")
            assert note.evaluate("el => el.scrollWidth <= el.clientWidth")
            page.keyboard.press("Escape")
        page.get_by_role("button", name="Edit JSON").click()
        config = page.locator("#training-json").input_value()
        for value in (dataset, refs[1], refs[2], selection):
            assert value in config
    finally:
        page.close()


@pytest.mark.parametrize(
    ("limit", "draft", "expected", "mixed"),
    [
        pytest.param(None, (None, None), ("48", "24"), False, id="older-catalog"),
        pytest.param(12, ("7", "8"), ("7", "8"), False, id="valid-edits"),
        pytest.param(12, (None, "13"), ("12", "13"), False, id="edit-over-limit"),
        pytest.param(80, (None, None), ("80", "24"), True, id="mixed-capped"),
        pytest.param(80, ("101", None), ("101", "24"), True, id="mixed-edited"),
    ],
)
def test_late_catalog_updates_only_untouched_preparation_sizes(
    browser: Any,
    limit: int | None,
    draft: tuple[str | None, str | None],
    expected: tuple[str, str],
    mixed: bool,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    catalog: list[Any] = []
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/datasets?*", lambda route: catalog.append(route))
    try:
        with page.expect_request("**/api/v1/datasets?*"):
            page.goto(ORIGIN + "/training/new")
        page.get_by_text("Prepare training data", exact=True).click()
        sizes = [
            page.get_by_label("Development experiments"),
            page.get_by_label("Final dataset experiments"),
        ]
        action = page.get_by_role("button", name="Generate datasets")
        expect(action).to_be_disabled()
        for field, value in zip(sizes, draft, strict=True):
            expect(field).to_be_editable()
            if value is not None:
                field.fill(value)
        if mixed:
            page.get_by_label("Simulation data", exact=True).select_option("exchange_and_drift")
        response: dict[str, Any] = {"items": [], "limit": 100, "offset": 0}
        if limit is not None:
            response["max_generation_experiments"] = limit
        catalog[0].fulfill(json=response)
        expect(action).to_be_enabled()
        create = page.get_by_role("button", name="Create a dataset")
        expect(create).to_be_visible()
        panel = page.locator("#data-preparation > summary")
        panel.click()
        create.focus()
        create.press("Enter")
        expect(panel).to_be_focused()
        expect(action).to_be_visible()
        for field, value in zip(sizes, expected, strict=True):
            expect(field).to_have_value(value)
            expect(field).to_have_attribute("max", str(limit or 1000))
            assert field.evaluate("input => input.validity.rangeOverflow") == (
                limit is not None and int(value) > limit
            )
    finally:
        page.close()


def test_catalog_retry_keeps_dataset_preparation_and_run_name(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    api = TrainingAPI()
    catalog: list[Any] = []
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/api/v1/architectures?*", lambda route: catalog.append(route), times=1)
    try:
        with page.expect_request("**/api/v1/architectures?*"):
            page.goto(ORIGIN + "/training/new")
        page.get_by_text("Prepare training data", exact=True).click()
        source = page.get_by_label("Simulation data", exact=True)
        development = page.get_by_label("Development experiments")
        final = page.get_by_label("Final dataset experiments")
        name = page.get_by_label("Run name (optional)")
        source.select_option("exchange_and_drift")
        development.fill("93")
        final.fill("31")
        name.fill("Mixed training run")
        catalog.pop().fulfill(status=503, json={"error": {"message": "Catalog unavailable."}})
        page.get_by_role("button", name="Retry loading training options").click()
        expect(page.get_by_role("button", name="Start training")).to_be_enabled()
        expect(development).to_be_visible()
        expect(source).to_have_value("exchange_and_drift")
        expect(development).to_have_value("93")
        expect(final).to_have_value("31")
        expect(name).to_have_value("Mixed training run")
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize(
    ("mixed", "custom"),
    [(False, None), (True, None), (True, 48)],
    ids=["exchange", "exchange-and-drift", "saved-custom-mixed-size"],
)
def test_preparation_restores_simulation_data_after_reload(
    browser: Any, mixed: bool, custom: int | None
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    requests: list[dict[str, Any]] = []

    def preparation(route: Any) -> None:
        preparation_id = urlsplit(route.request.url).path.split("/")[-1]
        if route.request.method == "PUT":
            requests.append(route.request.post_data_json)
        route.fulfill(
            status=202 if route.request.method == "PUT" else 200,
            json={
                "workspace_url": "/training/new?preparation=" + preparation_id,
                "request": requests[-1],
                "outputs": {},
                "stage": "development",
                "state": "queued",
            },
        )

    page.route(ORIGIN + "/api/v1/training-preparations/*", preparation)
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_text("Prepare training data", exact=True).click()
        population = page.get_by_label("Simulation data", exact=True)
        expect(population).to_have_value("exchange")
        # A help button on one heading must not push its picker below the adjacent input.
        steps = page.locator("#preparation-steps").bounding_box()
        profile = page.locator("#preparation-profile").bounding_box()
        assert steps and profile and profile["x"] > steps["x"]
        assert abs(steps["y"] - profile["y"]) <= 1
        hint = page.locator("#preparation-population-hint")
        expect(hint).to_be_hidden()
        expected: dict[str, int | str] = {"development": 48, "final": 24, "steps": 256}
        if mixed:
            development = page.get_by_label("Development experiments")
            population.select_option(label="Exchange and controlled drift")
            expect(development).to_have_value("128")
            expect(hint).to_contain_text("18 training groups")
            minimum = 2 * RoutedExpertsParameters().min_samples_leaf
            expect(hint).to_contain_text(f"{minimum} labeled instruments")
            population.select_option("exchange")
            expect(development).to_have_value("48")
            if custom is not None:
                development.fill(str(custom))
            population.select_option("exchange_and_drift")
            expect(hint).to_be_visible()
            expected["development"] = custom or 128
            expected["population"] = "exchange_and_drift"
        page.get_by_role("button", name="Generate datasets").click()
        expect(page).to_have_url(re.compile(r"/training/new\?preparation="))
        page.reload()
        expect(population).to_be_disabled()
        expect(population).to_have_value("exchange_and_drift" if mixed else "exchange")
        expect(page.get_by_label("Development experiments")).to_have_value(
            str(expected["development"])
        )
        assert requests == [expected]
        if custom is None:
            page.get_by_role("link", name="New preparation").click()
        else:
            preparation_id = parse_qs(urlsplit(page.url).query)["preparation"]
            page.get_by_label("Run history view").select_option("archived")
            expect(page.get_by_text("No archived runs.")).to_be_visible()
            assert parse_qs(urlsplit(page.url).query) == {
                "preparation": preparation_id,
                "view": ["archived"],
            }
            expect(population).to_be_disabled()
            expect(page.get_by_label("Development experiments")).to_have_value("48")
            page.get_by_role("link", name="New run", exact=True).click()
            expect(page.get_by_role("heading", name="New training run")).to_be_focused()
            expect(page.get_by_role("link", name="New run", exact=True)).to_be_hidden()
        expect(population).to_have_value("exchange")
        expect(page.get_by_label("Development experiments")).to_have_value("48")
    finally:
        page.close()


def _reserved_preparation(index: int, dataset: str, benchmark: str) -> dict[str, Any]:
    return {
        "preparation_id": str(UUID(int=index)),
        "workspace_url": f"/training/new?preparation={UUID(int=index)}",
        "created_at": "2026-01-01T12:00:00Z",
        "request": {"development": 12, "final": 5, "steps": 64},
        "outputs": {
            "development": dataset,
            "train": f"{dataset}-train",
            "validation": f"{dataset}-validation",
            "test": f"{dataset}-test",
        },
        "benchmark_id": benchmark,
    }


@pytest.mark.parametrize("outcome", ["applied", "new-preparation", "new-benchmark", "failed"])
def test_using_prepared_data_waits_for_the_catalog_and_respects_newer_choices(
    browser: Any, outcome: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.benchmarks["development"].append("selection-v2")
    prepared = "prepared/東京 + run?#" if outcome == "applied" else "prepared"
    api.benchmarks[prepared] = ["reserved"]
    page = browser.new_page()
    pending_catalog: list[Any] = []
    pending_dataset: list[Any] = []
    prep_url = f"{ORIGIN}/training/new?view=archived&preparation={UUID(int=7)}"
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/api/v1/architectures?*", lambda route: pending_catalog.append(route))
    page.route("**/api/v1/catalog/datasets?*", lambda route: pending_dataset.append(route))
    page.route(
        "**/api/v1/training-preparations/*",
        lambda r: r.fulfill(json=_reserved_preparation(7, prepared, "reserved")),
    )
    try:
        page.goto(prep_url)
        use = page.get_by_role("button", name="Use prepared data")
        expect(use).to_be_visible()
        expect(use).to_be_disabled()
        api.dispatch(pending_catalog.pop())
        expect(use).to_be_enabled()
        dataset = page.get_by_label("Development dataset")
        benchmark = page.get_by_label("Reserved benchmark")
        start = page.get_by_role("button", name="Start training")
        edit = page.get_by_role("button", name="Edit JSON")
        expect(dataset).to_have_value("development")
        expect(start).to_be_enabled()
        with page.expect_request("**/api/v1/catalog/datasets?*") as request:
            use.click()
        assert parse_qs(urlsplit(request.value.url).query) == {"dataset_id": [prepared]}
        expect(page.locator("#preparation-status")).to_contain_text("Loading the prepared")
        name = page.get_by_role("textbox", name="Run name (optional)")
        name.fill("Morning")
        expect(start).to_be_disabled()
        expect(edit).to_be_disabled()
        name.press("Enter")
        assert not api.posts
        if outcome == "new-preparation":
            page.get_by_role("link", name="New preparation").click()
            expect(page).to_have_url(ORIGIN + "/training/new?view=archived")
            expect(start).to_be_enabled()
        elif outcome == "new-benchmark":
            benchmark.select_option("selection-v2")
            expect(start).to_be_enabled()
        with page.expect_request_finished(lambda req: req == request.value):
            pending_dataset.pop().fulfill(
                json={
                    "dataset_id": "other" if outcome == "failed" else prepared,
                    "partitions": {"train": 4, "validation": 2},
                }
            )
        if outcome in ("failed", "new-benchmark"):
            expect(page.locator("#preparation-status")).to_contain_text(
                "does not match" if outcome == "failed" else "The form changed"
            )
            expect(page).to_have_url(prep_url)
            expect(use).to_be_enabled()
        else:
            expect(page).to_have_url(ORIGIN + "/training/new?view=archived")
        expect(dataset).to_have_value(prepared if outcome == "applied" else "development")
        expected = {"applied": "reserved", "new-benchmark": "selection-v2"}
        expect(benchmark).to_have_value(expected.get(outcome, "selection-v1"))
        expect(name).to_have_value("Morning")
        expect(edit).to_be_enabled()
        expect(start).to_be_enabled()
    finally:
        page.close()


def test_delayed_preparation_cannot_unlock_a_later_selection_from_history(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.benchmarks.update({"old": ["old-benchmark"], "new": ["new-benchmark"]})
    page = browser.new_page()
    previous = _reserved_preparation(1, "old", "old-benchmark")
    latest = _reserved_preparation(11, "new", "new-benchmark")
    rows = [
        previous,
        *[_reserved_preparation(i, f"data-{i}", f"test-{i}") for i in range(2, 11)],
        latest,
    ]
    pending: dict[str, Any] = {}

    def history(route: Any) -> None:
        offset = int(parse_qs(urlsplit(route.request.url).query)["offset"][0])
        route.fulfill(json={"items": rows[offset:], "offset": offset})

    def hold_dataset(route: Any) -> None:
        pending[parse_qs(urlsplit(route.request.url).query)["dataset_id"][0]] = route

    def release(dataset: str) -> None:
        with page.expect_request_finished(
            lambda req: req.url.endswith("/catalog/datasets?dataset_id=" + dataset)
        ):
            pending.pop(dataset).fulfill(
                json={"dataset_id": dataset, "partitions": {"train": 4, "validation": 2}}
            )

    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/training-preparations?*", history)
    page.route(
        "**/training-preparations/" + previous["preparation_id"], lambda r: r.fulfill(json=previous)
    )
    page.route(
        "**/training-preparations/" + latest["preparation_id"], lambda r: r.fulfill(json=latest)
    )
    page.route("**/api/v1/catalog/datasets?*", hold_dataset)
    try:
        page.goto(ORIGIN + previous["workspace_url"])
        use = page.get_by_role("button", name="Use prepared data")
        start = page.get_by_role("button", name="Start training")
        with page.expect_request("**/catalog/datasets?dataset_id=old"):
            use.click()
        page.get_by_text("Saved preparations", exact=True).click()
        page.get_by_role("button", name="Next", exact=True).click()
        page.locator(f'#preparation-list a[href="{latest["workspace_url"]}"]').click()
        expect(page).to_have_url(ORIGIN + latest["workspace_url"])
        with page.expect_request("**/catalog/datasets?dataset_id=new"):
            use.click()
        release("old")
        expect(start).to_be_disabled()
        expect(page.get_by_label("Development dataset")).to_have_value("development")
        release("new")
        expect(page.get_by_label("Development dataset")).to_have_value("new")
        with page.expect_request("**/training-runs") as submitted:
            start.click()
        body = submitted.value.post_data_json
        assert body["dataset_id"] == "new"
        assert body["labels_reference_set_id"] == "new-train"
        assert body["validation_reference_set_id"] == "new-validation"
        assert body["benchmark_selection_id"] == "new-benchmark"
    finally:
        page.close()


def test_new_preparation_leaves_browser_only_drafts_untouched(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    key = "regimex.training-preparation.v1.operator"
    draft = {
        "id": str(uuid4()),
        "development": 12,
        "final": 5,
        "steps": 64,
        "devSeed": 20,
        "finalSeed": 21,
    }
    page.route("**/training-preparations/*", lambda route: route.abort())
    try:
        page.goto(ORIGIN + "/training")
        page.evaluate(
            """([key, value]) => {
                localStorage.setItem(key, JSON.stringify(value));
                window.draftReads = 0;
                const read = Storage.prototype.getItem;
                Storage.prototype.getItem = function(name) {
                    if (name === key) window.draftReads++;
                    return read.call(this, name);
                };
            }""",
            [key, draft],
        )
        page.get_by_role("link", name="New run", exact=True).click()
        page.get_by_text("Prepare training data", exact=True).click()
        expect(page.get_by_text("Import browser draft")).to_have_count(0)
        expect(page.get_by_label("Development experiments")).to_have_value("48")
        with page.expect_request("**/training-preparations/*") as submitted:
            page.get_by_role("button", name="Generate datasets").click()
        expect(page.get_by_role("button", name="Retry request")).to_be_enabled()
        assert submitted.value.method == "PUT"
        assert not submitted.value.url.endswith(str(draft["id"]))
        assert submitted.value.post_data_json == {"development": 48, "final": 24, "steps": 256}
        assert page.evaluate("window.draftReads") == 0
        assert page.evaluate("key => JSON.parse(localStorage.getItem(key))", key) == draft
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


def _decoder_catalog(page: Any) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    standard, exact = "direction-32/2.2", "direction-32/2.3"
    available = {profile: [profile + "-test"] for profile in (standard, exact)}
    references: list[dict[str, Any]] = [
        {
            "reference_set_id": f"{profile}-{partition}",
            "dataset_id": "development",
            "analysis_profile_id": profile,
            "current_training_profile": profile == standard,
            "kind": "automatic",
            "partition": partition,
        }
        for profile in (exact, standard)
        for partition in ("train", "validation")
    ]
    page.route("**/reference-sets?*", lambda r: r.fulfill(json={"items": references}))

    def benchmarks(route: Any) -> None:
        params = parse_qs(urlsplit(route.request.url).query)
        profile = params.get("analysis_profile_id", [standard])[0]
        route.fulfill(json={"analysis_profile_id": profile, "benchmark_ids": available[profile]})

    page.route("**/training-options/benchmarks?*", benchmarks)
    return references, available


def test_new_run_prefers_a_usable_decoder_but_respects_an_explicit_choice(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    _, available = _decoder_catalog(page)
    standard, exact = "direction-32/2.2", "direction-32/2.3"
    available[standard] = []
    try:
        page.goto(ORIGIN + "/training/new")
        choice = page.locator("#training-profile")
        start = page.get_by_role("button", name="Start training")
        expect(choice).to_have_value(exact)
        expect(page.locator("#training-benchmark")).to_have_value(exact + "-test")
        expect(start).to_be_enabled()
        choice.select_option(standard)
        expect(page.locator("#training-labels")).to_have_value(standard + "-train")
        expect(start).to_be_disabled()
        expect(page.locator("#training-prerequisite")).to_contain_text("this decoder")
        page.get_by_role("link", name="Analyses", exact=True).click()
        page.go_back()
        expect(page.locator("#training-validation")).to_have_value(standard + "-validation")
        expect(choice).to_have_value(standard)
        expect(start).to_be_disabled()
    finally:
        page.close()


@pytest.mark.parametrize("saved", ["direction-32/2.2", "direction-32/2.3"])
def test_reopening_a_draft_never_silently_substitutes_another_decoder(
    browser: Any, saved: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    rows, available = _decoder_catalog(page)
    other = next(key for key in available if key != saved)
    try:
        page.goto(ORIGIN + "/training/new")
        choice = page.locator("#training-profile")
        start = page.get_by_role("button", name="Start training")
        expect(start).to_be_enabled()
        if saved != "direction-32/2.2":
            choice.select_option(saved)
        expect(page.locator("#training-labels")).to_have_value(saved + "-train")
        page.get_by_role("link", name="Analyses", exact=True).click()
        rows[:] = [row for row in rows if row["analysis_profile_id"] != saved]
        page.go_back()
        expect(page.locator("#training-prerequisite")).to_contain_text("references")
        expect(choice).to_have_value(saved)
        expect(start).to_be_disabled()
        choice.select_option(other)
        expect(page.locator("#training-benchmark")).to_have_value(other + "-test")
        expect(start).to_be_enabled()
    finally:
        page.close()


def test_decoder_change_keeps_references_benchmark_and_saved_draft_together(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 720})
    _decoder_catalog(page)
    standard, exact = "direction-32/2.2", "direction-32/2.3"
    try:
        page.goto(ORIGIN + "/training/new")
        choice = page.locator("#training-profile")
        start = page.get_by_role("button", name="Start training")
        expect(start).to_be_enabled()
        expect(choice).to_have_value(standard)
        for profile in (exact, standard, exact):
            choice.select_option(profile)
            expect(page.locator("#training-labels")).to_have_value(profile + "-train")
            expect(page.locator("#training-validation")).to_have_value(profile + "-validation")
            expect(page.locator("#training-benchmark")).to_have_value(profile + "-test")
            expect(page.locator("#training-labels option")).to_have_count(1)
            expect(start).to_be_enabled()
        page.get_by_role("link", name="Analyses", exact=True).click()
        page.go_back()
        expect(choice).to_have_value(exact)
        expect(start).to_be_enabled()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_role("button", name="Edit JSON").click()
        request = page.locator("#training-json").evaluate("el => JSON.parse(el.value)")
        assert request["analysis_profile_id"] == exact
        assert request["benchmark_selection_id"] == exact + "-test"
    finally:
        page.close()


def test_choose_saved_preparation_by_population_and_size_with_keyboard(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    rows: list[dict[str, Any]] = [
        {
            "workspace_url": f"/training/new?preparation={UUID(int=i)}",
            "created_at": "2026-01-01T12:00:00Z",
            "outputs": {},
            "stage": "development",
            "state": "running",
            "request": {"development": 9, "final": 5, "steps": 128},
        }
        for i in range(1, 12)
    ]
    # Same time, settings and eight-character suffix as the first preparation.
    rows[1]["workspace_url"] = f"/training/new?preparation={UUID(int=(1 << 120) + 1)}"
    rows[-1]["request"] = {
        "development": 32,
        "final": 12,
        "steps": 512,
        "population": "exchange_and_drift",
    }

    def history(route: Any) -> None:
        offset = int(parse_qs(urlsplit(route.request.url).query)["offset"][0])
        route.fulfill(json={"items": rows[offset:], "offset": offset})

    page.route("**/training-preparations?*", history)
    page.route("**/training-preparations/*", lambda route: route.fulfill(json=rows[-1]))
    try:
        page.goto(ORIGIN + "/training/new")
        expect(page.get_by_role("button", name="Start training")).to_be_enabled()
        page.get_by_text("Prepare training data", exact=True).press("Enter")
        page.get_by_text("Saved preparations", exact=True).press("Enter")
        first = page.locator("#preparation-list a").first
        expect(first).to_contain_text("Exchange simulations")
        expect(first).to_contain_text("9 development · 5 final · 128 steps")
        labels = page.locator("#preparation-list a").all_text_contents()
        assert len(set(labels)) == len(labels) == 10
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_role("button", name="Next", exact=True).press("Enter")
        mixed = page.get_by_role("link", name=re.compile("Exchange and controlled drift"))
        expect(mixed).to_be_focused()
        expect(mixed).to_contain_text("32 development · 12 final · 512 steps")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        mixed.press("Enter")
        expect(page).to_have_url(ORIGIN + str(rows[-1]["workspace_url"]))
        expect(page.get_by_label("Simulation data", exact=True)).to_have_value("exchange_and_drift")
        expect(page.get_by_label("Steps per experiment")).to_have_value("512")
    finally:
        page.close()


def test_saved_preparations_clear_between_admin_sessions(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    principal = {"owner_id": "first", "role": "admin"}
    held: list[Any] = []
    saved = {
        "workspace_url": f"/training/new?preparation={UUID(int=7)}",
        "created_at": "2026-01-01T12:00:00Z",
        "benchmark_id": "reserved",
    }
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(
        "**/api/v1/session",
        lambda r: (
            r.fulfill(status=204)
            if r.request.method == "DELETE"
            else r.fulfill(json=browser_session(principal["owner_id"]))
        ),
    )
    page.route(
        "**/training-preparations?*",
        lambda r: (
            r.fulfill(json={"items": [saved]})
            if principal["owner_id"] == "first"
            else held.append(r)
        ),
    )
    try:
        page.goto(ORIGIN + "/training/new")
        prepare = page.get_by_text("Prepare training data", exact=True)
        recent = page.get_by_text("Saved preparations", exact=True)
        prepare.click()
        recent.click()
        link = page.locator("#preparation-list a")
        expect(link).to_have_attribute("href", saved["workspace_url"])
        page.get_by_role("button", name="Sign out").click()
        principal["owner_id"] = "second"
        page.get_by_label("Access token").fill("second-admin")
        page.get_by_role("button", name="Sign in", exact=True).click()
        page.get_by_role("link", name="Training", exact=True).click()
        page.get_by_role("link", name="New run", exact=True).click()
        prepare.click()
        with page.expect_request("**/training-preparations?*"):
            recent.click()
        expect(link).to_have_count(0)
        held.pop().fulfill(json={"items": []})
        expect(page.get_by_text("No saved preparations.")).to_be_visible()
    finally:
        page.close()


@pytest.mark.parametrize("profile", ["direction-32/2.2", "direction-32/2.3"])
def test_resumable_preparation_generates_and_reserves_data_without_starting_training(
    administrative_api: AdministrativeAPI, browser: Any, profile: str
) -> None:
    pytest.importorskip("numpy")
    expect = pytest.importorskip("playwright.sync_api").expect
    ctx = administrative_api
    ctx.service.settings = ctx.service.settings.model_copy(
        update={"max_generation_experiments": 12}
    )

    def app(origin: str) -> Any:
        return create_app(
            ctx.analysis,
            admin_service=ctx.service,
            benchmark_service=ctx.benchmark,
            auth_service=AuthService(
                AuthRepository(ctx.analysis.repository),
                AuthPolicy(public_origin=origin, allow_loopback_http=True),
            ),
        )

    def login(page: Any, url: str) -> None:
        page.goto(url)
        page.locator("#token").fill(ctx.token)
        page.locator("#login-submit").click()

    with tcp_server(app) as server:
        first = browser.new_context()
        try:
            page = first.new_page()
            login(page, server.origin + "/training/new")
            page.get_by_text("Prepare training data", exact=True).click()
            expect(page.get_by_label("Development experiments")).to_have_attribute("max", "12")
            page.get_by_label("Simulation data", exact=True).select_option("exchange_and_drift")
            page.locator("#preparation-profile").select_option(profile)
            page.get_by_label("Development experiments").fill("9")
            page.get_by_label("Final dataset experiments").fill("5")
            page.get_by_label("Steps per experiment").fill("128")
            expect(page.locator("#preparation-counts")).to_have_text(
                "6 training and 2 validation experiments. "
                "3 separate experiments are reserved for final testing."
            )
            page.get_by_role("button", name="Generate datasets").click()
            expect(page).to_have_url(re.compile(r"/training/new\?preparation="))
            permalink = page.url
        finally:
            first.close()

        # Advance only through jobs already accepted by the server, without an open browser.
        (preparation_id,) = parse_qs(urlsplit(permalink).query)["preparation"]
        url = f"/api/v1/training-preparations/{preparation_id}"
        for stage in ("development", "final", "train", "validation", "test"):
            accepted = ctx.client.get(url, headers=ctx.headers).json()
            assert accepted["stage"] == stage and accepted["state"] == "queued"
            completed = ctx.service.run_admin(UUID(accepted["operation_id"]))
            assert completed is not None and completed.operation.state == "succeeded", completed
        ready = ctx.client.get(url, headers=ctx.headers).json()
        assert len(ready["outputs"]) == 5 and ready["benchmark_id"] is None

        other = browser.new_context(viewport={"width": 320, "height": 720})
        try:
            page = other.new_page()
            login(page, server.origin + "/training/new")
            page.get_by_text("Prepare training data", exact=True).click()
            page.get_by_text("Saved preparations", exact=True).click()
            page.get_by_role("link", name=re.compile("Ready for review")).click()
            expect(page).to_have_url(permalink)
            expect(page.locator("#preparation-profile")).to_have_value(profile)
            expect(page.get_by_label("Simulation data", exact=True)).to_have_value(
                "exchange_and_drift"
            )
            check = page.get_by_role("checkbox", name="I confirm")
            expect(check).to_be_visible()
            expect(check).not_to_be_checked()
            page.get_by_text("Review 14 source namespaces").click()
            assert len(page.locator("#preparation-sources").inner_text().splitlines()) == 14
            check.check()

            def lose_acknowledgement(route: Any) -> None:
                response = route.fetch()
                assert response.status == 200, response.text()
                route.abort("connectionreset")

            page.route("**/training-options/selection", lose_acknowledgement, times=1)
            page.get_by_role("button", name="Reserve benchmark").click()
            expect(page.locator("#preparation-status")).to_contain_text("Could not connect")
            page.reload()
            page.get_by_role("button", name="Use prepared data").click()
            expect(page).to_have_url(server.origin + "/training/new")
            expect(
                page.get_by_role("combobox", name="Development dataset", exact=True)
            ).to_have_value(ready["outputs"]["development"])
            benchmark = ctx.client.get(url, headers=ctx.headers).json()["benchmark_id"]
            expect(page.get_by_label("Reserved benchmark")).to_have_value(benchmark)
            expect(page.get_by_role("button", name="Start training")).to_be_enabled()
            page.get_by_role("button", name="Edit JSON").click()
            request = page.locator("#training-json").evaluate("el => JSON.parse(el.value)")
            assert request.get("analysis_profile_id", "direction-32/2.2") == profile
            assert request["labels_reference_set_id"] == ready["outputs"]["train"]
            page.get_by_role("button", name="Use form").click()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.go_back()
            expect(page).to_have_url(permalink)
            expect(page.get_by_role("button", name="Use prepared data")).to_be_visible()
            assert (
                ctx.client.get("/api/v1/training-runs", headers=ctx.headers).json()["items"] == []
            )
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        finally:
            other.close()


def test_preparation_retry_is_scoped_and_keeps_completed_stages(
    administrative_api: AdministrativeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.infrastructure.preparation_repository import PreparationRepository
    from regimex.service_worker import recover_operations

    ctx = administrative_api
    resource = "/api/v1/training-preparations"
    path = resource + "/" + str(uuid4())
    payload = {"development": 3, "final": 3, "steps": 64}
    ctx.service.settings = ctx.service.settings.model_copy(
        update={"max_generation_experiments": 5, "max_admin_pending_per_owner": 1}
    )
    old = {**payload, "browser_seeds": {"development": 20, "final": 21}}
    assert ctx.client.put(path, json=old, headers=ctx.headers).status_code == 422
    assert ctx.client.get(path, headers=ctx.headers).status_code == 404
    assert (
        ctx.client.put(path, json={**payload, "development": 8}, headers=ctx.headers).status_code
        == 429
    )
    response = ctx.client.put(path, json=payload, headers=ctx.headers)
    assert response.status_code == 202, response.text
    first = response.json()
    initial = ctx.service.repository.get_run_internal(UUID(first["operation_id"]))
    assert isinstance(initial.spec, GenerationSpec)
    assert initial.operation.request_sha256 == admin_request_hash(initial.spec, None)
    assert ctx.client.put(path, json=payload, headers=ctx.headers).json() == first
    assert (
        ctx.client.put(path, json={**payload, "steps": 128}, headers=ctx.headers).status_code == 409
    )
    other = ctx.analysis.repository.create_token("separate-owner", "admin")
    foreign = {"Authorization": "Bearer " + other}
    assert ctx.client.get(path, headers=foreign).status_code == 404
    assert ctx.client.get(resource, headers=foreign).json()["items"] == []
    assert (
        ctx.client.get(path, headers={"Authorization": "Bearer " + ctx.user_token}).status_code
        == 403
    )
    with monkeypatch.context() as old_worker:
        old_worker.setattr(PreparationRepository, "advance", lambda *_: None)
        completed = ctx.service.run_admin(UUID(first["operation_id"]))
    assert completed is not None and completed.operation.state == "succeeded"
    competing = ctx.client.put(resource + "/" + str(uuid4()), json=payload, headers=ctx.headers)
    assert competing.status_code == 202, competing.text
    assert recover_operations(ctx.service.settings, ctx.analysis.repository) == 0
    owner = ctx.analysis.authenticate(ctx.token)
    ctx.analysis.cancel_operation(owner, UUID(competing.json()["operation_id"]))
    assert recover_operations(ctx.service.settings, ctx.analysis.repository) == 1
    assert recover_operations(ctx.service.settings, ctx.analysis.repository) == 0
    second = ctx.client.get(path, headers=ctx.headers).json()
    assert second["stage"] == "final" and list(second["outputs"]) == ["development"]
    retry = {"operation_id": second["operation_id"]}
    assert ctx.client.post(path + "/retry", json=retry, headers=ctx.headers).status_code == 409
    ctx.analysis.cancel_operation(owner, UUID(second["operation_id"]))
    assert ctx.client.get(path, headers=ctx.headers).json()["state"] == "cancelled"
    assert ctx.client.post(path + "/retry", json=retry, headers=foreign).status_code == 404
    restored = ctx.client.post(path + "/retry", json=retry, headers=ctx.headers).json()
    assert restored["stage"] == second["stage"] and restored["outputs"] == second["outputs"]
    assert restored["state"] == "queued" and restored["operation_id"] != retry["operation_id"]
    assert ctx.client.post(path + "/retry", json=retry, headers=ctx.headers).json() == restored
    original = ctx.service.repository.get_run_internal(UUID(second["operation_id"]))
    repeated = ctx.service.repository.get_run_internal(UUID(restored["operation_id"]))
    assert isinstance(original.spec, GenerationSpec) and isinstance(repeated.spec, GenerationSpec)
    assert repeated.spec.plan == original.spec.plan
    assert repeated.spec.plan.seed != initial.spec.plan.seed
    assert repeated.spec.dataset_id != original.spec.dataset_id
    assert repeated.operation.request_sha256 == admin_request_hash(repeated.spec, None)
    assert repeated.operation.request_sha256 != original.operation.request_sha256


def _imported_preparation(
    ctx: AdministrativeAPI,
    tracked: Literal["final", "train"] = "final",
    policy: ReferencePolicy | None = DIRECTION_POLICY,
) -> tuple[UUID, UUID]:
    """Recreate a server row already imported by the previous release."""
    from psycopg.types.json import Jsonb

    preparation = uuid4()
    owner = ctx.analysis.authenticate(ctx.token)
    plan = PreparationPlan(
        request=PreparationRequest(development=3, final=4, steps=64),
        development_seed=20,
        final_seed=21,
        generator_version=GENERATOR_VERSION if policy else "4.0",
        policy=policy or PREVIOUS_DIRECTION_POLICY,
    )
    outputs: dict[Stage, str] = {}
    for stage in STAGES:
        spec = plan.next_job(stage, outputs)
        if policy is None:
            # Queued jobs could predate explicit generator and reference versions.
            field = "generator_version" if isinstance(spec, GenerationSpec) else "policy"
            spec = spec.model_copy(update={field: None})
        run = ctx.service.repository.submit(owner, spec, idempotency_key=f"{preparation}:{stage}:0")
        if stage == tracked:
            break
        assert isinstance(spec, GenerationSpec)
        completed = ctx.service.run_admin(run.run_id)
        assert completed is not None and completed.operation.state == "succeeded"
        outputs[stage] = spec.dataset_id

    raw = plan.model_dump(mode="json")
    raw["request"]["browser_seeds"] = {"development": 20, "final": 21}
    with ctx.service.repository.database.connection() as connection:
        connection.execute(
            "INSERT INTO regimex_training_preparations "
            "(owner_id,preparation_id,plan,stage,operation_id,outputs) "
            "VALUES (%s,%s,%s,%s,%s,%s)",
            (owner.owner_id, preparation, Jsonb(raw), tracked, run.run_id, Jsonb(outputs)),
        )
    return preparation, run.run_id


def test_imported_preparation_keeps_its_operation_and_server_history(
    administrative_api: AdministrativeAPI,
) -> None:
    ctx = administrative_api
    preparation, operation = _imported_preparation(ctx)
    resource = "/api/v1/training-preparations"
    path = f"{resource}/{preparation}"
    request = {"development": 3, "final": 4, "steps": 64}
    saved = ctx.client.get(path, headers=ctx.headers).json()
    assert saved["operation_id"] == str(operation)
    assert saved["request"] == request and list(saved["outputs"]) == ["development"]
    assert ctx.client.get(resource, headers=ctx.headers).json()["items"] == [saved]
    assert ctx.client.put(path, json=request, headers=ctx.headers).json() == saved
    mismatch = ctx.client.put(path, json={**request, "development": 4}, headers=ctx.headers)
    assert mismatch.status_code == 409
    completed = ctx.service.run_admin(operation)
    assert completed is not None and completed.operation.state == "succeeded"
    current = ctx.client.get(path, headers=ctx.headers).json()
    assert current["stage"] == "train" and set(current["outputs"]) == {"development", "final"}
    assert ctx.client.put(path, json=request, headers=ctx.headers).json() == current
    next_run = ctx.service.repository.get_run_internal(UUID(current["operation_id"]))
    assert UUID(next_run.operation.idempotency_key).version == 4


@pytest.mark.parametrize("administrative_api", ["local"], indirect=True)
def test_preparation_upgrade_detects_untracked_work_after_a_missed_stage(
    administrative_api: AdministrativeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.infrastructure.preparation_repository import PreparationRepository

    ctx = administrative_api
    preparation, tracked = _imported_preparation(ctx)
    owner = ctx.analysis.authenticate(ctx.token)
    query = (Path(__file__).parents[2] / "scripts/check_preparation_upgrade.sql").read_text()

    def check() -> list[tuple[object, ...]]:
        with ctx.service.repository.database.connection() as connection:
            return connection.execute(query).fetchall()

    # The final dataset was committed without linking the next operation.
    with monkeypatch.context() as old_worker:
        old_worker.setattr(PreparationRepository, "advance", lambda *_: None)
        done = ctx.service.run_admin(tracked)
    assert done is not None and done.operation.state == "succeeded"
    saved = ctx.service.get_preparation(owner, preparation)
    assert check() == []
    unlinked = ctx.service.generate_references(
        owner,
        ReferenceGenerationSpec(
            dataset_id=saved.outputs["development"], reference_set_id="old-train", partition="train"
        ),
        idempotency_key=f"{preparation}:train:0",
    )
    assert check() == [(preparation, tracked, "train", unlinked.run_id, "queued")]
    completed = ctx.service.run_admin(unlinked.run_id)
    assert completed is not None and completed.operation.state == "succeeded"
    assert check() == [(preparation, tracked, "train", unlinked.run_id, "succeeded")]
    assert ctx.service.get_preparation(owner, preparation) == saved


@pytest.mark.parametrize(
    "damage", ["missing-dataset", "other-dataset", "partition", "input", "policy"]
)
def test_preparation_recovery_verifies_saved_inputs_before_scheduling_references(
    administrative_api: AdministrativeAPI,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    damage: str,
) -> None:
    from psycopg.types.json import Jsonb

    from regimex.infrastructure.preparation_repository import PreparationRepository

    ctx = administrative_api
    preparation, operation = _imported_preparation(ctx)
    owner = ctx.analysis.authenticate(ctx.token)
    ctx.analysis.cancel_operation(owner, operation)
    retried = ctx.service.retry_preparation(owner, preparation, operation)
    retry = ctx.service.repository.get_run_internal(retried.operation_id)
    assert isinstance(retry.spec, GenerationSpec) and retry.spec.plan.seed == 21
    assert UUID(retry.operation.idempotency_key).version == 4
    assert ctx.service.retry_preparation(owner, preparation, operation) == retried
    with monkeypatch.context() as old_worker:
        old_worker.setattr(PreparationRepository, "advance", lambda *_: None)
        final = ctx.service.run_admin(retried.operation_id)
    assert final is not None and isinstance(final.spec, GenerationSpec)
    assert final.operation.state == "succeeded"
    preparations = ctx.service.preparations
    if damage in {"partition", "input", "policy"}:
        assert preparations.recover(1) == 1
        training = preparations.get(owner, preparation)
        with monkeypatch.context() as old_worker:
            old_worker.setattr(PreparationRepository, "advance", lambda *_: None)
            completed = ctx.service.run_admin(training.operation_id)
        assert completed is not None and isinstance(completed.spec, ReferenceGenerationSpec)
        assert completed.operation.state == "succeeded"
        change = {
            "partition": {"partition": "validation"},
            "input": {"dataset_id": final.spec.dataset_id},
            "policy": {"policy": "retrospective-directions/4.1"},
        }[damage]
        with preparations.database.connection() as connection:
            connection.execute(
                "UPDATE regimex_admin_runs SET request=(request::jsonb || %s)::json "
                "WHERE operation_id=%s",
                (Jsonb(change), training.operation_id),
            )
        expected = training.operation_id
    else:
        target = "private-missing" if damage == "missing-dataset" else final.spec.dataset_id
        with preparations.database.connection() as connection:
            connection.execute(
                "UPDATE regimex_training_preparations SET outputs=%s WHERE operation_id=%s",
                (Jsonb({"development": target}), retried.operation_id),
            )
        expected = retried.operation_id
    assert preparations.recover(1) == 0
    assert preparations.get(owner, preparation).operation_id == expected
    assert any(
        getattr(record, "action", None) == "invalid_operation"
        and getattr(record, "operation_id", None) == str(expected)
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "policy",
    ["retrospective-directions/4.1", "retrospective-directions/4.2", None],
    ids=["pinned-4-1", "pinned-4-2", "unversioned"],
)
def test_imported_preparation_keeps_the_saved_reference_policy(
    administrative_api: AdministrativeAPI,
    policy: ReferencePolicy | None,
) -> None:
    ctx = administrative_api
    preparation, _ = _imported_preparation(ctx, "train", policy)
    path = f"/api/v1/training-preparations/{preparation}"
    for stage in ("train", "validation", "test"):
        progress = ctx.client.get(path, headers=ctx.headers).json()
        assert progress["stage"] == stage
        done = ctx.service.run_admin(UUID(progress["operation_id"]))
        assert done is not None and done.operation.state == "succeeded"
        assert isinstance(done.spec, ReferenceGenerationSpec)
        assert done.spec.saved_policy == (policy or PREVIOUS_DIRECTION_POLICY)


@pytest.mark.parametrize("storage", [True, False], ids=["reload", "navigation-without-storage"])
def test_unconfirmed_preparation_reuses_its_request_after_reload(
    browser: Any, storage: bool
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    if not storage:
        page.add_init_script(
            "Object.defineProperty(window, 'sessionStorage', "
            "{get() { throw new DOMException('Storage disabled', 'SecurityError'); }});"
        )
    page.route(ORIGIN + "/**", api.dispatch)
    attempts: list[tuple[str, dict[str, Any]]] = []

    def lost(route: Any) -> None:
        attempts.append((route.request.url, route.request.post_data_json))
        route.abort()

    page.route(f"{ORIGIN}/api/v1/training-preparations/*", lost)
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_text("Prepare training data", exact=True).click()
        field = page.get_by_label("Development experiments")
        generate = page.get_by_role("button", name="Generate datasets")
        retry = page.get_by_role("button", name="Retry request")
        field.fill("37")
        decoder = page.locator("#preparation-profile")
        decoder.select_option("direction-32/2.3")
        generate.click()
        expect(retry).to_be_visible()
        if storage:
            page.reload()
        else:
            page.get_by_role("link", name="Analyses", exact=True).click()
            page.go_back()
        expect(field).to_have_value("37")
        expect(decoder).to_have_value("direction-32/2.3")
        decoder.select_option("direction-32/2.2")
        expect(generate).to_be_enabled()
        decoder.select_option("direction-32/2.3")
        expect(retry).to_be_enabled()
        field.fill("38")
        expect(generate).to_be_enabled()
        field.fill("37")
        expect(retry).to_be_enabled()
        population = page.get_by_label("Simulation data", exact=True)
        population.select_option("exchange_and_drift")
        expect(generate).to_be_enabled()
        population.select_option("exchange")
        retry.click()
        expect(page.locator("#preparation-status")).to_contain_text("Could not connect")
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        page.get_by_label("Steps per experiment").fill("128")
        generate.click()
        expect(retry).to_be_enabled()
        assert len(attempts) == 3
        assert attempts[2][0] != attempts[0][0]
        assert attempts[2][1] == {**attempts[0][1], "steps": 128}
    finally:
        page.close()


@pytest.mark.parametrize("reload", [False, True], ids=["defaults", "mixed-exact-after-reload"])
def test_opening_saved_preparation_confirms_only_the_matching_lost_request(
    browser: Any, reload: bool
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    submitted: list[Any] = []
    saved = _reserved_preparation(1, "prepared", "reserved")

    def preparation(route: Any) -> None:
        if route.request.method == "PUT":
            submitted.append(route.request)
            route.abort()
        else:
            route.fulfill(json=saved)

    page.route("**/training-preparations/*", preparation)
    page.route("**/training-preparations?*", lambda r: r.fulfill(json={"items": [saved]}))
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_text("Prepare training data", exact=True).click()
        if reload:
            page.get_by_label("Simulation data", exact=True).select_option("exchange_and_drift")
            page.locator("#preparation-profile").select_option("direction-32/2.3")
        development = page.get_by_label("Development experiments")
        development.fill("37")
        generate = page.get_by_role("button", name="Generate datasets")
        retry = page.get_by_role("button", name="Retry request")
        generate.click()
        expect(retry).to_be_enabled()
        if reload:
            page.reload()
            expect(retry).to_be_enabled()
        accepted_id = submitted[0].url.rsplit("/", 1)[1]
        # A read may return explicit defaults or a different JSON key order.
        request = {
            "analysis_profile_id": "direction-32/2.2",
            "population": "exchange",
            **submitted[0].post_data_json,
        }
        for resource_id, settings in [
            (saved["preparation_id"], request),
            (accepted_id, {**request, "steps": 128}),
            (accepted_id, request),
        ]:
            saved.update(
                preparation_id=resource_id,
                workspace_url="/training/new?preparation=" + resource_id,
                request=settings,
            )
            page.get_by_text("Saved preparations", exact=True).click()
            page.locator("#preparation-list a").click()
            expect(page.get_by_role("button", name="Use prepared data")).to_be_enabled()
            page.get_by_role("link", name="New preparation").click()
            if resource_id != accepted_id or settings != request:
                expect(retry).to_be_enabled()
                expect(development).to_have_value("37")
        expect(generate).to_be_enabled()
        expect(development).to_have_value("48")
        assert len(submitted) == 1
        assert (
            page.evaluate("sessionStorage.getItem('regimex.pending-preparation.v1.operator')")
            is None
        )
    finally:
        page.close()


def test_invalid_preparation_sizes_cannot_advertise_fractional_test_populations(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_text("Prepare training data", exact=True).click()
        field = page.get_by_label("Final dataset experiments")
        field.fill("3.5")
        expect(page.locator("#preparation-counts")).to_be_empty()
        field.fill("5")
        expect(page.locator("#preparation-counts")).to_contain_text("3 separate experiments")
    finally:
        page.close()


def test_small_generation_limit_keeps_the_available_population_usable(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    catalog: list[Any] = []
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/datasets?*", lambda route: catalog.append(route))
    try:
        with page.expect_request("**/api/v1/datasets?*"):
            page.goto(ORIGIN + "/training/new")
        page.get_by_text("Prepare training data", exact=True).click()
        population = page.get_by_label("Simulation data", exact=True)
        population.select_option("exchange_and_drift")
        catalog[0].fulfill(
            json={"items": [], "limit": 100, "offset": 0, "max_generation_experiments": 5}
        )
        expect(population).to_have_value("exchange")
        expect(population.locator('option[value="exchange_and_drift"]')).to_be_disabled()
        expect(page.locator("#preparation-status")).to_contain_text("at least 8")
        assert page.locator("#data-preparation-form").evaluate("form => form.checkValidity()")
    finally:
        page.close()
