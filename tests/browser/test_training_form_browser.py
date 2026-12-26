"""Configure training from the available datasets, benchmarks and model settings."""

import json
from typing import Any

import pytest
from support.browser import browser as browser
from support.workspace import (
    BASELINE,
    ORIGIN,
    POLICY,
    RUN_ID,
    SPEC,
    TCN,
    TrainingAPI,
)

from regimex.model_registry import (
    tcn_descriptor,
)


def test_hovered_training_help_floats_without_moving_fields(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        button = page.get_by_role("button", name="Help for Reserved benchmark")
        field = page.get_by_label("Reserved benchmark", exact=True)
        expect(button).to_be_visible()
        note = page.locator("#" + str(field.get_attribute("aria-describedby")))
        submit = page.get_by_role("button", name="Start training")
        expect(submit).to_be_enabled()
        position = "el => el.getBoundingClientRect().top + scrollY"
        initial_positions = [control.evaluate(position) for control in (field, submit)]

        button.hover()
        expect(note).to_be_visible()
        expect(note).to_contain_text("Its test labels stay sealed")
        assert [control.evaluate(position) for control in (field, submit)] == initial_positions
        assert note.evaluate("""tip => {
            const picker = document.getElementById("training-benchmark");
            return tip.getBoundingClientRect().bottom <= picker.getBoundingClientRect().top;
        }""")
        page.clock.install()
        note.hover()
        # Let the pointer's grace period for crossing the gap expire while reading the note.
        page.clock.run_for(1000)
        expect(note).to_be_visible()
        page.get_by_role("heading", name="New training run").hover()
        page.clock.run_for(1000)
        expect(note).to_be_hidden()

        button.click()
        page.get_by_role("heading", name="New training run").hover()
        page.clock.run_for(1000)
        expect(note).to_be_visible()
        name = page.get_by_label("Run name (optional)")
        name.click()
        expect(note).to_be_hidden()
        expect(name).to_be_focused()
    finally:
        page.close()


def test_pinned_help_near_the_top_keeps_its_picker_clickable(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": 320, "height": 580}, has_touch=True)
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        expect(page.get_by_role("button", name="Start training")).to_be_enabled()
        page.locator("#training-form-settings-label").click()
        help_button = page.get_by_role("button", name="Help for Reserved benchmark")
        help_button.evaluate("node => scrollBy(0, node.getBoundingClientRect().top - 18)")
        help_button.tap()
        page.keyboard.press("Tab")
        picker = page.get_by_label("Reserved benchmark", exact=True)
        expect(picker).to_be_focused()
        expect(page.get_by_role("tooltip")).to_be_visible()
        assert picker.evaluate("""node => {
            const box = node.getBoundingClientRect();
            return document.elementFromPoint(box.x + box.width/2, box.y + box.height/2) === node;
        }""")
        page.keyboard.press("Escape")
        page.clock.install()
        help_button.hover()
        page.clock.run_for(400)
        note = page.get_by_role("tooltip")
        expect(note).to_be_visible()
        picker.hover()
        page.clock.run_for(400)
        expect(note).to_be_visible()
        note.hover()
        page.clock.run_for(400)
        expect(note).to_be_visible()
    finally:
        page.close()


def test_training_help_opens_on_keyboard_focus_and_survives_form_updates(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        policy = page.get_by_text("Training policy", exact=True)
        expect(policy).to_be_visible()
        policy.press("Enter")
        field = page.get_by_label("Checks without improvement", exact=True)
        button = page.get_by_role("button", name="Help for Checks without improvement")
        before = field.input_value()
        note = page.locator("#" + str(field.get_attribute("aria-describedby")))
        field.focus()
        page.keyboard.press("Shift+Tab")
        expect(button).to_be_focused()
        expect(note).to_contain_text("validation interval macro-F1")
        expect(note).to_be_visible()
        page.keyboard.press("Escape")
        expect(note).to_be_hidden()
        expect(button).to_be_focused()

        page.keyboard.press("Tab")
        page.keyboard.press("Shift+Tab")
        expect(note).to_be_visible()
        page.keyboard.press("Tab")
        expect(field).to_be_focused()
        expect(note).to_be_hidden()
        page.keyboard.press("Shift+Tab")
        page.keyboard.press("Space")
        page.keyboard.press("Tab")
        expect(field).to_be_focused()
        expect(note).to_be_visible()
        page.keyboard.press("Escape")
        expect(note).to_be_hidden()
        expect(field).to_be_focused()
        expect(field).to_have_value(before)

        button.press("Enter")
        expect(note).to_be_visible()
        page.get_by_label("Architecture", exact=True).select_option("baseline")
        expect(note).to_be_hidden()
        seed_button = page.get_by_role("button", name="Help for Random seed", exact=True)
        seed_button.focus()
        seed = page.get_by_label("Random seed", exact=True)
        seed_note = page.locator("#" + str(seed.get_attribute("aria-describedby")))
        expect(seed_note).to_contain_text("logistic baseline")
        expect(seed_note).to_be_visible()
        assert not api.posts
    finally:
        page.close()


def test_training_help_on_phone_stays_onscreen_and_dismisses_on_tap(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": 320, "height": 440}, has_touch=True)
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        button = page.get_by_role("button", name="Help for Reserved benchmark")
        field = page.get_by_label("Reserved benchmark", exact=True)
        expect(button).to_be_visible()
        note = page.locator("#" + str(field.get_attribute("aria-describedby")))
        button.evaluate(
            "el => scrollTo(0, scrollY + el.getBoundingClientRect().bottom - innerHeight + 6)"
        )
        expect(note).to_be_hidden()
        button.tap()
        expect(note).to_be_visible()
        expect(button).to_have_attribute("aria-expanded", "true")
        bounds = note.bounding_box()
        assert bounds is not None
        assert 0 <= bounds["x"] < bounds["x"] + bounds["width"] <= 320
        assert 0 <= bounds["y"] < bounds["y"] + bounds["height"] <= 440
        anchor = button.bounding_box()
        assert anchor is not None
        assert (
            bounds["x"] <= anchor["x"] + anchor["width"]
            and bounds["x"] + bounds["width"] >= anchor["x"]
        )
        assert abs(bounds["y"] + bounds["height"] - anchor["y"]) <= 20
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        button.tap()
        expect(note).to_be_hidden()
        button.tap()
        expect(note).to_be_visible()
        page.get_by_role("heading", name="New training run").tap()
        expect(note).to_be_hidden()
        assert not api.posts
    finally:
        page.close()


def test_epoch_policy_uses_catalog_defaults_and_focuses_the_invalid_field(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        policy = page.get_by_text("Training policy", exact=True)
        expect(policy).to_be_visible()
        policy.press("Enter")
        budget = page.get_by_label("Training budget")
        expect(budget).to_have_value("epochs")
        epochs = page.get_by_label("Maximum epochs", exact=True)
        expect(epochs).to_have_value("2")
        seeds = page.get_by_label("Random seeds", exact=True)
        assert [int(value) for value in seeds.input_value().split(",")] == POLICY["seeds"]
        epochs.fill("12")
        seeds.fill("5, 7")
        batch_size = page.get_by_label("Batch size")
        batch_size.fill("0")
        policy.press("Enter")
        expect(batch_size).to_be_hidden()
        start = page.get_by_role("button", name="Start training")
        expect(start).to_be_enabled()
        start.press("Enter")
        expect(batch_size).to_be_focused()
        assert batch_size.evaluate("field => field.validity.rangeUnderflow")
        assert not api.posts

        batch_size.fill("8")
        page.get_by_label("Learning rate").fill("0.01")
        page.get_by_label("Weight decay").fill("0")
        page.get_by_label("Epochs between validation checks").fill("3")
        page.get_by_label("Checks without improvement").fill("2")
        start.press("Enter")
        expect(page.get_by_role("heading", name="TCN · development")).to_be_visible()
        assert api.posts[0][1]["policy"] == {
            **POLICY,
            "epochs": 12,
            "seeds": [5, 7],
            "batch_size": 8,
            "learning_rate": 0.01,
            "weight_decay": 0,
            "validation_interval": 3,
            "patience": 2,
        }
    finally:
        page.close()


def test_workspace_limits_follow_the_selected_training_budget(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    architecture = {
        **TCN,
        "architecture_id": "custom-optimizer",
        "default_training_policy": {
            **POLICY,
            "optimizer": "lbfgs",
            "epochs": 55,
            "seeds": [5, 8, 13],
        },
        "supported_optimizers": ["lbfgs", "adamw"],
        "max_training_seeds": 2,
        "max_training_epochs": 7,
        "max_training_updates": 3,
    }
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [architecture]})
    )
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_text("Training policy", exact=True).click()
        epochs = page.get_by_label("Maximum epochs")
        repeats = page.get_by_label("Training repeats")
        seeds = page.get_by_label("Random seeds", exact=True)
        expect(epochs).to_have_value("7")
        expect(epochs).to_have_attribute("max", "7")
        expect(repeats).to_have_attribute("max", "2")
        expect(seeds).to_have_value("5, 8")
        expect(page.get_by_label("Optimizer", exact=True)).to_have_value("lbfgs")
        start = page.get_by_role("button", name="Start training")
        epochs.fill("8")
        start.click()
        expect(epochs).to_be_focused()
        expect(epochs).to_have_value("8")
        epochs.fill("6")
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.get_by_label("Run configuration (JSON)")
        use_form = page.get_by_role("button", name="Use form")
        # Omitting epochs means the API default of 30, not the form's suggested 7.
        editor.fill('{"optimizer":"lbfgs","seeds":[5]}')
        use_form.click()
        expect(page.locator("#training-prerequisite")).to_contain_text("7 epochs per repeat")
        start.click()
        expect(page.locator("#training-submit-status")).to_contain_text("7 epochs per repeat")
        # Raw and form submissions enforce the workspace's update count per repeat.
        fixed = {"updates": 4, "validation_updates": [4], "seeds": [5, 8]}
        editor.fill(json.dumps(fixed))
        start.click()
        expect(page.locator("#training-submit-status")).to_contain_text("3 updates per repeat")
        expect(editor).to_have_value(json.dumps(fixed))
        assert not api.posts
        fixed.update(updates=3, validation_updates=[3])
        editor.fill(json.dumps(fixed))
        use_form.click()
        expect(editor).to_be_hidden()
        updates = page.get_by_label("Updates per seed")
        expect(updates).to_have_attribute("max", "3")
        expect(updates).to_have_value("3")
        expect(seeds).to_have_value("5, 8")
        page.get_by_role("button", name="Help for Updates per seed").click()
        expect(page.get_by_role("tooltip")).to_contain_text("3 updates per repeat")
        page.keyboard.press("Escape")
        start.click()
        expect(page.locator("#training-detail")).to_be_visible()
        assert api.posts[0][1]["policy"] == fixed
    finally:
        page.close()


def test_one_repeat_workspace_keeps_tcn_epoch_controls(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    architecture = tcn_descriptor().describe(max_training_seeds=1).model_dump(mode="json")
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [architecture]})
    )
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_text("Training policy", exact=True).click()
        expect(page.get_by_label("Training repeats")).to_have_attribute("max", "1")
        expect(page.get_by_label("Random seeds", exact=True)).to_have_value("11")
        page.get_by_label("Maximum epochs").fill("2")
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-detail")).to_be_visible()
        assert api.posts[0][1]["policy"] == {
            **architecture["default_training_policy"],
            "seeds": [11],
            "epochs": 2,
        }
    finally:
        page.close()


def test_routed_experts_exposes_router_settings_alongside_epoch_training(browser: Any) -> None:
    from regimex.model_registry import routed_experts_descriptor

    expect = pytest.importorskip("playwright.sync_api").expect
    descriptor = routed_experts_descriptor().describe().model_dump(mode="json")
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": 375, "height": 780})
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [TCN, descriptor]})
    )
    try:
        page.goto(ORIGIN + "/training/new")
        architecture = page.get_by_label("Architecture", exact=True)
        architecture.select_option(label="Routed TCN + Segment MoE")
        for key, default in (("trees", "96"), ("max_depth", "8"), ("min_samples_leaf", "8")):
            title = descriptor["parameter_schema"]["properties"][key]["title"]
            expect(page.get_by_label(title, exact=True)).to_have_value(default)
        page.get_by_role("button", name="Help for Minimum instruments per leaf").click()
        expect(page.get_by_role("tooltip")).to_contain_text("calibration instruments")
        expect(page.get_by_role("tooltip")).to_contain_text("development experiments")
        trees = page.locator("#training-parameter-trees")
        trees.fill("32")
        architecture.select_option("tcn")
        expect(trees).to_have_count(0)
        architecture.select_option("routed-experts")
        expect(trees).to_have_value("32")
        page.get_by_text("Training policy", exact=True).click()
        epochs = page.get_by_label("Maximum epochs", exact=True)
        epochs.fill("3")
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.get_by_label("Run configuration (JSON)")
        request = json.loads(editor.input_value())
        assert request["parameters"] == {"trees": 32}
        assert request["policy"]["epochs"] == 3 and request["policy"]["optimizer"] == "adamw"
        request["parameters"]["max_depth"] = 4
        editor.fill(json.dumps(request))
        page.get_by_role("button", name="Use form").click()
        expect(page.locator("#training-parameter-max_depth")).to_have_value("4")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-detail")).to_be_visible()
        assert api.posts[0][:2] == ("training-runs", request)
    finally:
        page.close()


def test_references_must_belong_to_the_selected_dataset(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    wrong = api.read("reference-sets", "dataset_id=development")
    assert isinstance(wrong, dict)
    for item in wrong["items"]:
        item["dataset_id"] = "other"
    page.route("**/reference-sets?*", lambda r: r.fulfill(json=wrong), times=1)
    try:
        page.goto(ORIGIN + "/training/new")
        hint = page.locator("#training-prerequisite")
        expect(hint).to_contain_text("different dataset")
        start = page.get_by_role("button", name="Start training")
        expect(start).to_be_disabled()
        hint.get_by_role("button", name="Retry").click()
        expect(start).to_be_enabled()
        expect(page.get_by_label("Training labels")).to_have_value("training-labels")
        assert api.posts == []
    finally:
        page.close()


def test_leaving_during_reference_loading_keeps_usable_draft_selections(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.benchmarks["other"] = ["other-first", "other-second"]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    train_refs = [
        {
            "reference_set_id": f"other-{i}",
            "dataset_id": "other",
            "partition": "train",
            "current_training_profile": True,
        }
        for i in range(100)
    ]
    page.route(
        "**/reference-sets?dataset_id=other&*offset=0",
        lambda r: r.fulfill(json={"items": train_refs}),
    )
    held: list[Any] = []
    try:
        page.goto(ORIGIN + "/training")
        page.get_by_role("link", name="New run", exact=True).click()
        start = page.get_by_role("button", name="Start training")
        expect(start).to_be_enabled()
        dataset = page.get_by_label("Development dataset")
        benchmark = page.get_by_label("Reserved benchmark")
        refs = "**/reference-sets?dataset_id=other&*offset=100"
        page.route(refs, lambda route: held.append(route), times=1)
        with page.expect_request(refs):
            dataset.select_option("other")
        page.go_back()
        page.go_forward()
        expect(benchmark).to_have_value("other-first")
        expect(start).to_be_enabled()
        benchmark.select_option("other-second")
        api.dispatch(held.pop())
        page.go_back()
        page.route(refs, lambda route: held.append(route), times=1)
        with page.expect_request(refs):
            page.go_forward()
        page.go_back()
        page.go_forward()
        expect(benchmark).to_have_value("other-second")
        expect(start).to_be_enabled()
        api.dispatch(held.pop())
        page.go_back()
        api.benchmarks["other"] = ["replacement"]
        page.go_forward()
        expect(benchmark).to_have_value("")
        expect(page.locator("#training-prerequisite")).to_contain_text(
            "saved selection is unavailable"
        )
        benchmark.select_option("replacement")
        expect(start).to_be_enabled()
        expect(page.locator("#training-prerequisite")).to_be_hidden()
    finally:
        page.close()


def test_benchmark_options_follow_the_selected_development_dataset(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.benchmarks["other"] = ["other-selection", "repeat-selection"]
    api.benchmarks["waiting"] = []
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN)
        page.get_by_role("link", name="Training", exact=True).click()
        page.get_by_role("link", name="New run", exact=True).click()
        dataset = page.get_by_label("Development dataset")
        benchmark = page.get_by_label("Reserved benchmark")
        start = page.get_by_role("button", name="Start training")
        expect(benchmark).to_have_value("selection-v1")
        expect(start).to_be_enabled()
        dataset.select_option("other")
        expect(benchmark.locator("option")).to_have_text(["other-selection", "repeat-selection"])
        benchmark.select_option("repeat-selection")

        held: list[Any] = []
        page.route(
            "**/training-options/benchmarks?dataset_id=waiting", lambda route: held.append(route)
        )
        with page.expect_request(lambda req: "benchmarks?dataset_id=waiting" in req.url):
            dataset.select_option("waiting")
        expect(start).to_be_disabled()
        assert len(held) == 1
        held[0].fulfill(json={"benchmark_ids": []})
        expect(benchmark).to_have_value("")
        expect(page.locator("#training-prerequisite")).to_contain_text(
            "This dataset has no benchmark open for model selection."
        )
        expect(page.get_by_role("link", name="Start benchmark selection")).to_be_visible()
        expect(start).to_be_disabled()
        retry = "**/training-options/benchmarks?dataset_id=development"
        page.route(retry, lambda request: request.abort("connectionreset"))
        dataset.select_option("development")
        expect(start).to_be_disabled()
        retry_button = page.get_by_role("button", name="Retry")
        expect(retry_button).to_be_visible()
        page.unroute(retry)
        retry_button.press("Enter")
        expect(benchmark).to_have_value("selection-v1")
        expect(start).to_be_enabled()
        expect(page.locator("#training-prerequisite")).to_be_hidden()

        with page.expect_request(lambda req: "benchmarks?dataset_id=waiting" in req.url):
            dataset.select_option("waiting")
        expect(start).to_be_disabled()
        dataset.select_option("other")
        expect(benchmark).to_have_value("other-selection")
        with page.expect_request_finished(lambda req: "benchmarks?dataset_id=waiting" in req.url):
            held[-1].fulfill(json={"benchmark_ids": []})
        expect(benchmark).to_have_value("other-selection")
        expect(start).to_be_enabled()
    finally:
        page.close()


def test_policy_drafts_survive_architecture_changes_and_browser_navigation(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training")
        page.get_by_role("link", name="New run", exact=True).click()
        new_run = page.get_by_role("heading", name="New training run")
        expect(new_run).to_be_visible()
        page.get_by_text("Training policy", exact=True).click()
        page.get_by_text("Advanced settings", exact=True).click()
        parameters = page.get_by_label("Model configuration (JSON)")
        parameters.fill('{"channels": 8}')
        architecture = page.get_by_label("Architecture")
        epochs = page.get_by_label("Maximum epochs", exact=True)
        epochs.fill("8")
        architecture.select_option("baseline")
        seed = page.get_by_label("Random seed", exact=True)
        expect(seed).to_have_value("11")
        seed.fill("")
        page.get_by_role("button", name="Generate seed", exact=True).click()
        assert 0 <= int(seed.input_value()) < 2**32
        expect(parameters).to_have_value("{}")
        for label in (
            "Training budget",
            "Training repeats",
            "Batch size",
            "Learning rate",
            "Weight decay",
            "Maximum epochs",
            "Epochs between validation checks",
            "Checks without improvement",
        ):
            expect(page.get_by_label(label, exact=True)).to_be_hidden()
        seed.fill("19")
        parameters.fill('{"context_sizes": [4, 16]}')
        architecture.select_option("tcn")
        expect(parameters).to_have_value('{"channels": 8}')
        expect(epochs).to_have_value("8")
        architecture.select_option("baseline")
        expect(seed).to_have_value("19")
        runtime = page.get_by_label("Training resources")
        runtime.fill('{"threads": 2}')
        name = page.get_by_label("Run name (optional)")
        name.fill("Weekend baseline")
        page.go_back()
        expect(page.get_by_text("No current runs.")).to_be_visible()
        held: list[Any] = []
        page.route("**/api/v1/architectures?*", lambda r: held.append(r), times=1)
        with page.expect_request("**/api/v1/architectures?*"):
            page.go_forward()
        expect(new_run).to_be_visible()
        expect(parameters).to_be_disabled()
        expect(runtime).to_have_value('{"threads": 2}')
        runtime.fill('{"threads": 3}')
        api.dispatch(held.pop())
        expect(page.get_by_role("button", name="Start training")).to_be_enabled()
        expect(runtime).to_have_value('{"threads": 3}')
        expect(name).to_have_value("Weekend baseline")
        expect(seed).to_be_visible()
        expect(seed).to_have_value("19")
        page.get_by_role("button", name="Start training").click()
        expect(page.get_by_role("heading", name="Weekend baseline")).to_be_visible()
        assert api.posts[0][1] == {
            **SPEC,
            "architecture_id": "baseline",
            "display_name": "Weekend baseline",
            "training_runtime": {"threads": 3},
            "parameters": {"context_sizes": [4, 16]},
            "policy": {**BASELINE["default_training_policy"], "seeds": [19]},
        }
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 912])
def test_training_choices_fit_on_phone_and_tablet(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": width, "height": 800}, has_touch=True)
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        expect(page.get_by_role("button", name="Start training")).to_be_enabled()
        clipped = page.locator("#training-fields select:visible").evaluate_all(
            # Measure the selected option with Chromium's own arrow and text insets.
            """choices => choices.filter(choice => {
                const probe = choice.cloneNode(false);
                probe.removeAttribute("id");
                probe.append(choice.selectedOptions[0].cloneNode(true));
                const style = getComputedStyle(choice);
                Object.assign(probe.style, {
                    position: "absolute", visibility: "hidden", width: "max-content",
                    maxWidth: "none", font: style.font, padding: style.padding,
                    letterSpacing: style.letterSpacing,
                });
                choice.after(probe);
                const clipped = probe.clientWidth > choice.clientWidth;
                probe.remove();
                return clipped;
            }).map(choice => choice.id)"""
        )
        assert clipped == []
        assert page.locator("#training-config summary:visible").evaluate_all(
            "items => items.length && items.every(el => el.getBoundingClientRect().height >= 32)"
        )
        dataset = page.get_by_label("Development dataset")
        dataset.press("Shift+Tab")
        details = page.locator("#training-dataset-help .choice-details")
        expect(details).to_be_visible()
        expect(details).to_contain_text(dataset.input_value())
        expect(details).to_contain_text("4 train · 2 validation")
        assert details.evaluate("el => el.scrollWidth <= el.clientWidth")
    finally:
        page.close()


def test_model_size_presets_edit_the_layout_and_identify_saved_runs(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run.update(trainable_parameters=135555)
    api.runs.append(api.run)
    page = browser.new_page(viewport={"width": 320, "height": 800})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.locator("#training-detail-title")).to_contain_text("TCN · 135,555 parameters")
        page.get_by_role("link", name="New run", exact=True).click()
        size = page.locator("#training-size")
        expect(size.locator("option:checked")).to_have_text("32 channels · 35,011 parameters")
        for field in ("training-architecture", "training-size"):
            select = page.locator("#" + field)
            label = select.locator("option:checked").inner_text()
            select.press("Shift+Tab")
            help_text = page.locator("#" + field + "-help")
            expect(help_text).to_be_visible()
            assert label in help_text.inner_text()
            assert help_text.evaluate("el => el.scrollWidth <= el.clientWidth")
            page.keyboard.press("Escape")
        size.select_option(label="16 channels · 9,315 parameters")
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.locator("#training-json")
        imported = json.loads(editor.input_value())
        assert imported["parameters"] == {"channels": 16}
        imported["parameters"].update(dropout=0.24, dilations=[1, 4], side_slopes=True)
        editor.fill(json.dumps(imported))
        page.get_by_role("button", name="Use form").click()
        expect(size.locator("option:checked")).to_have_text("Custom size (JSON)")
        size.select_option(label="64 channels · 135,555 parameters")
        page.get_by_role("button", name="Edit JSON").click()
        assert json.loads(editor.input_value())["parameters"] == {"channels": 64, "dropout": 0.24}
        page.get_by_role("button", name="Use form").click()
        page.locator("#training-architecture").select_option("baseline")
        expect(size).to_be_hidden()
        page.locator("#training-architecture").select_option("tcn")
        expect(size.locator("option:checked")).to_have_text("64 channels · 135,555 parameters")
        size.select_option(label="Custom size (JSON)")
        configuration = page.locator("#training-parameters")
        expect(configuration).to_be_focused()
        configuration.fill('{"dropout":0.0,"smoothing":0.10000000000000001}')
        size.select_option(label="48 channels · 77,091 parameters")
        updated = configuration.input_value()
        assert '"dropout": 0.0' in updated and '"smoothing": 0.10000000000000001' in updated
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()
