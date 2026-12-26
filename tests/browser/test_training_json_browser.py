"""Preserve training settings and numeric precision when switching editors."""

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
    FixedUpdatePolicy,
    adaptive_descriptor,
    segment_moe_descriptor,
)


def test_json_policy_requires_integer_tokens_in_both_editors(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.get_by_label("Run configuration (JSON)")
        use_form = page.get_by_role("button", name="Use form")
        start = page.get_by_role("button", name="Start training")
        for field, literal in (
            ("epochs", "2.0"),
            ("seeds", "[11e0]"),
            ("validation_updates", "[3.0]"),
        ):
            editor.fill('{"optimizer":"adamw","' + field + '":' + literal + "}")
            use_form.click()
            expect(editor).to_be_visible()
            expect(page.locator("#training-prerequisite")).to_contain_text(
                "JSON integer for " + field
            )
            start.click()
            expect(page.locator("#training-submit-status")).to_contain_text(
                "JSON integer for " + field
            )
        assert not api.posts
        editor.fill('{"optimizer":"adamw","epochs":2,"weight_decay":2.0}')
        use_form.click()
        expect(editor).to_be_hidden()
        expect(page.get_by_label("Maximum epochs")).to_have_value("2")
        start.click()
        expect(page.locator("#training-detail")).to_be_visible()
        assert api.posts[0][1]["policy"]["epochs"] == 2
    finally:
        page.close()


def test_repeat_count_and_generated_seeds_round_trip_through_run_json(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": 320, "height": 640})
    page.route(ORIGIN + "/**", api.dispatch)
    architecture = {**TCN, "default_training_policy": POLICY, "max_training_seeds": 5}
    page.route(
        ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [architecture]})
    )
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_text("Training policy", exact=True).click()
        repeats = page.get_by_label("Training repeats", exact=True)
        seeds = page.get_by_label("Random seeds", exact=True)
        expect(repeats).to_have_value(str(len(POLICY["seeds"])))
        seeds.fill("0, 4294967295, 7")
        expect(repeats).to_have_value("3")
        repeats.fill("1")
        expect(seeds).to_have_value("0")
        # Each draw repeats once so extending a list must handle collisions.
        page.evaluate("""() => {
            let draws = 0;
            crypto.getRandomValues = words => {
                for (let i = 0; i < words.length; i++) words[i] = Math.floor(draws++ / 2);
                return words;
            };
        }""")
        expect(repeats).to_have_attribute("max", "5")
        repeats.fill("5")
        expanded = [int(value) for value in seeds.input_value().split(",")]
        assert len(expanded) == len(set(expanded)) == 5 and expanded[0] == 0
        repeats.fill("6")
        start = page.get_by_role("button", name="Start training")
        start.click()
        expect(repeats).to_be_focused()
        assert not api.posts

        repeats.fill("4")
        generate = page.get_by_role("button", name="Generate seeds", exact=True)
        for control in (repeats, seeds, generate):
            box = control.bounding_box()
            assert box and 0 <= box["x"] < box["x"] + box["width"] <= 320
        generate.press("Enter")
        generated = [int(value) for value in seeds.input_value().split(",")]
        assert len(generated) == len(set(generated)) == 4 and generated != expanded[:4]
        assert all(0 <= value < 2**32 for value in generated)
        page.get_by_role("button", name="Edit JSON").click()
        expected_policy = {**POLICY, "seeds": generated}
        editor = page.get_by_label("Run configuration (JSON)")
        assert json.loads(editor.input_value())["policy"] == expected_policy
        page.get_by_role("button", name="Use form").click()
        expect(repeats).to_have_value("4")
        start.click()
        expect(page.get_by_role("heading", name="TCN · development")).to_be_visible()
        assert api.posts[0][1]["policy"] == expected_policy
    finally:
        page.close()


@pytest.mark.parametrize("custom", [False, True], ids=["automatic", "custom"])
def test_update_budget_submits_only_update_settings(browser: Any, custom: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        policy = page.get_by_text("Training policy", exact=True)
        expect(policy).to_be_visible()
        policy.press("Enter")
        page.get_by_label("Training budget").select_option("updates")
        for label in (
            "Maximum epochs",
            "Checks without improvement",
            "Epochs between validation checks",
        ):
            expect(page.get_by_label(label, exact=True)).to_be_hidden()
        page.get_by_label("Updates per seed").fill("3")
        checkpoints = page.get_by_label("Validation checkpoints")
        start = page.get_by_role("button", name="Start training")
        expect(start).to_be_enabled()
        if custom:
            checkpoints.fill("1, 2")
            start.press("Enter")
            expect(checkpoints).to_be_focused()
            expect(checkpoints).to_have_attribute("aria-invalid", "true")
            assert not api.posts
            checkpoints.fill("1, 3")
        else:
            expect(checkpoints).to_have_value("")

        start.press("Enter")
        expect(page.get_by_role("heading", name="TCN · development")).to_be_visible()
        expected = FixedUpdatePolicy(
            seeds=(11, 23), updates=3, validation_updates=(1, 3) if custom else (1, 2, 3)
        )
        assert api.posts[0][1]["policy"] == expected.model_dump(mode="json")
    finally:
        page.close()


@pytest.mark.parametrize("submit_in_json", [False, True], ids=["use-form", "start-in-json"])
def test_pasting_a_policy_preserves_the_rest_of_the_run(browser: Any, submit_in_json: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.drop_first_training_response = not submit_in_json
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_label("Run name (optional)").fill("Checkpoint run")
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.get_by_label("Run configuration (JSON)")
        policy = FixedUpdatePolicy(
            seeds=(4,),
            updates=6,
            validation_updates=(2, 6),
            learning_rate=0.025,
        ).model_dump(mode="json", exclude_unset=True)
        editor.fill(json.dumps(policy))
        start = page.get_by_role("button", name="Start training")
        if not submit_in_json:
            start.click()
            expect(page.locator("#training-submit-status")).to_contain_text("Could not connect")
            page.get_by_role("button", name="Use form").click()
            expect(editor).to_be_hidden()
            page.get_by_text("Training policy", exact=True).click()
            expect(page.get_by_label("Training budget")).to_have_value("updates")
            expect(page.get_by_label("Updates per seed")).to_have_value("6")
            expect(page.get_by_label("Learning rate")).to_have_value("0.025")
            expect(page.get_by_label("Random seeds", exact=True)).to_have_value("4")
            expect(page.get_by_label("Training repeats", exact=True)).to_have_value("1")
        start.click()
        expect(page.get_by_role("heading", name="Checkpoint run")).to_be_visible()
        assert api.posts[0][1] == {**SPEC, "display_name": "Checkpoint run", "policy": policy}
        if not submit_in_json:
            assert api.posts[0] == api.posts[1]
    finally:
        page.close()


def test_run_json_returns_to_the_form_with_the_selected_dataset_and_references(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.benchmarks["prices"] = ["prices-selection"]
    page = browser.new_page(viewport={"width": 320, "height": 800})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        start = page.get_by_role("button", name="Start training")
        expect(start).to_be_enabled()
        edit = page.get_by_role("button", name="Edit JSON")
        edit.click()
        editor = page.get_by_label("Run configuration (JSON)")
        assert json.loads(editor.input_value()) == SPEC
        editor.fill('{"policy":')
        start.click()
        expect(editor).to_be_focused()
        expect(editor).to_have_value('{"policy":')
        assert not api.posts

        request = {
            **SPEC,
            "architecture_id": "baseline",
            "dataset_id": "prices",
            "display_name": "Price sensitivity",
            "analysis_profile_id": "direction-32/2.2",
            "benchmark_selection_id": "prices-selection",
            "labels_reference_set_id": "prices-train",
            "validation_reference_set_id": "prices-validation",
            "policy": {**BASELINE["default_training_policy"], "seeds": [8]},
            "parameters": {"regularization": [0.5, 2]},
            "training_runtime": {"threads": 1},
            "inference_runtime": {"max_batch_size": 32},
        }
        use_form = page.get_by_role("button", name="Use form")
        editor.fill(json.dumps({**request, "analysis_profile_id": "direction-32/2.3"}))
        use_form.click()
        expect(page.locator("#training-prerequisite")).to_contain_text("decoder is unavailable")
        expect(editor).to_be_focused()
        invalid = json.dumps({**request, "validation_reference_set_id": "unknown-reference"})
        editor.fill(invalid)
        use_form.click()
        expect(editor).to_be_focused()
        expect(editor).to_have_value(invalid)
        assert not api.posts

        editor.fill(json.dumps(request))
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        use_form.click()
        expect(editor).to_be_hidden()
        expect(page.get_by_label("Development dataset")).to_have_value("prices")
        expect(page.get_by_label("Training labels")).to_have_value("prices-train")
        expect(page.get_by_label("Validation labels")).to_have_value("prices-validation")
        expect(page.get_by_label("Reserved benchmark")).to_have_value("prices-selection")
        expect(page.get_by_label("Architecture")).to_have_value("baseline")
        edit.click()
        assert json.loads(editor.input_value()) == request
        request["training_runtime"] = {"memory_budget_bytes": 9007199254740993}
        editor.fill(json.dumps(request))
        use_form.click()
        expect(editor).to_be_hidden()
        assert (
            json.loads(page.locator("#training-runtime").input_value())
            == request["training_runtime"]
        )
        start.click()
        expect(page.get_by_role("heading", name="Price sensitivity")).to_be_visible()
        assert api.posts[0][1] == request
    finally:
        page.close()


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ('{"trees":999}', "Number of trees must be a whole number from 1 to 128."),
        ('{"trees":30.00000000000000001}', "Number of trees"),
        ('{"feature_set":"unavailable"}', "Price features"),
    ],
)
def test_discard_after_invalid_json_import_restores_original_draft(
    browser: Any, parameters: str, message: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    forest = adaptive_descriptor().describe().model_dump(mode="json")
    page.route(
        ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [TCN, forest]})
    )
    try:
        page.goto(ORIGIN + "/training/new")
        architecture = page.get_by_label("Architecture")
        trees = page.get_by_label("Number of trees", exact=True)
        architecture.select_option("adaptive")
        trees.fill("24")
        architecture.select_option("tcn")
        edit = page.get_by_role("button", name="Edit JSON")
        edit.click()
        editor = page.get_by_label("Run configuration (JSON)")
        original = {
            **json.loads(editor.input_value()),
            "display_name": "Original TCN",
            "policy": {"optimizer": "adamw", "seeds": [17, 31], "epochs": 7},
            "training_runtime": {"memory_budget_bytes": 9007199254740993},
        }
        text = json.dumps(original, indent=1)
        editor.fill(text)
        use_form = page.get_by_role("button", name="Use form")
        use_form.click()
        expect(editor).to_be_hidden()
        edit.click()
        expect(editor).to_have_value(text)
        pasted = json.dumps(
            {
                **original,
                "architecture_id": "adaptive",
                "display_name": "Changed forest",
                "policy": {"optimizer": "extra_trees", "seeds": [99]},
                "parameters": {},
            }
        ).replace('"parameters": {}', '"parameters": ' + parameters)
        editor.fill(pasted)
        use_form.click()
        expect(editor).to_be_focused()
        expect(editor).to_have_value(pasted)
        expect(editor).to_have_attribute("aria-invalid", "true")
        expect(editor).to_have_attribute("aria-errormessage", "training-prerequisite")
        expect(page.locator("#training-prerequisite")).to_contain_text(message)
        page.get_by_role("button", name="Discard JSON edits").click()
        expect(architecture).to_have_value("tcn")
        expect(page.get_by_label("Run name (optional)")).to_have_value("Original TCN")
        expect(page.get_by_label("Random seeds", exact=True)).to_have_value("17, 31")
        architecture.select_option("adaptive")
        expect(trees).to_have_value("24")
        architecture.select_option("tcn")
        edit.click()
        expect(editor).to_have_value(text)
        use_form.click()
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-detail")).to_be_visible()
        assert api.posts[0][1] == original
    finally:
        page.close()


def test_segment_moe_copy_preserves_numbers_and_rejects_retired_id(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    descriptor = segment_moe_descriptor().describe().model_dump(mode="json")
    api.run["training"].update(
        architecture_id="segment-moe",
        policy=descriptor["default_training_policy"],
        training_runtime={"memory_budget_bytes": 9007199254740993},
    )
    api.runs.append(api.run)
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [descriptor]}))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        expect(page.get_by_role("heading", name="Segment MoE · development")).to_be_visible()
        saved = json.loads(page.locator("#training-settings").text_content())
        assert saved["architecture_id"] == "segment-moe"
        assert saved["training_runtime"]["memory_budget_bytes"] == 9007199254740993
        page.get_by_role("button", name="Reuse settings").click()
        picker = page.get_by_label("Architecture")
        expect(picker).to_have_value("segment-moe")
        expect(picker.locator("option")).to_have_text(["Segment MoE"])
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.get_by_label("Run configuration (JSON)")
        assert json.loads(editor.input_value()) == saved
        editor.fill(json.dumps({**saved, "architecture_id": "persistence"}))
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-submit-status")).to_contain_text("segment-moe")
        expect(editor).to_be_focused()
        assert not api.posts
        editor.fill(json.dumps(saved))
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-detail")).to_be_visible()
        assert api.posts[0][1] == saved
    finally:
        page.close()


def test_segment_moe_weighting_is_opt_in_and_round_trips_through_json(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    descriptor = segment_moe_descriptor().describe().model_dump(mode="json")
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": 375, "height": 780})
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [descriptor]}))
    try:
        page.goto(ORIGIN + "/training/new")
        weighting = page.get_by_label("Label weighting", exact=True)
        expect(weighting).to_have_value("uniform")
        weighting.select_option(label="Stability")
        page.get_by_role("button", name="Edit JSON").click()
        request = json.loads(page.get_by_label("Run configuration (JSON)").input_value())
        assert request["parameters"] == {"label_weighting": "stability"}
        page.get_by_role("button", name="Use form").click()
        expect(weighting).to_have_value("stability")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-detail")).to_be_visible()
        assert api.posts[0][:2] == ("training-runs", request)
    finally:
        page.close()


def test_copy_opens_unrepresentable_settings_in_json_with_a_working_form(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    forest = adaptive_descriptor().describe().model_dump(mode="json")
    api.run["training"].update(
        architecture_id="adaptive",
        parameters={"trees": 999},
        policy=forest["default_training_policy"],
    )
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [TCN, forest]})
    )
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        page.get_by_role("button", name="Reuse settings").click()
        editor = page.get_by_label("Run configuration (JSON)")
        expect(editor).to_be_focused()
        expect(page.locator("#training-prerequisite")).to_contain_text("Number of trees")
        assert json.loads(editor.input_value())["parameters"] == {"trees": 999}
        page.get_by_role("button", name="Discard JSON edits").click()
        expect(page.get_by_label("Architecture")).to_have_value("tcn")
        expect(page.get_by_role("button", name="Start training")).to_be_enabled()
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize("edit_json", [False, True], ids=["form", "policy-paste"])
def test_advanced_json_preserves_numeric_literals(browser: Any, edit_json: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        page.locator("#training-advanced-settings > summary").click()
        page.locator("#training-parameters").fill('{"plugin":[8.0,"8.0",1e-7,-0.0]}')
        page.locator("#training-runtime").fill('{"memory_budget_bytes":9007199254740993}')
        page.locator("#training-inference").fill('{"model_cache_budget_bytes":9007199254740995}')
        if edit_json:
            page.get_by_role("button", name="Edit JSON").click()
            editor = page.get_by_label("Run configuration (JSON)")
            assert "9007199254740993" in editor.input_value()
            editor.fill(json.dumps(POLICY))
            page.get_by_role("button", name="Use form").click()
            expect(editor).to_be_hidden()
            assert "8.0" in page.locator("#training-parameters").input_value()
            page.get_by_label("Run name (optional)").fill("Edited after import")
        with page.expect_request(
            lambda r: r.method == "POST" and r.url.endswith("/training-runs")
        ) as request:
            page.get_by_role("button", name="Start training").click()
        raw = request.value.post_data
        assert raw is not None
        assert all(
            token in raw
            for token in ("8.0", "1e-7", "-0.0", "9007199254740993", "9007199254740995")
        )
        parameters = json.loads(raw)["parameters"]["plugin"]
        assert isinstance(parameters[0], float) and parameters[1] == "8.0"
        expect(page.locator("#training-detail")).to_be_visible()
    finally:
        page.close()


def test_invalid_json_draft_survives_back_forward_until_discarded(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": 390, "height": 430})
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training")
        page.get_by_role("link", name="New run", exact=True).click()
        name = page.get_by_label("Run name (optional)")
        name.fill("Draft before paste")
        page.get_by_role("button", name="Edit JSON").click()
        editor = page.get_by_label("Run configuration (JSON)")
        invalid = '{"optimizer": "adamw",'
        editor.fill(invalid)
        page.get_by_role("button", name="Use form").click()
        expect(editor).to_be_focused()
        expect(page.locator("#training-prerequisite")).to_be_in_viewport(ratio=1)
        expect(editor).to_be_in_viewport()
        page.go_back()
        expect(page.get_by_text("No current runs.")).to_be_visible()
        page.go_forward()
        expect(editor).to_be_visible()
        expect(editor).to_have_value(invalid)
        page.get_by_role("button", name="Discard JSON edits").click()
        expect(name).to_be_visible()
        expect(name).to_have_value("Draft before paste")
        page.get_by_role("button", name="Edit JSON").click()
        assert json.loads(editor.input_value()) == {**SPEC, "display_name": "Draft before paste"}
        assert not api.posts
    finally:
        page.close()


@pytest.mark.parametrize("width", [360, 1280], ids=["phone", "desktop"])
def test_adaptive_form_edits_forest_settings_and_round_trips_json(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page(viewport={"width": width, "height": 800})
    page.route(ORIGIN + "/**", api.dispatch)
    adaptive = adaptive_descriptor().describe().model_dump(mode="json")
    page.route(
        ORIGIN + "/api/v1/architectures*", lambda r: r.fulfill(json={"items": [adaptive, TCN]})
    )
    try:
        page.goto(ORIGIN + "/training")
        page.get_by_role("link", name="New run", exact=True).click()
        expect(page.get_by_label("Architecture")).to_have_value("adaptive")
        trees = page.get_by_label("Number of trees", exact=True)
        depth = page.get_by_label("Maximum tree depth", exact=True)
        features = page.get_by_label("Price features", exact=True)
        weights = page.get_by_label("Training weights", exact=True)
        expect(trees).to_have_value("40")
        expect(depth).to_have_value("12")
        expect(features).to_have_value("greedy")
        expect(weights).to_have_value("per_step")
        gap, row_gap = page.locator("#training-model-fields").evaluate(
            """grid => {
                const field = document.querySelector('#training-architecture');
                const gap = grid.getBoundingClientRect().top - field.getBoundingClientRect().bottom;
                return [gap, parseFloat(getComputedStyle(grid).rowGap)];
            }"""
        )
        assert gap == pytest.approx(row_gap) and gap > 0
        features.select_option("multiscale")
        weights.select_option("interval")
        trees.fill("")
        depth.fill("8")
        expect(trees).to_have_value("")
        trees.fill("24")
        page.get_by_text("Training policy", exact=True).click()
        expect(page.get_by_label("Maximum epochs")).to_have_count(0)
        expect(page.get_by_label("Random seed", exact=True)).to_have_value("173")
        edit = page.get_by_role("button", name="Edit JSON")
        edit.click()
        editor = page.get_by_label("Run configuration (JSON)")
        request = json.loads(editor.input_value())
        assert request["parameters"] == {
            "trees": 24,
            "max_depth": 8,
            "feature_set": "multiscale",
            "sample_weighting": "interval",
        }
        assert request["policy"] == adaptive["default_training_policy"]
        request["policy"] = {"optimizer": "extra_trees", "seeds": [123]}
        request["parameters"] = {"max_depth": 7}
        editor.fill(json.dumps(request))
        page.get_by_role("button", name="Use form").click()
        expect(trees).to_have_value("40")
        expect(depth).to_have_value("7")
        expect(features).to_have_value("greedy")
        expect(weights).to_have_value("per_step")
        expect(page.get_by_label("Random seed", exact=True)).to_have_value("123")
        page.get_by_role("button", name="Start training").click()
        assert api.posts[0][:2] == ("training-runs", request)
    finally:
        page.close()
