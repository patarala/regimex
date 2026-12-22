"""Private validation reports, across a single run and a paired comparison."""

from typing import Any
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import (
    CANDIDATE,
    EVALUATION_ID,
    ORIGIN,
    RUN_ID,
    TrainingAPI,
    completed_run,
    evaluation_report,
)

OTHER = str(UUID(int=81))
SECOND_EVALUATION = str(UUID(int=82))


def report(challenger: bool = False) -> dict[str, Any]:
    spans = [
        {"start": 0, "stop": 4, "label": "growth"},
        {"start": 4, "stop": 8, "label": "decline"},
        {"start": 8, "stop": 12, "label": "sideways"},
    ]
    reference = [{**span, "outcome": "matched", "match": index} for index, span in enumerate(spans)]
    reference[0].update(price_steps=2, duration_steps=3)
    predicted = [dict(span) for span in spans]
    if not challenger:
        predicted[0]["label"] = "sideways"
        reference[0].update(outcome="wrong_direction", match=None)
    return {
        **evaluation_report(),
        "model_version_id": "challenger" if challenger else CANDIDATE,
        "bundle_sha256": ("b" if challenger else "a") * 64,
        "dataset_sha256": "1" * 64,
        "reference_sha256": "2" * 64,
        "validation_examples": {
            "review": {
                "total_series": 4,
                "context_steps": 8,
                "outcomes": {"matched": 3}
                if challenger
                else {"matched": 2, "wrong_direction": 1, "extra": 1},
                "calibration": {
                    "step_count": 12,
                    "brier": 0.06,
                    "expected_calibration_error": 0.05,
                    "bins": [
                        {"lower": 0.9, "upper": 1, "steps": 12, "confidence": 0.95, "accuracy": 1}
                    ],
                },
                "series": [
                    {
                        "experiment_id": "e" * 64,
                        "instrument_id": "SOL/USD",
                        "price_unit": "USD / SOL",
                        "prices": [8, 9, None, 11, 12, 11, 10, 9, 8, 8, 8, 8],
                        "reference": reference,
                        "prediction": predicted,
                        "extras": [] if challenger else [0],
                    }
                ],
            }
        },
    }


def test_private_evaluation_steps_and_confidence(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/evaluations/*/result", lambda r: r.fulfill(json=report()))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        review = page.get_by_role("region", name="Interval review")
        expect(review).to_contain_text("2 matched · 1 missed · 1 extra")
        expect(review).to_contain_text("Charts cover 1 of 4 series")
        expect(review).to_contain_text("Price or threshold changes affected 2 of 4 steps")
        expect(review).to_contain_text("Changing minimum duration affected 3 of 4 steps")
        review.get_by_label("Intervals to inspect").select_option("Extra predictions")
        expect(review.locator("figcaption")).to_contain_text("Extra prediction · sideways [0, 4)")
        review.get_by_label("Intervals to inspect").select_option("All reference intervals")
        review.get_by_role("button", name="Next interval").click()
        expect(review.locator("figcaption")).to_contain_text("decline [4, 8)")
        review.get_by_role("button", name="Previous interval").click()
        expect(review.locator("figcaption")).to_contain_text("growth [0, 4)")
        page.get_by_text("Confidence before interval decoding").click()
        expect(page.locator(".review-calibration")).to_contain_text("Calibration error 5%")
        expect(page.locator(".review-calibration tbody td")).to_have_text(["12", "95%", "100%"])
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


def test_review_navigation_keeps_the_interval_and_unit_readable_on_mobile(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.actions.append(completed_run(EVALUATION_ID, "evaluation"))
    result = report(True)
    result["model_version_id"] = CANDIDATE
    data = result["validation_examples"]["review"]
    first = data["series"][0]
    first.update(instrument_id="DOGE/USD", price_unit="USD / DOGE", prices=[136.51, 193.52] * 6)
    data.update(
        series=[{**first, "experiment_id": f"{i:064x}"} for i in range(50)],
        total_series=50,
        outcomes={"matched": 150},
    )
    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/evaluations/*/result", lambda r: r.fulfill(json=result))
    try:
        page.goto(f"{ORIGIN}/training/{RUN_ID}")
        review = page.get_by_role("region", name="Interval review")
        filters = review.get_by_label("Intervals to inspect")
        filters.select_option("All reference intervals")
        number = review.get_by_role("spinbutton", name="Interval number")
        expect(number).to_have_attribute("max", "150")
        number.fill("149")
        number.press("Enter")
        expect(review.locator("figcaption")).to_contain_text("decline [4, 8)")
        expect(number).to_be_focused()
        number.fill("151")
        number.press("Enter")
        expect(number).to_have_value("149")
        number.press("ArrowUp")
        expect(review.locator("figcaption")).to_contain_text("sideways [8, 12)")
        expect(review.get_by_role("button", name="Next interval")).to_be_disabled()
        for text in ["Reference · sideways [8, 12)", "USD / DOGE"]:
            assert review.get_by_text(text, exact=True).first.evaluate(
                """node => {
                    const range = document.createRange();
                    range.selectNodeContents(node);
                    return range.getClientRects().length === 1;
                }"""
            )
        filters.select_option("Sensitive labels")
        expect(number).to_have_value("1")
        expect(number).to_have_attribute("max", "50")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        page.close()


@pytest.mark.parametrize(
    "case",
    [
        "paired",
        "shared",
        "same_model",
        "same_bundle",
        "changed_grid",
        "changed_labels",
        "wrong_model",
        "held_out",
        "legacy",
    ],
)
def test_interval_pair_opens_on_demand_and_checks_the_same_price_grid(
    browser: Any, case: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    other = completed_run(OTHER, "training")
    other["training"]["model_version_id"] = "challenger"
    api.run["display_name"] = "Short context"
    other["display_name"] = "Long context"
    api.runs = [api.run, other]
    page = browser.new_page(viewport={"width": 375, "height": 780}, color_scheme="dark")
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        "**/validation-comparison?*",
        lambda r: r.fulfill(
            json={
                "status": "available",
                "delta": 0.125,
                "scores": [0.75, 0.875],
                "experiment_count": 4,
                "percentile_interval": [0.03, 0.18],
                "evaluation_ids": [EVALUATION_ID, SECOND_EVALUATION],
            }
        ),
    )
    first, second = report(), report(True)
    if case == "changed_grid":
        second["validation_examples"]["review"]["series"][0]["prices"][2] = 0
    elif case == "changed_labels":
        second["reference_sha256"] = "3" * 64
    elif case == "wrong_model":
        second["model_version_id"] = CANDIDATE
    elif case == "held_out":
        second["scope"] = "controlled_final_benchmark"
    elif case == "legacy":
        del second["validation_examples"]
    elif case in {"shared", "same_model", "same_bundle"}:
        second["validation_examples"] = report()["validation_examples"]
        if case == "same_model":
            other["training"]["model_version_id"] = second["model_version_id"] = CANDIDATE
        if case == "same_bundle":
            second["bundle_sha256"] = first["bundle_sha256"]
    reads = []

    def result(route: Any) -> None:
        reads.append(route.request.url)
        route.fulfill(json=second if SECOND_EVALUATION in route.request.url else first)

    page.route("**/evaluations/*/result", result)
    try:
        page.goto(f"{ORIGIN}/training/compare?left={RUN_ID}&right={OTHER}")
        trigger = page.get_by_role("button", name="Compare intervals")
        expect(trigger).to_be_enabled()
        assert reads == []
        trigger.press("Enter")
        errors = {
            "changed_grid": "recorded prices or labels differ",
            "changed_labels": "evaluations do not match",
            "wrong_model": "evaluations do not match",
            "held_out": "evaluations do not match",
            "legacy": "saved without interval tracks",
        }
        if case in errors:
            expect(page.locator("#training-comparison-results")).to_contain_text(errors[case])
            expect(page.locator(".interval-review")).to_have_count(0)
            return
        review = page.get_by_role("region", name="Interval review")
        filters = review.get_by_label("Intervals to inspect")
        shared = filters.locator("option", has_text="Shared disagreements")
        if case == "shared":
            expect(shared).to_have_text("Shared disagreements (2)")
            filters.select_option("Shared disagreements")
            expect(review.locator("figcaption")).to_contain_text("A and B · sideways [0, 2)")
            expect(review).to_contain_text("Reference · growth [0, 4)")
            expect(review).to_contain_text("2 observed steps")
            expect(review).to_contain_text("Both models can make the same mistake")
            review.get_by_role("button", name="Next interval").click()
            expect(review.locator("figcaption")).to_contain_text("A and B · sideways [3, 4)")
            expect(review.get_by_role("spinbutton", name="Step")).to_have_value("3")
            expect(review).to_contain_text("1 observed step")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert len(reads) == 2
            return
        expect(filters).to_have_value("Only A missed" if case == "paired" else "Both missed")
        expect(shared).to_have_count(0)
        if case != "paired":
            return
        expect(review.locator(".validation-example-grid svg")).to_have_count(4)
        expect(review).to_contain_text("A · Different direction")
        expect(review).to_contain_text("B · Matched [0, 4)")
        inspect = review.get_by_role("spinbutton", name="Step")
        inspect.fill("2")
        reading = review.locator(".review-step output")
        expect(reading).to_contain_text("Unavailable")
        expect(reading).to_contain_text("B · Growth")
        inspect.press("ArrowUp")
        expect(reading).to_contain_text("11 USD / SOL")
        chart = review.locator(".validation-example-grid svg").first
        chart.hover(position={"x": 1, "y": 2})
        expect(inspect).to_have_value("0")
        expect(reading).to_contain_text("8 USD / SOL")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_role("button", name="Hide intervals").click()
        expect(review).not_to_be_visible()
        trigger.click()
        expect(review).to_be_visible()
        review.get_by_label("Intervals to inspect").select_option("All reference intervals")
        review.get_by_role("button", name="Next interval").click()
        inspect.fill("7")
        # A temporary outage when returning to this tab must not discard the selected step.
        page.route("**/validation-comparison?*", lambda r: r.fulfill(status=503, json={}), times=1)
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        retry = page.locator("#training-comparison-retry")
        expect(retry).to_be_visible()
        expect(inspect).to_have_value("7")
        other["display_name"] = "Extended context"
        retry.click()
        expect(review).to_contain_text("A · Short context")
        expect(review).to_contain_text("B · Extended context")
        expect(inspect).to_have_value("7")
        assert len(reads) == 2
        page.route("**/validation-comparison?*", lambda r: r.fulfill(status=403, json={}))
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        expect(review).to_have_count(0)
        expect(page.get_by_role("table", name="Run results")).to_have_count(0)
    finally:
        page.close()
