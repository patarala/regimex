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


@pytest.mark.parametrize("case", ["paired", "changed_grid", "wrong_model", "legacy"])
def test_interval_pair_opens_on_demand_and_checks_the_same_price_grid(
    browser: Any, case: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    other = completed_run(OTHER, "training")
    other["training"]["model_version_id"] = "challenger"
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
    second = report(True)
    if case == "changed_grid":
        second["validation_examples"]["review"]["series"][0]["prices"][2] = 0
    elif case == "wrong_model":
        second["model_version_id"] = CANDIDATE
    elif case == "legacy":
        del second["validation_examples"]
    reads = []

    def result(route: Any) -> None:
        reads.append(route.request.url)
        route.fulfill(json=second if SECOND_EVALUATION in route.request.url else report())

    page.route("**/evaluations/*/result", result)
    try:
        page.goto(f"{ORIGIN}/training/compare?left={RUN_ID}&right={OTHER}")
        trigger = page.get_by_role("button", name="Compare intervals")
        expect(trigger).to_be_enabled()
        assert reads == []
        trigger.press("Enter")
        if case != "paired":
            error = {
                "changed_grid": "recorded prices or labels differ",
                "wrong_model": "evaluations do not match",
                "legacy": "saved without interval tracks",
            }[case]
            expect(page.locator("#training-comparison-results")).to_contain_text(error)
            expect(page.locator(".interval-review")).to_have_count(0)
            return
        review = page.get_by_role("region", name="Interval review")
        expect(review.get_by_label("Intervals to inspect")).to_have_value("Only A missed")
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
        assert len(reads) == 2
    finally:
        page.close()
