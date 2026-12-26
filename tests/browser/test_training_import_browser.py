"""Imported training evidence shares the service run history and navigation."""

from typing import Any
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import (
    ORIGIN,
    PREVIOUS,
    PUBLICATION_ID,
    RUN_ID,
    TrainingAPI,
    completed_run,
    copy_run,
)

IMPORTED = str(UUID(int=40))


def imported_run() -> dict[str, Any]:
    reference = {
        "reference_set_id": "offline-validation",
        "content_sha256": "a" * 64,
        "direction_semantics_sha256": "b" * 64,
    }
    evaluation = {
        "candidate": "forest",
        "interval_macro_f1": 0.75,
        "point_macro_f1": 0.83,
        "sample_count": 48,
        "passed": True,
        "bundle_sha256": "9" * 64,
        "report_sha256": "6" * 64,
        "freeze_sha256": "5" * 64,
        "protocol_sha256": "4" * 64,
    }
    return {
        "run_id": IMPORTED,
        "name_revision": 0,
        "display_name": None,
        "job": {
            "operation_id": IMPORTED,
            "resource_id": IMPORTED,
            "kind": "training",
            "state": "succeeded",
            "stage": "imported",
            "created_at": "2026-01-02T10:00:00Z",
            "launch_source": {"channel": "cli", "command": "regimex service register-model"},
        },
        "training": {
            "origin": "external",
            "model_version_id": "forest-v1",
            "architecture_id": "adaptive",
            "build_id": "source-e58b",
            "implementation_version": "3.2.1",
            "analysis_profile_id": "direction-32/2.2",
            "evidence": {
                "run_id": "offline-fit-3",
                "dataset_sha256": "1" * 64,
                "split_manifest_sha256": "2" * 64,
                "validation_references": reference,
                "labels": {**reference, "reference_set_id": "offline-training"},
            },
            "weights": {"path": "weights.npz", "size_bytes": 1024, "sha256": "3" * 64},
            "configuration": {"parameters": {"seed": 9007199254740993}},
            "external_evaluations": [
                {**evaluation, "kind": "native_final"},
                {
                    **evaluation,
                    "kind": "controlled_transfer",
                    "point_macro_f1": None,
                    "sample_count": 12,
                    "passed": False,
                    "interval_macro_f1": 0,
                },
            ],
            "external_latency": {
                "manifest_sha256": "9" * 64,
                "report_sha256": "7" * 64,
                "threads": 2,
                "timings": [{"steps": 256, "predict_ms": None, "predict_decode_ms": 4.25}],
            },
        },
        "output": {"bundle_sha256": "9" * 64, "validation_segment_macro_f1": 0.66},
    }


def test_imported_model_keeps_its_evidence_and_existing_run_controls(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [imported_run(), api.run]
    page = browser.new_page(viewport={"width": 320, "height": 760}, locale="en-US")
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"**/training-runs/{IMPORTED}/metrics",
        lambda route: route.fulfill(
            json={
                "model_version_id": "forest-v1",
                "validation_segment_macro_f1": 0.66,
                "selected_seed": 11,
                "history": {"fits": [{"seed": 11, "validation_segment_macro_f1": 0.66}]},
            }
        ),
    )
    try:
        page.goto(ORIGIN + "/training")
        expect(page).to_have_url(f"{ORIGIN}/training/{IMPORTED}")
        expect(page.locator("#training-detail-title")).to_contain_text("forest-v1")
        expect(page.locator("#training-state")).to_have_text("Imported")
        expect(page.get_by_text("Training build", exact=True)).to_have_count(1)
        expect(page.get_by_text("Backend version", exact=True)).to_have_count(1)
        expect(page.locator("#training-created time")).to_contain_text("Imported")
        expect(page.locator("#training-score")).to_contain_text("0.66 validation interval macro-F1")
        for selector in (
            "#training-copy-run",
            "#training-timing",
            "#training-cancel",
            "#training-validation-results",
            "#training-charts figure",
        ):
            expect(page.locator(selector)).to_be_hidden()
        results = page.locator("#training-external-evaluations")
        expect(results.get_by_role("heading", name="Native final benchmark")).to_be_visible()
        expect(results.locator("section").nth(0)).to_contain_text("Interval macro-F10.75")
        transfer = results.locator("section").nth(1)
        expect(transfer).to_contain_text("Interval macro-F10")
        expect(transfer).to_contain_text("Paired paths12")
        expect(transfer).to_contain_text("Quality gateFailed")
        expect(transfer).not_to_contain_text("Per-step")
        latency = results.get_by_role("table", name="Median inference latency (ms)")
        expect(latency.get_by_role("columnheader")).to_have_text(["Steps", "Prediction + decoding"])
        expect(latency.get_by_role("cell")).to_have_text(["256", "4.25"])
        transfer.get_by_text("Evaluation provenance").click()
        expect(transfer).to_contain_text("6" * 64)
        page.get_by_text("Bundle, weights and settings", exact=True).click()
        expect(page.locator("#training-facts")).to_contain_text("weights.npz · 1 KiB · saved")
        expect(page.get_by_text("Imported via", exact=True).locator("+ dd")).to_have_text(
            "regimex service register-model"
        )
        expect(page.locator("#training-settings")).to_contain_text("9007199254740993")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        expect(page.get_by_role("button", name="Use as default")).to_be_enabled()
        expect(page.get_by_role("button", name="Delete model weights")).to_be_visible()
        assert any(path == f"training-runs/{IMPORTED}/actions" for path in api.pages)
        page.get_by_role("button", name="Archive run", exact=True).click()
        expect(page.get_by_role("button", name="Restore run")).to_be_enabled()
        page.get_by_role("button", name="Run history", exact=True).click()
        view = page.get_by_role("combobox", name="Run history view")
        view.select_option("all")
        row = page.locator(f'a[data-run-id="{IMPORTED}"]')
        expect(row).to_contain_text("forest-v1")
        expect(row.locator("[data-state]")).to_have_text("Imported")
        page.locator(f'a[data-run-id="{RUN_ID}"]').click()
        expect(page.get_by_role("button", name="Reuse settings")).to_be_visible()
        expect(results).to_be_hidden()
        api.run["external_evaluations"] = api.runs[0]["training"]["external_evaluations"]
        api.run["external_latency"] = api.runs[0]["training"]["external_latency"]
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(latency).to_be_visible()
        expect(page.get_by_role("button", name="Evaluate model")).to_be_visible()
        expect(page.locator("#training-state")).to_have_text("Complete")
        page.go_back()
        page.get_by_role("button", name="Run history", exact=True).click()
        expect(view).to_have_value("all")
        expect(page.locator("#training-state")).to_have_text("Imported")
        expect(page.get_by_text("Training build", exact=True)).to_have_count(1)
        expect(page.get_by_text("Backend version", exact=True)).to_have_count(1)
        expect(results).to_be_visible()
        later = copy_run(api.runs[0], str(UUID(int=41)), display_name="Another terminal fit")
        api.runs.insert(0, later)
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.locator("#training-runs")).to_contain_text("Another terminal fit")
        expect(page.locator("#training-detail-title")).to_contain_text("forest-v1")
    finally:
        page.close()


def test_set_imported_model_as_default_requires_confirmation_and_tracks_publication(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    candidate = imported_run()
    api.runs = [candidate]
    actions: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"**/training-runs/{IMPORTED}/metrics",
        lambda r: r.fulfill(json={**api.metrics, "model_version_id": "forest-v1"}),
    )
    page.route(
        f"**/training-runs/{IMPORTED}/actions?*", lambda r: r.fulfill(json={"items": actions})
    )

    def publish(route: Any) -> None:
        assert route.request.headers["x-csrf-token"] == "test"
        assert UUID(route.request.headers["idempotency-key"]).version == 4
        requests.append(route.request.post_data_json)
        operation = completed_run(PUBLICATION_ID, "publication")
        operation["job"]["state"] = "queued"
        actions.append(operation)
        route.fulfill(status=202, json=operation)

    page.route("**/models/publish?model_version_id=forest-v1", publish)
    try:
        page.goto(f"{ORIGIN}/training/{IMPORTED}")
        button = page.get_by_role("button", name="Use as default")
        expect(button).to_be_enabled()
        detail_reads = api.pages.count(f"training-runs/{IMPORTED}")
        page.once("dialog", lambda dialog: dialog.dismiss())
        button.click()
        expect(button).to_be_enabled()
        assert api.pages.count(f"training-runs/{IMPORTED}") == detail_reads
        assert not requests
        page.once("dialog", lambda dialog: dialog.accept())
        button.click()
        expect(page.locator("#training-publications")).to_contain_text("Queued")
        expect(button).to_be_disabled()
        assert requests == [{"imported_training_run_id": IMPORTED, "expected_previous": PREVIOUS}]
        api.active_model = "forest-v1"
        actions[0]["job"]["state"] = "succeeded"
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.get_by_text("New analyses use this model by default.")).to_be_visible()
        expect(button).to_be_hidden()
        expect(page.get_by_role("button", name="Delete model weights")).to_be_hidden()
    finally:
        page.close()


def test_import_comparison_checks_validation_evidence_and_preserves_exact_settings(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    first = imported_run()
    first["training"].update(architecture_id="tcn", model_version_id="tcn-v1")
    first["training"]["configuration"]["training_policy"] = {"seeds": [11, 23], "epochs": 1}
    second = copy_run(first, RUN_ID)
    second["training"]["model_version_id"] = "tcn-v2"
    second["training"]["configuration"]["parameters"]["seed"] += 1
    second["output"]["validation_segment_macro_f1"] = 0.7
    api.run, api.runs = second, [first, second]
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    protocols: dict[str, str] = {}
    reads: list[str] = []

    def score(route: Any) -> None:
        run = first if IMPORTED in route.request.url else second
        reads.append(run["run_id"])
        maximum = run["output"]["validation_segment_macro_f1"]
        route.fulfill(
            json={
                **run["output"],
                "model_version_id": run["training"]["model_version_id"],
                "selection_protocol": protocols.get(run["run_id"]),
                "repeat_summary": {
                    "count": 2,
                    "minimum": 0,
                    "median": maximum / 2,
                    "maximum": maximum,
                },
            }
        )

    page.route("**/validation-score", score)
    try:
        page.goto(f"{ORIGIN}/training/compare?left={IMPORTED}&right={RUN_ID}")
        status = page.locator("#training-comparison-status")
        expect(status).to_contain_text("+0.0400")
        ranges = page.get_by_role("row", name="per training seed")
        expect(ranges).to_contain_text("median 0.3300")
        assert sorted(reads) == sorted([IMPORTED, RUN_ID])
        expect(page.get_by_role("row", name="Status")).to_contain_text("Imported")
        expect(page.get_by_role("row", name="parameters.seed")).to_contain_text("9007199254740993")
        protocols[IMPORTED] = "equal-source-interval-f1/1.0"
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(status).to_contain_text("These checkpoints used different validation scores")
        expect(page.get_by_role("row", name="Validation interval macro-F1")).to_have_count(0)
        protocols[RUN_ID] = protocols[IMPORTED]
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(status).to_contain_text("Equal-source validation interval macro-F1")
        expect(status).to_contain_text("+0.0400")
        expect(ranges).to_contain_text("Best equal-source validation interval macro-F1")
        assert sorted(reads) == sorted([IMPORTED, RUN_ID] * 3)
        assert not any(path.endswith("/metrics") for path in api.pages)
        first_evidence, second_evidence = (run["training"]["evidence"] for run in (first, second))
        second_evidence["split_manifest_sha256"] = "3" * 64
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(status).to_contain_text("Comparing validation scores requires the same")
        expect(
            page.get_by_role("row", name="Equal-source validation interval macro-F1")
        ).to_have_count(0)
        first_evidence["validation_dataset_sha256"] = "7" * 64
        second_evidence.update(validation_dataset_sha256="7" * 64, dataset_sha256="6" * 64)
        page.reload()
        expect(status).to_contain_text("+0.0400")
        second_evidence["validation_dataset_sha256"] = "5" * 64
        page.reload()
        expect(status).to_contain_text("Comparing validation scores requires the same")
        second_evidence["validation_dataset_sha256"] = first_evidence["validation_dataset_sha256"]
        second["training"]["evidence"]["validation_references"]["content_sha256"] = "8" * 64
        page.reload()
        expect(status).to_contain_text("Comparing validation scores requires the same")
        expect(page.get_by_role("row", name="Validation interval macro-F1")).to_have_count(0)
    finally:
        page.close()


def test_direction_scores_follow_the_run_and_show_only_measured_splits(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.runs = [imported_run(), api.run]

    def measurement(reference: str, split: str, f1: float, groups: int) -> dict[str, Any]:
        return {
            "reference": reference,
            "split": split,
            "interval_macro_f1": f1,
            "group_count": groups,
            "cohort_sha256": {"train": "1", "validation": "2", "independent": "3"}[split] * 64,
            "reference_sha256": ("b" if split == "independent" else "a") * 64,
            "measurement_sha256": {"train": "5", "validation": "6", "independent": "7"}[split] * 64,
        }

    report: dict[str, Any] = {
        "bundle_sha256": "9" * 64,
        "protocol_sha256": "4" * 64,
        "report_sha256": "a" * 64,
        "metric": "decoded_segment_macro_f1/iou-0.50",
        "rows": [
            measurement("known_direction", "independent", 0.0, 1),
            measurement("simulator", "validation", 0.57, 24),
            measurement("simulator", "train", 0.85, 96),
        ],
    }
    page = browser.new_page(viewport={"width": 320, "height": 760}, locale="en-US")
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        f"**/training-runs/{IMPORTED}/metrics",
        lambda route: route.fulfill(
            json={**api.metrics, "model_version_id": "forest-v1", "direction_quality": report}
        ),
    )
    try:
        page.goto(f"{ORIGIN}/training/{IMPORTED}")
        table = page.get_by_role("table", name="Interval macro-F1 by reference")
        expect(table.get_by_role("columnheader")).to_have_text(
            ["Reference", "Training", "Validation", "Independent"]
        )
        simulator = table.get_by_role("row", name="Simulator agreement")
        known = table.get_by_role("row", name="Known direction")
        expect(simulator.get_by_role("cell").nth(0)).to_have_accessible_name("0.85 96 groups")
        expect(simulator.get_by_role("cell").nth(1)).to_have_accessible_name("0.57 24 groups")
        expect(simulator.get_by_role("cell").nth(2)).to_have_accessible_name("Not measured")
        expect(known.get_by_role("cell").nth(2)).to_have_accessible_name("0 1 group")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        report["validation_aggregation"] = "equal_reference_weight"
        report["report_sha256"] = "c" * 64
        report["rows"].append(measurement("known_direction", "validation", 0.63, 24))
        page.reload()
        expect(known.get_by_role("cell").nth(1)).to_have_accessible_name("0.63 24 groups")
        expect(
            page.get_by_text("The validation score weights the two references equally.")
        ).to_be_visible()

        page.get_by_role("button", name="Run history", exact=True).click()
        page.locator(f'a[data-run-id="{RUN_ID}"]').click()
        expect(page.get_by_role("img", name="Training loss by epoch")).to_be_visible()
        expect(table).to_have_count(0)

        api.metrics["direction_quality"] = {
            **report,
            "report_sha256": "b" * 64,
            "validation_aggregation": None,
            "rows": [measurement("known_direction", "independent", 0.62, 32)],
        }
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(table.get_by_role("columnheader")).to_have_text(["Reference", "Independent"])
        expect(table.get_by_role("rowheader")).to_have_text(["Known direction"])
        expect(table.get_by_role("cell")).to_have_accessible_name("0.62 32 groups")
    finally:
        page.close()
