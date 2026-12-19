"""A comparison cannot mix data, reference conventions or model identities."""

import copy
import json
import shutil
import subprocess
from importlib.metadata import distribution
from pathlib import Path
from typing import cast

import pytest
from pydantic import JsonValue

from regimex.comparison import render_model_comparison
from regimex.directions import Direction
from regimex.storage import digest


def evaluation(model: str) -> dict[str, JsonValue]:
    pytest.importorskip("numpy")
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    reference = intervals(
        rows(96),
        [(0, 32, Direction.SIDEWAYS), (32, 64, Direction.GROWTH), (64, 96, Direction.DECLINE)],
    )
    value = report(sequences((reference,)), (reference,), bootstrap_repetitions=20)
    value.update(
        scope="fixed_model_validation",
        model_version_id=model,
        bundle_sha256="1" * 64 if model == "baseline" else "2" * 64,
        dataset_sha256="3" * 64,
        reference_sha256="4" * 64,
        reference_policy="fixture-directions/1.0",
        training_reference_kind="automatic",
        training_reference_policy="fixture-directions/1.0",
        training_reference_sha256="7" * 64,
        validation_selection_reference_sha256="4" * 64,
        analysis_profile_sha256="5" * 64,
        decoder_version="duration-viterbi/1.0",
        inference_runtime={"device": "cpu", "threads": 1},
    )
    return value


def test_comparison_preserves_downloads_and_escapes_embedded_script(tmp_path: Path) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    for value in (first, second):
        details = cast(list[dict[str, JsonValue]], value["experiment_statistics"])
        details[0]["experiment_id"] = "</script><script>alert(1)</script>"
    target = tmp_path / "comparison"
    render_model_comparison((first, second), target)
    assert json.loads((target / "evaluations.json").read_text()) == [first, second]
    html = (target / "index.html").read_text()
    assert "</script><script>alert(1)</script>" not in html
    assert "\\u003c/script\\u003e" in html
    manifest = json.loads((target / "report-manifest.json").read_text())
    notices = (target / "LICENSES.md").read_text()
    license_text = distribution("regimex").read_text("licenses/LICENSE")
    assert license_text and license_text in notices
    assert "# Plotly" not in notices
    assert manifest["files"] == {
        name: digest(target / name)
        for name in (
            "LICENSES.md",
            "index.html",
            "comparison.js",
            "comparison.css",
            "evaluations.json",
            "paired-comparisons.json",
        )
    }
    assert manifest["version"] == "model-comparison/2.7"
    paired = json.loads((target / "paired-comparisons.json").read_text())
    assert paired[0]["reference_model_version_id"] == "baseline"
    assert paired[0]["candidate_model_version_id"] == "tcn"
    assert paired[0]["metrics"]["segment_macro_f1"]["percentile_interval"] is None
    assert not list(target.glob("*.png"))


def test_interval_agreement_must_credit_existing_threshold_matches(tmp_path: Path) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    second["interval_agreement"] = {
        "macro": 0.0,
        "defined": True,
        "per_class": dict.fromkeys(("sideways", "growth", "decline"), 0.0),
    }
    with pytest.raises(ValueError, match="below the overlap"):
        render_model_comparison((first, second), tmp_path / "inconsistent")


def _check_growth_agreement(
    tmp_path: Path, metrics: dict[str, JsonValue], fabricated: float, *, strict: bool = True
) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    for item in (first, second):
        item.update(metrics)
        if not strict:
            del item["strict_segment_metrics"]
    render_model_comparison((first, second), tmp_path / "measured")
    second["interval_agreement"] = {
        "macro": fabricated / 3,
        "defined": True,
        "per_class": {"sideways": 0.0, "growth": fabricated, "decline": 0.0},
    }
    with pytest.raises(ValueError, match="interval agreement"):
        render_model_comparison((first, second), tmp_path / "inconsistent")


@pytest.mark.parametrize(
    ("ends", "fabricated", "strict"),
    [
        ((5,), 0.50, False),
        ((6,), 0.75, True),
        ((9,), 0.60, True),
        ((6, 9), 0.60, True),
        ((6, 9), 0.90, True),
    ],
)
def test_interval_agreement_respects_both_iou_thresholds(
    tmp_path: Path, ends: tuple[int, ...], fabricated: float, strict: bool
) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    observations = rows(12)
    reference = intervals(observations, [(0, 12, Direction.GROWTH)])
    predicted = tuple(
        intervals(observations, [(0, end, Direction.GROWTH), (end, 12, Direction.DECLINE)])
        for end in ends
    )
    metrics = report(sequences((reference,) * len(ends)), predicted, bootstrap_repetitions=20)
    # Each experiment has one possible growth pair with IoU end / 12.
    _check_growth_agreement(tmp_path, metrics, fabricated, strict=strict)


def test_interval_agreement_cannot_pair_intervals_without_a_matching_step(tmp_path: Path) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    observations = rows(12)
    growth, decline = Direction.GROWTH, Direction.DECLINE
    reference = intervals(observations, [(0, 6, growth), (6, 12, decline)])
    predicted = intervals(observations, [(0, 6, decline), (6, 12, growth)])
    metrics = report(sequences((reference,)), (predicted,), bootstrap_repetitions=20)
    _check_growth_agreement(tmp_path, metrics, 0.25)


def test_interval_agreement_cannot_exchange_partners_across_experiments(tmp_path: Path) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    observations = rows(12)
    growth, decline = Direction.GROWTH, Direction.DECLINE
    split = intervals(observations, [(0, 4, growth), (4, 8, decline), (8, 12, growth)])
    whole = intervals(observations, [(0, 12, growth)])
    metrics = report(sequences((split, whole)), (whole, split), bootstrap_repetitions=20)
    # Three growth spans on each side permit only one pair per experiment.
    # Neither pair reaches 0.50, so agreement must be below 2 * 0.50 / 3.
    _check_growth_agreement(tmp_path, metrics, 0.4)


def test_each_matched_interval_requires_a_correctly_classified_step() -> None:
    from regimex.evaluation_contracts import ExperimentMetrics

    metrics = evaluation("baseline")
    saved = cast(list[dict[str, JsonValue]], metrics["experiment_statistics"])[0]
    saved.update(point_macro_f1=0.0, point_counts=[[0, 32, 32]] * 3)
    with pytest.raises(ValueError, match="matched intervals exceed"):
        ExperimentMetrics.model_validate(saved)


@pytest.mark.parametrize("scope", ["fixed_model_validation", "controlled_final_benchmark"])
def test_displayed_selection_caveat_matches_evaluation_scope(tmp_path: Path, scope: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the shipped report controller")
    first, second = evaluation("baseline"), evaluation("tcn")
    first["scope"] = second["scope"] = scope
    target = tmp_path / "comparison"
    render_model_comparison((first, second), target)
    script = r"""
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const directory = process.argv[1];
const html = fs.readFileSync(path.join(directory, "index.html"), "utf8");
const expression = /<script id="comparison-data" type="application\/json">([\s\S]*?)<\/script>/;
const payload = html.match(expression)[1];
class Element {
  constructor() {
    this.textContent = ""; this.value = ""; this.children = []; this.attributes = new Map();
  }
  setAttribute(name, value) { this.attributes.set(name, value); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  closest(name) { return name === "section" ? this.section : null; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener() {}
  child() { const child = new Element(); this.append(child); return child; }
  createTHead() { return this.child(); }
  createTBody() { return this.child(); }
  insertRow() { return this.child(); }
  insertCell() { return this.child(); }
}
const elements = new Map();
const get = id => {
  if (!elements.has(id)) {
    const region = new Element();
    region.section = new Element();
    region.section.setAttribute("aria-labelledby", id + "-heading");
    elements.set(id, region);
  }
  return elements.get(id);
};
const data = JSON.parse(payload);
data.paired_comparisons[0].metrics.segment_macro_f1.delta = -0.00003;
data.evaluations[0].segment_macro_f1 = 0.99999;
data.evaluations[0].coverage.eligible_prediction_coverage = 0.99999;
data.evaluations[0].segment_metrics.per_class.sideways.predicted = 0;
get("comparison-data").textContent = JSON.stringify(data);
get("paired-metric").value = "segment_macro_f1";
get("metric-kind").value = "segment_metrics";
get("experiment").value = JSON.parse(payload).evaluations[0].experiment_statistics[0].experiment_id;
vm.runInNewContext(fs.readFileSync(path.join(directory, "comparison.js"), "utf8"), {
  document: {getElementById: get, createElement: () => new Element()}, Node: Element,
});
console.log(JSON.stringify({
  population: get("population").textContent, note: get("paired-note").textContent,
  regionRole: get("overview").getAttribute("role"),
  tableHeading: get("overview").children[0].getAttribute("aria-labelledby"),
  coverage: get("durations").children[0].children[1].children[1].children[6].textContent,
  precision: get("directions").children[0].children[1].children[0].children[1].textContent,
  delta: get("paired").children[0].children[1].children[0].children[1].children[0].textContent,
  score: get("overview").children[0].children[1].children[0].children[1].children[0].textContent,
}));
"""
    executed = subprocess.run(
        [node, "-e", script, str(target)], capture_output=True, text=True, check=True, timeout=10
    )
    displayed = json.loads(executed.stdout)
    assert displayed["regionRole"] == "region"
    assert displayed["tableHeading"] == "overview-heading"
    assert displayed["coverage"] == ">99.9%"
    assert displayed["precision"] == "—"
    assert float(displayed["delta"]) == -0.00003
    assert float(displayed["score"]) == 0.99999
    assert "do not include training-seed variation" in displayed["note"]
    assert "at least two independent experiments" in displayed["note"]
    if scope == "fixed_model_validation":
        assert "validation" in displayed["population"]
        assert "Reused selection data" in displayed["note"]
        assert "not used for selection" not in displayed["note"]
    else:
        assert "final benchmark" in displayed["population"]
        assert "fixed before opening" in displayed["note"]
        assert "not used for selection" in displayed["note"]
        assert "Reused selection data" not in displayed["note"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dataset_sha256", "6" * 64),
        ("reference_sha256", "6" * 64),
        ("analysis_profile_sha256", "6" * 64),
        ("reference_policy", "fixture-directions/2.0"),
        ("scope", "controlled_final_benchmark"),
        ("decoder_version", "duration-viterbi/2.0"),
    ],
)
def test_comparison_rejects_incomparable_evaluations(tmp_path: Path, key: str, value: str) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    second[key] = value
    target = tmp_path / "comparison"
    with pytest.raises(ValueError, match="same dataset, references and analysis policy"):
        render_model_comparison((first, second), target)
    assert not target.exists()


def test_comparison_rejects_missing_uncertainty_and_different_experiments(tmp_path: Path) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    no_uncertainty = {**second, "confidence_intervals": None}
    with pytest.raises(ValueError, match="confidence_intervals"):
        render_model_comparison((first, no_uncertainty), tmp_path / "missing")
    details = cast(list[dict[str, JsonValue]], second["experiment_statistics"])
    details[0]["experiment_id"] = "different-experiment"
    with pytest.raises(ValueError, match="populations"):
        render_model_comparison((first, second), tmp_path / "different")


def test_comparison_rejects_duplicate_model_and_invalid_score(tmp_path: Path) -> None:
    first = evaluation("baseline")
    with pytest.raises(ValueError, match="unique"):
        render_model_comparison((first, copy.deepcopy(first)), tmp_path / "duplicate")
    second = evaluation("tcn")
    second["segment_macro_f1"] = float("nan")
    with pytest.raises(ValueError):
        render_model_comparison((first, second), tmp_path / "invalid")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("segment_metrics", "iou_threshold"), 0.75),
        (("segment_metrics", "per_class", "growth", "precision"), 0.0),
        (("boundary_metrics", "matched"), 999),
        (("boundary_metrics", "defined"), False),
        (("coverage", "predicted_classified_step_count"), 100000),
        (("coverage", "predicted_classified_fraction"), 0.2),
        (("fragmentation", "predicted_to_reference_interval_ratio"), 5.0),
    ],
)
def test_comparison_rejects_inconsistent_metrics(
    tmp_path: Path, path: tuple[str, ...], value: JsonValue
) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    current = second
    for key in path[:-1]:
        current = cast(dict[str, JsonValue], current[key])
    current[path[-1]] = value
    with pytest.raises(ValueError):
        render_model_comparison((first, second), tmp_path / "invalid")


def test_predictions_outside_reference_must_fit_the_unlabeled_steps(tmp_path: Path) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    observations = rows(12)
    references = (intervals(observations, [(0, 9, Direction.GROWTH), (9, 12, None)]),)
    predictions = (intervals(observations, [(0, 9, None), (9, 12, Direction.SIDEWAYS)]),)
    first, second = evaluation("baseline"), evaluation("tcn")
    for item in (first, second):
        item.update(report(sequences(references), predictions, bootstrap_repetitions=20))
    render_model_comparison((first, second), tmp_path / "valid")

    coverage = cast(dict[str, JsonValue], second["coverage"])
    coverage.update(predicted_classified_step_count=4, predicted_classified_fraction=4 / 12)
    with pytest.raises(ValueError, match="coverage or interval totals"):
        render_model_comparison((first, second), tmp_path / "invalid")


def test_experiment_scores_cannot_disagree_with_saved_counts(tmp_path: Path) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    details = cast(list[dict[str, JsonValue]], second["experiment_statistics"])
    details[0]["segment_macro_f1"] = 0.0
    with pytest.raises(ValueError, match="experiment F1 disagrees"):
        render_model_comparison((first, second), tmp_path / "invalid")


def test_reference_support_cannot_be_swapped_between_experiment_ids(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    mixed = intervals(
        rows(96),
        [(0, 32, Direction.SIDEWAYS), (32, 64, Direction.GROWTH), (64, 96, Direction.DECLINE)],
    )
    growth = intervals(rows(96), [(0, 96, Direction.GROWTH)])
    metrics = report(sequences((mixed, growth)), (mixed, growth), bootstrap_repetitions=20)
    first, second = evaluation("baseline"), evaluation("tcn")
    first.update(copy.deepcopy(metrics))
    second.update(copy.deepcopy(metrics))
    details = cast(list[dict[str, JsonValue]], second["experiment_statistics"])
    details[0]["experiment_id"], details[1]["experiment_id"] = (
        details[1]["experiment_id"],
        details[0]["experiment_id"],
    )
    with pytest.raises(ValueError, match="populations differ within an experiment"):
        render_model_comparison((first, second), tmp_path / "invalid")


def test_comparison_rejects_old_metrics_and_different_reference_grids(tmp_path: Path) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    second["evaluation_version"] = "2.1"
    with pytest.raises(ValueError, match="evaluation_version"):
        render_model_comparison((first, second), tmp_path / "old")
    second = evaluation("tcn")
    details = cast(list[dict[str, JsonValue]], second["experiment_statistics"])
    details[0]["reference_grid_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="populations differ within an experiment"):
        render_model_comparison((first, second), tmp_path / "different-grid")


def test_comparison_checks_typed_alignment_against_experiment_lags(tmp_path: Path) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    details = cast(list[dict[str, JsonValue]], second["experiment_statistics"])
    details[0]["typed_boundary_lags"] = [3, 3]
    with pytest.raises(ValueError, match="lag summary"):
        render_model_comparison((first, second), tmp_path / "invalid")


@pytest.mark.parametrize("saved_draws", [False, True])
def test_paired_download_is_invariant_to_experiment_order_and_negates_on_swap(
    tmp_path: Path,
    saved_draws: bool,
) -> None:
    pytest.importorskip("numpy")
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    observations = rows(96)
    reference = intervals(
        observations,
        [
            (0, 32, Direction.SIDEWAYS),
            (32, 64, Direction.GROWTH),
            (64, 96, Direction.DECLINE),
        ],
    )
    wrong = intervals(observations, [(0, 96, Direction.GROWTH)])
    first, second = evaluation("baseline"), evaluation("tcn")
    data = sequences((reference, reference, reference))
    first.update(
        report(
            data,
            (wrong, reference, reference),
            bootstrap_repetitions=101,
            keep_segment_draws=saved_draws,
        )
    )
    second.update(
        report(
            data,
            (reference, reference, reference),
            bootstrap_repetitions=101,
            keep_segment_draws=saved_draws,
        )
    )
    details = cast(list[dict[str, JsonValue]], second["experiment_statistics"])
    details.reverse()
    render_model_comparison((first, second), tmp_path / "forward")
    render_model_comparison((second, first), tmp_path / "backward")
    forward = json.loads((tmp_path / "forward/paired-comparisons.json").read_text())[0]
    backward = json.loads((tmp_path / "backward/paired-comparisons.json").read_text())[0]
    from regimex.paired_scores import compare_interval_scores

    web = compare_interval_scores(first, second)
    if saved_draws:
        expected = compare_interval_scores(first, first)
        reordered = copy.deepcopy(first)
        sampling = cast(dict[str, JsonValue], reordered["confidence_intervals"])
        cast(list[JsonValue], sampling["segment_draws_pcg64"]).reverse()
        assert compare_interval_scores(first, reordered) == expected
        sampling.pop("segment_draws_pcg64")
        assert compare_interval_scores(first, reordered) == expected
    assert web.status == "available" and web.experiment_count == 3
    interval_score = forward["metrics"]["segment_macro_f1"]
    assert web.delta == pytest.approx(interval_score["delta"])
    assert web.percentile_interval == pytest.approx(interval_score["percentile_interval"])
    assert compare_interval_scores({**first, "evaluation_version": "2.3"}, second) == web
    assert (
        compare_interval_scores(first, {**second, "scope": "controlled_final_benchmark"}).status
        == "insufficient_evidence"
    )
    details[0]["reference_grid_sha256"] = "6" * 64
    assert compare_interval_scores(first, second).status == "different_population"
    for name, item in forward["metrics"].items():
        swapped = backward["metrics"][name]
        assert swapped["delta"] == -item["delta"]
        assert swapped["percentile_interval"] == [
            -item["percentile_interval"][1],
            -item["percentile_interval"][0],
        ]
        assert item["improved_experiments"] == 1 and item["tied_experiments"] == 2


def test_equal_source_validation_uses_same_score_for_checkpoint_report_and_paired_delta(
    tmp_path: Path,
) -> None:
    pytest.importorskip("numpy")
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import MixedIntervalEvaluator, report
    from regimex.paired_scores import compare_interval_scores

    observations = rows(96)
    reference = intervals(
        observations,
        [
            (0, 32, Direction.SIDEWAYS),
            (32, 64, Direction.GROWTH),
            (64, 96, Direction.DECLINE),
        ],
    )
    missed = intervals(observations, [(0, 96, Direction.SIDEWAYS)])
    # More simulator experiments means pooling can reverse the ranking.
    data = sequences((reference,) * 8)
    mixed = MixedIntervalEvaluator(
        ("simulator",) * 6 + ("known_direction",) * 2, tuple(i.experiment_id for i in data.info)
    )
    results = []
    summaries = []
    for model, predictions in (
        ("baseline", (reference,) * 6 + (missed,) * 2),
        ("tcn", (reference,) * 2 + (missed,) * 4 + (reference,) * 2),
    ):
        result = evaluation(model)
        result.update(
            report(
                data, predictions, bootstrap_repetitions=41, keep_segment_draws=True, mixed=mixed
            )
        )
        summary, _ = mixed.measure(data.references, predictions)
        assert result["mixed_interval_scores"] == summary.model_dump(mode="json")
        assert result["primary_metric"] == "equal_source_macro_f1"
        assert summary.pooled_macro_f1 == result["segment_macro_f1"]
        assert summary.simulator and summary.simulator.group_count == 6
        assert summary.known_direction and summary.known_direction.group_count == 2
        results.append(result)
        summaries.append(summary)

    first, second = summaries
    assert first.pooled_macro_f1 > second.pooled_macro_f1
    bounds = "equal_source_macro_f1_percentile_interval"
    first_sampling = cast(dict[str, JsonValue], results[0]["confidence_intervals"])
    # This model always gets the exchange right and the controlled drift wrong.
    # Only the pooled estimate can vary when resampling the experiments.
    assert first_sampling[bounds] == [0.5, 0.5]
    assert first_sampling["segment_macro_f1_percentile_interval"] != first_sampling[bounds]
    assert first.equal_source_macro_f1 is not None and second.equal_source_macro_f1 is not None
    assert first.equal_source_macro_f1 < second.equal_source_macro_f1
    legacy = copy.deepcopy(results[0])
    del legacy["equal_source_macro_f1"]
    del cast(dict[str, JsonValue], legacy["confidence_intervals"])[bounds]
    render_model_comparison((legacy, results[1]), tmp_path / "offline")
    html = (tmp_path / "offline/index.html").read_text()
    embedded = html.split('<script id="comparison-data" type="application/json">', 1)[1]
    saved = json.loads(embedded.split("</script>", 1)[0])["evaluations"]
    assert [item[item["primary_metric"]] for item in saved] == [
        first.equal_source_macro_f1,
        second.equal_source_macro_f1,
    ]
    for wrong_score in (None, 0.0):
        inconsistent = {**results[1], "equal_source_macro_f1": wrong_score}
        with pytest.raises(ValueError, match="Equal-source macro-F1 differs"):
            render_model_comparison((results[0], inconsistent), tmp_path / "inconsistent")
    missing = {key: value for key, value in legacy.items() if key != "mixed_interval_scores"}
    with pytest.raises(ValueError, match="Equal-source evaluation requires source scores"):
        render_model_comparison((missing, results[1]), tmp_path / "missing")
    paired = compare_interval_scores(*results)
    assert paired.status == "available" and paired.selection_protocol == first.protocol
    assert paired.scores == (first.equal_source_macro_f1, second.equal_source_macro_f1)
    offline = json.loads((tmp_path / "offline/paired-comparisons.json").read_text())[0]
    assert offline["equal_source_difference"] == paired.model_dump(mode="json")
    assert offline["metrics"]["segment_macro_f1"]["delta"] < 0
    assert paired.percentile_interval is not None and paired.delta is not None
    # The first model has a constant stratified score across all draws.
    second_sampling = cast(dict[str, JsonValue], results[1]["confidence_intervals"])
    assert second_sampling[bounds] == pytest.approx([0.5 + x for x in paired.percentile_interval])
    assert saved[1]["confidence_intervals"][bounds] == second_sampling[bounds]
    changed_bounds = copy.deepcopy(results[1])
    cast(dict[str, JsonValue], changed_bounds["confidence_intervals"])[bounds] = [0.1, 0.2]
    with pytest.raises(ValueError, match="Equal-source interval"):
        render_model_comparison((legacy, changed_bounds), tmp_path / "altered")
    assert compare_interval_scores(legacy, changed_bounds).status == "insufficient_evidence"
    backward = compare_interval_scores(*reversed(results))
    assert backward.delta == -paired.delta
    assert backward.percentile_interval == (
        -paired.percentile_interval[1],
        -paired.percentile_interval[0],
    )

    changed = copy.deepcopy(results[1])
    rows_by_group = cast(list[dict[str, JsonValue]], changed["experiment_statistics"])
    # These groups have identical interval counts, so the two source summaries still match.
    rows_by_group[0]["reference_source"], rows_by_group[-1]["reference_source"] = (
        rows_by_group[-1]["reference_source"],
        rows_by_group[0]["reference_source"],
    )
    # Moving an experiment changes its position in the stratified draws. Replay
    # the older format without saved source bounds to isolate the population check.
    del cast(dict[str, JsonValue], changed["confidence_intervals"])[bounds]
    assert compare_interval_scores(results[0], changed).status == "different_population"
    with pytest.raises(ValueError, match="different reference sources"):
        render_model_comparison((results[0], changed), tmp_path / "misaligned")


def test_paired_equal_source_ci_requires_labeled_intervals_in_every_source_draw() -> None:
    pytest.importorskip("numpy")
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import MixedIntervalEvaluator, report
    from regimex.paired_scores import compare_interval_scores

    observations = rows(96)
    reference = intervals(observations, [(0, 96, Direction.SIDEWAYS)])
    gaps = intervals(observations, [(0, 96, None)])
    for first_source in ((gaps, reference), (gaps, gaps)):
        data = sequences((*first_source, reference, reference))
        mixed = MixedIntervalEvaluator(
            ("simulator", "simulator", "known_direction", "known_direction"),
            tuple(i.experiment_id for i in data.info),
        )
        result = evaluation("baseline")
        result.update(report(data, (reference,) * 4, bootstrap_repetitions=41, mixed=mixed))
        confidence = cast(dict[str, JsonValue], result["confidence_intervals"])
        assert confidence["equal_source_macro_f1_percentile_interval"] is None
        pair = compare_interval_scores(result, result)
        assert pair.percentile_interval is None
        if first_source[1] == gaps:
            assert pair.status == "insufficient_evidence" and pair.delta is None
        else:
            assert pair.status == "available" and pair.delta == 0


def test_comparison_distinguishes_undefined_boundary_deltas_from_ties(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    observations = rows(96)
    flat = intervals(observations, [(0, 96, Direction.GROWTH)])
    change = intervals(observations, [(0, 48, Direction.GROWTH), (48, 96, Direction.DECLINE)])
    data = sequences((flat, flat))
    first, second = evaluation("baseline"), evaluation("tcn")
    first.update(report(data, (flat, flat), bootstrap_repetitions=100))
    second.update(report(data, (flat, change), bootstrap_repetitions=100))
    render_model_comparison((first, second), tmp_path / "absent")
    item = json.loads((tmp_path / "absent/paired-comparisons.json").read_bytes())[0]
    for metric in ("boundary_f1", "typed_boundary_f1"):
        assert item["metrics"][metric] == {
            "delta": None,
            "percentile_interval": None,
            "undefined_draws": 100,
            "undefined_experiments": 2,
            "tied_experiments": 0,
            "improved_experiments": 0,
            "worse_experiments": 0,
        }
    data = sequences((flat, change))
    first.update(report(data, (flat, flat), bootstrap_repetitions=100))
    second.update(report(data, (flat, change), bootstrap_repetitions=100))
    render_model_comparison((first, second), tmp_path / "mixed")
    item = json.loads((tmp_path / "mixed/paired-comparisons.json").read_bytes())[0]
    for metric in ("boundary_f1", "typed_boundary_f1"):
        values = item["metrics"][metric]
        assert values["delta"] == 1
        assert 0 < values["undefined_draws"] < 100
        assert values["percentile_interval"] is None
        assert values["improved_experiments"] == values["undefined_experiments"] == 1
        assert values["tied_experiments"] == 0


def test_paired_per_step_f1_omits_unlabeled_experiments_from_ties(tmp_path: Path) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    observations = rows(12)
    labeled = intervals(observations, [(0, 12, Direction.GROWTH)])
    empty = intervals(observations, [(0, 12, None)])
    references = (labeled, empty)
    first, second = evaluation("baseline"), evaluation("tcn")
    for item in (first, second):
        item.update(report(sequences(references), references, bootstrap_repetitions=100))
    render_model_comparison((first, second), tmp_path / "mixed")
    detail = json.loads((tmp_path / "mixed/paired-comparisons.json").read_text())[0]
    point = detail["metrics"]["point_macro_f1"]
    assert point["delta"] == 0
    assert point["tied_experiments"] == point["undefined_experiments"] == 1
    assert 0 < point["undefined_draws"] < 100
    assert point["percentile_interval"] is None


@pytest.mark.parametrize(
    "metric",
    ["segment_macro_f1", "point_macro_f1", "boundary_f1", "typed_boundary_f1", "cached_draw"],
)
def test_bootstrap_scores_must_be_possible_for_the_experiment_counts(
    tmp_path: Path, metric: str
) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report
    from regimex.paired_scores import compare_interval_scores

    reference = intervals(
        rows(12),
        [(0, 4, Direction.SIDEWAYS), (4, 8, Direction.GROWTH), (8, 12, Direction.DECLINE)],
    )
    if metric in ("point_macro_f1", "boundary_f1", "typed_boundary_f1"):
        # The first draw includes both experiments. The empty one contributes
        # no counts, so it cannot dilute a defined perfect score.
        targets = (reference, intervals(rows(12), [(0, 12, None)]))
        repetitions = 1
    else:
        targets = (reference, reference)
        repetitions = 100
    first, second = evaluation("baseline"), evaluation("tcn")
    for item in (first, second):
        item.update(
            report(
                sequences(targets),
                targets,
                bootstrap_repetitions=repetitions,
                keep_segment_draws=True,
            )
        )
    confidence = cast(dict[str, JsonValue], second["confidence_intervals"])
    if metric == "cached_draw":
        # A single impossible draw need not change either reported percentile.
        cast(list[JsonValue], confidence["segment_draws_pcg64"])[0] = 0.5
    else:
        assert confidence[f"{metric}_percentile_interval"] == [1.0, 1.0]
        confidence[f"{metric}_percentile_interval"] = [0.5, 0.5]
        if metric == "segment_macro_f1":
            confidence["segment_draws_pcg64"] = [0.5] * 100
    if metric in ("segment_macro_f1", "cached_draw"):
        assert compare_interval_scores(first, second).status == "insufficient_evidence"
    with pytest.raises(ValueError, match="bootstrap scores"):
        render_model_comparison((first, second), tmp_path / "output")


def test_pooled_bootstrap_can_exceed_every_experiment_macro_score(tmp_path: Path) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report
    from regimex.paired_scores import compare_interval_scores

    targets = tuple(
        intervals(rows(12), [(0, 12, d)]) for d in (Direction.GROWTH, Direction.DECLINE)
    )
    first, second = evaluation("baseline"), evaluation("tcn")
    for item in (first, second):
        item.update(
            report(sequences(targets), targets, bootstrap_repetitions=100, keep_segment_draws=True)
        )
    # Each experiment covers just one class. A draw containing both scores both classes.
    confidence = cast(dict[str, JsonValue], second["confidence_intervals"])
    assert confidence["segment_macro_f1_percentile_interval"] == [1 / 3, 2 / 3]
    assert compare_interval_scores(first, second).status == "available"
    render_model_comparison((first, second), tmp_path / "output")


@pytest.mark.parametrize(("score", "cached"), [(0.0, False), (0.0, True), (0.5, True)])
def test_bootstrap_respects_classes_present_in_a_whole_experiment(
    tmp_path: Path, score: float, cached: bool
) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report
    from regimex.paired_scores import compare_interval_scores

    targets = tuple(
        intervals(rows(12), [(0, 12, d)]) for d in (Direction.GROWTH, Direction.DECLINE)
    )
    first, second = evaluation("baseline"), evaluation("tcn")
    for item in (first, second):
        item.update(
            report(sequences(targets), targets, bootstrap_repetitions=2, keep_segment_draws=cached)
        )
    # Each draw scores exactly one or two perfect classes. Interpolation between
    # those scores is valid for percentiles, even though no draw can score 0.5.
    confidence = cast(dict[str, JsonValue], second["confidence_intervals"])
    limits = cast(list[float], confidence["segment_macro_f1_percentile_interval"])
    assert 1 / 3 < limits[0] < limits[1] < 2 / 3
    assert compare_interval_scores(first, second).status == "available"
    render_model_comparison((first, second), tmp_path / "measured")
    confidence["segment_macro_f1_percentile_interval"] = [score, score]
    if cached:
        confidence["segment_draws_pcg64"] = [score, score]
    assert compare_interval_scores(first, second).status == "insufficient_evidence"
    with pytest.raises(ValueError, match="bootstrap scores"):
        render_model_comparison((first, second), tmp_path / "inconsistent")


@pytest.mark.parametrize(
    ("population", "metric"),
    [
        ("labeled", "point_macro_f1"),
        ("unlabeled", "point_macro_f1"),
        ("unlabeled", "boundary_f1"),
        ("labeled", "typed_boundary_f1"),
        ("mixed", "typed_boundary_f1"),
    ],
)
def test_undefined_draws_must_agree_with_experiment_support(
    tmp_path: Path, population: str, metric: str
) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    observations = rows(12)
    labeled = intervals(observations, [(0, 6, Direction.GROWTH), (6, 12, Direction.DECLINE)])
    empty = intervals(observations, [(0, 12, None)])
    targets = {
        "labeled": (labeled, labeled),
        "unlabeled": (empty, empty),
        "mixed": (empty, labeled),
    }
    first, second = evaluation("baseline"), evaluation("tcn")
    for item in (first, second):
        # All abstentions score zero on labeled rows. They leave unlabeled rows undefined.
        item.update(
            report(sequences(targets[population]), (empty, empty), bootstrap_repetitions=100)
        )
    confidence = cast(dict[str, JsonValue], second["confidence_intervals"])
    confidence[f"{metric}_percentile_interval"] = None
    confidence[f"{metric}_undefined_draws"] = 1
    with pytest.raises(ValueError, match="undefined bootstrap draws"):
        render_model_comparison((first, second), tmp_path / "output")


def test_browser_comparison_rejects_sampling_intervals_for_one_experiment() -> None:
    from regimex.paired_scores import compare_interval_scores

    first, second = evaluation("baseline"), evaluation("tcn")
    confidence = cast(dict[str, JsonValue], second["confidence_intervals"])
    confidence["segment_macro_f1_percentile_interval"] = [1.0, 1.0]
    assert compare_interval_scores(first, second).status == "insufficient_evidence"
    second["evaluation_version"] = "2.3"
    assert compare_interval_scores(first, second).status == "available"


@pytest.mark.parametrize("version", ["2.3", "2.4"])
def test_comparison_supports_saved_evaluations(tmp_path: Path, version: str) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    for item in (first, second):
        item["evaluation_version"] = version
        del item["interval_agreement"]
        confidence = cast(dict[str, JsonValue], item["confidence_intervals"])
        del confidence["point_macro_f1_undefined_draws"]
        if version == "2.3":
            del (
                confidence["boundary_f1_undefined_draws"],
                confidence["typed_boundary_f1_undefined_draws"],
            )
            # Early 2.3 reports stored degenerate intervals for a single experiment.
            for name in tuple(confidence):
                if name.endswith("_percentile_interval"):
                    confidence[name] = [1.0, 1.0]
    render_model_comparison((first, second), tmp_path / "old")
    assert json.loads((tmp_path / "old/evaluations.json").read_bytes()) == [first, second]


@pytest.mark.parametrize(
    ("issue", "error"),
    [
        ("short", "short interval fraction"),
        ("covered_steps", "durations cannot cover"),
        ("series", "instrument series"),
        ("typed_population", "subset of timing boundaries"),
        ("uncertainty", "percentiles of the saved"),
    ],
)
def test_saved_comparison_requires_possible_measurements(
    tmp_path: Path, issue: str, error: str
) -> None:
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import report

    first, second = evaluation("baseline"), evaluation("tcn")
    reference = intervals(
        rows(96),
        [(0, 32, Direction.SIDEWAYS), (32, 64, Direction.GROWTH), (64, 96, Direction.DECLINE)],
    )
    for value in (first, second):
        value.update(
            report(
                sequences((reference, reference)),
                (reference, reference),
                keep_segment_draws=True,
                bootstrap_repetitions=20,
            )
        )
    fragment = cast(dict[str, dict[str, JsonValue]], second["fragmentation"])["predicted"]
    if issue == "short":
        fragment["one_or_two_step_fraction"] = 1.0
    elif issue == "covered_steps":
        fragment.update(minimum_steps=30, median_steps=30, maximum_steps=30)
    elif issue == "series":
        second["instrument_sequence_count"] = 1
    elif issue == "typed_population":
        entry = cast(list[dict[str, JsonValue]], second["experiment_statistics"])[0]
        entry.update(boundary_counts=[0, 2, 2], boundary_f1=0.0)
    else:
        confidence = cast(dict[str, JsonValue], second["confidence_intervals"])
        confidence["segment_macro_f1_percentile_interval"] = [0.2, 0.4]
    with pytest.raises(ValueError, match=error):
        render_model_comparison((first, second), tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_count", 0),
        ("unavailable_reference_count", 1),
        ("defined", False),
        ("confusion_matrix", [[31, 1, 0], [1, 31, 0], [0, 0, 32]]),
        ("abstentions_by_class", [1, 0, 0]),
    ],
)
def test_comparison_rejects_conflicting_step_evidence(
    tmp_path: Path, field: str, value: JsonValue
) -> None:
    first, second = evaluation("baseline"), evaluation("tcn")
    cast(dict[str, JsonValue], second["point_metrics"])[field] = value
    with pytest.raises(ValueError, match="per-step"):
        render_model_comparison((first, second), tmp_path / "report")


def test_saved_duration_summary_requires_attainable_median_and_total() -> None:
    from regimex.evaluation_contracts import LengthSummary

    def summary(count: int, median: float) -> LengthSummary:
        return LengthSummary(
            interval_count=count,
            minimum_steps=3,
            maximum_steps=9,
            median_steps=median,
            one_or_two_step_fraction=0.0,
        )

    for count, median in [(1, 3.0), (2, 4.0), (3, 4.5), (4, 3.25)]:
        with pytest.raises(ValueError, match="median duration"):
            summary(count, median)
    assert summary(3, 4).covers_steps(16) and not summary(3, 4).covers_steps(18)
    assert summary(4, 4.5).covers_steps(21) and not summary(4, 4.5).covers_steps(23)


def test_browser_comparison_rejects_mislabeled_sampling_population() -> None:
    from regimex.paired_scores import compare_interval_scores

    first, second = evaluation("baseline"), evaluation("tcn")
    cast(dict[str, JsonValue], second["confidence_intervals"])["experiment_count"] = 4
    assert compare_interval_scores(first, second).status == "insufficient_evidence"


def test_browser_comparison_rejects_an_unsupported_primary_threshold() -> None:
    from regimex.paired_scores import compare_interval_scores

    first, second = evaluation("baseline"), evaluation("tcn")
    for value in (first, second):
        cast(dict[str, JsonValue], value["segment_metrics"])["iou_threshold"] = 0.75
    assert compare_interval_scores(first, second).status == "insufficient_evidence"


def test_browser_comparison_rejects_conflicting_reference_provenance() -> None:
    from regimex.paired_scores import compare_interval_scores

    first, second = evaluation("baseline"), evaluation("tcn")
    for changed in ({"reference_kind": "human"}, {"reference_policy": "other-policy"}):
        assert (
            compare_interval_scores(first, {**second, **changed}).status == "different_population"
        )


def test_browser_comparison_checks_saved_draws_against_reported_bounds() -> None:
    from regimex.paired_scores import _Sampling

    sample = dict(
        seed=3,
        experiment_count=2,
        repetitions=3,
        confidence_level=0.95,
        segment_draws_pcg64=[0.0, 0.5, 1.0],
        segment_macro_f1_percentile_interval=[0, 0],
    )
    with pytest.raises(ValueError, match="percentiles of the saved"):
        _Sampling.model_validate(sample)
    with pytest.raises(ValueError):
        _Sampling.model_validate({**sample, "segment_draws_pcg64": [False, 0.5, 1.0]})


def test_fragmentation_median_agrees_with_short_interval_majority() -> None:
    from regimex.evaluation_contracts import LengthSummary

    # Lengths 1, 1, 2, 8.
    values = {
        "interval_count": 4,
        "minimum_steps": 1,
        "median_steps": 1.5,
        "maximum_steps": 8,
        "one_or_two_step_fraction": 0.75,
    }
    assert LengthSummary.model_validate(values).covers_steps(12)
    with pytest.raises(ValueError, match="short interval fraction"):
        LengthSummary.model_validate({**values, "median_steps": 6})
    # Lengths 1, 2, 3, 10.
    tied = {**values, "median_steps": 2.5, "maximum_steps": 10, "one_or_two_step_fraction": 0.5}
    assert LengthSummary.model_validate(tied).covers_steps(16)
    with pytest.raises(ValueError, match="short interval fraction"):
        LengthSummary.model_validate({**tied, "median_steps": 9})


def test_paired_comparison_checks_scores_against_their_population() -> None:
    from regimex.paired_scores import compare_interval_scores

    left, right = evaluation("baseline"), evaluation("tcn")
    assert (
        compare_interval_scores(left, {**right, "segment_macro_f1": 0.0}).status
        == "insufficient_evidence"
    )
    confidence = cast(dict[str, JsonValue], right["confidence_intervals"])
    for bounds in ([0.9, 0.1], [1.01, 1.1], ["0", "1"]):
        confidence["segment_macro_f1_percentile_interval"] = cast(JsonValue, bounds)
        assert compare_interval_scores(left, right).status == "insufficient_evidence"


@pytest.mark.parametrize("damage", ["summary", "experiment", "class_counts"])
def test_paired_comparison_checks_reported_interval_scores_against_counts(damage: str) -> None:
    from regimex.paired_scores import compare_interval_scores

    left, right = evaluation("baseline"), evaluation("tcn")
    metrics = cast(dict[str, JsonValue], right["segment_metrics"])
    if damage == "summary":
        metrics["macro_f1"] = 0.0
    elif damage == "experiment":
        rows = cast(list[dict[str, JsonValue]], right["experiment_statistics"])
        rows[0]["segment_macro_f1"] = 0.0
    else:
        # A second perfect match preserves all ratios but contradicts the experiment counts.
        directions = cast(dict[str, dict[str, JsonValue]], metrics["per_class"])
        directions["growth"].update(support=2, predicted=2, matched=2)
    assert compare_interval_scores(left, right).status == "insufficient_evidence"


def test_paired_comparison_allows_rounding_in_saved_interval_scores() -> None:
    from regimex.paired_scores import compare_interval_scores

    left, right = evaluation("baseline"), evaluation("tcn")
    metrics = cast(dict[str, JsonValue], right["segment_metrics"])
    rows = cast(list[dict[str, JsonValue]], right["experiment_statistics"])
    metrics["macro_f1"] = rows[0]["segment_macro_f1"] = 1 - 5e-13
    pair = compare_interval_scores(left, right)
    assert pair.status == "available" and pair.scores == (1.0, 1.0)


def test_one_model_manifest_cannot_identify_two_versions_in_a_comparison(tmp_path: Path) -> None:
    left, right = evaluation("baseline"), evaluation("tcn")
    right["bundle_sha256"] = left["bundle_sha256"]
    with pytest.raises(ValueError, match="multiple model versions"):
        render_model_comparison((left, right), tmp_path / "comparison")


@pytest.mark.parametrize("stratified", [False, True])
def test_equal_population_scores_can_have_an_uncertain_paired_difference(stratified: bool) -> None:
    pytest.importorskip("numpy")
    from test_evaluation import intervals, rows, sequences

    from regimex.evaluation import MixedIntervalEvaluator, report
    from regimex.paired_scores import compare_interval_scores

    observations = rows(12)
    correct = intervals(observations, [(0, 12, Direction.GROWTH)])
    wrong = intervals(observations, [(0, 12, Direction.DECLINE)])
    data = sequences((correct,) * 4)
    mixed = (
        MixedIntervalEvaluator(
            ("simulator", "simulator", "known_direction", "known_direction"),
            tuple(info.experiment_id for info in data.info),
        )
        if stratified
        else None
    )
    predictions = (correct, wrong, correct, wrong)
    left = evaluation("baseline")
    left.update(report(data, predictions, bootstrap_repetitions=41, mixed=mixed))
    right = evaluation("tcn")
    right.update(report(data, predictions[::-1], bootstrap_repetitions=41, mixed=mixed))

    assert compare_interval_scores(left, left).percentile_interval == (0.0, 0.0)
    comparison = compare_interval_scores(left, right)
    assert comparison.delta == 0.0
    assert comparison.percentile_interval is not None
    assert comparison.percentile_interval[0] < 0 < comparison.percentile_interval[1]
