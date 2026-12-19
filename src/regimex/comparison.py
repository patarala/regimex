"""Render comparable saved evaluations without running models or reading datasets."""

import json
from pathlib import Path

from pydantic import JsonValue

from regimex.directions import DIRECTION_NAMES
from regimex.evaluation_contracts import SavedEvaluation
from regimex.mixed_scores import ReferenceSource
from regimex.paired_scores import compare_interval_scores, paired_draws
from regimex.report_assets import report_assets
from regimex.report_licenses import license_notices
from regimex.score_contracts import PairedBootstrap
from regimex.storage import content_hash, digest, output_directory, write_json

COMPARISON_VERSION = "model-comparison/2.7"


class _PairedComparison(PairedBootstrap):
    reference_model_version_id: str
    candidate_model_version_id: str


class _EqualSourceComparison(_PairedComparison):
    equal_source_difference: dict[str, JsonValue]


def _paired_comparison(reference: SavedEvaluation, candidate: SavedEvaluation) -> _PairedComparison:
    import numpy as np

    from regimex.evaluation import ExperimentCounts, paired_bootstrap

    def counts(value: SavedEvaluation) -> dict[str, ExperimentCounts]:
        return {
            item.experiment_id: (
                np.asarray(item.segment_counts, dtype=np.int64),
                np.asarray(item.point_counts, dtype=np.int64),
                np.asarray(item.boundary_counts, dtype=np.int64),
                np.asarray(item.typed_boundary_counts, dtype=np.int64),
            )
            for item in value.experiment_statistics
        }

    result: _PairedComparison = {
        "reference_model_version_id": reference.model_version_id,
        "candidate_model_version_id": candidate.model_version_id,
        **paired_bootstrap(
            counts(reference),
            counts(candidate),
            repetitions=reference.confidence_intervals.repetitions,
            seed=reference.confidence_intervals.seed,
            index_samples=paired_draws(
                reference.experiment_count,
                reference.confidence_intervals.repetitions,
                reference.confidence_intervals.seed,
            ),
        ),
    }
    if reference.primary_metric == candidate.primary_metric == "equal_source_macro_f1":
        paired = compare_interval_scores(
            reference.model_dump(mode="json"),
            candidate.model_dump(mode="json"),
            scope=reference.scope,
        )
        return _EqualSourceComparison(
            **result, equal_source_difference=paired.model_dump(mode="json")
        )
    return result


def render_model_comparison(evaluations: tuple[dict[str, JsonValue], ...], output: Path) -> None:
    """Create an offline comparison of fixed models evaluated on identical references.

    Inputs are the saved JSON reports returned by the administrative evaluation
    workflow. This renderer neither authorizes nor performs final evaluation.
    """
    parsed = tuple(SavedEvaluation.model_validate(item) for item in evaluations)
    if len(parsed) < 2:
        raise ValueError("comparison requires at least two fixed-model evaluations")
    if len({item.model_version_id for item in parsed}) != len(parsed):
        raise ValueError("comparison model version IDs must be unique")
    if len({item.bundle_sha256 for item in parsed}) != len(parsed):
        raise ValueError("A model bundle cannot identify multiple model versions")
    first = parsed[0]
    shared = (
        "evaluation_version",
        "scope",
        "dataset_sha256",
        "reference_sha256",
        "reference_policy",
        "reference_kind",
        "analysis_profile_sha256",
        "decoder_version",
        "experiment_count",
        "instrument_sequence_count",
    )
    source_by_group: dict[str, ReferenceSource] = {}
    for evaluation in parsed:
        if evaluation.mixed_interval_scores is not None:
            for entry in evaluation.experiment_statistics:
                source = entry.reference_source
                if (
                    source is None
                    or source_by_group.setdefault(entry.experiment_id, source) != source
                ):
                    raise ValueError(
                        "Comparison assigns an experiment to different reference sources."
                    )
    for item in parsed[1:]:
        if any(getattr(item, key) != getattr(first, key) for key in shared):
            raise ValueError("comparison requires the same dataset, references and analysis policy")
        reference_experiments = {
            entry.experiment_id: entry for entry in first.experiment_statistics
        }
        for entry in item.experiment_statistics:
            expected = reference_experiments.get(entry.experiment_id)
            if expected is None or (
                entry.reference_grid_sha256 != expected.reference_grid_sha256
                or any(
                    actual[0] + actual[2] != wanted[0] + wanted[2]
                    for name in ("segment_counts", "point_counts")
                    for actual, wanted in zip(
                        getattr(entry, name), getattr(expected, name), strict=True
                    )
                )
                or entry.boundary_counts[0] + entry.boundary_counts[2]
                != expected.boundary_counts[0] + expected.boundary_counts[2]
                or entry.typed_boundary_counts[0] + entry.typed_boundary_counts[2]
                != expected.typed_boundary_counts[0] + expected.typed_boundary_counts[2]
            ):
                raise ValueError("comparison reference populations differ within an experiment")
        if (
            {entry.experiment_id for entry in item.experiment_statistics}
            != {entry.experiment_id for entry in first.experiment_statistics}
            or item.boundary_metrics.tolerance_steps != first.boundary_metrics.tolerance_steps
            or item.fragmentation.reference != first.fragmentation.reference
            or item.coverage.observed_step_count != first.coverage.observed_step_count
            or item.coverage.reference_classified_step_count
            != first.coverage.reference_classified_step_count
            or any(
                getattr(item.confidence_intervals, key) != getattr(first.confidence_intervals, key)
                for key in ("seed", "repetitions", "confidence_level")
            )
            or any(
                getattr(item, name).per_class[direction].support
                != getattr(first, name).per_class[direction].support
                for name in ("segment_metrics", "point_metrics")
                for direction in DIRECTION_NAMES
            )
        ):
            raise ValueError("comparison evaluation populations or uncertainty policies differ")
    payload = {
        "version": COMPARISON_VERSION,
        "evaluations": [item.model_dump(mode="json") for item in parsed],
        "evaluation_sha256": [content_hash(item) for item in evaluations],
        "paired_comparisons": [_paired_comparison(first, item) for item in parsed[1:]],
    }
    encoded = (
        json.dumps(payload, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    with output_directory(output) as target:
        (target / "LICENSES.md").write_bytes(license_notices().encode("utf-8"))
        (target / "index.html").write_text(
            report_assets("model-comparison.html").replace("__COMPARISON_JSON__", encoded),
            encoding="utf-8",
        )
        (target / "comparison.js").write_text(
            report_assets("model-comparison.js"), encoding="utf-8"
        )
        css = report_assets("report-theme.css", "model-comparison.css")
        (target / "comparison.css").write_text(css, encoding="utf-8")
        write_json(target / "evaluations.json", list(evaluations))
        write_json(target / "paired-comparisons.json", payload["paired_comparisons"])
        write_json(
            target / "report-manifest.json",
            {
                "version": COMPARISON_VERSION,
                "evaluation_sha256": payload["evaluation_sha256"],
                "files": {path.name: digest(path) for path in sorted(target.iterdir())},
            },
        )
