"""Read the selected model's scores from an offline direction comparison."""

import hashlib
import math
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from regimex.contracts import Identifier, StrictModel
from regimex.directions import DIRECTION_NAMES
from regimex.json_input import decode_json
from regimex.mixed_scores import interval_macro_f1, source_macro_f1
from regimex.operations import Sha256
from regimex.score_contracts import DirectionScores, check_point_counts
from regimex.storage import read_file

Score = Annotated[float, Field(ge=0, le=1)]


EvaluationKind = Literal["native_final", "controlled_transfer"]


class ExternalEvaluation(StrictModel):
    kind: EvaluationKind
    bundle_sha256: Sha256
    freeze_sha256: Sha256
    report_sha256: Sha256
    protocol_sha256: Sha256
    candidate: Identifier
    sample_count: Annotated[int, Field(ge=1, le=2**31 - 1)]
    interval_macro_f1: Score
    point_macro_f1: Score | None = None
    passed: bool


def read_evidence_file(path: Path) -> tuple[dict[str, Any], str]:
    data = read_file(path, 8 * 1024**2)

    report = decode_json(data)
    if not isinstance(report, dict):
        raise ValueError("Expected a JSON object in the external comparison")
    return report, hashlib.sha256(data).hexdigest()


def _controlled_passed(report: dict[str, Any], candidate: str) -> bool:
    # The original single-challenger protocol stored its gates directly.
    checks = report["checks"].get(candidate, report["checks"])
    per_class = checks["per_class"]
    if set(per_class) != {"sideways", "growth", "decline"}:
        raise ValueError("Incomplete controlled checks")
    gates = [checks["pooled"], checks["stability"], *per_class.values()]
    if any(type(gate) is not bool for gate in gates):
        raise ValueError("Invalid controlled checks")
    passed = all(gates)
    if "passed" in report and report["passed"] is not passed:
        raise ValueError("Inconsistent controlled result")
    return passed


def _check_native_counts(
    report: dict[str, Any], candidate: str, interval: float, point: float | None
) -> None:
    if "experiment_counts" not in report:
        return
    groups = report["experiment_counts"][candidate]
    if not isinstance(groups, dict) or not groups or len(groups) != report["experiments"]:
        raise ValueError("Native experiment count differs from the scored population")
    pooled = [0] * 20
    # Native reports store 9 interval counts, 2 short-interval counts, then 9 step counts.
    for row in groups.values():
        if (
            not isinstance(row, list)
            or len(row) != len(pooled)
            or any(type(n) is not int or n < 0 for n in row)
        ):
            raise ValueError("Invalid native experiment counts")
        matched_short, reference_short = row[9:11]
        if matched_short > min(row[0], reference_short) or reference_short - matched_short > row[2]:
            raise ValueError("Short sideways counts exceed their interval population")
        step_rows = (row[11:14], row[14:17], row[17:20])
        check_point_counts(step_rows)
        for i, count in enumerate(row):
            pooled[i] += count
    segment_counts = [pooled[i : i + 3] for i in (0, 3, 6)]
    point_counts = [pooled[i : i + 3] for i in (11, 14, 17)]
    expected = source_macro_f1(point_counts)
    if not math.isclose(interval_macro_f1(segment_counts), interval, abs_tol=1e-12) or (
        (point is None) != (expected is None)
        or (
            point is not None
            and expected is not None
            and not math.isclose(expected, point, abs_tol=1e-12)
        )
    ):
        raise ValueError("Native scores disagree with the per-experiment evidence")

    scores = report["scores"][candidate]
    if "interval_per_class" in scores:
        details = DirectionScores.model_validate(
            {
                "class_names": list(DIRECTION_NAMES),
                "per_class": scores["interval_per_class"],
                "macro_f1": interval,
            }
        )
        for name, (tp, fp, fn) in zip(details.class_names, segment_counts, strict=True):
            metrics = details.per_class[name]
            if (metrics.matched, metrics.predicted, metrics.support) != (tp, tp + fp, tp + fn):
                raise ValueError("Native class counts differ from the per-experiment evidence")
    for field, value in {
        "short_sideways_matched": pooled[9],
        "short_sideways_references": pooled[10],
        "false_sideways_intervals": pooled[1],
    }.items():
        if field in scores and (type(scores[field]) is not int or scores[field] != value):
            raise ValueError(f"{field} differs from the native counts")
    for field, numerator, denominator in (
        ("short_sideways_recall", pooled[9], pooled[10]),
        ("sideways_precision", pooled[0], pooled[0] + pooled[1]),
    ):
        if field in scores:
            _check_fraction(scores[field], numerator, denominator)
    if "probabilities" in scores:
        probability = scores["probabilities"]
        support = sum(tp + fn for tp, _, fn in point_counts)
        if type(probability["rows"]) is not int or probability["rows"] != support:
            raise ValueError("Probability metrics refer to another scored population")
        for field, maximum in (("brier", 2.0), ("log_loss", math.inf)):
            value = probability[field]
            if support == 0 and value is None:
                continue
            if (
                not support
                or type(value) not in (int, float)
                or not 0 <= value <= min(maximum, sys.float_info.max)
            ):
                raise ValueError("Invalid native probability score")

    if "by_length" in scores and "lengths" in report:
        by_length = scores["by_length"]
        if not by_length or set(by_length) != set(report["lengths"]):
            raise ValueError("Native stratified scores do not cover the recorded lengths")
        strata = [
            DirectionScores.model_validate(
                {
                    "class_names": list(DIRECTION_NAMES),
                    "per_class": score["interval_per_class"],
                    "macro_f1": score["interval_macro_f1"],
                }
            )
            for score in by_length.values()
        ]
        for (tp, fp, fn), name in zip(segment_counts, strata[0].class_names, strict=True):
            for field, value in (("matched", tp), ("predicted", tp + fp), ("support", tp + fn)):
                if sum(getattr(panel.per_class[name], field) for panel in strata) != value:
                    raise ValueError("Stratified native counts differ from the pooled evidence")


def _check_fraction(value: object, numerator: int, denominator: int) -> None:
    if denominator == 0 and value is None:
        return
    if (
        denominator == 0
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
        or not math.isclose(value, numerator / denominator, abs_tol=1e-12)
    ):
        raise ValueError("Rate disagrees with its supporting counts")


def _check_controlled_panels(result: dict[str, Any], pooled: DirectionScores) -> None:
    intervals = result["interval"]
    if "complete" in intervals or "masked" in intervals:
        views = [DirectionScores.model_validate(intervals[name]) for name in ("complete", "masked")]
        for direction in pooled.class_names:
            for field in ("matched", "predicted", "support"):
                if getattr(pooled.per_class[direction], field) != sum(
                    getattr(view.per_class[direction], field) for view in views
                ):
                    raise ValueError(
                        "Pooled interval counts differ from the complete and masked views"
                    )
    if "designed_short_pauses" in result:
        panels = result["designed_short_pauses"]
        if set(panels) != {"complete", "masked"}:
            raise ValueError("Short-pause evidence must cover both paired views")
        for record in panels.values():
            matched, references = record["matched"], record["references"]
            if (
                type(matched) is not int
                or type(references) is not int
                or not 0 <= matched <= references
            ):
                raise ValueError("Invalid designed short-pause counts")
            _check_fraction(record["fraction"], matched, references)
        if panels["complete"]["references"] != panels["masked"]["references"]:
            raise ValueError("Short pauses must be observed in both registered views")
    if "changed" in result:
        panels = result["changed"]
        for record in panels.values():
            changed, common = record["changed"], record["common"]
            if type(changed) is not int or type(common) is not int or not 0 <= changed <= common:
                raise ValueError("Invalid changed-step counts")
            _check_fraction(record["fraction"], changed, common)
        bands = [panel for name, panel in panels.items() if name != "pooled"]
        if bands and any(
            sum(panel[field] for panel in bands) != panels["pooled"][field]
            for field in ("common", "changed")
        ):
            raise ValueError("Pooled stability differs from its distance bands")


def read_external_evaluations(
    manifest_sha256: str,
    *,
    selection_file: Path | None,
    native_final: Path | None,
    controlled_final: Path | None,
) -> tuple[ExternalEvaluation, ...]:
    if selection_file is None:
        if native_final is not None or controlled_final is not None:
            raise ValueError("Final reports require --selection-file to bind them to the bundle")
        return ()
    frozen, freeze_sha = read_evidence_file(selection_file)
    if frozen.get("bundle_sha256") != manifest_sha256:
        raise ValueError("Frozen selection belongs to another bundle")
    results = []
    reports: tuple[tuple[EvaluationKind, Path | None], ...] = (
        ("native_final", native_final),
        ("controlled_transfer", controlled_final),
    )
    for kind, path in reports:
        if path is None:
            continue
        report, report_sha = read_evidence_file(path)
        candidate = frozen.get("challenger")
        if (
            not isinstance(candidate, str)
            or candidate != report.get("challenger")
            or report.get("freeze_sha256") != freeze_sha
            or report.get("bundle_sha256", manifest_sha256) != manifest_sha256
        ):
            raise ValueError("Final report belongs to a different selection or candidate")
        try:
            if kind == "native_final":
                scores = report["scores"][candidate]
                count = report["experiments"]
                interval = scores["interval_macro_f1"]
                point = scores["point_macro_f1"]
                _check_native_counts(report, candidate, interval, point)
                passed = report["native_qualified"]
                if "checks" in report:
                    gates = report["checks"]
                    if (
                        not isinstance(gates, dict)
                        or not gates
                        or any(type(value) is not bool for value in gates.values())
                        or passed is not all(gates.values())
                    ):
                        raise ValueError("Inconsistent native qualification checks")
                protocol = frozen["protocol_sha256"]
                if report.get("protocol_sha256", protocol) != protocol:
                    raise ValueError("Native protocol differs from selection")
                if "lengths" in report:
                    lengths = report["lengths"]
                    if (
                        not isinstance(lengths, dict)
                        or any(
                            not size.isascii()
                            or not size.isdecimal()
                            or size.startswith("0")
                            or type(members) is not int
                            or members < 1
                            for size, members in lengths.items()
                        )
                        or sum(lengths.values()) != count
                    ):
                        raise ValueError("Length strata disagree with the native experiment count")
            else:
                protocol = report["plan_sha256"]
                if frozen.get("controlled_plan_sha256", protocol) != protocol:
                    raise ValueError("Controlled plan differs from selection")
                count = report["paired_paths"]
                if "groups" in report:
                    groups = report["groups"]
                    if type(groups) is not int or groups < 1 or count % groups:
                        raise ValueError(
                            "Paired paths do not divide evenly among the registered groups"
                        )
                pooled = report["results"][candidate]["interval"]["pooled"]
                # Compact historical reports contain only the final macro score.
                if "per_class" in pooled or "class_names" in pooled:
                    complete_score = DirectionScores.model_validate(pooled)
                    _check_controlled_panels(report["results"][candidate], complete_score)
                    interval = complete_score.macro_f1
                else:
                    interval = pooled["macro_f1"]
                point = None
                passed = _controlled_passed(report, candidate)
            result = ExternalEvaluation(
                kind=kind,
                bundle_sha256=manifest_sha256,
                freeze_sha256=freeze_sha,
                report_sha256=report_sha,
                protocol_sha256=protocol,
                candidate=candidate,
                sample_count=count,
                interval_macro_f1=interval,
                point_macro_f1=point,
                passed=passed,
            )
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"Invalid {kind} report for the frozen candidate") from exc
        results.append(result)
    return tuple(results)
