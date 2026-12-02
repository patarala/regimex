"""Read the selected model's scores from an offline direction comparison."""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from regimex.contracts import Identifier, StrictModel
from regimex.mixed_scores import interval_macro_f1, source_macro_f1
from regimex.operations import Sha256
from regimex.score_contracts import DirectionScores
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

    def unique_fields(items: list[tuple[str, Any]]) -> dict[str, Any]:
        fields = dict(items)
        if len(fields) != len(items):
            raise ValueError("Duplicate JSON field in external evidence")
        return fields

    def invalid_number(token: str) -> None:
        raise ValueError(f"Invalid JSON number in external evidence: {token}")

    try:
        report = json.loads(data, object_pairs_hook=unique_fields, parse_constant=invalid_number)
    except RecursionError:
        raise ValueError("External evidence exceeds the supported JSON nesting depth") from None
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
        missed = sum(fn for _, _, fn in step_rows)
        if sum(fp for _, fp, _ in step_rows) > missed or any(
            fp > missed - fn for _, fp, fn in step_rows
        ):
            raise ValueError("Step confusion counts cannot come from the same reference population")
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
                            or int(size) < 1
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
                pooled = report["results"][candidate]["interval"]["pooled"]
                # Compact historical reports contain only the final macro score.
                if "per_class" in pooled or "class_names" in pooled:
                    interval = DirectionScores.model_validate(pooled).macro_f1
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
