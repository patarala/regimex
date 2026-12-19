"""Join accepted analysis IDs to operator-side queue and child timings."""

import os
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, TypedDict
from uuid import UUID

from regimex.json_input import decode_json
from regimex.storage import write_json

if TYPE_CHECKING:
    from regimex.infrastructure.analysis_timings import QueueActivity
    from regimex.infrastructure.database import DatabaseRepository

CHILD_METRICS = ("child_process", "model_load", "prediction", "report")
METRICS = ("queue_wait", "worker_occupancy", *CHILD_METRICS, "backend_predict")


@dataclass
class AnalysisTiming:
    phase: str
    analysis_id: str
    state: str | None
    attempts: int | None
    deliveries: int | None
    events: list[str]
    issues: list[str]
    queue_wait_ms: float | None = None
    worker_occupancy_ms: float | None = None
    child_process_ms: float | None = None
    model_load_ms: float | None = None
    prediction_ms: float | None = None
    backend_predict_ms: float | None = None
    report_ms: float | None = None
    predictor_reused: bool | None = None


def submissions(path: Path) -> dict[UUID, str]:
    jobs: dict[UUID, str] = {}
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                item = decode_json(line)
                if not isinstance(item, dict) or not isinstance(item.get("analysis_id"), str):
                    raise ValueError
                job = UUID(item["analysis_id"])
                phase = item.get("phase")
            except ValueError, RecursionError:
                raise ValueError(f"Invalid analysis acceptance on line {line_number}.") from None
            if not isinstance(phase, str) or not phase.strip() or job in jobs:
                raise ValueError("Expected a named phase and a unique analysis ID per acceptance")
            jobs[job] = phase
    if not jobs:
        raise ValueError("No accepted analyses in the jobs manifest")
    return jobs


def child_records(
    paths: list[Path], operation_ids: set[UUID]
) -> dict[str, list[dict[str, object]]]:
    ids = {str(operation_id) for operation_id in operation_ids}
    records: dict[str, list[dict[str, object]]] = defaultdict(list)
    for path in paths:
        with path.open("rb") as stream:
            for line in stream:
                # The action must occur literally in ordinary UTF-8 logs. Escaped
                # strings and wide JSON encodings still go through the full decoder.
                if (
                    b"analysis_child_finished" not in line
                    and b"\\" not in line
                    and b"\x00" not in line
                ):
                    continue
                try:
                    record = decode_json(line)
                except ValueError, RecursionError:
                    continue
                if (
                    isinstance(record, dict)
                    and record.get("logger") == "regimex.analysis"
                    and record.get("action") == "analysis_child_finished"
                    and isinstance(record.get("operation_id"), str)
                    and record.get("operation_id") in ids
                ):
                    matches = records[record["operation_id"]]
                    # Two events already disqualify an ambiguous attempt.
                    if len(matches) < 2:
                        matches.append(record)
    return records


def duration_ms(value: object) -> float | None:
    if (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and 0 <= value <= sys.float_info.max
    ):
        return float(value)
    return None


def measure(
    phase: str, job: UUID, activity: QueueActivity | None, children: list[dict[str, object]]
) -> AnalysisTiming:
    if activity is None:
        return AnalysisTiming(phase, str(job), None, None, None, [], ["analysis_missing"])
    record = AnalysisTiming(
        phase, str(job), activity.state, activity.attempts, activity.deliveries, activity.events, []
    )
    if activity.state != "succeeded":
        record.issues.append("analysis_" + activity.state)
    if activity.attempts > 1:
        record.issues.append("analysis_retried")
    if activity.deliveries > 1:
        record.issues.append("multiple_deliveries")
    if activity.events.count("started") > 1:
        record.issues.append("multiple_starts")
    if activity.events != ["deferred", "started", "succeeded"]:
        record.issues.append("incomplete_or_irregular_queue_events")
    elif (
        activity.deferred is None
        or activity.started is None
        or activity.succeeded is None
        or not activity.deferred <= activity.started <= activity.succeeded
    ):
        record.issues.append("invalid_queue_timestamps")
    elif activity.deliveries == 1 and activity.attempts == 1:
        record.queue_wait_ms = (activity.started - activity.deferred).total_seconds() * 1000
        record.worker_occupancy_ms = (activity.succeeded - activity.started).total_seconds() * 1000
    else:
        record.issues.append("delivery_without_unique_attempt")

    if len(children) != 1:
        record.issues.append("child_event_missing" if not children else "multiple_child_events")
    elif (
        activity.attempts != 1
        or type(children[0].get("attempt")) is not int
        or children[0]["attempt"] != 1
    ):
        record.issues.append("child_attempt_not_unique")
    else:
        if "predictor_reused" in children[0]:
            reused = children[0]["predictor_reused"]
            if isinstance(reused, bool):
                record.predictor_reused = reused
            else:
                record.issues.append("invalid_predictor_reuse_flag")
        child, model, prediction, report = [
            duration_ms(children[0].get(metric + "_ms")) for metric in CHILD_METRICS
        ]
        if child is None or model is None or prediction is None or report is None:
            record.issues.append("invalid_child_timings")
        elif model + prediction + report > child:
            record.issues.append("stages_exceed_child_time")
        else:
            record.child_process_ms = child
            record.model_load_ms = model
            record.prediction_ms = prediction
            record.report_ms = report
            backend = duration_ms(children[0].get("backend_predict_ms"))
            if backend is None or backend > prediction:
                record.issues.append("invalid_backend_predict_timing")
            else:
                record.backend_predict_ms = backend
            if record.worker_occupancy_ms is not None and child > record.worker_occupancy_ms:
                record.issues.append("child_exceeds_worker_occupancy")
    return record


class TimingSummary(TypedDict):
    complete: int
    median_ms: dict[str, float | None]


class PhaseSummary(TimingSummary):
    submitted: int
    by_predictor: dict[str, TimingSummary]


def _summary(complete: list[AnalysisTiming]) -> TimingSummary:
    return {
        "complete": len(complete),
        "median_ms": {
            metric: statistics.median(getattr(record, metric + "_ms") for record in complete)
            if complete
            else None
            for metric in METRICS
        },
    }


def phase_summaries(records: list[AnalysisTiming]) -> dict[str, PhaseSummary]:
    phases: dict[str, list[AnalysisTiming]] = defaultdict(list)
    for record in records:
        phases[record.phase].append(record)
    summaries: dict[str, PhaseSummary] = {}
    for phase, submitted in phases.items():
        complete = [record for record in submitted if not record.issues]
        by_predictor: dict[str, list[AnalysisTiming]] = defaultdict(list)
        modes = {False: "cold", True: "warm", None: "unknown"}
        for record in complete:
            by_predictor[modes[record.predictor_reused]].append(record)
        groups = {mode: _summary(group) for mode, group in by_predictor.items()}
        if len(groups) == 1:
            sole = next(iter(groups.values()))
            overall = TimingSummary(complete=sole["complete"], median_ms=sole["median_ms"].copy())
        else:
            overall = _summary(complete)
        summaries[phase] = {
            **overall,
            "submitted": len(submitted),
            "by_predictor": groups,
        }
    return summaries


def collect_timings(
    repository: DatabaseRepository, jobs_path: Path, worker_logs: list[Path], output: Path
) -> bool:
    """Write the report even when incomplete evidence disqualifies a measurement."""
    from regimex.infrastructure.analysis_timings import queue_activity

    if output.exists() and any(output.samefile(path) for path in (jobs_path, *worker_logs)):
        raise ValueError("The timing report must use a different file from its input evidence.")
    jobs = submissions(jobs_path)
    deadline = time.monotonic() + 5
    while True:
        activity = queue_activity(repository, list(jobs))
        # A client can download a result before the worker acknowledges its delivery.
        pending_ack = any(
            row.state == "succeeded" and row.events == ["deferred", "started"]
            for row in activity.values()
        )
        if not pending_ack or time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    children = child_records(worker_logs, {row.operation_id for row in activity.values()})
    records = []
    for analysis_id, phase in jobs.items():
        row = activity.get(analysis_id)
        events = children.get(str(row.operation_id), []) if row else []
        records.append(measure(phase, analysis_id, row, events))
    report = {"analyses": [asdict(r) for r in records], "phases": phase_summaries(records)}
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "report.json"
        write_json(staged, report)
        os.replace(staged, output)
    return all(not record.issues for record in records)
