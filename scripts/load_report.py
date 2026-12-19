"""Reconcile k6 measurements, retain interrupted evidence and present comparisons."""

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from load_environment import publish_text, save

from regimex.application.load_timings import duration_ms
from regimex.json_input import decode_json

# The shape varies by workload and interrupted runs may lack individual metrics.
type ReportRow = dict[str, Any]
type MetricGroups = dict[str, ReportRow]


def summarize(cell: Path, name: str, peak_bytes: int, arrival_seconds: int) -> ReportRow:
    metrics = decode_json((cell / f"{name}.json").read_bytes())["metrics"]
    starts: list[datetime] = []
    finishes: list[datetime] = []
    accounted: list[datetime] = []
    event_lists = {
        "analyses_started": starts,
        "analyses_verified": finishes,
        "analyses_accounted": accounted,
    }
    with (cell / f"{name}-points.jsonl").open("rb") as stream:
        for line in stream:
            point = decode_json(line)
            if point["type"] != "Point" or point["metric"] not in event_lists:
                continue
            value = point["data"]["value"]
            if type(value) is not int or value not in (0, 1):
                raise ValueError("Expected one k6 counter increment per analysis")
            if value:
                timestamp = datetime.fromisoformat(point["data"]["time"])
                if timestamp.utcoffset() is None:
                    raise ValueError("k6 timing samples must include a time zone")
                event_lists[point["metric"]].append(timestamp)
    completed = metrics["analyses_verified"]["count"]
    if not starts or len(starts) != metrics["analyses_started"]["count"]:
        raise ValueError("k6 start samples do not match the summary")
    if not finishes or len(finishes) != completed:
        raise ValueError("k6 completion samples do not match the summary")
    starts.sort()

    def check_completions(events: list[datetime]) -> None:
        # Concurrent workers can emit points out of order, but each outcome needs a prior start.
        if len(events) > len(starts) or any(
            end < start for start, end in zip(starts, sorted(events), strict=False)
        ):
            raise ValueError("A k6 outcome precedes its possible start")

    check_completions(finishes)
    seconds = (max(finishes) - starts[0]).total_seconds()
    if seconds <= 0:
        raise ValueError("k6 observation window must have a positive duration")
    if len(accounted) != len(starts):
        raise ValueError("Missing completion or quota-refusal samples")
    check_completions(accounted)
    # Refusals have no verified result. Even if they account for the earliest
    # events, each verified result still needs a distinct later accounting event.
    if any(
        recorded < finished
        for recorded, finished in zip(
            sorted(accounted)[-len(finishes) :], sorted(finishes), strict=True
        )
    ):
        raise ValueError("A k6 outcome was accounted for before its verification")
    throughput_window = seconds
    if name == "sustained":
        throughput_window = max(
            arrival_seconds, (max(accounted) - starts[0]).total_seconds(), seconds
        )
    summary = outcomes(metrics, name)
    required = (
        "requested",
        "started",
        "accepted",
        "completed",
        "quota_refused",
        "accounted",
        "failed",
        "submit_failed",
        "http_failures",
    )
    if any(type(summary[key]) is not int or summary[key] < 0 for key in required):
        raise ValueError("Missing or invalid load outcome counter")
    if not (
        summary["requested"] == summary["started"] == summary["accounted"]
        and summary["accepted"] == summary["completed"]
        and summary["completed"] + summary["quota_refused"] == summary["requested"]
        and summary["failed"] == summary["submit_failed"] == summary["http_failures"] == 0
        and (name == "sustained" or summary["quota_refused"] == 0)
    ):
        raise ValueError("Load outcomes do not reconcile with verified work")
    median = duration_ms(summary["result_median_ms"])
    p95 = duration_ms(summary["result_p95_ms"])
    if median is None or p95 is None or median > p95:
        raise ValueError("Verified load results require ordered, finite latency quantiles")
    if duration_ms(summary["intake_median_ms"]) is None:
        raise ValueError("Accepted jobs require a valid intake latency")
    for metric, expected in (
        ("analysis_to_result", completed),
        ("analysis_intake", summary["accepted"]),
    ):
        count = metrics[metric].get("count")
        if type(count) is not int or count != expected:
            raise ValueError(f"{metric} latency samples do not match the job count")
    if summary["dropped"] is not None and (
        type(summary["dropped"]) is not int or summary["dropped"] != 0
    ):
        raise ValueError("k6 dropped scheduled iterations")
    if name == "sustained":
        errors = metrics.get("analysis_queue_sample_errors", {}).get("count")
        if type(errors) is not int or errors:
            raise ValueError("Every queue sample must succeed")
        samples, active = summary["after_drain_samples"], summary["active_after_drain"]
        recorded = metrics.get("analysis_active_after_drain", {}).get("count")
        if (
            type(samples) is not int
            or samples != 1
            or type(recorded) is not int
            or recorded != samples
            or type(active) is not int
            or active != 0
        ):
            raise ValueError("The sustained queue must be sampled and empty after drain")
        for half in ("first", "second"):
            group = summary[f"queued_{half}_half"]
            recorded = metrics.get(f"analysis_queued_{half}_half", {}).get("count")
            if (
                type(group["samples"]) is not int
                or group["samples"] < 1
                or type(recorded) is not int
                or recorded != group["samples"]
                or duration_ms(group["med"]) is None
                or type(group["max"]) is not int
                or group["max"] < group["med"]
            ):
                raise ValueError(f"Invalid queue observations in the {half} half")
    return {
        **summary,
        "status": "passed",
        "observed_seconds": seconds,
        "throughput_window_seconds": throughput_window,
        "completed_per_minute": completed * 60 / throughput_window,
        "cgroup_peak_bytes": peak_bytes,
    }


def outcomes(metrics: MetricGroups, name: str) -> ReportRow:
    counters = {
        key: metrics.get(metric, {}).get("count")
        for key, metric in {
            "requested": "analyses_scheduled",
            "started": "analyses_started",
            "accepted": "analyses_accepted",
            "completed": "analyses_verified",
            "quota_refused": "analyses_quota_refused",
            "failed": "analyses_failed",
            "submit_failed": "analyses_submit_failed",
            "accounted": "analyses_accounted",
            "dropped": "dropped_iterations",
        }.items()
    }
    queue: ReportRow = {}
    if name == "sustained":
        for half in ("first", "second"):
            trend = metrics.get(f"analysis_queued_{half}_half", {})
            queue[f"queued_{half}_half"] = {
                "med": trend.get("med"),
                "max": trend.get("max"),
                "samples": metrics.get(f"analysis_queue_{half}_half_samples", {}).get("count"),
            }
        queue["active_after_drain"] = metrics.get("analysis_active_after_drain", {}).get("max")
        queue["after_drain_samples"] = metrics.get("analysis_after_drain_samples", {}).get("count")
    result = metrics.get("analysis_to_result", {}) if counters["completed"] else {}
    intake = metrics.get("analysis_intake", {}) if counters["accepted"] else {}
    # k6's legacy Rate export counts true samples (unexpected HTTP responses) as passes.
    return {
        **counters,
        **queue,
        "http_failures": metrics.get("http_req_failed", {}).get("passes"),
        "result_median_ms": result.get("med"),
        "result_p95_ms": result.get("p(95)"),
        "intake_median_ms": intake.get("med"),
    }


def predictor_timings(phases: MetricGroups) -> MetricGroups:
    return {
        name: phase["by_predictor"] for name, phase in phases.items() if phase.get("by_predictor")
    }


def recover_phase_timings(phases: MetricGroups, unreadable: set[str]) -> MetricGroups:
    def mapping(value: object) -> ReportRow:
        if isinstance(value, dict):
            return value
        unreadable.add("timings.json")
        return {}

    def medians(group: ReportRow) -> dict[str, float | None]:
        measurements: dict[str, float | None] = {}
        for stage, value in mapping(group.get("median_ms")).items():
            measurements[stage] = duration_ms(value)
            if measurements[stage] is None and value is not None:
                unreadable.add("timings.json")
        return measurements

    recovered: MetricGroups = {}
    for phase, group in phases.items():
        modes = {}
        for mode, summary in mapping(group.get("by_predictor", {})).items():
            if not isinstance(summary, dict):
                unreadable.add("timings.json")
                continue
            complete = summary.get("complete")
            if type(complete) is not int or complete < 0:
                unreadable.add("timings.json")
                complete = None
            modes[mode] = {"complete": complete, "median_ms": medians(summary)}
        recovered[phase] = {"median_ms": medians(group), "by_predictor": modes}
    return recovered


def measured_steps(phase: str, steps: int) -> str | int:
    return (
        "mixed" if phase in ("journey-contention", "journey-cancel", "journey-uploads") else steps
    )


def checked_cell(row: object, phase: str, steps: int, workers: int) -> ReportRow:
    expected_steps = measured_steps(phase, steps)
    if (
        not isinstance(row, dict)
        or row.get("status") != "passed"
        or row.get("phase") != phase
        or type(row.get("workers")) is not int
        or row.get("workers") != workers
        or type(row.get("steps")) is not type(expected_steps)
        or row.get("steps") != expected_steps
    ):
        raise ValueError("Measured result does not match the planned load cell")
    for key in ("requested", "completed", "accepted", "http_failures", "cgroup_peak_bytes"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"Invalid measured cell counter: {key}")
    if (
        row["completed"] < 1
        or row["http_failures"]
        or not row["completed"] <= row["accepted"] <= row["requested"]
    ):
        raise ValueError("Measured cell has inconsistent completion counts")
    return row


def failed_cell(cell: Path, planned_phase: str, steps: int, workers: int) -> ReportRow:
    unreadable: set[str] = set()

    def read_artifact(name: str) -> ReportRow:
        try:
            data = decode_json((cell / name).read_bytes())
            if isinstance(data, dict):
                return data
        except FileNotFoundError:
            return {}
        except OSError, ValueError:
            pass
        unreadable.add(name)
        return {}

    measured = read_artifact("result.json")
    if measured:
        try:
            checked_cell(measured, planned_phase, steps, workers)
            comparison_lines([measured], 1)
        except KeyError, TypeError, ValueError, AttributeError:
            unreadable.add("result.json")
        else:
            return {**measured, "status": "failed", "failure_stage": "after measurement"}

    # A warm-up summary cannot describe a measured phase that started but never exported.
    phase = "setup"
    for candidate in (planned_phase, "warmup"):
        if (cell / f"{candidate}-k6.log").exists() or (cell / f"{candidate}.json").exists():
            phase = candidate
            break

    def read_groups(filename: str, field: str) -> MetricGroups:
        artifact = read_artifact(filename)
        if not artifact:
            return {}
        groups = artifact.get(field)
        if not isinstance(groups, dict):
            unreadable.add(filename)
            return {}
        valid = {name: group for name, group in groups.items() if isinstance(group, dict)}
        if len(valid) != len(groups):
            unreadable.add(filename)
        return valid

    metrics = read_groups(f"{phase}.json", "metrics")
    row: ReportRow = {
        "phase": phase,
        "planned_phase": planned_phase,
        "steps": steps,
        "workers": workers,
        "status": "failed",
        **outcomes(metrics, phase),
    }
    peak = read_artifact("envelope.json").get("peak_bytes")
    if peak is not None and (type(peak) is not int or peak < 0):
        unreadable.add("envelope.json")
        peak = None
    row["cgroup_peak_bytes"] = peak
    phases = recover_phase_timings(read_groups("timings.json", "phases"), unreadable)
    row["median_stage_ms"] = phases.get(phase, {}).get("median_ms", {})
    row["predictor_timings"] = predictor_timings({phase: phases.get(phase, {})})
    points = cell / f"{phase}-points.jsonl"
    if planned_phase.startswith("journey-") and (cell / "k6.log").is_file():
        from load_journeys import journey_summary

        row.update(journey_summary(read_groups("summary.json", "metrics")))
        row.update(
            phase=planned_phase,
            steps=measured_steps(planned_phase, steps),
            failure_stage="journey",
            stage_groups={key: value.get("median_ms", {}) for key, value in phases.items()},
            predictor_timings=predictor_timings(phases),
        )
        points = cell / "points.jsonl"
    if unreadable:
        row["unreadable_artifacts"] = sorted(unreadable)
    if points.exists():
        failures: Counter[tuple[str, str]] = Counter()
        with points.open("rb") as stream:
            for line in stream:
                try:
                    point = decode_json(line)
                except ValueError:
                    continue
                if (
                    not isinstance(point, dict)
                    or point.get("type") != "Point"
                    or point.get("metric") != "http_req_failed"
                ):
                    continue
                data = point.get("data")
                if not isinstance(data, dict) or data.get("value") != 1:
                    continue
                tags = data.get("tags")
                if not isinstance(tags, dict):
                    tags = {}
                request, status = tags.get("name"), tags.get("status")
                failures[
                    (
                        request if isinstance(request, str) else "unknown request",
                        str(status) if isinstance(status, (str, int)) else "unknown status",
                    )
                ] += 1
        row["http_failure_samples"] = [
            {"request": request, "status": status, "count": count}
            for (request, status), count in sorted(failures.items())
        ]
    return row


@contextmanager
def record_cell(
    out: Path, rows: list[ReportRow], total: int, name: str, steps: int, workers: int
) -> Iterator[None]:
    cell = out / f"{name}-{steps}-{workers}w"
    try:
        yield
        row = checked_cell(decode_json((cell / "result.json").read_bytes()), name, steps, workers)
        report(out, [*rows, row], total)
    except (Exception, KeyboardInterrupt, SystemExit) as failure:
        try:
            row = failed_cell(cell, name, steps, workers)
            if cell.is_dir():
                save(cell / "result.json", row)
            report(out, [*rows, row], total)
        except Exception as diagnostic:
            failure.add_note(f"Could not summarize the failed cell: {diagnostic}")
        raise
    rows.append(row)


def display(value: object, divisor: int = 1, digits: int | None = None) -> str:
    number = duration_ms(value)
    if number is None:
        return "unavailable"
    return str(value) if digits is None else f"{number / divisor:.{digits}f}"


def report(out: Path, rows: list[ReportRow], total: int) -> None:
    lines = comparison_lines(rows, total)
    save(out / "comparison.json", rows)
    publish_text(out / "comparison.md", "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def comparison_lines(rows: list[ReportRow], total: int) -> list[str]:
    status = "Complete" if len(rows) == total else "Partial"
    if any(row.get("status") == "failed" for row in rows):
        status = "Failed"
    lines = [
        f"# {status} load comparison ({len(rows)} of {total} cells reported)",
        "",
        "| Phase | Status | Steps | Workers | Completed / requested | Jobs/min | Median result s | "
        "p95 result s | Peak MiB | HTTP failures |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['phase']} | {row.get('status', 'passed')} | "
            f"{row['steps']} | {row['workers']} | "
            f"{display(row.get('completed'))} / {display(row.get('requested'))} | "
            f"{display(row.get('completed_per_minute'), 1, 2)} | "
            f"{display(row.get('result_median_ms'), 1000, 2)} | "
            f"{display(row.get('result_p95_ms'), 1000, 2)} | "
            f"{display(row.get('cgroup_peak_bytes'), 2**20, 1)} | "
            f"{display(row.get('http_failures'))} |"
        )
    lines.extend(
        [
            "",
            "Matrix jobs/min uses the first measured submission through the last verified "
            "download. Sustained jobs/min includes the full arrival window and any further time "
            "through the final verification or quota refusal. "
            "Peak memory is the fresh cgroup's kernel high-water mark from bootstrap through that "
            "phase, including PostgreSQL, API, worker trees, k6 and charged file cache.",
        ]
    )
    lines.extend(
        [
            "",
            "## Median stage durations in milliseconds",
            "",
            "| Phase | Steps | Workers | Queue wait | Worker occupancy | Child process | "
            "Model load | Prediction | Backend predict | HTML report |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        fields = (
            "queue_wait",
            "worker_occupancy",
            "child_process",
            "model_load",
            "prediction",
            "backend_predict",
            "report",
        )
        groups = row.get("stage_groups", {row["phase"]: row["median_stage_ms"]})
        for phase_name, stages in groups.items():
            values = [display(stages.get(k), digits=1) for k in fields]
            lines.append(
                f"| {phase_name} | {row['steps']} | {row['workers']} | " + " | ".join(values) + " |"
            )
    if any(row.get("predictor_timings") for row in rows):
        lines.extend(
            [
                "",
                "## Cold and warm analyses",
                "",
                "| Phase | Steps | Workers | Predictor | Analyses | Median worker ms | "
                "Median model load ms | Median backend predict ms |",
                "|---|---:|---:|---|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            for phase_name, modes in row.get("predictor_timings", {}).items():
                for mode, group in sorted(modes.items()):
                    stages = group["median_ms"]
                    values = [
                        display(stages.get(k), digits=1)
                        for k in ("worker_occupancy", "model_load", "backend_predict")
                    ]
                    lines.append(
                        f"| {phase_name} | {row['steps']} | {row['workers']} | "
                        f"{mode} | {display(group['complete'])} | " + " | ".join(values) + " |"
                    )
    for row in rows:
        if row.get("status") == "failed":
            counters = (
                "requested",
                "started",
                "accepted",
                "completed",
                "capacity_refusals" if row["phase"].startswith("journey-") else "quota_refused",
                "submit_failed",
                "failed",
                "dropped",
                "http_failures",
            )
            lines.extend(
                [
                    "",
                    f"## Failed {row['phase']} cell, {row['steps']} steps "
                    f"and {row['workers']} workers",
                    "",
                    "| Requested | Started | Accepted | Verified | Quota refused | "
                    "Failed submissions | Failed iterations | Dropped | HTTP failures |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                    "| " + " | ".join(display(row.get(field)) for field in counters) + " |",
                    "",
                ]
            )
            for item in row.get("http_failure_samples", []):
                lines.append(f"- {item['request']}: HTTP {item['status']} (count {item['count']})")
            if row.get("unreadable_artifacts"):
                lines.extend(["", "Could not read " + ", ".join(row["unreadable_artifacts"]) + "."])
        if row["phase"] == "sustained" and row.get("status") != "failed":
            counts = [row[f"queued_{half}_half"].get("samples") for half in ("first", "second")]
            coverage = " and ".join("unavailable" if n is None else str(n) for n in counts)
            worker_label = "worker" if row["workers"] == 1 else "workers"
            lines.extend(
                [
                    "",
                    f"Sustained intake with {row['workers']} {worker_label} started "
                    f"{row['started']} arrivals, accepted "
                    f"{row['accepted']}, refused {row['quota_refused']} at quota, "
                    f"failed {row['failed']} and dropped {row['dropped']}. "
                    f"Queued jobs peaked at {row['queued_first_half']['max']} in the "
                    f"first half and {row['queued_second_half']['max']} in the second. "
                    f"Queue samples per half were {coverage}. "
                    f"{row['active_after_drain']} jobs remained active after drain.",
                ]
            )
    return lines
