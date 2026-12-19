"""Ambiguous queue deliveries and absent child timings stay out of load-test medians."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("procrastinate")
pytest.importorskip("alembic")


def test_retried_and_missing_events_are_reported_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.application.load_timings import (
        collect_timings,
        measure,
        phase_summaries,
        submissions,
    )
    from regimex.infrastructure.analysis_timings import QueueActivity
    from regimex.infrastructure.database import DatabaseRepository

    job, operation_id = uuid4(), uuid4()
    start = datetime.now(UTC)
    done = QueueActivity(
        job,
        operation_id,
        "succeeded",
        1,
        1,
        ["deferred", "started", "succeeded"],
        start,
        start + timedelta(seconds=1),
        start + timedelta(seconds=4),
    )
    child = {
        "logger": "regimex.analysis",
        "action": "analysis_child_finished",
        "operation_id": str(operation_id),
        "attempt": 1,
        "child_process_ms": 2000,
        "model_load_ms": 1000,
        "prediction_ms": 200,
        "backend_predict_ms": 100,
        "report_ms": 300,
    }
    log = tmp_path / "worker.log"
    unrelated = {**child, "operation_id": str(job), "prediction_ms": 0}
    log.write_bytes(
        b"worker started\n\xff\n"
        + b"\n".join(
            json.dumps(item).encode() for item in ({**child, "operation_id": []}, unrelated, child)
        )
    )
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text(json.dumps({"analysis_id": str(job), "phase": "serial"}) + "\n")
    monkeypatch.setattr(
        "regimex.infrastructure.analysis_timings.queue_activity", lambda repo, ids: {job: done}
    )
    output = tmp_path / "timings.json"
    assert collect_timings(Mock(spec=DatabaseRepository), jobs, [log], output)
    (measured,) = json.loads(output.read_bytes())["analyses"]
    assert measured["analysis_id"] == str(job)
    assert measured["prediction_ms"] == 200
    events = [child]
    good = measure("serial", job, done, events)
    assert good.queue_wait_ms == 1000 and good.worker_occupancy_ms == 3000
    assert good.backend_predict_ms == 100
    cold = measure("serial", job, done, [{**child, "predictor_reused": False}])
    warm = measure("serial", job, done, [{**child, "predictor_reused": True, "model_load_ms": 3}])
    invalid_flag = measure("serial", job, done, [{**child, "predictor_reused": 1}])
    assert invalid_flag.issues == ["invalid_predictor_reuse_flag"]
    modes = phase_summaries([cold, warm, good, invalid_flag])["serial"]["by_predictor"]
    assert {name: group["complete"] for name, group in modes.items()} == {
        "cold": 1,
        "warm": 1,
        "unknown": 1,
    }
    assert modes["warm"]["median_ms"]["model_load"] == 3
    assert modes["cold"]["median_ms"]["model_load"] == 1000
    invalid = measure("serial", job, done, [{**child, "backend_predict_ms": 201}])
    assert invalid.backend_predict_ms is None and invalid.prediction_ms == 200
    assert invalid.issues == ["invalid_backend_predict_timing"]
    missing = measure("serial", job, done, [])
    assert missing.issues == ["child_event_missing"] and missing.model_load_ms is None
    retried = replace(done, attempts=2, deliveries=2, events=done.events + done.events)
    repeat = measure("parallel", job, retried, events * 2)
    assert {
        "analysis_retried",
        "multiple_deliveries",
        "multiple_starts",
        "multiple_child_events",
    } <= set(repeat.issues)
    assert repeat.worker_occupancy_ms is None and repeat.child_process_ms is None
    incomplete = measure("parallel", job, replace(done, events=done.events[:-1]), events)
    assert incomplete.queue_wait_ms is None and incomplete.issues
    assert measure(
        "parallel", job, replace(done, started=start - timedelta(seconds=1)), events
    ).issues
    assert measure("parallel", job, None, []).issues == ["analysis_missing"]
    assert measure("parallel", job, done, [{**child, "attempt": 2}]).issues == [
        "child_attempt_not_unique"
    ]
    assert measure("parallel", job, done, [{**child, "report_ms": None}]).issues == [
        "invalid_child_timings"
    ]
    summary = phase_summaries([good, missing, repeat, incomplete])
    assert summary["serial"]["submitted"] == 2 and summary["serial"]["complete"] == 1
    assert summary["serial"]["median_ms"]["worker_occupancy"] == 3000
    assert summary["serial"]["median_ms"]["backend_predict"] == 100
    assert summary["parallel"]["median_ms"]["worker_occupancy"] is None

    jobs.write_text((json.dumps({"analysis_id": str(job), "phase": "serial"}) + "\n") * 2)
    with pytest.raises(ValueError, match="unique analysis ID"):
        submissions(jobs)


def test_reports_preserve_input_evidence_and_explain_malformed_acceptances(tmp_path: Path) -> None:
    from regimex.application.load_timings import collect_timings, submissions
    from regimex.infrastructure.database import DatabaseRepository

    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text('{"phase":"warm"}\n')
    with pytest.raises(ValueError, match="line 1"):
        submissions(jobs)
    alias = tmp_path / "report.json"
    alias.hardlink_to(jobs)
    with pytest.raises(ValueError, match="input evidence"):
        collect_timings(Mock(spec=DatabaseRepository), jobs, [], alias)
    assert jobs.read_text() == '{"phase":"warm"}\n'


def test_duplicate_child_logs_keep_bounded_ambiguity_evidence(tmp_path: Path) -> None:
    from regimex.application.load_timings import child_records

    job = uuid4()
    record = {
        "logger": "regimex.analysis",
        "action": "analysis_child_finished",
        "operation_id": str(job),
    }
    log = tmp_path / "worker.jsonl"
    log.write_text((json.dumps(record) + "\n") * 7)
    assert child_records([log], {job}) == {str(job): [record, record]}


def test_interrupted_timing_report_preserves_the_previous_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.application import load_timings
    from regimex.infrastructure.database import DatabaseRepository

    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text(json.dumps({"analysis_id": str(uuid4()), "phase": "warm"}) + "\n")
    output = tmp_path / "report.json"
    output.write_text("previous report")

    def interrupted(path: Path, _: object) -> None:
        path.write_text("partial")
        raise OSError("interrupted")

    monkeypatch.setattr("regimex.infrastructure.analysis_timings.queue_activity", lambda *_: {})
    monkeypatch.setattr(load_timings, "write_json", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        load_timings.collect_timings(Mock(spec=DatabaseRepository), jobs, [], output)
    assert output.read_text() == "previous report"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le", "utf-32-be"])
@pytest.mark.parametrize("escaped", [False, True])
def test_child_event_prefilter_preserves_supported_json_spellings(
    tmp_path: Path, encoding: str, escaped: bool
) -> None:
    from regimex.application.load_timings import child_records

    identifier = uuid4()
    record = {
        "logger": "regimex.analysis",
        "action": "analysis_child_finished",
        "operation_id": str(identifier),
    }
    text = json.dumps(record)
    if escaped:
        text = text.replace("analysis_child_finished", r"analysis_child_finishe\u0064")
    log = tmp_path / "worker.log"
    log.write_bytes(text.encode(encoding))
    assert child_records([log], {identifier}) == {str(identifier): [record]}
