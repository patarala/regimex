"""Check the measured interval excludes setup markers and includes the final verification."""

import json
import os
import runpy
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest


@pytest.fixture(autouse=True)
def load_script_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))


@pytest.mark.parametrize("complete", [True, False])
def test_workspace_bundles_only_the_disposable_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, complete: bool
) -> None:
    scripts = Path(__file__).parents[1] / "scripts"
    build = runpy.run_path(str(scripts / "load_workspace.py"))["bundled_source"]
    root = tmp_path / "checkout"
    web = root / "src/regimex/web"
    web.mkdir(parents=True)
    (root / "pyproject.toml").write_text("version marker")
    (web / "app.js").write_text("source")
    (web / "ui.js").write_text("shared")
    scratch = tmp_path / "private"
    bundle = scratch / "web/bundle"
    bundle.mkdir(parents=True)
    (bundle / "app.js").write_text("built")
    if complete:
        (bundle / "analysis-workspace.js").write_text("analysis")
        (bundle / "vendor/basic").mkdir(parents=True)
        (bundle / "vendor/basic/LICENSE").write_text("plot notice")
    compile_web = Mock()
    monkeypatch.setitem(build.__globals__, "ROOT", root)
    monkeypatch.setitem(build.__globals__, "once", compile_web)
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "unrelated")
    if complete:
        source = build(scratch, tmp_path)
        assert (source.parent / "pyproject.toml").read_text() == "version marker"
        assert (source / "regimex/web/app.js").read_text() == "built"
        assert (source / "regimex/web/ui.js").read_text() == "shared"
        assert (source / "regimex/web/analysis-workspace.js").read_text() == "analysis"
        assert (source / "regimex/web/vendor/basic/LICENSE").read_text() == "plot notice"
    else:
        with pytest.raises(RuntimeError, match="entry points"):
            build(scratch, tmp_path)
    command, env, _ = compile_web.call_args.args
    assert command == ["sh", root / "scripts/build_web.sh", scratch / "web"]
    assert "REGIMEX_DATABASE_DSN" not in env
    assert (web / "app.js").read_text() == "source"


def write_acceptances(path: Path, phase: str, identities: list[int], count: int) -> None:
    records = [{"phase": phase, "analysis_id": str(UUID(int=i))} for i in identities]
    (path / f"{phase}-console.log").write_text(
        "".join("REGIMEX_ACCEPTED " + json.dumps(record) + "\n" for record in records)
    )
    (path / f"{phase}.json").write_text(
        json.dumps({"metrics": {"analyses_accepted": {"count": count}}})
    )


@pytest.mark.parametrize(
    ("identities", "count", "error"),
    [
        ([1, 2], 2, None),
        ([1, 2, 1, 3], 4, "4 acceptances reused 3 unique analysis IDs"),
        ([1, 2], 3, "expected 3 acceptance records, found 2"),
        ([1], True, "integer acceptance count"),
    ],
)
def test_phase_checks_acceptance_marks_across_virtual_users(
    tmp_path: Path, identities: list[int], count: int, error: str | None
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    collect = runpy.run_path(str(scripts / "load_acceptances.py"))["collect_acceptances"]
    write_acceptances(tmp_path, "sustained", identities, count)
    if error:
        with pytest.raises(ValueError, match=error):
            collect(tmp_path, "sustained")
    else:
        collect(tmp_path, "sustained")
    jobs = [json.loads(line) for line in (tmp_path / "jobs.jsonl").read_text().splitlines()]
    assert [UUID(job["analysis_id"]).int for job in jobs] == list(dict.fromkeys(identities))
    assert all(job["phase"] == "sustained" for job in jobs)


def test_reconciling_a_phase_twice_preserves_unique_ids_across_phases(tmp_path: Path) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    collect = runpy.run_path(str(scripts / "load_acceptances.py"))["collect_acceptances"]
    write_acceptances(tmp_path, "warmup", [1], 1)
    collect(tmp_path, "warmup")
    ledger = tmp_path / "jobs.jsonl"
    ledger.write_bytes(ledger.read_bytes().rstrip(b"\n"))
    collect(tmp_path, "warmup")
    write_acceptances(tmp_path, "sustained", [2, 1, 3], 3)
    for _ in range(2):
        with pytest.raises(ValueError, match=f"{UUID(int=1)} already accepted in warmup"):
            collect(tmp_path, "sustained")
    jobs = [json.loads(line) for line in (tmp_path / "jobs.jsonl").read_text().splitlines()]
    assert [(job["phase"], UUID(job["analysis_id"]).int) for job in jobs] == [
        ("warmup", 1),
        ("sustained", 2),
        ("sustained", 3),
    ]
    write_acceptances(tmp_path, "sustained", [2], 1)
    with pytest.raises(ValueError, match="missing a previously recorded acceptance"):
        collect(tmp_path, "sustained")


def test_bad_acceptance_marker_still_records_later_valid_ids(tmp_path: Path) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    collect = runpy.run_path(str(scripts / "load_acceptances.py"))["collect_acceptances"]
    write_acceptances(tmp_path, "parallel", [1, 2], 3)
    log = tmp_path / "parallel-console.log"
    log.write_text("REGIMEX_ACCEPTED {\n" + log.read_text())
    with pytest.raises(ValueError, match="invalid acceptance marker"):
        collect(tmp_path, "parallel")
    jobs = [json.loads(line) for line in (tmp_path / "jobs.jsonl").read_text().splitlines()]
    assert [UUID(job["analysis_id"]).int for job in jobs] == [1, 2]


@pytest.mark.parametrize(("last_accounted", "window"), [(9, 12), (21, 18)])
def test_load_summary_uses_arrival_window_and_drain(
    tmp_path: Path, last_accounted: int, window: int
) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_report.py"))
    metrics = {
        "analyses_scheduled": {"count": 3},
        "analyses_started": {"count": 3},
        "analyses_accepted": {"count": 2},
        "analyses_verified": {"count": 2},
        "analyses_quota_refused": {"count": 1},
        "analyses_accounted": {"count": 3},
        "analyses_failed": {"count": 0},
        "analyses_submit_failed": {"count": 0},
        "http_req_failed": {"passes": 0},
        "dropped_iterations": {"count": 0},
        "analysis_to_result": {"med": 4_000, "p(95)": 5_900, "count": 2},
        "analysis_intake": {"med": 150, "count": 2},
        "analysis_queued_first_half": {"med": 1, "max": 1, "count": 2},
        "analysis_queued_second_half": {"med": 2, "max": 2, "count": 3},
        "analysis_active_after_drain": {"max": 0, "count": 1},
        "analysis_queue_sample_errors": {"count": 0},
        "analysis_queue_first_half_samples": {"count": 2},
        "analysis_queue_second_half_samples": {"count": 3},
        "analysis_after_drain_samples": {"count": 1},
    }
    (tmp_path / "sustained.json").write_text(json.dumps({"metrics": metrics}))
    points = [
        (0, "analyses_started", 0),
        (0, "analyses_verified", 0),
        (3, "analyses_started", 1),
        (4, "analyses_started", 1),
        (5, "analyses_started", 1),
        (7, "analyses_accounted", 1),
        (7, "analyses_verified", 1),
        (9, "analyses_verified", 1),
        (9, "analyses_accounted", 1),
        (last_accounted, "analyses_accounted", 1),
        (24, "analysis_active_after_drain", 0),
    ]
    with (tmp_path / "sustained-points.jsonl").open("w") as stream:
        for second, metric, value in points:
            timestamp = f"2026-01-01T00:00:{second:02}Z"
            stream.write(
                json.dumps(
                    {"type": "Point", "metric": metric, "data": {"time": timestamp, "value": value}}
                )
                + "\n"
            )
    summary = stand["summarize"](tmp_path, "sustained", 123456, 12)
    assert summary["completed_per_minute"] == 120 / window
    assert summary["throughput_window_seconds"] == window
    assert summary["observed_seconds"] == 6
    assert summary["requested"] == 3
    assert summary["quota_refused"] == 1
    assert summary["dropped"] == 0
    assert summary["queued_second_half"]["max"] == 2
    assert summary["cgroup_peak_bytes"] == 123456

    for metric, change, error in (
        ("analyses_accepted", {"count": 3}, "do not reconcile"),
        ("analysis_to_result", {"med": 5_000, "p(95)": 100}, "latency quantiles"),
        ("analysis_intake", {"med": -1}, "intake latency"),
        ("dropped_iterations", {"count": 1}, "dropped scheduled iterations"),
        ("analysis_after_drain_samples", {"count": True}, "sampled and empty"),
        ("analysis_active_after_drain", {"max": 1}, "sampled and empty"),
        ("analysis_queued_first_half", {"med": 2, "max": 1}, "in the first half"),
        ("analysis_to_result", {"med": 12, "p(95)": 15, "count": 1}, "latency samples"),
        ("analysis_intake", {"med": 2, "count": 3}, "latency samples"),
        ("analysis_queue_sample_errors", {"count": 1}, "queue sample"),
        ("analysis_queue_second_half_samples", {"count": 2}, "second half"),
        ("analysis_active_after_drain", {"max": 0, "count": True}, "sampled and empty"),
    ):
        (tmp_path / "sustained.json").write_text(
            json.dumps({"metrics": {**metrics, metric: change}})
        )
        with pytest.raises(ValueError, match=error):
            stand["summarize"](tmp_path, "sustained", 123456, 12)


@pytest.mark.parametrize(
    ("started_count", "finish_second", "error"),
    [(2, 8, "start samples"), (1, 5, "observation window"), (1, 4, "precedes")],
)
def test_load_summary_rejects_incomplete_or_unordered_measurements(
    tmp_path: Path, started_count: int, finish_second: int, error: str
) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_report.py"))
    metrics = {"analyses_started": {"count": started_count}, "analyses_verified": {"count": 1}}
    (tmp_path / "parallel.json").write_text(json.dumps({"metrics": metrics}))
    with (tmp_path / "parallel-points.jsonl").open("w") as points:
        for metric, second in (("analyses_started", 5), ("analyses_verified", finish_second)):
            data = {"value": 1, "time": f"2026-01-01T00:00:{second:02}Z"}
            points.write(json.dumps({"type": "Point", "metric": metric, "data": data}) + "\n")
    with pytest.raises(ValueError, match=error):
        stand["summarize"](tmp_path, "parallel", 123_456, 0)


@pytest.mark.parametrize("outcome", ["analyses_verified", "analyses_accounted"])
def test_two_outcomes_cannot_follow_only_one_start(tmp_path: Path, outcome: str) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_report.py"))
    metrics = {
        metric: {"count": 2}
        for metric in ("analyses_started", "analyses_verified", "analyses_scheduled")
    }
    (tmp_path / "sustained.json").write_text(json.dumps({"metrics": metrics}))
    with (tmp_path / "sustained-points.jsonl").open("w") as points:
        for metric, times in [
            ("analyses_started", [15, 5]),
            ("analyses_verified", [9, 10] if outcome == "analyses_verified" else [20, 10]),
            ("analyses_accounted", [9, 10] if outcome == "analyses_accounted" else [20, 10]),
        ]:
            for second in times:
                data = {"value": 1, "time": f"2026-01-01T00:00:{second:02}Z"}
                points.write(json.dumps({"type": "Point", "metric": metric, "data": data}) + "\n")
    with pytest.raises(ValueError, match="precedes"):
        stand["summarize"](tmp_path, "sustained", 0, 20)


@pytest.mark.parametrize(
    ("recorded", "error"),
    [([8], "Missing completion"), ([8, 9], "before its verification")],
)
def test_parallel_analysis_must_be_accounted_for_after_verification(
    tmp_path: Path, recorded: list[int], error: str
) -> None:
    stand = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_report.py"))
    metrics = {name: {"count": 2} for name in ("analyses_started", "analyses_verified")}
    (tmp_path / "parallel.json").write_text(json.dumps({"metrics": metrics}))
    events = {
        "analyses_started": [5, 6],
        "analyses_verified": [10, 8],
        "analyses_accounted": recorded,
    }
    with (tmp_path / "parallel-points.jsonl").open("w") as stream:
        for metric, times in events.items():
            for second in times:
                data = {"value": 1, "time": f"2026-01-01T00:00:{second:02}Z"}
                stream.write(json.dumps({"type": "Point", "metric": metric, "data": data}) + "\n")
    with pytest.raises(ValueError, match=error):
        stand["summarize"](tmp_path, "parallel", 0, 20)


def test_secondary_evidence_failure_preserves_the_load_error() -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_environment.py"))

    def unavailable() -> None:
        raise RuntimeError("queue evidence unavailable")

    with (
        pytest.raises(RuntimeError, match="k6 failed") as failure,
        stand["finish_with"](unavailable),
    ):
        raise RuntimeError("k6 failed")
    assert "queue evidence unavailable" in failure.value.__notes__[0]


def test_stand_freezes_the_normalized_runtime(tmp_path: Path) -> None:
    from regimex.data_catalog import content_hash
    from regimex.model_registry import InferenceRuntime

    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_environment.py"))
    policy = tmp_path / "runtime.json"
    policy.write_text('{"threads":1}')
    frozen = stand["inference_policy"](policy)
    policy.write_text('{"threads":3}')
    expected = InferenceRuntime(threads=1).model_dump(mode="json")
    assert frozen == {
        "inference_runtime": expected,
        "inference_policy_sha256": content_hash(expected),
        "runtime_override": True,
    }
    default = stand["inference_policy"](None)
    assert default["inference_policy_sha256"] == content_hash(
        InferenceRuntime().model_dump(mode="json")
    )
    policy.write_bytes(b" " * 8193)
    with pytest.raises(ValueError, match="8 KiB"):
        stand["inference_policy"](policy)


def test_stop_failure_preserves_private_data_and_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_stand.py"))

    (tmp_path / "cell-group").mkdir()

    def unverifiable(group: Path) -> None:
        raise OSError(f"Cannot verify cgroup {group}")

    globals_ = stand["private_scratch"].__wrapped__.__globals__
    monkeypatch.setitem(globals_, "stop_group", unverifiable)
    with (
        pytest.raises(ValueError, match="k6 failed") as failure,
        stand["private_scratch"](tmp_path, tmp_path / "cell-group") as scratch,
    ):
        marker = scratch / "query-in-progress"
        marker.write_text("data")
        raise ValueError("k6 failed")
    assert marker.is_file()
    assert str(scratch) in failure.value.__notes__[0]


def test_stop_confirmation_only_removes_the_original_scratch_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_stand.py"))
    globals_ = stand["private_scratch"].__wrapped__.__globals__
    monkeypatch.setitem(globals_, "stop_group", lambda _group: None)
    (tmp_path / "cell-group").mkdir()
    (tmp_path / "second-group").mkdir()
    with (
        pytest.raises(RuntimeError, match=r"directory at .* changed"),
        stand["private_scratch"](tmp_path, tmp_path / "cell-group") as scratch,
    ):
        scratch.rename(tmp_path / "moved")
        scratch.mkdir()
        marker = scratch / "unrelated"
        marker.touch()
    assert marker.is_file()
    external = tmp_path / "external"
    external.mkdir()
    with stand["private_scratch"](tmp_path, tmp_path / "second-group") as clean:
        digest_dir = clean / "worker-1" / "cache" / ("a" * 64)
        digest_dir.mkdir(parents=True)
        (digest_dir / "weights.pt").touch(mode=0o400)
        (digest_dir / "external-link").symlink_to(external, target_is_directory=True)
        digest_dir.chmod(0o500)
    assert external.is_dir()
    assert not clean.exists()


def test_failed_cell_reports_partial_k6_outcomes_and_keeps_failure_status(tmp_path: Path) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_report.py"))
    cell = tmp_path / "sustained-512-2w"
    cell.mkdir()
    metrics = {
        "analyses_scheduled": {"count": 3},
        "analyses_started": {"count": 3},
        "analyses_accepted": {"count": 2},
        "analyses_verified": {"count": 2},
        "analyses_failed": {"count": 1},
        "analyses_submit_failed": {"count": 1},
        "http_req_failed": {"passes": 1, "fails": 8},
        "analysis_to_result": {"med": 3000, "p(95)": 3900},
    }
    (cell / "sustained.json").write_text(json.dumps({"metrics": metrics}))
    (cell / "sustained-points.jsonl").write_text(
        json.dumps(
            {
                "type": "Point",
                "metric": "http_req_failed",
                "data": {"value": 1, "tags": {"status": "503", "name": "submit analysis"}},
            }
        )
        + "\n"
    )
    with (
        pytest.raises(RuntimeError, match="exit 99"),
        stand["record_cell"](tmp_path, [], 1, "sustained", 512, 2),
    ):
        raise RuntimeError("k6 exit 99")
    rows = json.loads((tmp_path / "comparison.json").read_text())
    assert rows == [json.loads((cell / "result.json").read_text())]
    assert rows[0]["status"] == "failed"
    assert rows[0]["http_failures"] == 1
    assert rows[0]["http_failure_samples"] == [
        {"request": "submit analysis", "status": "503", "count": 1}
    ]
    assert rows[0]["completed"] == 2 and rows[0]["requested"] == 3
    assert rows[0]["dropped"] is None and rows[0]["cgroup_peak_bytes"] is None
    markdown = (tmp_path / "comparison.md").read_text()
    assert "# Failed load comparison (1 of 1 cells reported)" in markdown
    assert "2 / 3" in markdown and "HTTP 503 (count 1)" in markdown
    assert "3.00 | 3.90 | unavailable | 1 |" in markdown


def test_interrupted_cell_preserves_evidence_from_intact_files(tmp_path: Path) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_report.py"))
    cell = tmp_path / "sustained-512-2w"
    cell.mkdir()
    (cell / "warmup.json").write_text('{"metrics":{"analyses_verified":{"count":1}}}')
    for name in ("sustained.json", "result.json", "timings.json"):
        (cell / name).write_bytes(b'{"')
    (cell / "envelope.json").write_text('{"peak_bytes":1234}')
    (cell / "sustained-points.jsonl").write_bytes(
        b'null\n{"type":"Point","metric":"http_req_failed"}\n'
        b'{"type":"Point","metric":"http_req_failed",'
        b'"data":{"value":1,"tags":{"name":"poll analysis","status":"503"}}}\n{"\xc3'
    )
    with (
        pytest.raises(KeyboardInterrupt),
        stand["record_cell"](tmp_path, [], 1, "sustained", 512, 2),
    ):
        raise KeyboardInterrupt
    (row,) = json.loads((tmp_path / "comparison.json").read_bytes())
    assert (row["phase"], row["status"], row["completed"]) == ("sustained", "failed", None)
    assert row["cgroup_peak_bytes"] == 1234
    assert row["http_failure_samples"] == [
        {"request": "poll analysis", "status": "503", "count": 1}
    ]
    assert set(row["unreadable_artifacts"]) == {"result.json", "sustained.json", "timings.json"}
    markdown = (tmp_path / "comparison.md").read_text()
    assert "# Failed load comparison (1 of 1 cells reported)" in markdown
    assert "poll analysis: HTTP 503 (count 1)" in markdown
    assert "timings.json" in markdown


def test_cgroup_parent_requires_delegated_controllers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_stand.py"))
    check = stand["delegated_parent"]
    monkeypatch.setitem(check.__globals__, "CGROUP_ROOT", tmp_path)
    parent = tmp_path / "load-delegation"
    parent.mkdir()
    (parent / "cgroup.controllers").write_text("cpu memory")
    enabled = parent / "cgroup.subtree_control"
    enabled.write_text("cpu")
    with pytest.raises(ValueError, match="REGIMEX_LOAD_CGROUP_PARENT"):
        check(None)
    with pytest.raises(ValueError, match=r"cgroup\.subtree_control"):
        check(parent)
    assert enabled.read_text() == "cpu"
    enabled.write_text("cpu memory")
    assert check(parent) == parent


def test_stopping_a_cell_waits_until_descendants_are_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_stand.py"))
    events = tmp_path / "cgroup.events"
    events.write_text("populated 1\nfrozen 0\n")

    def finish_exit(_delay: float) -> None:
        assert (tmp_path / "cgroup.kill").read_text() == "1"
        events.write_text("populated 0\nfrozen 0\n")

    monkeypatch.setattr("time.sleep", finish_exit)
    stand["stop_group"](tmp_path)
    assert "populated 0" in events.read_text()


def test_moved_group_keeps_its_identity_during_cleanup(tmp_path: Path) -> None:
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_stand.py"))
    with (
        pytest.raises(RuntimeError, match=r"directory at .* changed"),
        stand["new_group"](tmp_path) as (handle, _),
    ):
        path = handle.resolve()
        path.rename(tmp_path / "moved")
        path.mkdir()
        (path / "cgroup.kill").write_text("unrelated")
        (handle / "cgroup.events").write_text("populated 0")
        stand["stop_group"](handle)
    assert (path / "cgroup.kill").read_text() == "unrelated"
    assert (tmp_path / "moved" / "cgroup.kill").read_text() == "1"


def test_cell_supervisor_observes_timeout_and_driver_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_stand.py"))
    reader, writer = os.pipe()
    with (
        os.fdopen(reader, "rb") as lifetime,
        os.fdopen(writer, "wb") as driver,
        subprocess.Popen(["sleep", "30"]) as cell,
    ):
        try:
            monkeypatch.setattr("sys.stdin", lifetime)
            with pytest.raises(subprocess.TimeoutExpired):
                stand["wait_for_cell"](cell, 0)
            driver.close()
            with pytest.raises(RuntimeError, match="driver disappeared"):
                stand["wait_for_cell"](cell, 1)
        finally:
            cell.kill()


@pytest.mark.parametrize("exit_code", [0, 7])
def test_cell_supervisor_reports_exit_without_pidfd(
    monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_stand.py"))
    reader, writer = os.pipe()
    with (
        os.fdopen(reader, "rb") as lifetime,
        os.fdopen(writer, "wb"),
        subprocess.Popen([sys.executable, "-c", f"raise SystemExit({exit_code})"]) as cell,
    ):
        monkeypatch.setattr("sys.stdin", lifetime)
        if exit_code:
            with pytest.raises(subprocess.CalledProcessError) as failure:
                stand["wait_for_cell"](cell, 5)
            assert failure.value.returncode == exit_code
        else:
            stand["wait_for_cell"](cell, 5)
        assert cell.returncode == exit_code


def test_driver_cleans_owned_resources_after_supervisor_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    stand = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/load_stand.py"))
    script = tmp_path / "killed-supervisor.py"
    script.write_text(
        "import os, signal, sys\nfrom pathlib import Path\n"
        "scratch = Path(sys.argv[3])\n"
        "(scratch / 'token').touch()\n"
        "(scratch.parent / 'started').write_text(str(scratch))\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    parent = tmp_path / "cgroups"
    parent.mkdir()

    @contextmanager
    def group_fixture(parent: Path) -> Iterator[tuple[Path, int]]:
        with stand["new_group"](parent) as (group, fd):
            (group / "memory.peak").write_text("0")
            (group / "cgroup.events").write_text("populated 0\n")
            try:
                yield group, fd
            finally:
                assert (group / "cgroup.kill").read_text() == "1"
                for control in group.iterdir():
                    control.unlink()

    start = stand["start_supervisor"]
    monkeypatch.setitem(start.__globals__, "__file__", str(script))
    monkeypatch.setitem(start.__globals__, "new_group", group_fixture)
    config = {"cgroup_parent": str(parent), "cpu_ids": [1], "memory_bytes": 4096}
    with pytest.raises(subprocess.CalledProcessError) as failure:
        start(tmp_path / "run.json", config, 512, 2, "sustained")
    assert failure.value.returncode == -9
    assert not Path((tmp_path / "started").read_text()).exists()
    assert not list(parent.iterdir())


def test_failed_journey_preserves_partial_counts_and_http_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    stand = runpy.run_path(str(scripts / "load_report.py"))
    (tmp_path / "k6.log").touch()
    metrics = {
        "journey_jobs_requested": {"count": 5},
        "journey_jobs_accepted": {"count": 4},
        "journey_results_verified": {"count": 1},
        "http_req_failed": {"passes": 1},
    }
    (tmp_path / "summary.json").write_text(json.dumps({"metrics": metrics}))
    stages = {
        "queue_wait": 123.4,
        "model_load": 11.0,
        "worker_occupancy": 130.0,
        "backend_predict": 32.0,
    }
    modes = {"warm": {"complete": 1, "median_ms": stages}}
    (tmp_path / "timings.json").write_text(
        json.dumps(
            {"phases": {"contention-first-short": {"median_ms": stages, "by_predictor": modes}}}
        )
    )
    point = {
        "type": "Point",
        "metric": "http_req_failed",
        "data": {"value": 1, "tags": {"name": "poll analysis", "status": "0"}},
    }
    (tmp_path / "points.jsonl").write_text(json.dumps(point) + "\n")
    report = stand["failed_cell"](tmp_path, "journey-contention", 256, 2)
    assert report["status"] == "failed" and report["phase"] == "journey-contention"
    assert report["requested"] == 5 and report["accepted"] == 4 and report["completed"] == 1
    assert report["stage_groups"] == {"contention-first-short": stages}
    assert report["predictor_timings"] == {"contention-first-short": modes}
    stand["report"](tmp_path, [report], 1)
    assert (
        "| contention-first-short | mixed | 2 | warm | 1 | 130.0 | 11.0 | 32.0 |"
        in (tmp_path / "comparison.md").read_text()
    )
    assert report["result_median_ms"] is None and report["cancelled"] is None
    assert report["http_failure_samples"] == [
        {"request": "poll analysis", "status": "0", "count": 1}
    ]


def test_acceptances_ignore_unrelated_binary_console_output(tmp_path: Path) -> None:
    collect = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_acceptances.py"))[
        "collect_acceptances"
    ]
    write_acceptances(tmp_path, "parallel", [1], 1)
    log = tmp_path / "parallel-console.log"
    log.write_bytes(b"diagnostic: \xff\n" + log.read_bytes())
    collect(tmp_path, "parallel")
    assert str(UUID(int=1)) in (tmp_path / "jobs.jsonl").read_text()


def test_partially_typed_k6_metrics_leave_other_measurements_available(tmp_path: Path) -> None:
    failed = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_report.py"))[
        "failed_cell"
    ]
    (tmp_path / "sustained.json").write_text(
        '{"metrics":{"http_req_failed":null,"analyses_verified":{"count":4}}}'
    )
    (tmp_path / "timings.json").write_text('{"phases":null}')
    row = failed(tmp_path, "sustained", 512, 2)
    assert row["completed"] == 4 and row["http_failures"] is None
    assert set(row["unreadable_artifacts"]) == {"sustained.json", "timings.json"}


@pytest.mark.parametrize("phase", ["sustained", "journey-browse"])
def test_failed_cell_reports_the_readable_parts_of_nested_timing_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    scripts = Path(__file__).parents[1] / "scripts"
    stand = runpy.run_path(str(scripts / "load_report.py"))
    cell = tmp_path / f"{phase}-512-2w"
    cell.mkdir()
    (cell / ("k6.log" if phase.startswith("journey-") else f"{phase}-k6.log")).touch()
    (cell / "timings.json").write_text(
        json.dumps(
            {
                "phases": {
                    phase: {
                        "median_ms": None,
                        "by_predictor": {
                            "cold": {"complete": 2, "median_ms": {"model_load": 6, "report": []}},
                            "warm": {"complete": False, "median_ms": "truncated"},
                            "other": [],
                        },
                    },
                    "another": {"median_ms": {"queue_wait": 4}, "by_predictor": 1},
                }
            }
        )
    )
    with (
        pytest.raises(RuntimeError, match="k6 stopped"),
        stand["record_cell"](tmp_path, [], 1, phase, 512, 2),
    ):
        raise RuntimeError("k6 stopped")
    (row,) = json.loads((tmp_path / "comparison.json").read_bytes())
    assert row["unreadable_artifacts"] == ["timings.json"]
    assert row["predictor_timings"][phase] == {
        "cold": {"complete": 2, "median_ms": {"model_load": 6, "report": None}},
        "warm": {"complete": None, "median_ms": {}},
    }
    markdown = (tmp_path / "comparison.md").read_text()
    assert "# Failed load comparison" in markdown and "Could not read timings.json." in markdown
    assert f"| {phase} | 512 | 2 | cold | 2 | unavailable | 6.0 | unavailable |" in markdown
    assert f"| {phase} | 512 | 2 | warm | unavailable |" in markdown
    if phase.startswith("journey-"):
        assert row["stage_groups"] == {phase: {}, "another": {"queue_wait": 4}}
        assert "| another | 512 | 2 | 4.0 |" in markdown
    else:
        assert row["median_stage_ms"] == {}


def test_live_load_results_stay_readable_until_the_next_complete_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_environment.py"))[
        "publish_text"
    ]
    path = tmp_path / "comparison.json"
    old = '{"completed":1}'
    publish(path, old)

    def interrupted(staged: Path, destination: Path) -> None:
        assert destination.read_text() == old
        assert staged.read_text() == '{"completed":2}'
        raise OSError("interrupted publication")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted publication"):
            publish(path, '{"completed":2}')
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text() == old


@pytest.mark.parametrize(
    "bad",
    [{"phase": None, "analysis_id": str(UUID(int=1))}, {"phase": "parallel", "analysis_id": 1}],
)
def test_reconciliation_identifies_malformed_prior_job(
    tmp_path: Path, bad: dict[str, object]
) -> None:
    recorded = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_acceptances.py"))[
        "recorded_phases"
    ]
    path = tmp_path / "jobs.jsonl"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="line 1"):
        recorded(path)


@pytest.mark.parametrize(
    ("field", "value"), [("steps", 512.0), ("workers", True), ("workers", 1.0)]
)
def test_comparison_requires_exact_planned_dimensions(field: str, value: object) -> None:
    check = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_report.py"))[
        "checked_cell"
    ]
    row: dict[str, object] = {
        "status": "passed",
        "phase": "parallel",
        "steps": 512,
        "workers": 1,
        "requested": 4,
        "completed": 4,
        "accepted": 4,
        "http_failures": 0,
        "cgroup_peak_bytes": 1000,
    }
    assert check(row, "parallel", 512, 1) == row
    with pytest.raises(ValueError, match="planned load cell"):
        check({**row, field: value}, "parallel", 512, 1)


def test_wrong_measured_cell_recovers_from_its_own_raw_evidence(tmp_path: Path) -> None:
    stand = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_report.py"))
    cell = tmp_path / "parallel-512-2w"
    cell.mkdir()
    (cell / "parallel-k6.log").touch()
    (cell / "result.json").write_text('{"phase":"warmup","status":"passed","workers":1}')
    (cell / "envelope.json").write_text('{"peak_bytes":"invalid"}')
    points = [
        b'{"n":' + b"[" * 1500 + b"null" + b"]" * 1500 + b"}",
        b'{"type":"Point","metric":"http_req_failed","data":{"value":1,"tags":{"status":"502"}}}',
    ]
    (cell / "parallel-points.jsonl").write_bytes(b"\n".join(points))
    with (
        pytest.raises(ValueError, match="planned load cell"),
        stand["record_cell"](tmp_path, [], 1, "parallel", 512, 2),
    ):
        pass
    (row,) = json.loads((tmp_path / "comparison.json").read_bytes())
    assert row["phase"] == "parallel" and row["workers"] == 2 and row["status"] == "failed"
    assert row["unreadable_artifacts"] == ["envelope.json", "result.json"]
    assert row["http_failure_samples"][0]["status"] == "502"


def test_parallel_phase_collectors_keep_one_acceptance_per_id(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    collect = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_acceptances.py"))[
        "collect_acceptances"
    ]
    write_acceptances(tmp_path, "parallel", list(range(1, 150)), 149)
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(lambda _: collect(tmp_path, "parallel"), range(8)))
    records = (tmp_path / "jobs.jsonl").read_text().splitlines()
    assert len(records) == len(set(records)) == 149


@pytest.mark.parametrize(
    ("arguments", "next_check"),
    [([], "supply --bundle"), (["--cpus", "2"], "exceeds the available CPU count (1)")],
)
def test_stand_default_fits_single_cpu_affinity(
    arguments: list[str],
    next_check: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    stand = runpy.run_path(str(scripts / "load_stand.py"))["main"]
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {7})
    monkeypatch.setitem(stand.__globals__, "delegated_parent", lambda _: tmp_path)
    monkeypatch.setattr(sys, "argv", ["load_stand.py", "--bundle", str(tmp_path), *arguments])
    with pytest.raises(SystemExit) as exit:
        stand()
    assert exit.value.code == 2 and next_check in capsys.readouterr().err


@pytest.mark.parametrize(
    ("arguments", "counts"),
    [([], [2]), (["--sustained-workers", "2", "1"], [2, 1])],
)
def test_sustained_load_freezes_one_cell_per_worker_count(
    arguments: list[str], counts: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    main = runpy.run_path(str(scripts / "load_stand.py"))["main"]
    out = tmp_path / "load"
    monkeypatch.setattr(
        sys, "argv", ["load_stand.py", "--profile", "sustained", "--output", str(out), *arguments]
    )
    monkeypatch.setitem(main.__globals__, "delegated_parent", lambda _: tmp_path)
    monkeypatch.setitem(main.__globals__, "installation_config", lambda *args: {})
    monkeypatch.setitem(main.__globals__, "versions", lambda _: {})
    monkeypatch.setitem(main.__globals__, "SEEDS", ())
    workers_seen = []

    @contextmanager
    def record(*args: object) -> Iterator[None]:
        yield

    def start(config: Path, _: object, steps: int, workers: int, phase: str) -> None:
        assert steps == 512 and phase == "sustained"
        assert json.loads(config.read_text())["planned_cells"] == [
            f"sustained-512-{count}w" for count in counts
        ]
        workers_seen.append(workers)

    monkeypatch.setitem(main.__globals__, "record_cell", record)
    monkeypatch.setitem(main.__globals__, "start_supervisor", start)
    main()
    assert workers_seen == counts


@pytest.mark.parametrize(
    ("profile", "workers", "message"),
    [
        ("matrix", ["1"], "requires sustained"),
        ("sustained", ["1", "1"], "must be distinct"),
        ("sustained", ["0"], "invalid choice"),
    ],
)
def test_invalid_worker_plans_fail_before_allocating_a_stand(
    profile: str,
    workers: list[str],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    main = runpy.run_path(str(scripts / "load_stand.py"))["main"]
    monkeypatch.setattr(
        sys, "argv", ["load_stand.py", "--profile", profile, "--sustained-workers", *workers]
    )
    with pytest.raises(SystemExit) as exit:
        main()
    assert exit.value.code == 2 and message in capsys.readouterr().err


@pytest.mark.skipif(sys.platform != "linux", reason="The workspace stand requires Linux")
@pytest.mark.parametrize("graceful", [True, False], ids=["terminate", "kill"])
def test_workspace_cleans_private_files_after_driver_loss(tmp_path: Path, graceful: bool) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import sys, tempfile, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(scripts)!r})\n"
        "from load_supervision import run_workspace\n"
        "def work():\n"
        "    with tempfile.TemporaryDirectory(dir='.') as folder:\n"
        "        (Path(folder) / 'sessions.json').touch()\n"
        "        print(folder, flush=True)\n"
        "        time.sleep(20)\n"
        "run_workspace(work)\n"
    )
    with subprocess.Popen(
        [sys.executable, driver], cwd=tmp_path, stdout=subprocess.PIPE, text=True
    ) as process:
        assert process.stdout is not None
        folder = tmp_path / process.stdout.readline().strip()
        assert (folder / "sessions.json").is_file()
        if graceful:
            process.terminate()
        else:
            process.kill()
        process.wait(timeout=10)
        deadline = time.monotonic() + 10
        while folder.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not folder.exists()


def test_workspace_accounts_for_each_configured_api_process(tmp_path: Path) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    counts = runpy.run_path(str(scripts / "load_workspace.py"))["api_process_counts"]
    log = tmp_path / "api.log"
    entries = [{"action": "api_started", "process_id": pid} for pid in (96, 97)]
    request = {
        "action": "request",
        "route": "/api/v1/session",
        "method": "GET",
        "status": 200,
        "response_complete": True,
    }

    def write(*pids: int) -> None:
        rows = [
            *entries,
            {**request, "process_id": 96, "method": "POST"},
            *({**request, "process_id": pid} for pid in pids),
        ]
        log.write_text("".join(json.dumps(item) + "\n" for item in rows))

    write(96, 97, 96)
    assert counts(log, 2, 3) == {96: 2, 97: 1}
    for pids in [(96, 96, 96), (96, 97, 98), (96, 97)]:
        write(*pids)
        with pytest.raises(ValueError, match="API process"):
            counts(log, 2, 3)
    entries.append({"action": "api_started", "process_id": 98})
    write(96, 97, 98)
    with pytest.raises(ValueError, match="API process"):
        counts(log, 2, 3)


def test_workspace_requires_multiple_processes_to_reload(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    main = runpy.run_path(str(scripts / "load_workspace.py"))["main"]
    monkeypatch.setattr(sys, "argv", ["load_workspace.py", "--reload-api"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "at least two API processes" in capsys.readouterr().err


def test_workspace_signals_only_the_live_supervisor_in_the_visit_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from load_api_reload import reload_during_visits

    api, k6 = Mock(spec=subprocess.Popen), Mock(spec=subprocess.Popen)
    api.poll.return_value = k6.poll.return_value = None
    log = tmp_path / "console.log"
    deadline = time.monotonic() + 60
    end = int(time.time() * 1000) + 10_000
    log.write_text("REGIMEX_API_")

    def finish_marker(delay: float) -> None:
        api.send_signal.assert_not_called()
        log.write_text(f"REGIMEX_API_RELOAD {end}\n")

    monkeypatch.setattr(time, "sleep", finish_marker)
    reload = reload_during_visits(api, k6, log, 30, deadline)
    assert reload is not None and reload.read_until == datetime.fromtimestamp(end / 1000, UTC)
    api.send_signal.assert_called_once_with(signal.SIGHUP)
    api.reset_mock()
    log.write_text("REGIMEX_WORKSPACE {}\n")
    assert reload_during_visits(api, k6, log, 30, deadline) is None
    log.write_text("REGIMEX_API_RELOAD 1\n")
    with pytest.raises(ValueError, match="outside"):
        reload_during_visits(api, k6, log, 30, deadline)
    with pytest.raises(TimeoutError):
        reload_during_visits(api, k6, log, 30, 0)
    api.poll.return_value = 1
    with pytest.raises(RuntimeError, match="supervisor exited"):
        reload_during_visits(api, k6, log, 30, deadline)
    k6.poll.return_value = 99
    assert reload_during_visits(api, k6, log, 30, deadline) is None
    api.send_signal.assert_not_called()
    k6.send_signal.assert_not_called()


def test_workspace_requires_ordered_handovers_and_live_status_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from load_api_reload import ApiReload

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    finish = runpy.run_path(str(scripts / "load_workspace.py"))["finish_workspace"]
    monkeypatch.setitem(finish.__globals__, "verify_completions", lambda *args: None)
    config = {"users": 2, "duration_seconds": 30, "api_processes": 2, "reload_api": True}

    def event(second: int, pid: int, action: str) -> dict[str, object]:
        record: dict[str, object] = {
            "time": datetime.fromtimestamp(second, UTC).isoformat(),
            "process_id": pid,
            "action": action,
        }
        if action in ("session", "status"):
            record.update(
                action="request",
                route="/api/v1/session"
                if action == "session"
                else "/api/v1/analyses/{analysis_id}",
                method="GET",
                status=200,
                response_complete=True,
            )
        return record

    rows = [
        event(0, 1, "api_started"),
        event(0, 2, "api_started"),
        event(1, 1, "session"),
        event(2, 2, "session"),
        event(11, 3, "api_started"),
        event(12, 2, "status"),
        event(13, 1, "api_stopped"),
        event(14, 4, "api_started"),
        event(15, 2, "api_stopped"),
        event(16, 3, "status"),
        event(17, 4, "status"),
        event(31, 3, "api_stopped"),
        event(31, 4, "api_stopped"),
    ]

    def check(records: list[dict[str, object]], code: int = 0) -> None:
        (tmp_path / "api.log").write_text("".join(json.dumps(item) + "\n" for item in records))
        window = ApiReload(datetime.fromtimestamp(10, UTC), datetime.fromtimestamp(30, UTC))
        finish(tmp_path, tmp_path / "sessions.json", config, code, window)

    with pytest.raises(RuntimeError, match="k6 exited 99"):
        check(rows, 99)
    assert json.loads((tmp_path / "api-processes.json").read_bytes()) == {"1": 1, "2": 1}
    report = json.loads((tmp_path / "api-reload.json").read_bytes())
    assert report["status_reads_during"] == 1
    assert report["status_reads_after"] == {"3": 1, "4": 1}
    for index, replacement in (
        (4, event(11, 1, "api_stopped")),
        (5, {**rows[5], "response_complete": False}),
        (6, event(13, 2, "status")),
        (8, event(30, 2, "api_stopped")),
        (10, event(30, 4, "status")),
        (11, event(28, 3, "api_stopped")),
        (12, event(31, 3, "api_stopped")),
    ):
        invalid = rows.copy()
        invalid[index] = replacement
        with pytest.raises(ValueError, match="API"):
            check(invalid)
    with pytest.raises(ValueError, match="Incomplete API"):
        check(rows[:-1])


@pytest.mark.parametrize("processes", [0, 9])
def test_workspace_rejects_an_invalid_api_process_count(
    processes: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    main = runpy.run_path(str(scripts / "load_workspace.py"))["main"]
    monkeypatch.setattr(sys, "argv", ["load_workspace.py", "--api-processes", str(processes)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "Use 1-8 API processes" in capsys.readouterr().err


@pytest.mark.parametrize("configured", [None, 4])
def test_workspace_records_and_applies_the_request_limit_per_api_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: int | None
) -> None:
    from regimex import plotly_assets
    from regimex.service_settings import DEFAULT_HTTP_CONCURRENCY_LIMIT

    scripts = Path(__file__).parents[1] / "scripts"
    main = runpy.run_path(str(scripts / "load_workspace.py"))["main"]
    out = tmp_path / "measurement"
    argv = ["load_workspace.py", "--output", str(out), "--api-processes", "2"]
    if configured is not None:
        argv.extend(["--http-concurrency-limit", str(configured)])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(plotly_assets, "plot_runtime", Mock(return_value=object()))
    monkeypatch.setitem(main.__globals__, "installation_config", Mock(return_value={}))
    monkeypatch.setitem(main.__globals__, "versions", Mock(return_value={}))
    start = Mock(side_effect=RuntimeError("test installation boundary"))
    monkeypatch.setitem(main.__globals__, "disposable_services", start)
    with pytest.raises(RuntimeError, match="test installation boundary"):
        main()
    expected = DEFAULT_HTTP_CONCURRENCY_LIMIT if configured is None else configured
    assert start.call_args.kwargs["http_concurrency_limit"] == expected
    assert json.loads((out / "run.json").read_text())["http_concurrency_limit"] == expected


@pytest.mark.parametrize("script", ["load_stand.py", "load_workspace.py"])
def test_load_runners_reject_a_single_http_slot(
    script: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scripts = Path(__file__).parents[1] / "scripts"
    main = runpy.run_path(str(scripts / script))["main"]
    monkeypatch.setattr(sys, "argv", [script, "--http-concurrency-limit", "1"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "at least 2" in capsys.readouterr().err


def test_workspace_keeps_verified_counts_on_threshold_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    finish = runpy.run_path(str(scripts / "load_workspace.py"))["finish_workspace"]
    config = {"users": 2, "duration_seconds": 30, "api_processes": 1}
    sessions = tmp_path / "sessions.json"
    checked = []

    def verify(out: Path, path: Path, duration: int) -> None:
        checked.append((out, path, duration))

    monkeypatch.setitem(finish.__globals__, "verify_completions", verify)
    log = tmp_path / "api.log"
    request = {
        "action": "request",
        "process_id": 41,
        "route": "/api/v1/session",
        "method": "GET",
        "status": 200,
        "response_complete": True,
    }
    log.write_text('{"action":"api_started","process_id":41}\n' + (json.dumps(request) + "\n") * 2)
    with pytest.raises(RuntimeError, match="k6 exited 99"):
        finish(tmp_path, sessions, config, 99)
    assert checked == [(tmp_path, sessions, 30)]
    counts = tmp_path / "api-processes.json"
    assert json.loads(counts.read_bytes()) == {"41": 2}

    counts.unlink()
    log.write_text("")
    with pytest.raises(RuntimeError, match="k6 exited 99") as error:
        finish(tmp_path, sessions, config, 99)
    assert "API process logs" in error.value.__notes__[0]
    assert not counts.exists()
    with pytest.raises(ValueError, match="API process logs"):
        finish(tmp_path, sessions, config, 0)


def test_workspace_uses_the_effective_client_affinity_and_restores_the_server_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    workspace = runpy.run_path(str(scripts / "load_workspace.py"))
    affinity = {0, 1}

    def set_affinity(pid: int, requested: set[int] | list[int]) -> None:
        assert pid == 0
        # The kernel intersects a request with the enclosing cpuset.
        selected = set(requested) & {0, 1, 2, 3}
        affinity.clear()
        affinity.update(selected)

    monkeypatch.setattr(os, "sched_setaffinity", set_affinity)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: affinity.copy())
    with workspace["on_cpus"](workspace["cpu_ids"]("3,2")) as client:
        assert affinity == {2, 3}
        assert client == [2, 3]
    assert affinity == {0, 1}
    with pytest.raises(ValueError, match="Only CPUs"), workspace["on_cpus"]([1, 4]):
        pytest.fail("A narrowed CPU mask must fail before launching k6")
    assert affinity == {0, 1}


def test_disposable_http_ignores_proxies_and_rejects_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from email.message import Message
    from importlib import import_module
    from unittest.mock import Mock
    from urllib.error import HTTPError
    from urllib.request import HTTPHandler, Request

    destinations = []

    def redirect(_handler: HTTPHandler, request: Request) -> Mock:
        destinations.append((request.host, request.selector))
        headers = Message()
        headers["Location"] = "http://redirect.invalid/elsewhere"
        response = Mock(code=302, msg="Found")
        response.info.return_value = headers
        return response

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.delitem(sys.modules, "load_environment", raising=False)
    monkeypatch.setattr(HTTPHandler, "http_open", redirect)
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:8080")
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
    stand = import_module("load_environment")
    workspace = runpy.run_path(str(scripts / "load_workspace.py"))
    origin = "http://127.0.0.1:8123"
    with pytest.raises(HTTPError, match="302") as health:
        stand.loopback_request(origin + "/health/models", timeout=2)
    with pytest.raises(HTTPError, match="302") as sign_in:
        workspace["sign_in"](origin, "fixture-owner", "fixture-token")
    for failed in (health, sign_in):
        assert isinstance(failed.value.fp, Mock)
        failed.value.fp.close.assert_called_once()
    with pytest.raises(ValueError, match="loopback"):
        stand.loopback_request("http://nonlocal.invalid:8123/health/models", timeout=2)
    assert destinations == [
        ("127.0.0.1:8123", "/health/models"),
        ("127.0.0.1:8123", "/api/v1/session"),
    ]


def test_workspace_requires_distinct_completed_users_and_fresh_jobs(tmp_path: Path) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    verify = runpy.run_path(str(scripts / "load_workspace.py"))["verify_completions"]
    sessions = tmp_path / "sessions.json"
    users = [
        {"analysis": str(UUID(int=index)), "operation": str(UUID(int=1000 + index))}
        for index in range(101)
    ]
    sessions.write_text(json.dumps(users))
    records: list[dict[str, object]] = []
    for index in range(len(users)):
        row: dict[str, object] = {"index": index, "reads": 11}
        if index % 10 == 0:
            row.update(analysis=str(UUID(int=2000 + index)), operation=str(UUID(int=3000 + index)))
        records.append(row)

    def write(rows: list[dict[str, object]]) -> None:
        (tmp_path / "console.log").write_text(
            "".join("REGIMEX_WORKSPACE " + json.dumps(row) + "\n" for row in reversed(rows))
        )

    metrics = {
        "workspace_users_completed": {"count": 101},
        "workspace_cold_open_ms": {"count": 101},
        "workspace_read_ms{name:workspace}": {"count": 101},
        "workspace_new_results_verified": {"count": 11},
        "workspace_submit_to_result_ms": {"count": 11},
        "workspace_previews_verified": {"count": 112},
        "workspace_plotly_downloads": {"count": 101},
        "workspace_first_preview_ms": {"count": 101},
        "workspace_visits_completed": {"count": 1111},
        "workspace_asset_bytes": {"count": 27524},
        "http_req_failed": {"passes": 0},
    }
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"metrics": metrics}))
    write(records)
    verify(tmp_path, sessions, 31)
    sessions.write_text(json.dumps([*users[:-1], users[0]]))
    with pytest.raises(ValueError, match="Duplicate prepared"):
        verify(tmp_path, sessions, 31)
    for bad in (None, {}, {"analysis": 2}, {"analysis": "corrupt"}):
        sessions.write_text(json.dumps([*users[:-1], bad]))
        with pytest.raises(ValueError, match="prepared workspace analysis"):
            verify(tmp_path, sessions, 31)
    sessions.write_text(json.dumps(users))
    for changes, error in (
        ({"index": 1}, "duplicate workspace completion"),
        ({"reads": 10}, "Insufficient completed visits"),
        ({"analysis": records[10]["analysis"]}, "Reused workspace analysis"),
        ({"operation": users[17]["operation"]}, "Reused workspace operation"),
        ({"operation": None}, "Missing workspace operation"),
    ):
        write([{**records[0], **changes}, *records[1:]])
        with pytest.raises(ValueError, match=error):
            verify(tmp_path, sessions, 31)
    write(records[:-1])
    with pytest.raises(ValueError, match="Missing 1 workspace completion"):
        verify(tmp_path, sessions, 31)
    write(records)
    for metric, change, error in (
        ("workspace_cold_open_ms", {"count": 0}, "workspace_cold_open_ms"),
        ("workspace_read_ms{name:workspace}", {"count": 100}, "workspace_read_ms"),
        ("workspace_submit_to_result_ms", {"count": 10}, "workspace_submit_to_result_ms"),
        ("workspace_previews_verified", {"count": 111}, "workspace_previews_verified"),
        ("workspace_plotly_downloads", {"count": 1}, "workspace_plotly_downloads"),
        ("workspace_first_preview_ms", {"count": 102}, "workspace_first_preview_ms"),
        ("workspace_visits_completed", {"count": 1112}, "workspace_visits_completed"),
        ("workspace_asset_bytes", {"count": 0}, "asset transfer size"),
        ("http_req_failed", {"passes": 1}, "HTTP failure count"),
    ):
        summary.write_text(json.dumps({"metrics": {**metrics, metric: change}}))
        with pytest.raises(ValueError, match=error):
            verify(tmp_path, sessions, 31)
