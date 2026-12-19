"""Keep completed analysis IDs when the k6 process times out."""

import json
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path
from uuid import UUID

import pytest

from regimex.exports import ExportV2


@pytest.mark.parametrize(
    "file_option", ["REGIMEX_LOAD_TOKEN_FILE", "REGIMEX_LOAD_SECOND_TOKEN_FILE"]
)
def test_standalone_journeys_reject_invalid_credential_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    file_option: str,
) -> None:
    token = tmp_path / "valid.token"
    token.write_bytes(b"test-bearer")
    invalid = tmp_path / "invalid.token"
    invalid.write_bytes(b"invalid token")
    monkeypatch.setenv("REGIMEX_LOAD_MODEL", "test-model")
    monkeypatch.setenv("REGIMEX_LOAD_TOKEN_FILE", str(token))
    monkeypatch.setenv("REGIMEX_LOAD_SECOND_TOKEN_FILE", str(token))
    monkeypatch.setenv(file_option, str(invalid))
    monkeypatch.setattr(sys, "argv", ["load_journeys.py", "browse"])
    module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_journeys.py"))
    with pytest.raises(SystemExit) as failure:
        module["main"]()
    assert failure.value.code == 2
    assert (
        f"{file_option}: The token file must contain a single ASCII bearer token."
        in capsys.readouterr().err
    )


def test_corrupt_marker_preserves_later_verifications(tmp_path: Path) -> None:
    collect = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_journeys.py"))[
        "collect_journey_evidence"
    ]
    valid = {"phase": "burst-second-anchor", "analysis_id": str(UUID(int=2))}
    (tmp_path / "console.log").write_bytes(
        b"REGIMEX_VERIFIED {}\nREGIMEX_VERIFIED " + json.dumps(valid).encode()
    )
    with pytest.raises(ValueError, match="line 1"):
        collect(tmp_path, "burst", interrupted=True)
    assert json.loads((tmp_path / "verified.jsonl").read_bytes()) == valid


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("broken_summary", [False, True])
def test_timeout_preserves_verified_jobs_and_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken_summary: bool, cancelled: bool
) -> None:
    pytest.importorskip("numpy")
    from regimex import market_export

    root = Path(__file__).resolve().parents[1]
    journey = runpy.run_path(str(root / "scripts/load_journeys.py"))
    snapshot = ExportV2.model_validate_json(
        (root / "tests/fixtures/experiment-v2.json").read_bytes()
    )
    monkeypatch.setattr(market_export, "sample_snapshot", lambda **_: snapshot)
    verified = {"phase": "browse-first-anchor", "analysis_id": str(UUID(int=1))}

    def timeout(command: list[str], **_: object) -> None:
        (tmp_path / "console.log").write_text(
            "REGIMEX_VERIFIED " + json.dumps(verified) + "\n" + 'REGIMEX_VERIFIED {"phase":"'
        )
        if broken_summary:
            (tmp_path / "summary.json").write_text('{"metrics":')
        if cancelled:
            raise KeyboardInterrupt
        raise subprocess.TimeoutExpired(command, 1000)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(KeyboardInterrupt if cancelled else subprocess.TimeoutExpired) as failure:
        journey["run_journey"]("browse", tmp_path, {}, "k6")
    assert json.loads((tmp_path / "verified.jsonl").read_bytes()) == verified
    if broken_summary:
        assert "collecting k6 evidence" in failure.value.__notes__[0]
    else:
        assert json.loads((tmp_path / "journey.json").read_bytes())["completed"] is None


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        ({}, "without exercising"),
        (
            {
                name: {"count": 1}
                for name in (
                    "journey_jobs_requested",
                    "journey_capacity_refusals",
                    "journeys_verified",
                )
            },
            "verified, cancelled and refused",
        ),
        ({"journey_jobs_cancelled": {"count": False}}, "invalid k6 counter"),
    ],
)
def test_successful_k6_exit_with_empty_or_invalid_evidence_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: dict[str, dict[str, int]], error: str
) -> None:
    pytest.importorskip("numpy")
    from regimex import market_export

    root = Path(__file__).parents[1]
    run = runpy.run_path(str(root / "scripts/load_journeys.py"))["run_journey"]
    fixture = ExportV2.model_validate_json(
        (root / "tests/fixtures/experiment-v2.json").read_bytes()
    )
    monkeypatch.setattr(market_export, "sample_snapshot", lambda **_: fixture)
    metrics = {
        name: {"count": 0}
        for name in (
            "journey_jobs_requested",
            "journey_jobs_accepted",
            "journey_results_verified",
            "journey_jobs_cancelled",
            "journey_capacity_refusals",
            "journeys_verified",
        )
    }
    (tmp_path / "summary.json").write_text(json.dumps({"metrics": {**metrics, **extra}}))
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0)
    )
    with pytest.raises(ValueError, match=error):
        run("browse", tmp_path, {}, "k6")


def test_verification_marker_from_a_different_journey_is_excluded(tmp_path: Path) -> None:
    collect = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_journeys.py"))[
        "collect_journey_evidence"
    ]
    marker = {"phase": "browse-first-anchor", "analysis_id": str(UUID(int=2))}
    (tmp_path / "console.log").write_text("REGIMEX_VERIFIED " + json.dumps(marker) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        collect(tmp_path, "burst")
    assert not (tmp_path / "verified.jsonl").read_bytes()


def test_recovered_verifications_store_only_join_keys(tmp_path: Path) -> None:
    collect = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_journeys.py"))[
        "collect_journey_evidence"
    ]
    marker = {"phase": "browse-first-anchor", "analysis_id": UUID(int=4).hex, "debug": "irrelevant"}
    (tmp_path / "console.log").write_text("REGIMEX_VERIFIED " + json.dumps(marker) + "\n")
    collect(tmp_path, "browse", interrupted=True)
    collect(tmp_path, "browse", interrupted=True)
    assert json.loads((tmp_path / "verified.jsonl").read_text()) == {
        "analysis_id": str(UUID(int=4)),
        "phase": marker["phase"],
    }


def test_missing_metric_does_not_hide_other_journey_evidence(tmp_path: Path) -> None:
    collect = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_journeys.py"))[
        "collect_journey_evidence"
    ]
    metrics = {"journey_jobs_accepted": {"count": 4}, "http_req_failed": None}
    (tmp_path / "summary.json").write_text(json.dumps({"metrics": metrics}))
    _, result = collect(tmp_path, "browse", interrupted=True)
    assert result["accepted"] == 4 and result["http_failures"] is None


def test_missing_console_cannot_silently_reuse_older_verifications(tmp_path: Path) -> None:
    collect = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_journeys.py"))[
        "collect_journey_evidence"
    ]
    previous = {"phase": "browse-first-anchor", "analysis_id": str(UUID(int=3))}
    evidence = tmp_path / "verified.jsonl"
    evidence.write_text(json.dumps(previous))
    with pytest.raises(ValueError, match="previous list"):
        collect(tmp_path, "browse")
    assert json.loads(evidence.read_bytes()) == previous


def test_partial_fixture_generation_keeps_all_planned_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    from regimex import market_export

    root = Path(__file__).parents[1]
    fixture = ExportV2.model_validate_json(
        (root / "tests/fixtures/experiment-v2.json").read_bytes()
    )
    calls = 0

    def generate(**settings: int) -> ExportV2:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise OSError("generator interrupted")
        return fixture

    monkeypatch.setattr(market_export, "sample_snapshot", generate)
    run = runpy.run_path(str(root / "scripts/load_journeys.py"))["run_journey"]
    with pytest.raises(OSError, match="interrupted"):
        run("uploads", tmp_path, {}, "k6")
    inputs = json.loads((tmp_path / "inputs.json").read_bytes())
    assert len({settings["seed"] for settings in inputs.values()}) == 3
    assert inputs["anchor"]["content_sha256"] == fixture.content_sha256
    assert "content_sha256" not in inputs["long"] and inputs["long"]["steps"] == 4096


@pytest.mark.parametrize(
    ("profile", "phases", "refused"),
    [
        ("browse", ["first-anchor"], 0),
        ("replay", ["first-anchor", "first-anchor"], 0),
        ("contention", ["first-long"] * 8 + ["second-short"] * 2, 0),
        ("cancel", ["first-long"], 0),
        ("uploads", ["first-long", "second-short"], 0),
        ("burst", ["first-anchor"] * 5 + ["first-recovery", "second-recovery"], 3),
        ("burst", ["first-anchor"] * 4 + ["second-anchor"] * 4 + ["first-recovery"] * 2, 0),
    ],
)
def test_balanced_counters_cannot_hide_missing_owner_or_input_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str, phases: list[str], refused: int
) -> None:
    pytest.importorskip("numpy")
    from regimex import market_export

    root = Path(__file__).parents[1]
    run = runpy.run_path(str(root / "scripts/load_journeys.py"))["run_journey"]
    snapshot = ExportV2.model_validate_json(
        (root / "tests/fixtures/experiment-v2.json").read_bytes()
    )
    monkeypatch.setattr(market_export, "sample_snapshot", lambda **_: snapshot)
    cancelled = int(profile == "cancel")
    metrics = {
        "journey_jobs_requested": {"count": len(phases) + cancelled + refused},
        "journey_jobs_accepted": {"count": len(phases) + cancelled},
        "journey_results_verified": {"count": len(phases)},
        "journey_jobs_cancelled": {"count": cancelled},
        "journey_capacity_refusals": {"count": refused},
        "journeys_verified": {"count": 12 if profile == "browse" else 1},
        "idle_owners_after_journey": {"count": 2},
        "http_req_failed": {"passes": 0},
        "journey_submit_to_result_ms": {"med": 10, "p(95)": 20, "count": len(phases)},
    }
    (tmp_path / "summary.json").write_text(json.dumps({"metrics": metrics}))
    with (tmp_path / "console.log").open("w") as records:
        for i, phase in enumerate(phases):
            marker = {"phase": f"{profile}-{phase}", "analysis_id": str(UUID(int=i + 1))}
            records.write("REGIMEX_VERIFIED " + json.dumps(marker) + "\n")
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0)
    )
    with pytest.raises(ValueError, match="coverage"):
        run(profile, tmp_path, {}, "k6")


def test_one_owner_can_be_throttled_during_the_burst_but_must_recover() -> None:
    check = runpy.run_path(str(Path(__file__).parents[1] / "scripts/load_journeys.py"))[
        "check_journey"
    ]
    results = {
        "requested": 10,
        "accepted": 6,
        "completed": 6,
        "capacity_refusals": 4,
        "cancelled": 0,
        "verified_iterations": 1,
        "idle_owners": 2,
        "http_failures": 0,
        "result_samples": 6,
        "result_median_ms": 100,
        "result_p95_ms": 250,
    }
    coverage = Counter({"first-anchor": 4, "first-recovery": 1, "second-recovery": 1})
    check("burst", results, coverage, 4)
    with pytest.raises(ValueError, match="latency sample"):
        check("burst", {**results, "result_samples": 5}, coverage, 4)
    with pytest.raises(ValueError, match="coverage"):
        check("burst", results, coverage, 6)
