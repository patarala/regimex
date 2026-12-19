"""Run bounded two-owner k6 scenarios against a dedicated test installation."""

import argparse
import json
import os
import secrets
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import NotRequired, TypedDict
from uuid import UUID

from regimex.application.load_timings import duration_ms
from regimex.json_input import decode_json
from regimex.service_client import read_token
from regimex.storage import write_json

ROOT = Path(__file__).resolve().parents[1]
JOURNEYS = ("contention", "burst", "replay", "browse", "cancel", "uploads")
# Allow k6 its full setup, iterations, graceful stop and teardown, plus time to export.
JOURNEY_TIMEOUT_SECONDS = 240 + 720 + 10 + 65 + 30
INPUT_KINDS = {
    "contention": ("anchor", "short", "long"),
    "burst": ("anchor",),
    "replay": ("anchor", "short"),
    "browse": ("anchor",),
    "cancel": ("anchor", "long"),
    "uploads": ("anchor", "short", "long"),
}


# Each entry represents a downloaded and verified result. Cancelled work has no result.
EXPECTED_RESULTS = {
    "contention": {"first-long": 4, "second-long": 4, "first-short": 1, "second-short": 1},
    "replay": {"first-anchor": 1, "second-anchor": 1},
    "browse": {"first-anchor": 1, "second-anchor": 1},
    "cancel": {"second-anchor": 1},
    "uploads": {"first-short": 1, "second-long": 1},
}

type JourneySummary = dict[str, int | float | None]


class Fixture(TypedDict):
    seed: int
    steps: int
    instruments: int
    content_sha256: NotRequired[str]


def publish_json(path: Path, value: object) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        write_json(staged, value)
        staged.replace(path)


def journey_summary(metrics: Mapping[str, object]) -> JourneySummary:
    counts = {
        "requested": "journey_jobs_requested",
        "accepted": "journey_jobs_accepted",
        "completed": "journey_results_verified",
        "cancelled": "journey_jobs_cancelled",
        "capacity_refusals": "journey_capacity_refusals",
        "verified_iterations": "journeys_verified",
        "idle_owners": "idle_owners_after_journey",
    }

    def value(metric: str, field: str) -> int | float | None:
        record = metrics.get(metric)
        sample = record.get(field) if isinstance(record, dict) else None
        return sample if isinstance(sample, (int, float)) and not isinstance(sample, bool) else None

    result = {key: value(name, "count") for key, name in counts.items()}
    for key, field in (("result_median_ms", "med"), ("result_p95_ms", "p(95)")):
        result[key] = value("journey_submit_to_result_ms", field) if result["completed"] else None
    result["result_samples"] = value("journey_submit_to_result_ms", "count")
    result["http_failures"] = value("http_req_failed", "passes")
    return result


def collect_journey_evidence(
    out: Path, profile: str, *, interrupted: bool = False
) -> tuple[Counter[str], JourneySummary]:
    phases = {
        f"{profile}-{owner}-{kind}"
        for owner in ("first", "second")
        for kind in INPUT_KINDS[profile]
    }
    if profile == "burst":
        phases.update({"burst-first-recovery", "burst-second-recovery"})
    seen: set[UUID] = set()
    coverage: Counter[str] = Counter()
    console = out / "console.log"
    marker_error = None
    if console.is_file():
        with (
            console.open("rb") as lines,
            tempfile.TemporaryDirectory(dir=out) as directory,
            (Path(directory) / "verified.jsonl").open("w") as stream,
        ):
            for number, line in enumerate(lines, start=1):
                if not line.startswith(b"REGIMEX_VERIFIED "):
                    continue
                try:
                    job = decode_json(line.removeprefix(b"REGIMEX_VERIFIED "))
                    if not isinstance(job, dict) or not isinstance(job.get("analysis_id"), str):
                        raise ValueError("Expected a verified analysis ID")
                    identity = UUID(job["analysis_id"])
                    if not isinstance(job.get("phase"), str) or job["phase"] not in phases:
                        raise ValueError("Unexpected journey, owner or input kind")
                except ValueError, RecursionError:
                    if not (interrupted and not line.endswith(b"\n")):
                        marker_error = (
                            marker_error or f"Invalid verification marker on line {number}"
                        )
                    continue
                if identity in seen:
                    marker_error = marker_error or f"Duplicate verified analysis on line {number}"
                    continue
                seen.add(identity)
                coverage[job["phase"].removeprefix(profile + "-")] += 1
                stream.write(
                    json.dumps({"analysis_id": str(identity), "phase": job["phase"]}) + "\n"
                )
            stream.close()
            Path(stream.name).replace(out / "verified.jsonl")
    elif (out / "verified.jsonl").exists():
        marker_error = "Verification log is missing; the previous list could not be reconciled"
    summary = out / "summary.json"
    summary_error = None
    metrics = {}
    if summary.exists():
        try:
            document = decode_json(summary.read_bytes())
            if not isinstance(document, dict) or not isinstance(document.get("metrics"), dict):
                raise ValueError("Missing k6 metrics object")
            metrics = document["metrics"]
        except ValueError as error:
            summary_error = error
    results = journey_summary(metrics)
    publish_json(out / "journey.json", results)
    if summary_error is not None:
        raise ValueError(f"Invalid k6 summary: {summary_error}") from summary_error
    if marker_error:
        raise ValueError(marker_error)
    return coverage, results


def check_journey(
    profile: str, results: JourneySummary, coverage: Counter[str], burst_per_owner: int
) -> None:
    def counter(key: str) -> int:
        value = results[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"Missing or invalid k6 counter: {key}")
        return value

    requested = counter("requested")
    accepted = counter("accepted")
    completed = counter("completed")
    cancelled = counter("cancelled")
    refusals = counter("capacity_refusals")
    iterations = counter("verified_iterations")
    if not iterations or not requested:
        raise ValueError("The journey finished without exercising its workload")
    if (
        not completed
        or coverage.total() != completed
        or accepted != completed + cancelled
        or requested != accepted + refusals
    ):
        raise ValueError("Submitted jobs do not match verified, cancelled and refused outcomes")
    if counter("http_failures") != 0:
        raise ValueError("The journey requires a recorded zero HTTP failure count")
    expected_iterations = 12 if profile == "browse" else 1
    if iterations != expected_iterations:
        raise ValueError(f"{profile} requires {expected_iterations} completed iterations")
    if counter("idle_owners") != 2:
        raise ValueError("The journey must finish with two idle owners")
    if cancelled != int(profile == "cancel") or (refusals and profile != "burst"):
        raise ValueError("The verified outcomes do not exercise the requested journey")
    if profile == "burst":
        # Either owner may be throttled. Both must recover after the queue drains.
        if (
            requested != 2 * (burst_per_owner + 1)
            or completed <= 2
            or any(
                coverage[f"{owner}-anchor"] > burst_per_owner or coverage[f"{owner}-recovery"] != 1
                for owner in ("first", "second")
            )
        ):
            raise ValueError("Burst result coverage disagrees with the per-owner plan")
    elif coverage != EXPECTED_RESULTS[profile]:
        raise ValueError(f"Unexpected result coverage for {profile} by owner and input kind")
    if counter("result_samples") != completed:
        raise ValueError("Each verified result must have one latency sample")
    median = duration_ms(results["result_median_ms"])
    p95 = duration_ms(results["result_p95_ms"])
    if median is None or p95 is None or median > p95:
        raise ValueError("Journey latency evidence requires a finite median and p95 in order")


def run_journey(profile: str, out: Path, env: dict[str, str], k6: str) -> JourneySummary:
    from regimex.market_export import sample_snapshot

    burst_per_owner = int(env.get("REGIMEX_LOAD_BURST_PER_OWNER") or "4")
    if not 2 <= burst_per_owner <= 12:
        raise ValueError("Use 2 to 12 requests per owner in a burst")
    inputs = out / "inputs"
    inputs.mkdir()
    required = INPUT_KINDS[profile]
    unique_seeds = secrets.SystemRandom().sample(range(2**32), len(required))
    seeds: dict[str, Fixture] = {
        kind: {
            "seed": seed,
            "steps": 4096 if kind == "long" else 256,
            "instruments": 2 if kind == "long" else 1,
        }
        for kind, seed in zip(required, unique_seeds, strict=True)
    }
    publish_json(out / "inputs.json", seeds)
    for kind, settings in seeds.items():
        market = sample_snapshot(
            seed=settings["seed"], steps=settings["steps"], instruments=settings["instruments"]
        )
        publish_json(inputs / f"{kind}.json", market.model_dump(mode="json"))
        settings["content_sha256"] = market.content_sha256
        publish_json(out / "inputs.json", seeds)
    limits = {**env, "REGIMEX_LOAD_JOURNEY": profile, "REGIMEX_LOAD_DIR": str(inputs.resolve())}
    try:
        with (out / "k6.log").open("wb") as log:
            result = subprocess.run(
                [
                    k6,
                    "run",
                    "--no-usage-report",
                    "--quiet",
                    "--log-format=raw",
                    "--console-output",
                    str(out / "console.log"),
                    "--summary-export",
                    str(out / "summary.json"),
                    "--out",
                    f"json={out / 'points.jsonl'}",
                    str(ROOT / "scripts/load_journeys.js"),
                ],
                env=limits,
                stdout=log,
                stderr=log,
                timeout=JOURNEY_TIMEOUT_SECONDS,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"k6 {profile} exited {result.returncode}. See {out / 'k6.log'}")
    except (subprocess.TimeoutExpired, RuntimeError, KeyboardInterrupt) as failure:
        try:
            collect_journey_evidence(out, profile, interrupted=True)
        except Exception as error:
            failure.add_note(f"Could not finish collecting k6 evidence: {error}")
        raise
    coverage, results = collect_journey_evidence(out, profile)
    check_journey(profile, results, coverage, burst_per_owner)
    print(
        f"{profile}: {results['completed']} verified, {results['cancelled']} cancelled, "
        f"{results['capacity_refusals']} refused",
        flush=True,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("all", *JOURNEYS), nargs="?", default="all")
    args = parser.parse_args()
    env = dict(os.environ)
    if not env.get("REGIMEX_LOAD_MODEL") or env["REGIMEX_LOAD_MODEL"] == "active":
        parser.error("Set REGIMEX_LOAD_MODEL to an immutable published version")
    for option in ("REGIMEX_LOAD_TOKEN_FILE", "REGIMEX_LOAD_SECOND_TOKEN_FILE"):
        if not env.get(option):
            parser.error(f"Set {option} to the dedicated test owner's token file")
        try:
            env[option.removesuffix("_FILE")] = read_token(Path(env[option]))
        except (OSError, ValueError) as error:
            parser.error(f"{option}: {error}")
    if not env["REGIMEX_LOAD_TOKEN"] or not env["REGIMEX_LOAD_SECOND_TOKEN"]:
        parser.error("Both test credentials must be nonempty")
    if env["REGIMEX_LOAD_TOKEN"] == env["REGIMEX_LOAD_SECOND_TOKEN"]:
        parser.error("Use two distinct test owners")
    k6 = shutil.which("k6")
    if not k6:
        parser.error("Install k6 and add it to PATH")
    parent = ROOT / "var/load-test"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="journeys-", dir=parent))
    print(f"Inputs, k6 summaries and samples: {out}", flush=True)
    for name in JOURNEYS if args.profile == "all" else (args.profile,):
        cell = out / name
        cell.mkdir()
        run_journey(name, cell, env, k6)


if __name__ == "__main__":
    main()
