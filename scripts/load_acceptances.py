"""Reconcile k6 acceptance markers with the jobs recorded for this load run."""

import argparse
import json
import sys
from pathlib import Path
from uuid import UUID

from regimex.json_input import decode_json


def recorded_phases(path: Path) -> dict[UUID, str]:
    phases: dict[UUID, str] = {}
    if path.is_file():
        with path.open("rb") as lines:
            for number, line in enumerate(lines, start=1):
                try:
                    job = decode_json(line)
                    if not isinstance(job, dict) or not isinstance(job.get("analysis_id"), str):
                        raise ValueError
                    identity = UUID(job["analysis_id"])
                    if not isinstance(job.get("phase"), str) or not job["phase"].strip():
                        raise ValueError
                except ValueError:
                    raise ValueError(f"Invalid acceptance in jobs.jsonl on line {number}") from None
                if identity in phases:
                    raise ValueError(f"jobs.jsonl contains repeated analysis ID {identity}")
                phases[identity] = job["phase"]
    return phases


def collect_acceptances(directory: Path, phase: str) -> None:
    # Concurrent phases append to the same manifest. A phase must see everything
    # committed by the previous writer before checking whether an ID is new.
    with (directory / ".jobs.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        _collect_locked(directory, phase)


def _collect_locked(directory: Path, phase: str) -> None:
    console = directory / f"{phase}-console.log"
    jobs_path = directory / "jobs.jsonl"
    previous = recorded_phases(jobs_path)
    seen: set[UUID] = set()
    recorded = 0
    marker_error = None
    if console.is_file():
        with console.open("rb") as lines, jobs_path.open("ab+") as jobs:
            # JSONL permits an unterminated final record; append a delimiter before the next one.
            if jobs.tell():
                jobs.seek(-1, 2)
                if jobs.read(1) != b"\n":
                    jobs.write(b"\n")
            for line in lines:
                if not line.startswith(b"REGIMEX_ACCEPTED "):
                    continue
                try:
                    record = decode_json(line.removeprefix(b"REGIMEX_ACCEPTED "))
                    if record["phase"] != phase:
                        raise ValueError("k6 acceptance marker has the wrong phase")
                    if not isinstance(record["analysis_id"], str):
                        raise ValueError("analysis_id must be a UUID string")
                    identity = UUID(record["analysis_id"])
                except (ValueError, KeyError, TypeError, RecursionError) as exc:
                    marker_error = marker_error or f"{phase}: invalid acceptance marker: {exc}"
                    continue
                recorded += 1
                if identity in seen:
                    continue
                seen.add(identity)
                earlier_phase = previous.get(identity)
                if earlier_phase is None:
                    jobs.write(
                        (json.dumps({"phase": phase, "analysis_id": str(identity)}) + "\n").encode()
                    )
                elif earlier_phase != phase:
                    marker_error = marker_error or (
                        f"{phase}: analysis ID {identity} already accepted in {earlier_phase}"
                    )
    if marker_error:
        raise ValueError(marker_error)
    if recorded != len(seen):
        raise ValueError(f"{phase}: {recorded} acceptances reused {len(seen)} unique analysis IDs")
    if any(identity not in seen and owner == phase for identity, owner in previous.items()):
        raise ValueError(f"{phase}: current log is missing a previously recorded acceptance")
    summary = decode_json((directory / f"{phase}.json").read_bytes())
    try:
        expected = summary["metrics"]["analyses_accepted"]["count"]
    except KeyError, TypeError:
        raise ValueError(f"{phase}: k6 summary is missing its acceptance count") from None
    if type(expected) is not int or expected < 0:
        raise ValueError(f"{phase}: k6 must report a nonnegative integer acceptance count")
    if recorded != expected:
        raise ValueError(f"{phase}: expected {expected} acceptance records, found {recorded}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("phase", choices=["warmup", "serial", "parallel", "sustained"])
    args = parser.parse_args()
    try:
        collect_acceptances(args.directory, args.phase)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
