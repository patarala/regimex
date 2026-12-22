"""Run a fresh loopback service in a delegated cgroup v2 for each comparison."""

import argparse
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from load_environment import (
    CLI,
    ROOT,
    Environment,
    Installation,
    clean_env,
    disposable_services,
    finish_with,
    installation_config,
    once,
    save,
    versions,
)
from load_report import ReportRow, measured_steps, predictor_timings, record_cell, report, summarize

from regimex.storage import digest

SEEDS = (42, 43, 44, 45)
type DirectoryIdentity = tuple[int, int]


class ComparisonPlan(Installation):
    http_concurrency_limit: int
    cpu_ids: list[int]
    cgroup_parent: str
    memory_bytes: int
    rate_per_minute: int
    duration_seconds: int
    max_vus: int
    burst_per_owner: int
    profile: str
    versions: dict[str, str | bool]
    planned_cells: list[str]
    inputs: dict[str, str]


CGROUP_ROOT = Path("/sys/fs/cgroup")


def delegated_parent(value: str | Path | None) -> Path:
    if not value:
        raise ValueError(
            "Pass --cgroup-parent or set REGIMEX_LOAD_CGROUP_PARENT to a delegated cgroup v2 "
            "directory with cpu and memory enabled for child groups."
        )
    parent = Path(value).resolve(strict=True)
    if not parent.is_relative_to(CGROUP_ROOT) or not (parent / "cgroup.controllers").is_file():
        raise ValueError(f"{parent} must be a cgroup v2 directory under {CGROUP_ROOT}")
    enabled = (parent / "cgroup.subtree_control").read_text().split()
    if not {"cpu", "memory"}.issubset(enabled) or not os.access(parent, os.W_OK):
        raise ValueError(
            f"{parent} needs write access and cpu and memory in cgroup.subtree_control"
        )
    return parent


def owned_directory(path: Path, identity: DirectoryIdentity) -> bool:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return False
    if (current.st_dev, current.st_ino) != identity:
        raise RuntimeError(f"The directory at {path} changed. Inspect it before cleanup.")
    return True


def identity(stat: os.stat_result) -> DirectoryIdentity:
    return stat.st_dev, stat.st_ino


def remove_group(path: Path, fd: int) -> None:
    if owned_directory(path, identity(os.fstat(fd))):
        path.rmdir()


@contextmanager
def new_group(parent: Path) -> Iterator[tuple[Path, int]]:
    path = parent / f"regimex-load-{uuid4().hex}"
    path.mkdir()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # Keep attach and kill bound to this group if an operator renames the directory.
        with finish_with(lambda: remove_group(path, fd)):
            yield Path(f"/proc/self/fd/{fd}"), fd
    finally:
        os.close(fd)


def stop_group(group: Path) -> None:
    (group / "cgroup.kill").write_text("1")
    deadline = time.monotonic() + 10
    while "populated 0" not in (group / "cgroup.events").read_text().splitlines():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Processes remain in {group} after cgroup.kill")
        time.sleep(0.05)


def cleanup_cell(group: Path, scratch: Path, scratch_id: DirectoryIdentity) -> None:
    # Both resources may already have been released by the other supervisor.
    if scratch.exists() or (group / "cgroup.kill").exists():
        try:
            stop_group(group)
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"Preserved private data at {scratch}. Verify {group.resolve()} is empty first."
            ) from exc
    if owned_directory(scratch, scratch_id):
        # Cached model directories become read-only after validation.
        for _, _, _, fd in os.fwalk(scratch, follow_symlinks=False):
            os.fchmod(fd, 0o700)
        shutil.rmtree(scratch)


@contextmanager
def private_scratch(out: Path, group: Path) -> Iterator[Path]:
    scratch = Path(tempfile.mkdtemp(prefix="runtime-", dir=out))
    scratch_id = identity(scratch.lstat())
    with finish_with(lambda: cleanup_cell(group, scratch, scratch_id)):
        yield scratch


def phase_timeout(name: str, duration_seconds: int) -> int:
    # k6 can spend three minutes on setup and 210 seconds draining accepted jobs.
    # Also allow a minute for teardown and 30 seconds to flush the evidence.
    return (duration_seconds + 180 + 210 + 60 + 30) if name == "sustained" else 600


def phase(config: ComparisonPlan, cell: Path, env: Environment, name: str) -> None:
    from load_acceptances import collect_acceptances

    summary = cell / f"{name}.json"
    events = cell / f"{name}-points.jsonl"
    console = cell / f"{name}-console.log"
    env = {
        **env,
        "REGIMEX_LOAD_PHASE": name,
        "REGIMEX_LOAD_CLIENTS": "1" if name == "warmup" else "4",
        "REGIMEX_LOAD_JOBS": "1" if name == "warmup" else "4",
        "REGIMEX_LOAD_RATE_PER_MINUTE": str(config["rate_per_minute"]),
        "REGIMEX_LOAD_DURATION_SECONDS": str(config["duration_seconds"]),
        "REGIMEX_LOAD_MAX_VUS": str(config["max_vus"]),
    }

    with finish_with(lambda: collect_acceptances(cell, name)):
        once(
            [
                config["k6"],
                "run",
                "--quiet",
                "--no-usage-report",
                "--log-format=raw",
                "--console-output",
                console,
                "--summary-export",
                summary,
                "--out",
                f"json={events}",
                ROOT / "scripts/load_analysis.js",
            ],
            env,
            cell / f"{name}-k6.log",
            timeout=phase_timeout(name, config["duration_seconds"]),
        )


def run_cell(
    config_file: Path, scratch: Path, group: Path, steps: int, workers: int, name: str
) -> None:
    config: ComparisonPlan = json.loads(config_file.read_bytes())
    out = config_file.parent
    cell = out / f"{name}-{steps}-{workers}w"
    cell.mkdir()
    os.sched_setaffinity(0, config["cpu_ids"])
    quota, period = (group / "cpu.max").read_text().split()
    if (
        str(os.getpid()) not in (group / "cgroup.procs").read_text().splitlines()
        or quota == "max"
        or int(quota) != len(config["cpu_ids"]) * int(period)
        or set(config["cpu_ids"]) != os.sched_getaffinity(0)
        or int((group / "memory.max").read_text()) != config["memory_bytes"]
        or (group / "memory.swap.max").read_text().strip() != "0"
    ):
        raise RuntimeError("The requested cgroup CPU, memory or swap limit is not active")
    envelope = {
        "cgroup": "/" + str(group.resolve().relative_to(CGROUP_ROOT)),
        "cpu_ids": sorted(os.sched_getaffinity(0)),
        "cpu_max": [int(quota), int(period)],
        "memory_max": config["memory_bytes"],
        "swap_max": 0,
    }
    save(cell / "envelope.json", envelope)

    journey = name.startswith("journey-")
    accounts = ("user", "second-user") if journey else ("user",)
    with disposable_services(
        config,
        scratch,
        cell,
        workers,
        users=accounts,
        http_concurrency_limit=config["http_concurrency_limit"],
    ) as (env, logs, _):
        env["REGIMEX_LOAD_TOKEN"] = (scratch / "user").read_text().strip()
        env["REGIMEX_LOAD_DIR"] = str(out / "inputs" / str(steps))

        def collect_stages(jobs: Path) -> None:
            once(
                [
                    sys.executable,
                    ROOT / "scripts/load_timings.py",
                    "--jobs",
                    jobs,
                    *(arg for log in logs for arg in ("--worker-log", log)),
                    "--output",
                    cell / "timings.json",
                ],
                env,
                cell / "timings.log",
            )

        def collect() -> None:
            envelope["peak_bytes"] = int((group / "memory.peak").read_text())
            save(cell / "envelope.json", envelope)
            jobs = cell / ("verified.jsonl" if journey else "jobs.jsonl")
            if not jobs.is_file() or not jobs.stat().st_size:
                return
            collect_stages(jobs)

        if journey:
            from load_journeys import run_journey

            env["REGIMEX_LOAD_SECOND_TOKEN"] = (scratch / "second-user").read_text().strip()
            env["REGIMEX_LOAD_BURST_PER_OWNER"] = str(config["burst_per_owner"])
            with finish_with(collect):
                outcome = run_journey(name.removeprefix("journey-"), cell, env, config["k6"])
            phases = json.loads((cell / "timings.json").read_bytes())["phases"]
            save(
                cell / "result.json",
                {
                    **outcome,
                    "status": "passed",
                    "phase": name,
                    "steps": measured_steps(name, steps),
                    "workers": workers,
                    "median_stage_ms": {},
                    "stage_groups": {key: value["median_ms"] for key, value in phases.items()},
                    "predictor_timings": predictor_timings(phases),
                    "cgroup_peak_bytes": envelope["peak_bytes"],
                },
            )
            return

        with finish_with(collect):
            phase(config, cell, env, "warmup")
            phase(config, cell, env, name)
            row = {
                "phase": name,
                "steps": steps,
                "workers": workers,
                **summarize(
                    cell, name, int((group / "memory.peak").read_text()), config["duration_seconds"]
                ),
            }
        timings = json.loads((cell / "timings.json").read_bytes())
        measured_phase = timings["phases"][name]
        row["median_stage_ms"] = measured_phase["median_ms"]
        row["predictor_timings"] = predictor_timings({name: measured_phase})
        save(cell / "result.json", row)


def supervise_cell(
    config_file: Path,
    scratch: Path,
    scratch_id: DirectoryIdentity,
    group_name: Path,
    fd: int,
    steps: str,
    workers: str,
    name: str,
) -> None:
    """Stay outside the measured process tree so either supervisor can release its resources."""
    config: ComparisonPlan = json.loads(config_file.read_bytes())
    if name.startswith("journey-"):
        from load_journeys import JOURNEY_TIMEOUT_SECONDS

        measured_seconds = JOURNEY_TIMEOUT_SECONDS
    else:
        measured_seconds = phase_timeout("warmup", 0) + phase_timeout(
            name, config["duration_seconds"]
        )
    # The supervisor also owns database startup, fixture preparation and evidence collection.
    runtime = measured_seconds + 600
    group = Path(f"/proc/self/fd/{fd}")
    with (
        finish_with(lambda: remove_group(group_name, fd)),
        finish_with(lambda: cleanup_cell(group, scratch, scratch_id)),
    ):
        # The shell joins first so the interpreter and all its children inherit the limit.
        command = [
            "/bin/sh",
            "-ec",
            'if ! echo 0 > "$1/cgroup.procs"; then '
            'echo "Run the driver inside the delegation with migration permission" >&2; '
            'exit 1; fi; shift; exec "$@"',
            "regimex-load",
            str(group),
            sys.executable,
            str(Path(__file__).resolve()),
            "--cell",
            str(config_file),
            str(scratch),
            str(group),
            steps,
            workers,
            name,
        ]
        with subprocess.Popen(
            command, cwd=ROOT, env=clean_env(), umask=0o077, pass_fds=(fd,)
        ) as cell:
            try:
                wait_for_cell(cell, runtime)
            finally:
                cell.kill()


def wait_for_cell(cell: subprocess.Popen[bytes], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        selector.register(sys.stdin, selectors.EVENT_READ)
        while True:
            # Driver exit wakes the pipe immediately. Check the child periodically
            # because some Linux Python builds lack process file descriptors.
            remaining = max(0, deadline - time.monotonic())
            if selector.select(min(0.25, remaining)):
                raise RuntimeError("Load driver disappeared during the cell")
            code = cell.poll()
            if code is not None:
                if code:
                    raise subprocess.CalledProcessError(code, cell.args)
                return
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cell.args, timeout)


def start_supervisor(
    config_file: Path, config: ComparisonPlan, steps: int, workers: int, name: str
) -> None:
    from load_supervision import run_supervisor

    # The driver retains independent handles in case the supervisor itself dies.
    with new_group(Path(config["cgroup_parent"])) as (group, fd):
        (group / "cpu.max").write_text(f"{len(config['cpu_ids']) * 100000} 100000")
        (group / "memory.max").write_text(str(config["memory_bytes"]))
        (group / "memory.swap.max").write_text("0")
        (group / "memory.peak").read_text()
        with (group / "cgroup.kill").open("w"):
            pass
        with private_scratch(config_file.parent, group) as scratch:
            dev, ino = identity(scratch.lstat())
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--supervise",
                str(config_file),
                str(scratch),
                str(dev),
                str(ino),
                str(group.resolve()),
                str(fd),
                str(steps),
                str(workers),
                name,
            ]
            code = run_supervisor(command, pass_fds=(fd,))
            if code:
                raise subprocess.CalledProcessError(code, command)


def main() -> None:
    from load_journeys import JOURNEYS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("standard", "matrix", "sustained", "journeys", *JOURNEYS, "all"),
        default="standard",
        help="standard runs matrix and sustained. Choose a named journey, journeys or all for more",
    )
    parser.add_argument("--bundle", type=Path, default=ROOT / "release/models/tcn")
    parser.add_argument("--runtime-file", type=Path, help="inference runtime JSON for all cells")
    parser.add_argument("--output", type=Path, help="new directory (default var/load-test/run-*)")
    parser.add_argument(
        "--http-concurrency-limit", type=int, default=8, help="maximum active API requests"
    )
    parser.add_argument(
        "--cgroup-parent",
        default=os.environ.get("REGIMEX_LOAD_CGROUP_PARENT"),
        help="delegated cgroup v2 directory with cpu and memory enabled for children",
    )
    cpus = sorted(os.sched_getaffinity(0))
    parser.add_argument(
        "--cpus",
        type=int,
        default=min(2, len(cpus)),
        help="logical CPUs (default: up to two available)",
    )
    parser.add_argument("--memory-mib", type=int, default=3072)
    parser.add_argument("--rate-per-minute", type=int, default=6)
    parser.add_argument("--duration-seconds", type=int, default=120)
    parser.add_argument("--max-vus", type=int, default=16)
    parser.add_argument(
        "--sustained-workers",
        nargs="+",
        type=int,
        action="extend",
        choices=range(1, 9),
        help="compare these worker counts on separate sustained workloads (default: 2)",
    )
    parser.add_argument("--burst-per-owner", type=int, choices=range(2, 13), default=4)
    options = parser.parse_args()
    if options.http_concurrency_limit < 2:
        parser.error("--http-concurrency-limit must be at least 2")
    if min(options.cpus, options.memory_mib) < 1:
        parser.error("CPU and memory limits must be positive")
    sustained_workers: list[int] = []
    if options.profile in ("sustained", "standard", "all"):
        sustained_workers = options.sustained_workers or [2]
        if len(set(sustained_workers)) != len(sustained_workers):
            parser.error("sustained worker counts must be distinct")
        if not (
            1 <= options.rate_per_minute <= 120
            and 2 <= options.duration_seconds <= 600
            and 1 <= options.max_vus <= 32
            and options.rate_per_minute * options.duration_seconds <= 6000
        ):
            parser.error(
                "sustained limit: 120 arrivals/min, 2-600 seconds, 32 VUs and 100 arrivals"
            )
        if options.rate_per_minute * options.duration_seconds % 60:
            parser.error("rate * duration / 60 must be a whole number of arrivals")
    elif options.sustained_workers:
        parser.error("--sustained-workers requires sustained, standard or all")
    try:
        parent_group = delegated_parent(options.cgroup_parent)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if options.cpus > len(cpus):
        parser.error(f"--cpus {options.cpus} exceeds the available CPU count ({len(cpus)})")
    if not (ROOT / "scripts/load_timings.py").is_file():
        parser.error("the disposable stand requires the scripts/load_timings.py stage collector")
    try:
        installation = installation_config(options.bundle, options.runtime_file)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    config: ComparisonPlan = {
        **installation,
        "versions": versions(installation),
        "planned_cells": [],
        "inputs": {},
        "http_concurrency_limit": options.http_concurrency_limit,
        "cpu_ids": cpus[: options.cpus],
        "cgroup_parent": str(parent_group),
        "memory_bytes": options.memory_mib * 2**20,
        "rate_per_minute": options.rate_per_minute,
        "duration_seconds": options.duration_seconds,
        "max_vus": options.max_vus,
        "burst_per_owner": options.burst_per_owner,
        "profile": options.profile,
    }
    if options.output:
        out = options.output.resolve()
        out.mkdir(mode=0o700, parents=True)
    else:
        parent = ROOT / "var/load-test"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    print(f"Load artifacts: {out}", flush=True)
    cells: list[tuple[str, int, int]] = []
    if options.profile in ("all", "standard", "matrix"):
        cells.extend(("parallel", steps, workers) for steps in (512, 4096) for workers in (1, 2))
    cells.extend(("sustained", 512, workers) for workers in sustained_workers)
    if options.profile in ("all", "journeys"):
        cells.extend((f"journey-{name}", 256, 2) for name in JOURNEYS)
    elif options.profile in JOURNEYS:
        cells.append((f"journey-{options.profile}", 256, 2))
    config_file = out / "run.json"
    config["planned_cells"] = [f"{name}-{steps}-{workers}w" for name, steps, workers in cells]
    rows: list[ReportRow] = []
    report(out, rows, len(cells))
    save(config_file, config)
    for steps in sorted({steps for phase, steps, _ in cells if not phase.startswith("journey-")}):
        inputs = out / "inputs" / str(steps)
        inputs.mkdir(parents=True)
        for seed in SEEDS:
            market = inputs / f"market-{seed}.json"
            once(
                [
                    *CLI,
                    "generate",
                    "--seed",
                    str(seed),
                    "--steps",
                    str(steps),
                    "--instruments",
                    "2",
                    "--output",
                    market,
                ],
                clean_env(),
                out / "generate.log",
            )
            config["inputs"][str(market.relative_to(out))] = digest(market)
            save(config_file, config)
    for name, steps, workers in cells:
        print(f"Running {name}, {steps} steps, {workers} worker(s)", flush=True)
        with record_cell(out, rows, len(cells), name, steps, workers):
            start_supervisor(config_file, config, steps, workers, name)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cell"]:
        run_cell(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            Path(sys.argv[4]),
            int(sys.argv[5]),
            int(sys.argv[6]),
            sys.argv[7],
        )
    elif sys.argv[1:2] == ["--supervise"]:
        supervise_cell(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            (int(sys.argv[4]), int(sys.argv[5])),
            Path(sys.argv[6]),
            int(sys.argv[7]),
            *sys.argv[8:],
        )
    else:
        signal.signal(signal.SIGTERM, lambda number, _frame: sys.exit(128 + number))
        main()
