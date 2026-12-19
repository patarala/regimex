"""Run a fresh loopback service in a delegated cgroup v2 for each comparison."""

import argparse
import hashlib
import json
import os
import re
import secrets
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4

import psycopg

from regimex import __version__
from regimex.application.load_timings import duration_ms
from regimex.data_catalog import content_hash
from regimex.json_input import decode_json
from regimex.model_bundles import MAX_BUNDLE_MANIFEST_BYTES, ModelBundle
from regimex.model_registry import InferenceRuntime, read_inference_runtime
from regimex.storage import digest, read_file, write_json

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, "-m", "regimex"]
SEEDS = (42, 43, 44, 45)


def publish_text(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(text)
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save(path, data):
    publish_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def clean_env():
    # A throwaway run must never inherit an installed service's store or DSN.
    return {
        "PATH": os.environ["PATH"],
        "HOME": os.environ["HOME"],
        "LANG": "C.UTF-8",
        "PYTHONPATH": str(ROOT / "src"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# The driver still has the caller's environment. Keep the health probe and
# credentialed fixture requests on the disposable API even with HTTP_PROXY set.
_DIRECT = build_opener(ProxyHandler({}), _NoRedirect())


def loopback_request(request, *, timeout):
    if isinstance(request, str):
        request = Request(request)
    if request.type != "http" or not re.fullmatch(r"127\.0\.0\.1:[0-9]+", request.host):
        raise ValueError("The disposable service requires an IPv4 loopback endpoint")
    try:
        return _DIRECT.open(request, timeout=timeout)
    except HTTPError as error:
        # A failed readiness probe owns the open response until it is closed.
        error.close()
        raise


def once(command, env, log, timeout=120):
    with log.open("ab") as output:
        result = subprocess.run(command, env=env, stdout=output, stderr=output, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exited {result.returncode}. See {log}")


def stop(process, *, supervisor=False):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(35 if supervisor else 8)
        except subprocess.TimeoutExpired:
            if not supervisor:
                process.kill()
                process.wait(5)
    if supervisor and process.returncode != 0:
        # If the supervisor exited unexpectedly, its children may still be
        # listening while the test directory is about to be removed.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(5)


def launch(stack, command, env, log, *, supervisor=False):
    with log.open("ab") as output:
        process = subprocess.Popen(
            command, env=env, stdout=output, stderr=output, start_new_session=supervisor
        )
    stack.callback(stop, process, supervisor=supervisor)
    return process


def wait_ready(processes, probe: Callable[[], bool], component):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if any(process.poll() is not None for process in processes):
            raise RuntimeError(f"{component} exited during startup. See the cell logs")
        try:
            if probe():
                return
        except OSError, psycopg.OperationalError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"{component} did not become ready within 45 seconds")


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def bin_path(name, directory=None):
    location = shutil.which(str(Path(directory) / name) if directory else name)
    if location is None:
        raise ValueError(f"Missing {name}. Check PATH or REGIMEX_PG_BINDIR for PostgreSQL.")
    return str(Path(location).absolute())


def inference_policy(path):
    runtime = InferenceRuntime() if path is None else read_inference_runtime(path)
    resolved = runtime.model_dump(mode="json")
    return {
        "inference_runtime": resolved,
        "inference_policy_sha256": content_hash(resolved),
        "runtime_override": path is not None,
    }


def installation_config(bundle, runtime_file):
    bundle = bundle.resolve()
    manifest = bundle / "manifest.json"
    if not manifest.is_file():
        raise ValueError("supply --bundle pointing to an unpacked Regimex model directory")
    try:
        manifest_bytes = read_file(manifest, MAX_BUNDLE_MANIFEST_BYTES)
        model = ModelBundle.from_manifest_bytes(manifest_bytes)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot load bundle manifest: {error}") from error
    pgdir = os.environ.get("REGIMEX_PG_BINDIR")
    if not pgdir and not shutil.which("initdb") and shutil.which("pg_config"):
        pgdir = subprocess.check_output(["pg_config", "--bindir"], text=True).strip()
    return {
        **inference_policy(runtime_file),
        "bundle": str(bundle),
        "model": model.model_version_id,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "k6": bin_path("k6"),
        "initdb": bin_path("initdb", pgdir),
        "postgres": bin_path("postgres", pgdir),
    }


def versions(config):
    env = clean_env()
    recorded = {
        "regimex": __version__,
        "source_version": tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"][
            "version"
        ],
        "python": sys.version.split()[0],
        "k6": subprocess.check_output(
            [config["k6"], "version"], env=env, text=True, timeout=10
        ).strip(),
    }
    for name in ("postgres", "initdb"):
        output = subprocess.check_output(
            [config[name], "--version"], env=env, text=True, timeout=10
        ).strip()
        if not re.fullmatch(rf"{name} \(PostgreSQL\) 16\.\d+(?: \([^\r\n]+\))?", output):
            raise ValueError(f"PostgreSQL 16 is required; found {output!r} for {name}")
        recorded[name] = output
    if (ROOT / ".git").exists() and shutil.which("git"):
        recorded["git_commit"] = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], env=env, text=True, timeout=10
        ).strip()
        recorded["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "-C", ROOT, "status", "--porcelain"], env=env, text=True, timeout=10
            )
        )
    return recorded


@contextmanager
def finish_with(action):
    """Keep the load failure and attach any secondary diagnostic or cleanup failure."""
    try:
        yield
    except BaseException as failure:
        try:
            action()
        except Exception as secondary:
            failure.add_note(f"Additional failure while finishing the phase: {secondary}")
        raise
    else:
        action()


CGROUP_ROOT = Path("/sys/fs/cgroup")


def delegated_parent(value):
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


def owned_directory(path, identity):
    try:
        current = path.lstat()
    except FileNotFoundError:
        return False
    if (current.st_dev, current.st_ino) != identity:
        raise RuntimeError(f"The directory at {path} changed. Inspect it before cleanup.")
    return True


def identity(stat):
    return stat.st_dev, stat.st_ino


def remove_group(path, fd):
    if owned_directory(path, identity(os.fstat(fd))):
        path.rmdir()


@contextmanager
def new_group(parent):
    path = parent / f"regimex-load-{uuid4().hex}"
    path.mkdir()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # Keep attach and kill bound to this group if an operator renames the directory.
        with finish_with(lambda: remove_group(path, fd)):
            yield Path(f"/proc/self/fd/{fd}"), fd
    finally:
        os.close(fd)


def stop_group(group):
    (group / "cgroup.kill").write_text("1")
    deadline = time.monotonic() + 10
    while "populated 0" not in (group / "cgroup.events").read_text().splitlines():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Processes remain in {group} after cgroup.kill")
        time.sleep(0.05)


def cleanup_cell(group, scratch, scratch_id):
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
def private_scratch(out, group):
    scratch = Path(tempfile.mkdtemp(prefix="runtime-", dir=out))
    scratch_id = identity(scratch.lstat())
    with finish_with(lambda: cleanup_cell(group, scratch, scratch_id)):
        yield scratch


def phase_timeout(name, duration_seconds):
    # k6 can spend three minutes on setup and 210 seconds draining accepted jobs.
    # Also allow a minute for teardown and 30 seconds to flush the evidence.
    return (duration_seconds + 180 + 210 + 60 + 30) if name == "sustained" else 600


def phase(config, cell, env, name):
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


def summarize(cell, name, peak_bytes, arrival_seconds):
    metrics = decode_json((cell / f"{name}.json").read_bytes())["metrics"]
    starts, finishes, accounted = [], [], []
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


def outcomes(metrics, name):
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
    queue = {}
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


@contextmanager
def disposable_services(config, scratch, cell, workers, *, users=()):
    """Start an isolated PostgreSQL, API and analysis workers on loopback."""
    env = clean_env()
    pg_port = port()
    password = secrets.token_urlsafe(32)
    password_file = scratch / "pg-password"
    password_file.write_text(password)
    pgdata = scratch / "pg"
    once(
        [
            config["initdb"],
            "-D",
            pgdata,
            "-U",
            "loaduser",
            "-A",
            "scram-sha-256",
            "--pwfile",
            password_file,
            "--no-locale",
            "--encoding=UTF8",
        ],
        env,
        cell / "postgres.log",
    )
    dsn = f"postgresql://loaduser:{password}@127.0.0.1:{pg_port}/postgres"
    with ExitStack() as stack:
        pg = launch(
            stack,
            [config["postgres"], "-D", pgdata, "-h", "127.0.0.1", "-p", str(pg_port), "-k", ""],
            env,
            cell / "postgres.log",
        )

        def pg_ready():
            with psycopg.connect(dsn, connect_timeout=1):
                return True

        wait_ready([pg], pg_ready, "PostgreSQL")
        api_port = port()
        origin = f"http://127.0.0.1:{api_port}"
        env.update(
            REGIMEX_DATABASE_DSN=dsn,
            REGIMEX_OBJECT_ROOT=str(scratch / "objects"),
            REGIMEX_WORK_ROOT=str(scratch / "api-work"),
            REGIMEX_PUBLIC_ORIGIN=origin,
            REGIMEX_ALLOW_LOOPBACK_HTTP="true",
        )
        service = [*CLI, "service"]
        setup_log = cell / "setup.log"
        once([*service, "migrate"], env, setup_log)
        accounts = [("admin", "admin"), *((name, "user") for name in users)]
        for account, role in accounts:
            once(
                [
                    *service,
                    "token-create",
                    "--owner",
                    account,
                    "--role",
                    role,
                    "--output",
                    scratch / account,
                ],
                env,
                setup_log,
            )
        policy_options = []
        if config["runtime_override"]:
            snapshot = scratch / "inference-runtime.json"
            write_json(snapshot, config["inference_runtime"])
            policy_options = ["--runtime-file", snapshot]
        once(
            [
                *service,
                "register-model",
                *policy_options,
                "--bundle",
                config["bundle"],
                "--manifest-sha256",
                config["manifest_sha256"],
                "--token-file",
                scratch / "admin",
                "--activate",
            ],
            env,
            setup_log,
        )
        api_env = dict(env)
        api_processes = config.get("api_processes", 1)
        api_env["REGIMEX_API_PROCESSES"] = str(api_processes)
        if config.get("http_concurrency_limit") is not None:
            api_env["REGIMEX_HTTP_CONCURRENCY_LIMIT"] = str(config["http_concurrency_limit"])
        services = [
            pg,
            launch(
                stack,
                [*service, "serve", "--port", str(api_port)],
                api_env,
                cell / "api.log",
                supervisor=api_processes > 1,
            ),
        ]
        logs = []
        for index in range(1, workers + 1):
            log = cell / f"worker-{index}.log"
            logs.append(log)
            worker_env = {**env, "REGIMEX_WORK_ROOT": str(scratch / f"worker-{index}")}
            services.append(
                launch(stack, [*service, "worker", "--queue", "analysis"], worker_env, log)
            )

        def ready():
            with loopback_request(origin + "/health/models", timeout=2) as response:
                if not json.load(response)["deployment_configured"]:
                    return False
            with psycopg.connect(dsn, connect_timeout=2) as connection:
                return (
                    connection.execute(
                        "SELECT count(*) FROM regimex_worker_queues WHERE queue_name='analysis'"
                    ).fetchone()[0]
                    == workers
                )

        wait_ready(services, ready, "API and analysis workers")
        env.update(
            REGIMEX_LOAD_PORT=str(api_port),
            REGIMEX_LOAD_MODEL=config["model"],
            REGIMEX_LOAD_EXPECTED_BUNDLE_SHA256=config["manifest_sha256"],
            REGIMEX_LOAD_EXPECTED_POLICY_SHA256=config["inference_policy_sha256"],
            REGIMEX_LOAD_EXPECTED_RUNTIME=json.dumps(config["inference_runtime"]),
        )

        yield env, logs


def run_cell(config_file, scratch, group, steps, workers, name):
    config = json.loads(config_file.read_bytes())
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
    with disposable_services(config, scratch, cell, workers, users=accounts) as (env, logs):
        env["REGIMEX_LOAD_TOKEN"] = (scratch / "user").read_text().strip()
        env["REGIMEX_LOAD_DIR"] = str(out / "inputs" / str(steps))

        def collect_stages(jobs):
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

        def collect():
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


def predictor_timings(phases):
    return {
        name: phase["by_predictor"] for name, phase in phases.items() if phase.get("by_predictor")
    }


def recover_phase_timings(phases, unreadable):
    def mapping(value):
        if isinstance(value, dict):
            return value
        unreadable.add("timings.json")
        return {}

    def medians(group):
        measurements = {}
        for stage, value in mapping(group.get("median_ms")).items():
            measurements[stage] = duration_ms(value)
            if measurements[stage] is None and value is not None:
                unreadable.add("timings.json")
        return measurements

    recovered = {}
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


def measured_steps(phase, steps):
    return (
        "mixed" if phase in ("journey-contention", "journey-cancel", "journey-uploads") else steps
    )


def checked_cell(row, phase, steps, workers):
    if (
        not isinstance(row, dict)
        or row.get("status") != "passed"
        or row.get("phase") != phase
        or row.get("workers") != workers
        or row.get("steps") != measured_steps(phase, steps)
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


def failed_cell(cell, planned_phase, steps, workers):
    unreadable = set()

    def read_artifact(name):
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

    def read_groups(filename, field):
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
    row = {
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
        failures = Counter()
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
def record_cell(out, rows, total, name, steps, workers):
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


def display(value, divisor=1, digits=None):
    if duration_ms(value) is None:
        return "unavailable"
    return str(value) if digits is None else f"{value / divisor:.{digits}f}"


def report(out, rows, total):
    lines = comparison_lines(rows, total)
    save(out / "comparison.json", rows)
    publish_text(out / "comparison.md", "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def comparison_lines(rows, total):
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
            fields = (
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
                    "| " + " | ".join(display(row.get(field)) for field in fields) + " |",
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
                    f"Completed samples by half: {coverage}. "
                    f"Active after drain: {row['active_after_drain']}.",
                ]
            )
    return lines


def supervise_cell(config_file, scratch, scratch_id, group_name, fd, steps, workers, name):
    """Stay outside the measured process tree so either supervisor can release its resources."""
    config = json.loads(config_file.read_bytes())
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


def wait_for_cell(cell, timeout):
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


def start_supervisor(config_file, config, steps, workers, name):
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


def main():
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
    sustained_workers = []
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
    config = {
        **installation,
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
    config["versions"] = versions(config)
    if options.output:
        out = options.output.resolve()
        out.mkdir(mode=0o700, parents=True)
    else:
        parent = ROOT / "var/load-test"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    print(f"Load artifacts: {out}", flush=True)
    cells = []
    if options.profile in ("all", "standard", "matrix"):
        cells.extend(("parallel", steps, workers) for steps in (512, 4096) for workers in (1, 2))
    cells.extend(("sustained", 512, workers) for workers in sustained_workers)
    if options.profile in ("all", "journeys"):
        cells.extend((f"journey-{name}", 256, 2) for name in JOURNEYS)
    elif options.profile in JOURNEYS:
        cells.append((f"journey-{options.profile}", 256, 2))
    config_file = out / "run.json"
    config["planned_cells"] = [f"{name}-{steps}-{workers}w" for name, steps, workers in cells]
    rows = []
    report(out, rows, len(cells))
    config["inputs"] = {}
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
