"""Measure concurrent signed-in users on a disposable loopback installation."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.request import Request
from uuid import UUID

from load_api_reload import ApiReload, reload_during_visits
from load_environment import (
    ROOT,
    Environment,
    Installation,
    add_http_concurrency_limit,
    clean_env,
    disposable_services,
    finish_with,
    installation_config,
    launch,
    loopback_request,
    once,
    save,
    versions,
)


class WorkspacePlan(Installation):
    users: int
    workers: int
    api_processes: int
    http_concurrency_limit: int
    reload_api: bool
    bundle_web: bool
    duration_seconds: int
    cpu_ids: list[int]
    client_cpu_ids: list[int]
    versions: dict[str, str | bool]


def cpu_ids(raw: str) -> list[int]:
    try:
        values = [int(field) for field in raw.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated logical CPU IDs") from error
    if not values or min(values) < 0 or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Use distinct nonnegative CPU IDs")
    return sorted(values)


@contextmanager
def on_cpus(requested: list[int] | None) -> Iterator[list[int]]:
    original = os.sched_getaffinity(0)
    try:
        if requested is not None:
            os.sched_setaffinity(0, requested)
        actual = sorted(os.sched_getaffinity(0))
        if requested is not None and actual != requested:
            raise ValueError(f"Only CPUs {actual} from the requested set are available")
        yield actual
    finally:
        if requested is not None:
            os.sched_setaffinity(0, original)


def sign_in(origin: str, owner: str, token: str) -> dict[str, str]:
    request = Request(
        f"{origin}/api/v1/session",
        data=json.dumps({"token": token}).encode(),
        headers={"Origin": origin, "Content-Type": "application/json"},
    )
    with loopback_request(request, timeout=15) as response:
        cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        session = json.load(response)
    if session["principal"] != {"owner_id": owner, "role": "user"}:
        raise ValueError("Session belongs to a different owner")
    return {"cookie": cookie, "csrf": session["csrf_token"], "expires_at": session["expires_at"]}


def prepare_users(count: int, env: Environment, scratch: Path, out: Path) -> Path:
    """Populate owner-scoped histories before the timed browser workload starts."""

    from regimex.infrastructure.database import DatabaseRepository
    from regimex.market_export import sample_snapshot

    origin = env["REGIMEX_PUBLIC_ORIGIN"]
    db = DatabaseRepository(env["REGIMEX_DATABASE_DSN"])
    sample = sample_snapshot(seed=42, steps=256, instruments=2)
    raw = sample.model_dump_json().encode()
    save(out / "input.json", sample.model_dump(mode="json"))
    users: list[dict[str, str]] = []
    tokens = []
    for index in range(count):
        owner = f"workspace-{index}"
        token = db.create_token(owner, "user")
        tokens.append(token)
        session = sign_in(origin, owner, token)
        headers = {
            "Cookie": session["cookie"],
            "Origin": origin,
            "X-CSRF-Token": session["csrf"],
            "Content-Type": "application/json",
        }
        upload = Request(f"{origin}/api/v1/snapshots", data=raw, headers=headers)
        with loopback_request(upload, timeout=15) as response:
            snapshot = json.load(response)
            if response.status != 201 or snapshot["content_sha256"] != sample.content_sha256:
                raise ValueError("The saved snapshot differs from the prepared input")
        submit = Request(
            f"{origin}/api/v1/analyses",
            data=json.dumps(
                {
                    "snapshot_id": snapshot["snapshot_id"],
                    "model_version_id": env["REGIMEX_LOAD_MODEL"],
                }
            ).encode(),
            headers={**headers, "Idempotency-Key": "prior-analysis"},
        )
        with loopback_request(submit, timeout=15) as response:
            anchor = json.load(response)
            if response.status != 202 or anchor["snapshot_id"] != snapshot["snapshot_id"]:
                raise ValueError("The prepared job references a different snapshot")
        users.append(
            {
                "owner": owner,
                "snapshot": snapshot["snapshot_id"],
                "analysis": anchor["analysis_id"],
                "operation": anchor["job"]["operation_id"],
            }
        )
    for key in ("snapshot", "analysis", "operation"):
        if len({user[key] for user in users}) != count:
            raise ValueError(f"Duplicate {key} among the prepared users")

    print(f"Waiting for {count} prepared analyses to finish", flush=True)
    deadline = time.monotonic() + 900
    for user, token in zip(users, tokens, strict=True):
        status = Request(
            f"{origin}/api/v1/analyses/{user['analysis']}",
            headers={"Authorization": f"Bearer {token}"},
        )
        while time.monotonic() < deadline:
            with loopback_request(status, timeout=15) as response:
                view = json.load(response)
            if (
                view["analysis_id"] != user["analysis"]
                or view["snapshot_id"] != user["snapshot"]
                or view["job"]["operation_id"] != user["operation"]
            ):
                raise ValueError("The prepared analysis changed identity")
            if (
                view["job"]["state"] == "succeeded"
                and view["result_available"] is True
                and view["report_available"] is True
            ):
                break
            if view["job"]["state"] not in ("queued", "running"):
                raise RuntimeError(f"Prepared analysis reached {view['job']['state']}")
            time.sleep(0.5)
        else:
            raise TimeoutError("Prepared analyses did not drain within 15 minutes")

    # A slow model can consume the initial session lifetime during fixture preparation.
    for user, token in zip(users, tokens, strict=True):
        user.update(sign_in(origin, user["owner"], token))
    if len({user["cookie"] for user in users}) != count:
        raise ValueError("Owners received duplicate browser sessions")
    path = scratch / "sessions.json"
    save(path, users)
    return path


def workspace_id(record: object, key: str, *, prepared: bool = False) -> UUID:
    label = "prepared workspace" if prepared else "workspace"
    value = record.get(key) if isinstance(record, dict) else None
    if not isinstance(value, str):
        raise ValueError(f"Missing {label} {key} ID")
    try:
        return UUID(value)
    except ValueError:
        raise ValueError(f"Invalid {label} {key} ID") from None


def verify_completions(out: Path, sessions: Path, duration: int) -> None:
    """Reconcile the per-user k6 evidence before removing the private fixture."""
    from regimex.json_input import decode_json

    users = decode_json(sessions.read_bytes())
    if not isinstance(users, list) or not users:
        raise ValueError("Missing prepared workspace sessions")
    missing = set(range(len(users)))
    identities = {
        key: {workspace_id(user, key, prepared=True) for user in users}
        for key in ("analysis", "operation")
    }
    if any(len(values) != len(users) for values in identities.values()):
        raise ValueError("Duplicate prepared workspace identities")
    visits = 0
    with (out / "console.log").open("rb") as lines:
        for line in lines:
            if not line.startswith(b"REGIMEX_WORKSPACE "):
                continue
            record = decode_json(line.removeprefix(b"REGIMEX_WORKSPACE "))
            index = record.get("index") if isinstance(record, dict) else None
            if type(index) is not int or index not in missing:
                raise ValueError("Unexpected or duplicate workspace completion")
            missing.remove(index)
            reads = record.get("reads")
            if type(reads) is not int or reads * 3 < duration:
                raise ValueError("Insufficient completed visits in a workspace session")
            visits += reads
            for key, seen in identities.items():
                if index % 10:
                    if key in record:
                        raise ValueError("Unexpected submission from a read-only session")
                    continue
                identity = workspace_id(record, key)
                if identity in seen:
                    raise ValueError(f"Reused workspace {key} ID")
                seen.add(identity)
    if missing:
        raise ValueError(f"Missing {len(missing)} workspace completions")

    writers = (len(users) + 9) // 10
    metrics = decode_json((out / "summary.json").read_bytes())["metrics"]
    expected = {
        "workspace_users_completed": len(users),
        "workspace_cold_open_ms": len(users),
        "workspace_read_ms{name:workspace}": len(users),
        "workspace_new_results_verified": writers,
        "workspace_submit_to_result_ms": writers,
        "workspace_previews_verified": len(users) + writers,
        "workspace_plotly_downloads": len(users),
        "workspace_first_preview_ms": len(users),
        "workspace_visits_completed": visits,
    }
    for metric, count in expected.items():
        actual = metrics.get(metric, {}).get("count")
        if type(actual) is not int or actual != count:
            raise ValueError(f"Workspace evidence disagrees with {metric}")
    asset_bytes = metrics.get("workspace_asset_bytes", {}).get("count")
    if type(asset_bytes) is not int or asset_bytes <= 0:
        raise ValueError("Missing workspace asset transfer size")
    failures = metrics.get("http_req_failed", {}).get("passes")
    if type(failures) is not int or failures != 0:
        raise ValueError("Workspace requires a recorded zero HTTP failure count")


def api_process_counts(
    log: Path, expected: int, users: int, reload: ApiReload | None = None
) -> dict[int, int]:
    """Verify which API processes answered the timed workspace requests."""
    starts: set[int] = set()
    visits: Counter[int] = Counter()
    routes = {"/api/v1/session"}
    if reload:
        routes.add("/api/v1/analyses/{analysis_id}")
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            action = record.get("action")
            pid = record.get("process_id")
            route = record.get("route")
            if action == "api_started":
                if type(pid) is not int or pid <= 0 or pid in starts:
                    raise ValueError("Invalid API process start record")
                starts.add(pid)
            elif action == "request":
                if (
                    route not in routes
                    or record.get("method") != "GET"
                    or record.get("status") != 200
                    or record.get("response_complete") is not True
                ):
                    continue
            elif not reload or action != "api_stopped":
                continue
            if type(pid) is not int or pid not in starts:
                raise ValueError("Unknown API process for a workspace request or shutdown")
            if action == "request" and route == "/api/v1/session":
                visits[pid] += 1
            elif reload:
                reload.observe(action, pid, record["time"], expected)
    if reload:
        starts.difference_update(reload.replacements)
    if len(starts) != expected or visits.keys() != starts or visits.total() != users:
        raise ValueError("API process logs disagree with the configured processes or users")
    return dict(sorted(visits.items()))


def bundled_source(scratch: Path, out: Path) -> Path:
    """Overlay the same JS as the image without changing the editable installation."""
    build = scratch / "web"
    once(["sh", ROOT / "scripts/build_web.sh", build], clean_env(), out / "web-build.log")
    bundle = build / "bundle"
    if not (bundle / "app.js").is_file() or not (bundle / "analysis-workspace.js").is_file():
        raise RuntimeError("The web build did not produce both workspace entry points")

    source = scratch / "src"
    package = source / "regimex"
    shutil.copyfile(ROOT / "pyproject.toml", scratch / "pyproject.toml")
    shutil.copytree(
        ROOT / "src/regimex", package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    shutil.copytree(bundle, package / "web", dirs_exist_ok=True)
    return source


def run_visits(
    out: Path, scratch: Path, config: WorkspacePlan
) -> tuple[Path, int, ApiReload | None]:
    from regimex.plotly_assets import basic_runtime, plot_runtime

    users, duration = config["users"], config["duration_seconds"]
    bundled = config["bundle_web"]
    source = bundled_source(scratch, out) if bundled else ROOT / "src"
    assets = source / "regimex/web"
    runtime = basic_runtime(assets / "vendor/basic") if bundled else plot_runtime()
    if runtime is None:
        raise RuntimeError("The workspace workload requires the installed Plotly runtime")
    with disposable_services(
        config,
        scratch,
        out,
        config["workers"],
        api_processes=config["api_processes"],
        http_concurrency_limit=config["http_concurrency_limit"],
        service_source=source,
    ) as (env, _, api):
        sessions = prepare_users(users, env, scratch, out)
        digests = {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in assets.iterdir()
            if file.suffix in (".html", ".js", ".css")
        }
        digests["plotly.min.js"] = runtime.digest
        save(out / "asset-digests.json", digests)
        print(f"Running {users} browser sessions for {duration} seconds", flush=True)
        # The load generator needs browser credentials and expected public model metadata.
        load_env = {key: value for key, value in env.items() if key.startswith("REGIMEX_LOAD_")}
        run_env = {
            **clean_env(),
            **load_env,
            "REGIMEX_LOAD_SESSIONS": str(sessions),
            "REGIMEX_LOAD_ASSETS": str(out / "asset-digests.json"),
            "REGIMEX_LOAD_INPUT": str(out / "input.json"),
            "REGIMEX_LOAD_DURATION_SECONDS": str(duration),
            "REGIMEX_LOAD_PLOTLY_INTEGRITY": runtime.integrity,
        }
        reload = None
        if config["reload_api"]:
            run_env["REGIMEX_LOAD_RELOAD_API"] = "1"
        # The server, PostgreSQL and workers already inherited the original CPU mask.
        with on_cpus(config["client_cpu_ids"]), ExitStack() as processes:
            # Share the original timeout across the marker wait and the remaining
            # result drain, graceful stop and summary export.
            active_deadline = time.monotonic() + 60 + duration + 15
            k6 = launch(
                processes,
                [
                    config["k6"],
                    "run",
                    "--quiet",
                    "--no-usage-report",
                    "--log-format=raw",
                    "--console-output",
                    out / "console.log",
                    "--summary-export",
                    out / "summary.json",
                    ROOT / "scripts/load_workspace.js",
                ],
                run_env,
                out / "k6.log",
            )
            if config["reload_api"]:
                reload = reload_during_visits(
                    api, k6, out / "console.log", duration, active_deadline
                )
            status = k6.wait(timeout=max(0, active_deadline + 180 + 30 + 30 - time.monotonic()))
            if reload and not status and api.poll() is not None:
                raise RuntimeError("The API supervisor exited during the workspace run")
    return sessions, status, reload


def finish_workspace(
    out: Path, sessions: Path, config: WorkspacePlan, status: int, reload: ApiReload | None = None
) -> None:
    def record_evidence() -> None:
        verify_completions(out, sessions, config["duration_seconds"])
        if config.get("reload_api") and not reload:
            raise ValueError("k6 exited before signalling the API reload")
        counts = api_process_counts(
            out / "api.log", config["api_processes"], config["users"], reload
        )
        if reload:
            save(out / "api-reload.json", reload.report(set(counts)))
        save(out / "api-processes.json", counts)

    # A missed latency threshold can leave complete evidence. Reconcile it
    # after the API closes its log and before the private IDs disappear.
    with finish_with(record_evidence):
        if status:
            raise RuntimeError(f"k6 exited {status}. See {out / 'k6.log'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=100)
    parser.add_argument("--duration-seconds", type=int, default=120)
    parser.add_argument("--workers", type=int, default=2)
    add_http_concurrency_limit(parser)
    parser.add_argument("--api-processes", type=int, default=1, help="API processes on one port")
    parser.add_argument(
        "--bundle-web", action="store_true", help="build and serve the container browser modules"
    )
    parser.add_argument(
        "--reload-api", action="store_true", help="replace API processes during active browsing"
    )
    parser.add_argument(
        "--client-cpus",
        type=cpu_ids,
        metavar="ID,ID",
        help="logical CPUs for k6 only (default: inherit the service affinity)",
    )
    parser.add_argument("--bundle", type=Path, default=ROOT / "release/models/tcn")
    parser.add_argument("--runtime-file", type=Path)
    parser.add_argument("--output", type=Path, help="new directory for measurements")
    args = parser.parse_args()
    if not 100 <= args.users <= 250 or not 30 <= args.duration_seconds <= 600:
        parser.error("Use 100-250 users and a 30-600 second measurement window")
    if not 1 <= args.workers <= 8:
        parser.error("Use 1-8 analysis workers")
    if not 1 <= args.api_processes <= 8:
        parser.error("Use 1-8 API processes")
    if args.reload_api and args.api_processes < 2:
        parser.error("--reload-api requires at least two API processes")

    try:
        with on_cpus(args.client_cpus) as client_cpus:
            installation = installation_config(args.bundle, args.runtime_file)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    config: WorkspacePlan = {
        **installation,
        "versions": versions(installation),
        "users": args.users,
        "duration_seconds": args.duration_seconds,
        "workers": args.workers,
        "api_processes": args.api_processes,
        "http_concurrency_limit": args.http_concurrency_limit,
        "reload_api": args.reload_api,
        "bundle_web": args.bundle_web,
        "cpu_ids": sorted(os.sched_getaffinity(0)),
        "client_cpu_ids": client_cpus,
    }
    if args.output:
        out = args.output.resolve()
        out.mkdir(mode=0o700, parents=True)
    else:
        parent = ROOT / "var/load-test"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="workspace-", dir=parent))
    print(f"Load artifacts: {out}", flush=True)
    save(out / "run.json", config)
    with tempfile.TemporaryDirectory(prefix="workspace-", dir=out) as directory:
        sessions, status, reload = run_visits(out, Path(directory), config)
        finish_workspace(out, sessions, config, status, reload)
    print(
        f"Passed. Open {out / 'summary.json'} for per-route latency and request counts.", flush=True
    )


if __name__ == "__main__":
    from load_supervision import run_workspace

    run_workspace(main)
