"""Private loopback installation shared by the k6 drivers."""

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from http.client import HTTPMessage, HTTPResponse
from pathlib import Path
from typing import IO, TypedDict
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from regimex import __version__
from regimex.data_catalog import content_hash
from regimex.model_bundles import MAX_BUNDLE_MANIFEST_BYTES, ModelBundle
from regimex.model_registry import InferenceRuntime, read_inference_runtime
from regimex.service_settings import DEFAULT_HTTP_CONCURRENCY_LIMIT
from regimex.storage import read_file, write_json

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, "-m", "regimex"]
type Command = Sequence[str | Path]
type Environment = dict[str, str]
type Process = subprocess.Popen[bytes]


class InferencePolicy(TypedDict):
    inference_runtime: dict[str, object]
    inference_policy_sha256: str
    runtime_override: bool


class Installation(InferencePolicy):
    bundle: str
    model: str
    manifest_sha256: str
    k6: str
    initdb: str
    postgres: str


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


def save(path: Path, data: object) -> None:
    publish_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def add_http_concurrency_limit(parser: argparse.ArgumentParser) -> None:
    def parse(value: str) -> int:
        limit = int(value)
        if limit < 2:
            raise argparse.ArgumentTypeError("must be at least 2")
        return limit

    parser.add_argument(
        "--http-concurrency-limit",
        type=parse,
        default=DEFAULT_HTTP_CONCURRENCY_LIMIT,
        help="maximum concurrent requests per API process (default: %(default)s)",
    )


def clean_env() -> Environment:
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
    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> None:
        return None


# The driver still has the caller's environment. Keep the health probe and
# credentialed fixture requests on the disposable API even with HTTP_PROXY set.
_DIRECT = build_opener(ProxyHandler({}), _NoRedirect())


def loopback_request(request: str | Request, *, timeout: float) -> HTTPResponse:
    if isinstance(request, str):
        request = Request(request)
    if request.type != "http" or not re.fullmatch(r"127\.0\.0\.1:[0-9]+", request.host):
        raise ValueError("The disposable service requires an IPv4 loopback endpoint")
    try:
        response: HTTPResponse = _DIRECT.open(request, timeout=timeout)
        return response
    except HTTPError as error:
        # A failed readiness probe owns the open response until it is closed.
        error.close()
        raise


def once(command: Command, env: Mapping[str, str], log: Path, timeout: int = 120) -> None:
    with log.open("ab") as output:
        result = subprocess.run(command, env=env, stdout=output, stderr=output, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exited {result.returncode}. See {log}")


def stop(process: Process, *, supervisor: bool = False) -> None:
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


def launch(
    stack: ExitStack,
    command: Command,
    env: Mapping[str, str],
    log: Path,
    *,
    supervisor: bool = False,
) -> Process:
    with log.open("ab") as output:
        process = subprocess.Popen(
            command, env=env, stdout=output, stderr=output, start_new_session=supervisor
        )
    stack.callback(stop, process, supervisor=supervisor)
    return process


def wait_ready(processes: Sequence[Process], probe: Callable[[], bool], component: str) -> None:
    import psycopg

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


def port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def bin_path(name: str, directory: str | None = None) -> str:
    location = shutil.which(str(Path(directory) / name) if directory else name)
    if location is None:
        raise ValueError(f"Missing {name}. Check PATH or REGIMEX_PG_BINDIR for PostgreSQL.")
    return str(Path(location).absolute())


def inference_policy(path: Path | None) -> InferencePolicy:
    runtime = InferenceRuntime() if path is None else read_inference_runtime(path)
    resolved = runtime.model_dump(mode="json")
    return {
        "inference_runtime": resolved,
        "inference_policy_sha256": content_hash(resolved),
        "runtime_override": path is not None,
    }


def installation_config(bundle: Path, runtime_file: Path | None) -> Installation:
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


def versions(config: Installation) -> dict[str, str | bool]:
    env = clean_env()
    recorded: dict[str, str | bool] = {
        "regimex": __version__,
        "source_version": tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"][
            "version"
        ],
        "python": sys.version.split()[0],
        "k6": subprocess.check_output(
            [config["k6"], "version"], env=env, text=True, timeout=10
        ).strip(),
    }
    for name, command in (("postgres", config["postgres"]), ("initdb", config["initdb"])):
        output = subprocess.check_output(
            [command, "--version"], env=env, text=True, timeout=10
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
def finish_with(action: Callable[[], object]) -> Iterator[None]:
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


@contextmanager
def disposable_services(
    config: Installation,
    scratch: Path,
    cell: Path,
    workers: int,
    *,
    users: Sequence[str] = (),
    api_processes: int = 1,
    service_source: Path | None = None,
    http_concurrency_limit: int | None = None,
) -> Iterator[tuple[Environment, list[Path], Process]]:
    """Start an isolated PostgreSQL, API and analysis workers on loopback."""
    import psycopg

    env = clean_env()
    if service_source is not None:
        env["PYTHONPATH"] = str(service_source)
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

        def pg_ready() -> bool:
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
        policy_options: list[str | Path] = []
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
        api_env["REGIMEX_API_PROCESSES"] = str(api_processes)
        if http_concurrency_limit is not None:
            api_env["REGIMEX_HTTP_CONCURRENCY_LIMIT"] = str(http_concurrency_limit)
        api = launch(
            stack,
            [*service, "serve", "--port", str(api_port)],
            api_env,
            cell / "api.log",
            supervisor=api_processes > 1,
        )
        services = [pg, api]
        logs = []
        for index in range(1, workers + 1):
            log = cell / f"worker-{index}.log"
            logs.append(log)
            worker_env = {**env, "REGIMEX_WORK_ROOT": str(scratch / f"worker-{index}")}
            services.append(
                launch(stack, [*service, "worker", "--queue", "analysis"], worker_env, log)
            )

        def ready() -> bool:
            with loopback_request(origin + "/health/models", timeout=2) as response:
                if not json.load(response)["deployment_configured"]:
                    return False
            with psycopg.connect(dsn, connect_timeout=2) as connection:
                row = connection.execute(
                    "SELECT count(*) FROM regimex_worker_queues WHERE queue_name='analysis'"
                ).fetchone()
                return row == (workers,)

        wait_ready(services, ready, "API and analysis workers")
        env.update(
            REGIMEX_LOAD_PORT=str(api_port),
            REGIMEX_LOAD_MODEL=config["model"],
            REGIMEX_LOAD_EXPECTED_BUNDLE_SHA256=config["manifest_sha256"],
            REGIMEX_LOAD_EXPECTED_POLICY_SHA256=config["inference_policy_sha256"],
            REGIMEX_LOAD_EXPECTED_RUNTIME=json.dumps(config["inference_runtime"]),
        )

        yield env, logs, api
