"""Thin operational commands; optional dependencies load only on execution."""

import ipaddress
import json
import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import typer

from regimex.integration_cli import install_integration_commands, new_token_file
from regimex.service_settings import ServiceSettings
from regimex.storage_cli import install_storage_commands

app = typer.Typer(
    help="Run and administer the persistent analysis service.", pretty_exceptions_show_locals=False
)


def _execute(action: Callable[[], None]) -> None:
    try:
        settings = ServiceSettings.from_env()
        from psycopg import Error as DatabaseError
        from sqlalchemy.exc import SQLAlchemyError

        from regimex.service_logging import service_logging

        with service_logging(settings):
            action()
    except typer.Exit:
        raise
    except ModuleNotFoundError as exc:
        typer.echo(
            "Install service dependencies with uv sync --locked --extra service; "
            "S3 also requires --extra s3 and computation requires --extra ml.",
            err=True,
        )
        raise typer.Exit(1) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    except (DatabaseError, SQLAlchemyError) as exc:
        # Driver messages and rich tracebacks may contain connection arguments.
        typer.echo("Error: Database infrastructure is unavailable or incompatible.", err=True)
        raise typer.Exit(1) from exc


install_storage_commands(app, _execute)
install_integration_commands(app, _execute)


@app.command("doctor")
def doctor(
    json_output: Annotated[bool, typer.Option("--json", help="Print a structured JSON report.")] = (
        False
    ),
) -> None:
    """Diagnose database, storage, worker queues and local isolated model loading."""

    def action() -> None:
        from regimex.service_diagnostics import diagnose

        report = diagnose(ServiceSettings.from_env())
        if json_output:
            typer.echo(
                json.dumps(
                    {"healthy": report.healthy, **report.model_dump(mode="json")}, sort_keys=True
                )
            )
        else:
            labels = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}
            for check in report.checks:
                typer.echo(f"{labels[check.status]} {check.name}: {check.message}")
        if not report.healthy:
            raise typer.Exit(1)

    _execute(action)


@app.command("health")
def health(
    component: Annotated[
        Literal["ready", "models", "worker", "database"], typer.Option()
    ] = "ready",
    queue: Annotated[Literal["analysis", "admin", "maintenance"] | None, typer.Option()] = None,
    port: Annotated[int | None, typer.Option(min=1, max=65535)] = None,
    host: Annotated[str | None, typer.Option(help="Address of the API listener to probe.")] = None,
    ca_file: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Check the API, this worker's heartbeat, or the database schema for this release."""

    def action() -> None:
        from regimex.service_health import api_healthy, worker_healthy

        settings = ServiceSettings.from_env()
        if component == "database":
            if any(option is not None for option in (queue, port, host, ca_file)):
                raise ValueError("Database health accepts no queue or HTTP settings")
            from regimex.infrastructure.database import DatabaseRepository

            healthy = DatabaseRepository(
                settings.database_dsn.get_secret_value(), schema=settings.database_schema
            ).readiness()
        elif component == "worker":
            if queue is None or any(option is not None for option in (port, host, ca_file)):
                raise ValueError("Worker health requires a queue and accepts no HTTP settings")
            healthy = worker_healthy(settings, queue)
        else:
            if queue is not None:
                raise ValueError("An API health probe does not accept a worker queue")
            healthy = api_healthy(
                settings, component=component, port=port or 8000, connect_host=host, ca_file=ca_file
            )
        typer.echo(
            json.dumps(
                {
                    "status": "healthy" if healthy else "unhealthy",
                    "component": component,
                    "worker_capability": "not_probed",
                }
            )
        )
        if not healthy:
            raise typer.Exit(1)

    _execute(action)


@app.command("migrate")
def migrate() -> None:
    """Apply packaged Alembic and compatible Procrastinate schema migrations."""

    def action() -> None:
        settings = ServiceSettings.from_env()
        from regimex.infrastructure.database import DatabaseRepository

        DatabaseRepository(
            settings.database_dsn.get_secret_value(), schema=settings.database_schema
        ).migrate()
        typer.echo("Database migrations are current.")

    _execute(action)


@app.command("token-create")
def token_create(
    owner: Annotated[str, typer.Option(help="Authenticated local owner ID.")],
    role: Annotated[Literal["user", "admin", "integration"], typer.Option()],
    output: Annotated[Path, typer.Option(help="New private file for the bearer token.")],
    source: Annotated[str | None, typer.Option(help="Required integration source ID.")] = None,
) -> None:
    """Provision a revocable token; persist only its hash in PostgreSQL."""

    def action() -> None:
        settings = ServiceSettings.from_env()
        from regimex.infrastructure.database import DatabaseRepository

        repository = DatabaseRepository(
            settings.database_dsn.get_secret_value(), schema=settings.database_schema
        )
        with new_token_file(output) as save:
            principal, _ = repository.issue_token(owner, role, source_namespace=source, save=save)
        typer.echo(f"Created {principal.role} token {principal.token_id}; saved to {output}.")

    _execute(action)


@app.command("token-revoke")
def token_revoke(token_id: Annotated[UUID, typer.Option()]) -> None:
    """Revoke a provisioned credential by public token ID."""

    def action() -> None:
        settings = ServiceSettings.from_env()
        from regimex.infrastructure.database import DatabaseRepository

        DatabaseRepository(
            settings.database_dsn.get_secret_value(), schema=settings.database_schema
        ).revoke_token(token_id)
        typer.echo("Token revoked.")

    _execute(action)


@app.command("register-model")
def register_model(
    bundle: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    manifest_sha256: Annotated[str, typer.Option()],
    token_file: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    activate: Annotated[
        bool, typer.Option(help="Explicitly activate this verified import.")
    ] = False,
    expected_previous: Annotated[str | None, typer.Option()] = None,
    threads: Annotated[int | None, typer.Option(min=1, max=256)] = None,
    runtime_file: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, readable=True, help="Inference runtime JSON."),
    ] = None,
    name: Annotated[
        str | None, typer.Option(help="Display name for the imported training run.")
    ] = None,
    selection_file: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="Frozen selection JSON for external final reports."
        ),
    ] = None,
    native_final: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="Completed native experiment comparison JSON."
        ),
    ] = None,
    controlled_final: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="Completed controlled transfer comparison JSON."
        ),
    ] = None,
    inference_latency: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Offline inference latency evidence JSON."),
    ] = None,
    forest_validation_curve: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Tree-count scores on the bundle's original validation set.",
        ),
    ] = None,
    direction_quality: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="Per-group interval counts by reference and split."
        ),
    ] = None,
) -> None:
    """Import a verified bundle into Training. Use --activate to serve it."""

    def action() -> None:
        from regimex.admin_contracts import ForestValidationCurve
        from regimex.direction_quality import read_direction_quality
        from regimex.external_evaluations import read_external_evaluations
        from regimex.external_latency import read_latency_evidence
        from regimex.infrastructure.admin_repository import AdminRepository
        from regimex.json_input import parse_record
        from regimex.model_registry import InferenceRuntime, read_inference_runtime
        from regimex.operations import LaunchSource
        from regimex.service_bootstrap import create_service
        from regimex.service_client import display_text, read_token
        from regimex.storage import read_file

        if expected_previous is not None and not activate:
            raise ValueError("--expected-previous requires --activate.")
        if runtime_file is None:
            runtime = InferenceRuntime() if threads is None else InferenceRuntime(threads=threads)
        else:
            if threads is not None:
                raise ValueError("Set threads in the runtime file when using --runtime-file.")
            runtime = read_inference_runtime(runtime_file)
        settings = ServiceSettings.from_env()
        service = create_service(settings)
        principal = service.authenticate(read_token(token_file))
        service.repository._admin(principal)
        evaluations = read_external_evaluations(
            manifest_sha256,
            selection_file=selection_file,
            native_final=native_final,
            controlled_final=controlled_final,
        )
        latency = (
            read_latency_evidence(
                inference_latency, manifest_sha256=manifest_sha256, selection_file=selection_file
            )
            if inference_latency is not None
            else None
        )
        curve = None
        if forest_validation_curve is not None:
            curve_bytes = read_file(forest_validation_curve, 64 * 1024)
            curve = parse_record(curve_bytes, ForestValidationCurve)
        model = service.register_bundle(
            principal,
            bundle,
            manifest_sha256=manifest_sha256,
            inference_runtime=runtime,
            activate=activate,
            expected_previous=expected_previous,
            record_training=True,
            launch_source=LaunchSource(channel="cli", command="regimex service register-model"),
            display_name=name,
            external_evaluations=evaluations,
            external_latency=latency,
            forest_validation_curve=curve,
            direction_quality=read_direction_quality(direction_quality)
            if direction_quality
            else None,
        )
        typer.echo(f"Registered {display_text(model.model_version_id)} ({model.bundle_sha256}).")
        run = AdminRepository(service.repository).get_training_run_for_model(
            principal, model.model_version_id
        )
        if run is not None:
            typer.echo(
                f"Open in browser: {settings.public_origin.rstrip('/')}/training/{run.run_id}"
            )

    _execute(action)


@app.command("serve")
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
    tls_cert_file: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    tls_key_file: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Serve the API without migrations, model loading, or automatic training."""

    def action() -> None:
        import uvicorn

        from regimex.http_protocol import BoundedHTTPProtocol
        from regimex.service_bootstrap import create_app, create_service

        settings = ServiceSettings.from_env()
        if (tls_cert_file is None) != (tls_key_file is None):
            raise ValueError("TLS requires both certificate and private key files")
        secure = settings.auth_policy.secure
        if secure != (tls_cert_file is not None):
            raise ValueError(
                "An HTTPS public origin requires direct TLS; "
                "HTTP is limited to explicit loopback development"
            )
        if not secure:
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loopback = False
            if not loopback:
                raise ValueError("HTTP development requires a literal loopback listener")
        if tls_key_file is not None:
            descriptor = os.open(tls_key_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                info = os.fstat(descriptor)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077
                    or info.st_size > 1024**2
                ):
                    raise ValueError(
                        "The TLS private key must be a bounded private file "
                        "owned by the service user"
                    )
            finally:
                os.close(descriptor)
        # A spawned process must create its own application after binding.
        # Pass workers explicitly so WEB_CONCURRENCY cannot override our pool budget.
        multiple = settings.api_processes > 1
        if multiple:
            # Reject unusable object and scratch directories before a supervisor
            # can enter a loop restarting children with the same configuration.
            create_service(settings)
        uvicorn.run(
            "regimex.service_bootstrap:create_app" if multiple else create_app(),
            factory=multiple,
            workers=settings.api_processes,
            host=host,
            port=port,
            http=BoundedHTTPProtocol,
            lifespan="on",
            ws="none",
            proxy_headers=False,
            access_log=False,
            log_config=None,
            # Uvicorn also uses the heartbeat timeout to wait for each replacement
            # to finish importing the application while its peers serve traffic.
            timeout_worker_healthcheck=15,
            timeout_graceful_shutdown=30,
            limit_concurrency=settings.transport_limit,
            ssl_certfile=None if tls_cert_file is None else str(tls_cert_file),
            ssl_keyfile=None if tls_key_file is None else str(tls_key_file),
        )

    _execute(action)


@app.command("activate-model")
def activate_model(
    model_version_id: Annotated[str, typer.Option()],
    token_file: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    expected_previous: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Verify and activate an existing immutable import with compare-and-set."""

    def action() -> None:
        from regimex.service_bootstrap import create_service
        from regimex.service_client import display_text, read_token

        service = create_service(ServiceSettings.from_env())
        principal = service.authenticate(read_token(token_file))
        model = service.activate_model(
            principal, model_version_id, expected_previous=expected_previous
        )
        typer.echo(f"Activated {display_text(model.model_version_id)} ({model.bundle_sha256}).")

    _execute(action)


@app.command("worker")
def worker(
    queue: Annotated[Literal["analysis", "admin", "maintenance"], typer.Option()] = "analysis",
    fresh_process: Annotated[
        bool,
        typer.Option(
            "--fresh-process", help="Load the predictor in a new process for each analysis."
        ),
    ] = False,
    stop_timeout_seconds: Annotated[
        int,
        typer.Option(min=16, max=172800, help="Process stop budget, including 15s for cleanup."),
    ] = 45,
) -> None:
    """Run one computation at a time, or the separate recovery scheduler."""

    def action() -> None:
        from contextlib import ExitStack

        from regimex.analysis_process import AnalysisProcess
        from regimex.service_bootstrap import create_admin_service, create_service
        from regimex.service_health import worker_health_lease
        from regimex.service_worker import create_worker_app

        if fresh_process and queue != "analysis":
            raise ValueError("--fresh-process applies to the analysis queue")
        settings = ServiceSettings.from_env()
        service = create_service(settings)
        if not service.repository.readiness():
            raise ValueError("Apply service migrations before starting workers")
        with ExitStack() as lifetime:
            process = AnalysisProcess() if queue == "analysis" and not fresh_process else None
            if process is not None:
                lifetime.callback(process.close)
            queue_app = create_worker_app(
                settings,
                service,
                admin_service=create_admin_service(settings, service),
                health_queue=queue,
                worker_slots=1,
                analysis_process=process,
            )
            lifetime.enter_context(worker_health_lease(settings, queue))
            queue_app.run_worker(
                queues=[queue],
                concurrency=1,
                name=f"regimex-{queue}",
                update_heartbeat_interval=settings.heartbeat_seconds,
                stalled_worker_timeout=settings.stale_seconds,
                shutdown_graceful_timeout=stop_timeout_seconds - 15,
            )

    _execute(action)


@app.command("recover")
def recover() -> None:
    """Run one recovery pass; the maintenance worker also schedules this task."""

    def action() -> None:
        from regimex.service_bootstrap import create_service
        from regimex.service_worker import recover_operations

        settings = ServiceSettings.from_env()
        service = create_service(settings)
        count = recover_operations(settings, service)
        typer.echo(f"Recovered {count} stale application operations.")

    _execute(action)
