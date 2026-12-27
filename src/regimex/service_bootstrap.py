"""Construct explicitly configured service components without changing the schema."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING

from regimex.service_settings import ServiceSettings

if TYPE_CHECKING:
    from fastapi import FastAPI

    from regimex.application.admin_service import AdminService
    from regimex.application.benchmark_service import BenchmarkService
    from regimex.application.service import AnalysisService
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.infrastructure.object_store import LocalObjectStore
    from regimex.infrastructure.s3_object_store import S3ObjectStore


def create_database(settings: ServiceSettings) -> DatabaseRepository:
    from regimex.infrastructure.database import DatabaseRepository

    return DatabaseRepository(
        settings.database_dsn.get_secret_value(), schema=settings.database_schema
    )


def create_object_store(
    settings: ServiceSettings, *, database: DatabaseRepository | None = None
) -> LocalObjectStore | S3ObjectStore:
    if settings.s3 is not None:
        from regimex.infrastructure.s3_coordination import S3Coordinator
        from regimex.infrastructure.s3_object_store import S3ObjectStore

        return S3ObjectStore(
            settings.s3,
            coordinator=S3Coordinator(database or create_database(settings)),
            max_object_bytes=settings.max_object_bytes,
            max_total_bytes=settings.max_store_bytes,
        )
    from regimex.infrastructure.object_store import LocalObjectStore

    return LocalObjectStore(
        settings.object_root,
        max_object_bytes=settings.max_object_bytes,
        max_total_bytes=settings.max_store_bytes,
    )


def create_service(
    settings: ServiceSettings, *, database: DatabaseRepository | None = None
) -> AnalysisService:
    from regimex.application.service import AnalysisService
    from regimex.model_registry import ArchitectureRegistry

    database = database or create_database(settings)
    return AnalysisService(
        database,
        create_object_store(settings, database=database),
        ArchitectureRegistry.discover(),
        settings.work_root,
        max_pending=settings.max_pending_per_owner,
        integration_max_pending=settings.integration_max_pending,
        max_training_seeds=settings.max_training_seeds,
        max_training_epochs=settings.max_training_epochs,
        max_training_updates=settings.max_training_updates,
        max_owner_storage_bytes=settings.max_owner_storage_bytes,
        max_integration_storage_bytes=settings.max_integration_storage_bytes,
        heartbeat_seconds=settings.heartbeat_seconds,
        stale_seconds=settings.stale_seconds,
        cache_budget_bytes=settings.cache_budget_bytes,
        time_budget_seconds=settings.analysis_time_budget_seconds,
        memory_budget_bytes=settings.analysis_memory_budget_bytes,
        scratch_budget_bytes=settings.analysis_scratch_budget_bytes,
    )


def create_administration(
    settings: ServiceSettings, analysis: AnalysisService
) -> tuple[AdminService, BenchmarkService]:
    from regimex.application.admin_service import AdminService
    from regimex.application.benchmark_service import BenchmarkService
    from regimex.infrastructure.admin_repository import AdminRepository

    repository = AdminRepository(analysis.repository)
    benchmarks = BenchmarkService(
        analysis.repository, repository, analysis.store, analysis.work_root
    )
    administration = AdminService(
        analysis,
        repository,
        settings,
        authorize_selection=benchmarks.authorize_selection,
        authorize_final_evaluation=benchmarks.authorize_final_evaluation,
    )
    return administration, benchmarks


def create_app(*, settings: ServiceSettings | None = None) -> FastAPI:
    """Uvicorn factory: construction is lightweight and never auto-migrates."""
    from regimex.api import create_app as api_factory
    from regimex.application.auth import AuthService
    from regimex.application.deletion import DeletionService
    from regimex.http_protocol import http_lifespan_state
    from regimex.infrastructure.auth_repository import AuthRepository
    from regimex.infrastructure.deletion_repository import DeletionRepository
    from regimex.service_logging import install_http_logging, service_logging

    if settings is None:
        settings = ServiceSettings.from_env()
    analysis = create_service(settings)
    administration, benchmarks = create_administration(settings, analysis)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[dict[str, object]]:
        # Spawned processes have their own Python logging state and database pools.
        with service_logging(settings) if settings.api_processes > 1 else nullcontext():
            log = logging.getLogger("regimex.http")
            with analysis.repository.serve_reads(max_size=settings.database_read_pool_size):
                log.info("API process started", extra={"action": "api_started"})
                yield http_lifespan_state(
                    header_timeout_seconds=settings.http_header_timeout_seconds,
                    body_timeout_seconds=settings.http_body_timeout_seconds,
                )
            log.info("API process stopped", extra={"action": "api_stopped"})

    app = api_factory(
        analysis,
        lifespan=lifespan,
        admin_service=administration,
        http_concurrency_limit=settings.http_concurrency_limit,
        http_queue_limit=settings.http_queue_limit,
        body_timeout_seconds=settings.http_body_timeout_seconds,
        benchmark_service=benchmarks,
        auth_service=AuthService(AuthRepository(analysis.repository), settings.auth_policy),
        deletion_service=DeletionService(DeletionRepository(analysis.repository), analysis.store),
    )

    install_http_logging(app)
    return app
