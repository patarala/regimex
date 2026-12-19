"""Construct an isolated administrative worker on a test database and local object store."""

from pathlib import Path

from pydantic import SecretStr

from regimex.application.admin_service import AdminService
from regimex.application.benchmark_service import BenchmarkService
from regimex.application.service import AnalysisService
from regimex.infrastructure.admin_repository import AdminRepository
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.object_store import LocalObjectStore
from regimex.model_registry import ArchitectureRegistry
from regimex.service_settings import ServiceSettings


def make_admin(repository: DatabaseRepository, tmp_path: Path) -> AdminService:
    settings = ServiceSettings(
        database_dsn=SecretStr(repository._dsn),
        database_schema=repository.schema,
        object_root=tmp_path / "objects",
        work_root=tmp_path / "work",
        admin_time_budget_seconds=120,
        admin_memory_budget_bytes=4 * 1024**3,
        admin_scratch_budget_bytes=64 * 1024**2,
    )
    base = AnalysisService(
        repository,
        LocalObjectStore(
            settings.object_root, max_object_bytes=16 * 1024**2, max_total_bytes=128 * 1024**2
        ),
        ArchitectureRegistry.discover(),
        settings.work_root,
        heartbeat_seconds=0.1,
    )
    administrative_repository = AdminRepository(repository)
    benchmark = BenchmarkService(repository, administrative_repository, base.store, base.work_root)
    return AdminService(
        base,
        administrative_repository,
        settings,
        authorize_selection=benchmark.authorize_selection,
        authorize_final_evaluation=benchmark.authorize_final_evaluation,
    )
