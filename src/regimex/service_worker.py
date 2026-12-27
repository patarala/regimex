"""Queue entry points; operations, rather than deliveries, own result state."""

import asyncio
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID

import procrastinate
import psycopg
from procrastinate.connector import BaseConnector
from procrastinate.jobs import Job
from procrastinate.manager import JobManager

from regimex.diagnostic_contracts import QueueName
from regimex.infrastructure import service_probes
from regimex.infrastructure.database import DatabaseRepository, connection_options
from regimex.infrastructure.maintenance import service_application_name
from regimex.service_health import (
    read_worker_identity,
    worker_health_lease,
    worker_identity_path,
    write_worker_identity,
)
from regimex.service_settings import ServiceSettings

if TYPE_CHECKING:
    from regimex.analysis_process import AnalysisProcess
    from regimex.application.admin_service import AdminService
    from regimex.application.service import AnalysisService


class _DeliveryFailure(RuntimeError):
    def __init__(self, failed_at: datetime) -> None:
        super().__init__("The worker could not finish the queue delivery.")
        self.failed_at = failed_at


class _DeliveryRetries(procrastinate.RetryStrategy):
    def get_retry_decision(
        self, *, exception: BaseException, job: Job
    ) -> procrastinate.RetryDecision | None:
        if not isinstance(exception, _DeliveryFailure) or job.attempts >= 3:
            return None
        delay = timedelta(seconds=2 ** (job.attempts + 1))
        return procrastinate.RetryDecision(retry_at=exception.failed_at + delay)


@contextmanager
def _date_delivery_failure(repository: DatabaseRepository) -> Iterator[None]:
    try:
        yield
    except (OSError, psycopg.InterfaceError, psycopg.OperationalError) as exc:
        # Read the clock on the worker thread. If PostgreSQL is still down,
        # maintenance will repair the failed or abandoned delivery.
        raise _DeliveryFailure(repository.delivery_failure_time()) from exc


@contextmanager
def worker_application(
    settings: ServiceSettings, queue: QueueName, *, fresh_process: bool
) -> Iterator[procrastinate.App]:
    from regimex.service_bootstrap import create_administration, create_database, create_service

    database = create_database(settings)
    if not database.readiness():
        raise ValueError("Apply service migrations before starting workers")
    with worker_health_lease(settings, queue):
        if queue == "maintenance":
            yield _queue_app(settings, database, queue)
            return

        service = create_service(settings, database=database)
        if queue == "admin":
            administration, _ = create_administration(settings, service)
            yield _admin_worker(settings, administration)
        elif fresh_process:
            yield create_analysis_worker(settings, service)
        else:
            from regimex.analysis_process import AnalysisProcess

            with closing(AnalysisProcess()) as process:
                yield create_analysis_worker(settings, service, process=process)


class _TrackedJobManager(JobManager):
    """Bind the documented queue manager registration to our local health identity."""

    def __init__(
        self,
        *,
        connector: BaseConnector,
        settings: ServiceSettings,
        queue: QueueName,
        slots: int = 1,
    ) -> None:
        super().__init__(connector=connector)
        self.settings = settings
        self.queue = queue
        if type(slots) is not int or slots < 1:
            raise ValueError("worker slots must be a positive integer")
        self.slots = slots

    async def register_worker(self) -> int:
        worker_id = await super().register_worker()
        try:
            await service_probes.register_queue(self.connector, worker_id, self.queue, self.slots)
            write_worker_identity(self.settings, self.queue, worker_id)
        except BaseException as error:
            try:
                await super().unregister_worker(worker_id)
            except Exception as cleanup:
                error.add_note(f"Worker registration cleanup failed ({type(cleanup).__name__}).")
            raise
        return worker_id

    async def unregister_worker(self, worker_id: int) -> None:
        await super().unregister_worker(worker_id)
        target = worker_identity_path(self.settings, self.queue)
        try:
            identity = read_worker_identity(self.settings, self.queue)
        except OSError, ValueError:
            return
        if identity.worker_id == worker_id:
            target.unlink(missing_ok=True)


def _queue_app(
    settings: ServiceSettings, database: DatabaseRepository, queue: QueueName
) -> procrastinate.App:
    dsn = settings.database_dsn.get_secret_value()
    connector = procrastinate.PsycopgConnector(
        conninfo=dsn,
        kwargs={
            "application_name": service_application_name(settings.database_schema),
            "options": connection_options(dsn, settings.database_schema),
            "connect_timeout": 5,
        },
        min_size=1,
        max_size=4,
        timeout=5,
    )
    app = procrastinate.App(connector=connector)
    app.job_manager = _TrackedJobManager(connector=connector, settings=settings, queue=queue)

    # Each worker can schedule the tick. PostgreSQL deduplicates it, and only
    # a worker listening to the maintenance queue performs the repair.
    @app.periodic(cron="* * * * *")
    @app.task(name="regimex.recover", queue="maintenance")
    async def recover(timestamp: int) -> None:
        await asyncio.to_thread(recover_operations, settings, database)

    return app


def create_analysis_worker(
    settings: ServiceSettings, service: AnalysisService, *, process: AnalysisProcess | None = None
) -> procrastinate.App:
    app = _queue_app(settings, service.repository, "analysis")

    @app.task(name="regimex.analysis", queue="analysis", retry=_DeliveryRetries())
    def analyze(operation_id: str) -> None:
        with _date_delivery_failure(service.repository):
            service.run_analysis(UUID(operation_id), process=process)

    return app


def _admin_worker(settings: ServiceSettings, service: AdminService) -> procrastinate.App:
    database = service.analysis_service.repository
    app = _queue_app(settings, database, "admin")

    @app.task(name="regimex.admin", queue="admin", retry=_DeliveryRetries())
    def administer(operation_id: str) -> None:
        with _date_delivery_failure(database):
            service.run_admin(UUID(operation_id))

    return app


def recover_operations(settings: ServiceSettings, database: DatabaseRepository) -> int:
    """Fence stale attempts and repair operations whose queue deliveries were lost."""
    from regimex.infrastructure.admin_repository import AdminRepository
    from regimex.infrastructure.preparation_repository import PreparationRepository

    recovered = database.recover_operations(stale_after=timedelta(seconds=settings.stale_seconds))
    queued = database.recover_queued_deliveries(stalled_worker_seconds=settings.stale_seconds)
    database.prune_successful_recovery_deliveries()
    preparations = PreparationRepository(AdminRepository(database)).recover(
        settings.max_admin_pending_per_owner
    )
    return len(recovered) + len(queued) + preparations
