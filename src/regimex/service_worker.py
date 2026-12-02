"""Queue entry points; operations, rather than deliveries, own result state."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Literal
from uuid import UUID

import procrastinate
import psycopg
from procrastinate.jobs import Job

from regimex.application.service import AnalysisService
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.maintenance import service_application_name
from regimex.service_settings import ServiceSettings

if TYPE_CHECKING:
    from regimex.analysis_process import AnalysisProcess
    from regimex.application.admin_service import AdminService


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


def create_worker_app(
    settings: ServiceSettings,
    service: AnalysisService,
    *,
    admin_service: AdminService | None = None,
    health_queue: Literal["analysis", "admin", "maintenance"] | None = None,
    worker_slots: int = 1,
    analysis_process: AnalysisProcess | None = None,
) -> procrastinate.App:
    if analysis_process is not None and (worker_slots != 1 or health_queue != "analysis"):
        raise ValueError("the resident predictor requires a single-slot analysis worker")
    if type(worker_slots) is not int or worker_slots < 1:
        raise ValueError("worker slots must be a positive integer")
    if health_queue is None and worker_slots != 1:
        raise ValueError("declaring worker slots requires a tracked worker queue")
    connector = procrastinate.PsycopgConnector(
        conninfo=settings.database_dsn.get_secret_value(),
        kwargs={
            "application_name": service_application_name(settings.database_schema),
            "options": f"-csearch_path={settings.database_schema} -cstatement_timeout=10000",
            "connect_timeout": 5,
        },
        min_size=1,
        max_size=4,
        timeout=5,
    )
    app = procrastinate.App(connector=connector)
    if health_queue is not None:
        from regimex.service_health import TrackedJobManager

        app.job_manager = TrackedJobManager(
            connector=connector, settings=settings, queue=health_queue, slots=worker_slots
        )

    @app.task(
        name="regimex.analysis",
        queue="analysis",
        retry=_DeliveryRetries(),
    )
    def analyze(operation_id: str) -> None:
        with _date_delivery_failure(service.repository):
            service.run_analysis(UUID(operation_id), process=analysis_process)

    if admin_service is not None:

        @app.task(
            name="regimex.admin",
            queue="admin",
            retry=_DeliveryRetries(),
        )
        def administer(operation_id: str) -> None:
            with _date_delivery_failure(service.repository):
                admin_service.run_admin(UUID(operation_id))

    @app.periodic(cron="* * * * *")
    @app.task(name="regimex.recover", queue="maintenance")
    async def recover(timestamp: int) -> None:
        # The timestamp identifies a scheduled delivery, never an observation time.
        await asyncio.to_thread(recover_operations, settings, service)

    return app


def recover_operations(settings: ServiceSettings, service: AnalysisService) -> int:
    """Fence stale attempts and repair operations whose queue deliveries were lost."""
    from regimex.infrastructure.admin_repository import AdminRepository
    from regimex.infrastructure.preparation_repository import PreparationRepository

    recovered = service.repository.recover_operations(
        stale_after=timedelta(seconds=settings.stale_seconds)
    )
    queued = service.repository.recover_queued_deliveries(
        stalled_worker_seconds=settings.stale_seconds
    )
    service.repository.prune_successful_recovery_deliveries()
    preparations = PreparationRepository(AdminRepository(service.repository)).recover(
        settings.max_admin_pending_per_owner
    )
    return len(recovered) + len(queued) + preparations
