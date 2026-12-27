"""PostgreSQL schema names and the single migration head required by the service."""

import re
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import Field

if TYPE_CHECKING:
    from regimex.infrastructure.maintenance import Connection

SCHEMA_REVISION: Final = "0022_training_recovery"

# The migration test compares this inventory with a fresh installation. Extra
# tables are allowed in a deployed schema, but none of these may be missing.
SCHEMA_TABLES: Final = (
    "alembic_version",
    "procrastinate_events",
    "procrastinate_jobs",
    "procrastinate_periodic_defers",
    "procrastinate_workers",
    "regimex_access_events",
    "regimex_admin_runs",
    "regimex_analyses",
    "regimex_analysis_reports",
    "regimex_benchmark_bindings",
    "regimex_benchmark_checkpoint",
    "regimex_benchmark_choices",
    "regimex_benchmark_history_datasets",
    "regimex_benchmark_revisions",
    "regimex_catalog_bindings",
    "regimex_dataset_members",
    "regimex_datasets",
    "regimex_deleted_analyses",
    "regimex_deleted_object_keys",
    "regimex_deleted_snapshots",
    "regimex_deletion_objects",
    "regimex_deletion_plans",
    "regimex_deliveries",
    "regimex_deployment",
    "regimex_evaluation_keys",
    "regimex_evaluation_records",
    "regimex_evaluation_requests",
    "regimex_generation_targets",
    "regimex_intake_keys",
    "regimex_integration_request_windows",
    "regimex_integration_subjects",
    "regimex_integrations",
    "regimex_maintenance_identity",
    "regimex_model_members",
    "regimex_models",
    "regimex_object_delete_fences",
    "regimex_object_version_claims",
    "regimex_objects",
    "regimex_operations",
    "regimex_orphan_cleanup_events",
    "regimex_orphan_plans",
    "regimex_publication_audit",
    "regimex_publication_requests",
    "regimex_queue_schema",
    "regimex_reference_objects",
    "regimex_reference_sets",
    "regimex_reference_targets",
    "regimex_restore_state",
    "regimex_s3_namespaces",
    "regimex_s3_pending_writes",
    "regimex_sessions",
    "regimex_snapshots",
    "regimex_storage_reservations",
    "regimex_terminal_activities",
    "regimex_tokens",
    "regimex_training_attempts",
    "regimex_training_checkpoints",
    "regimex_training_metrics",
    "regimex_training_preparations",
    "regimex_training_progress",
    "regimex_training_runs",
    "regimex_worker_queues",
)

_SERVICE_NAME = r"^[a-z][a-z0-9_]{0,62}$"
# Offline tools also accept archives whose schema starts with an underscore.
_ARCHIVE_NAME = r"^[a-z_][a-z0-9_]{0,62}$"
ServiceSchema = Annotated[str, Field(pattern=_SERVICE_NAME)]
ArchiveSchema = Annotated[str, Field(pattern=_ARCHIVE_NAME)]


def service_schema(name: str) -> str:
    if re.fullmatch(_SERVICE_NAME, name) is None:
        raise ValueError("database schema must be a lowercase PostgreSQL identifier")
    return name


def archive_schema(name: str) -> str:
    if re.fullmatch(_ARCHIVE_NAME, name) is None:
        raise ValueError("Maintenance requires a bounded lowercase PostgreSQL schema identifier.")
    return name


def has_revision(connection: Connection, expected: str) -> bool:
    # Alembic can store more than one head after diverging migrations.
    rows = connection.execute("SELECT version_num FROM alembic_version LIMIT 2").fetchall()
    return rows == [(expected,)]
