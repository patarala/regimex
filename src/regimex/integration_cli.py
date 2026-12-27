"""Operator commands for platform connections and their narrowly scoped keys."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

import typer

from regimex.operator_commands import new_token_file, read_admin_token, service_command
from regimex.service_settings import ServiceSettings

if TYPE_CHECKING:
    from regimex.infrastructure.integration_repository import IntegrationRepository
    from regimex.service_contracts import Principal


def _administrator(
    context: typer.Context, settings: ServiceSettings
) -> tuple[IntegrationRepository, Principal]:
    from regimex.infrastructure.integration_repository import IntegrationRepository
    from regimex.service_bootstrap import create_database

    path = context.obj
    if not isinstance(path, Path):
        raise ValueError("Supply --token-file before the connection command.")
    token = read_admin_token(path)
    database = create_database(settings)
    principal = database.authenticate(token)
    principal.require_admin()
    return IntegrationRepository(database), principal


def install_integration_commands(app: typer.Typer) -> None:
    connections = typer.Typer(help="Manage platform connections and API keys.")
    app.add_typer(connections, name="connections")

    @connections.callback()
    def credentials(
        context: typer.Context,
        token_file: Annotated[
            Path | None, typer.Option(help="Private administrator token file.")
        ] = None,
    ) -> None:
        context.obj = token_file

    @connections.command("list")
    def list_connections(
        context: typer.Context,
        limit: Annotated[int, typer.Option(min=1, max=100)] = 50,
        offset: Annotated[int, typer.Option(min=0, max=1_000_000)] = 0,
    ) -> None:
        """List connections without exposing any credentials."""

        with service_command() as settings:
            repository, actor = _administrator(context, settings)
            for item in repository.list(actor, limit=limit, offset=offset):
                typer.echo(item.model_dump_json())

    @connections.command("create")
    def create_connection(
        context: typer.Context,
        owner: Annotated[str, typer.Option()],
        source: Annotated[str, typer.Option()],
        name: Annotated[str, typer.Option()],
    ) -> None:
        """Register a stable integration account and source namespace."""

        with service_command() as settings:
            from regimex.access_contracts import IntegrationCreate

            repository, actor = _administrator(context, settings)
            item = repository.create(
                actor,
                IntegrationCreate(owner_id=owner, source_namespace=source, display_name=name),
            )
            typer.echo(item.model_dump_json())

    @connections.command("update")
    def update_connection(
        context: typer.Context,
        integration_id: UUID,
        revision: Annotated[int, typer.Option(min=0)],
        name: Annotated[str | None, typer.Option()] = None,
        enabled: Annotated[bool | None, typer.Option("--enable/--disable")] = None,
    ) -> None:
        """Rename or suspend a connection using its last observed revision."""

        with service_command() as settings:
            from regimex.access_contracts import IntegrationUpdate

            repository, actor = _administrator(context, settings)
            item = repository.update(
                actor,
                integration_id,
                IntegrationUpdate(expected_revision=revision, display_name=name, enabled=enabled),
            )
            typer.echo(item.model_dump_json())

    @connections.command("keys")
    def list_keys(
        context: typer.Context,
        integration_id: UUID,
        limit: Annotated[int, typer.Option(min=1, max=100)] = 50,
        offset: Annotated[int, typer.Option(min=0, max=1_000_000)] = 0,
    ) -> None:
        """List key metadata; a saved secret cannot be retrieved."""

        with service_command() as settings:
            repository, actor = _administrator(context, settings)
            for item in repository.list_keys(actor, integration_id, limit=limit, offset=offset):
                typer.echo(item.model_dump_json())

    @connections.command("key-create")
    def create_key(
        context: typer.Context,
        integration_id: UUID,
        name: Annotated[str, typer.Option()],
        output: Annotated[Path, typer.Option(help="New private file for the one-time secret.")],
        days: Annotated[int, typer.Option(min=1, max=365)] = 30,
        scope: Annotated[
            list[str] | None,
            typer.Option(help="Repeat read, upload, analyze or delete; deletion is opt-in."),
        ] = None,
    ) -> None:
        """Issue a key with an expiry and explicit capabilities."""

        with service_command() as settings:
            from regimex.access_contracts import IntegrationKeyCreate

            repository, actor = _administrator(context, settings)
            request = IntegrationKeyCreate.model_validate(
                {
                    "name": name,
                    "lifetime_days": days,
                    "scopes": tuple(scope) if scope is not None else ("read", "upload", "analyze"),
                }
            )
            with new_token_file(output) as save:
                issued = repository.issue_key(actor, integration_id, request, save=save)
            typer.echo(issued.key.model_dump_json())

    @connections.command("key-revoke")
    def revoke_key(context: typer.Context, integration_id: UUID, token_id: UUID) -> None:
        """Permanently revoke this key without removing saved analyses."""

        with service_command() as settings:
            repository, actor = _administrator(context, settings)
            repository.revoke_key(actor, integration_id, token_id)
            typer.echo("Key revoked.")

    @connections.command("events")
    def list_events(
        context: typer.Context,
        integration_id: UUID,
        limit: Annotated[int, typer.Option(min=1, max=100)] = 50,
        offset: Annotated[int, typer.Option(min=0, max=1_000_000)] = 0,
    ) -> None:
        """Inspect access changes without printing secrets or input files."""

        with service_command() as settings:
            repository, actor = _administrator(context, settings)
            for item in repository.events(actor, integration_id, limit=limit, offset=offset):
                typer.echo(item.model_dump_json())
