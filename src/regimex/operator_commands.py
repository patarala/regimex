"""Shared configuration and credential handling for local service commands."""

import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import typer

from regimex.service_settings import ServiceSettings
from regimex.storage import open_binary_input

DATABASE_ERROR = "Database infrastructure is unavailable or incompatible."


@contextmanager
def service_command() -> Iterator[ServiceSettings]:
    """Use one settings snapshot for both log filtering and the operation."""
    try:
        settings = ServiceSettings.from_env()
        from psycopg import Error as DatabaseError

        from regimex.service_logging import service_logging

        with service_logging(settings):
            try:
                yield settings
            except DatabaseError as exc:
                # Driver messages may include connection arguments.
                raise RuntimeError(DATABASE_ERROR) from exc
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


def read_admin_token(path: Path) -> str:
    """Check permissions on the same descriptor that supplies the token."""
    from regimex.service_client import decode_token

    with open_binary_input(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("The administrator token file must be private and owned by this user.")
        raw = stream.read(4097)
    if len(raw) > 4096:
        raise ValueError("The administrator token file exceeds the 4096-byte limit.")
    return decode_token(raw)


@contextmanager
def new_token_file(output: Path) -> Iterator[Callable[[str], None]]:
    """Publish the complete secret before the issuing transaction commits."""
    from tempfile import NamedTemporaryFile

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Token file already exists: {output}")
    published = False
    try:
        with NamedTemporaryFile(dir=output.parent) as staged:
            written = False

            def save(token: str) -> None:
                nonlocal published, written
                if written:
                    raise ValueError("A token file can only receive one issued secret.")
                written = True
                staged.write((token + "\n").encode("ascii"))
                staged.flush()
                os.fsync(staged.fileno())
                directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.link(staged.name, output.name, dst_dir_fd=directory)
                    try:
                        os.fsync(directory)
                    except BaseException:
                        # The issuing transaction cannot commit until this callback returns.
                        with suppress(FileNotFoundError):
                            current = os.stat(output.name, dir_fd=directory, follow_symlinks=False)
                            if os.path.samestat(current, os.fstat(staged.fileno())):
                                os.unlink(output.name, dir_fd=directory)
                        raise
                    published = True
                finally:
                    os.close(directory)

            yield save
    except BaseException:
        if published:
            # A lost commit acknowledgement can leave the saved token active.
            typer.echo(f"Token file saved to {output}. Check its status before retrying.", err=True)
        raise
