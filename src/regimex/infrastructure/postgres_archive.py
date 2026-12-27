"""Run pg_dump and pg_restore against the endpoint pinned by a maintenance session."""

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import BinaryIO

from psycopg.conninfo import conninfo_to_dict, make_conninfo
from pydantic import SecretStr

from regimex.infrastructure.maintenance import (
    Connection,
)
from regimex.infrastructure.postgres_schema import archive_schema
from regimex.process_lifetime import child_exit_waiter, child_finished, stop_child_group
from regimex.recovery_contracts import (
    BackupManifest,
    PostgresTools,
    RecoveryLimits,
)
from regimex.recovery_deadline import check_deadline
from regimex.storage import write_new_file


def _tool_version(executable: Path, *, deadline: float) -> str:
    with tempfile.TemporaryFile() as output:
        _run_tool(
            [str(executable), "--version"],
            deadline=min(deadline, time.monotonic() + 10),
            stdout=output,
            output_limit=4096,
        )
        output.seek(0)
        return output.read().decode().strip()


def _postgres_major(value: str) -> str:
    version = re.search(r"\b([1-9][0-9]*)\.", value)
    if version is None:
        raise ValueError("A PostgreSQL tool did not report a supported version.")
    return version.group(1)


def _tool_database(connection: Connection) -> str:
    # Pin the server chosen by libpq, including the address selected from a
    # multi-host DSN. Keep the hostname for TLS verification and passfile lookup.
    info = connection.info
    return make_conninfo(
        dbname=info.dbname, user=info.user, host=info.host, port=info.port, hostaddr=info.hostaddr
    )


def _libpq_environment(dsn: SecretStr) -> dict[str, str]:
    # Match the guard's libpq defaults (including service and passfile settings).
    # Explicit DSN options override them. Credentials stay out of tool arguments.
    environment = os.environ.copy()
    names = {
        "host": "PGHOST",
        "hostaddr": "PGHOSTADDR",
        "port": "PGPORT",
        "dbname": "PGDATABASE",
        "user": "PGUSER",
        "password": "PGPASSWORD",
        "passfile": "PGPASSFILE",
        "service": "PGSERVICE",
        "sslmode": "PGSSLMODE",
        "sslcert": "PGSSLCERT",
        "sslkey": "PGSSLKEY",
        "sslrootcert": "PGSSLROOTCERT",
        "sslcrl": "PGSSLCRL",
        "sslcrldir": "PGSSLCRLDIR",
        "sslpassword": "PGSSLPASSWORD",
        "channel_binding": "PGCHANNELBINDING",
        "gssencmode": "PGGSSENCMODE",
        "target_session_attrs": "PGTARGETSESSIONATTRS",
        "options": "PGOPTIONS",
        "connect_timeout": "PGCONNECT_TIMEOUT",
        "application_name": "PGAPPNAME",
    }
    parameters = conninfo_to_dict(dsn.get_secret_value())
    for key, value in parameters.items():
        if key not in names:
            raise ValueError("This libpq setting is not supported by offline recovery.")
        if value is not None:
            environment[names[key]] = str(value)
    environment["PGAPPNAME"] = "regimex-offline-recovery"
    environment["PGCONNECT_TIMEOUT"] = "5"
    return environment


def _run_tool(
    command: list[str],
    dsn: SecretStr | None = None,
    *,
    deadline: float,
    output: Path | None = None,
    stdout: BinaryIO | None = None,
    output_limit: int,
) -> None:
    check_deadline(deadline)
    # Diagnostics can contain connection details and do not belong in the archive.
    with subprocess.Popen(
        command,
        env=_libpq_environment(dsn) if dsn is not None else None,
        stdout=subprocess.DEVNULL if stdout is None else stdout,
        stdin=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as process:

        def within_output_limit() -> None:
            size = output.stat().st_size if output is not None else 0
            if stdout is not None:
                size += os.fstat(stdout.fileno()).st_size
            if size > output_limit:
                raise ValueError("A PostgreSQL recovery output exceeds its byte limit.")

        try:
            with child_exit_waiter(process) as wait:
                while not child_finished(process):
                    check_deadline(deadline)
                    within_output_limit()
                    wait(max(0, min(0.05, deadline - time.monotonic())))
        finally:
            # A tool wrapper can exit before a child that still owns archive files.
            stop_child_group(process)
        check_deadline(deadline)
        if process.returncode:
            raise RuntimeError(
                f"{Path(command[0]).name} exited with status {process.returncode} "
                "during offline recovery."
            )
        within_output_limit()


def _server_version(connection: Connection) -> str:
    row = connection.execute("SHOW server_version").fetchone()
    if row is None or not isinstance(row[0], str):
        raise ValueError("The PostgreSQL server did not report its version.")
    return row[0]


def dump_snapshot(
    connection: Connection,
    database_dsn: SecretStr,
    schema: str,
    snapshot: str,
    dump: Path,
    *,
    tools: PostgresTools,
    limits: RecoveryLimits,
    deadline: float,
) -> tuple[str, str]:
    version = _server_version(connection)
    tool_version = _tool_version(tools.pg_dump, deadline=deadline)
    if _postgres_major(version) != _postgres_major(tool_version):
        raise ValueError("Offline backup requires a pg_dump matching the server major version.")
    _run_tool(
        [
            str(tools.pg_dump),
            "--format=custom",
            "--no-password",
            "--no-owner",
            "--no-privileges",
            "--schema=" + schema,
            "--snapshot=" + snapshot,
            "--dbname=" + _tool_database(connection),
            "--file=" + str(dump),
        ],
        database_dsn,
        deadline=deadline,
        output_limit=limits.max_dump_bytes,
        output=dump,
    )
    return version, tool_version


def _contents(
    dump: Path, dsn: SecretStr, tools: PostgresTools, *, deadline: float, limit: int
) -> list[str]:
    with tempfile.TemporaryFile() as output:
        _run_tool(
            [str(tools.pg_restore), "--list", str(dump)],
            dsn,
            stdout=output,
            deadline=deadline,
            output_limit=limit,
        )
        output.seek(0)
        return output.read().decode("utf-8").splitlines(keepends=True)


def check_restore_target(
    connection: Connection,
    dsn: SecretStr,
    tools: PostgresTools,
    manifest: BackupManifest,
    *,
    deadline: float,
    metadata_limit: int,
) -> None:
    major = _postgres_major(manifest.postgres_version)
    if (
        _postgres_major(_server_version(connection)) != major
        or _postgres_major(manifest.dump_tool_version) != major
        or any(
            _postgres_major(_tool_version(tool, deadline=deadline)) != major
            for tool in (tools.pg_dump, tools.pg_restore)
        )
    ):
        raise ValueError("Offline restore requires matching PostgreSQL server and tool majors.")
    # A schema-only dump omits large objects. Its TOC covers the other dumpable
    # objects, including types without a relation, such as collations and casts.
    if connection.execute("SELECT 1 FROM pg_catalog.pg_largeobject_metadata LIMIT 1").fetchone():
        raise ValueError("Restore requires an empty database without existing large objects.")
    with tempfile.TemporaryDirectory(prefix="regimex-restore-schema-") as temporary:
        dump = Path(temporary) / "target.dump"
        dump.touch(mode=0o600)
        _run_tool(
            [
                str(tools.pg_dump),
                "--format=custom",
                "--no-password",
                "--schema-only",
                "--dbname=" + _tool_database(connection),
                "--file=" + str(dump),
            ],
            dsn,
            deadline=deadline,
            output=dump,
            output_limit=metadata_limit,
        )
        toc = _contents(dump, dsn, tools, deadline=deadline, limit=metadata_limit)
        if any(line.strip() and not line.startswith(";") for line in toc):
            raise ValueError("Restore requires an empty database without existing objects.")


def _filtered_contents(lines: list[str], schema: str) -> bytes:
    # A new database already has public. Exclude only its CREATE and the ready
    # row. The schema name is validated before it enters the TOC pattern.
    schema = archive_schema(schema)
    kept = []
    excluded_guard = 0
    for line in lines:
        if schema == "public" and re.match(r"^[0-9]+; [0-9]+ [0-9]+ SCHEMA - public ", line):
            continue
        if re.match(
            r"^[0-9]+; [0-9]+ [0-9]+ TABLE DATA " + schema + r" regimex_restore_state ",
            line,
        ):
            excluded_guard += 1
            continue
        kept.append(line)
    if excluded_guard != 1:
        raise ValueError("The archive does not contain exactly one restore-guard data entry.")
    return "".join(kept).encode()


def restore_closed_archive(
    connection: Connection,
    target_dsn: SecretStr,
    schema: str,
    dump: Path,
    *,
    tools: PostgresTools,
    limits: RecoveryLimits,
    deadline: float,
) -> None:
    command = [
        str(tools.pg_restore),
        "--no-password",
        "--no-owner",
        "--no-privileges",
        "--single-transaction",
        "--exit-on-error",
        "--dbname=" + _tool_database(connection),
    ]
    lines = _contents(dump, target_dsn, tools, deadline=deadline, limit=limits.max_manifest_bytes)
    with tempfile.TemporaryDirectory(prefix="regimex-restore-toc-") as temporary:
        toc = Path(temporary) / "restore.list"
        write_new_file(toc, _filtered_contents(lines, schema))
        command.append("--use-list=" + str(toc))
        _run_tool(
            [*command, str(dump)],
            target_dsn,
            deadline=deadline,
            output_limit=limits.max_dump_bytes,
        )
