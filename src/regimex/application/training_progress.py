"""Relay measured training history from the compute child to its claimed attempt."""

import logging
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from typing import BinaryIO
from uuid import UUID

from pydantic import JsonValue, TypeAdapter

from regimex.admin_contracts import MAX_PROGRESS_POINTS, progress_measurement
from regimex.service_contracts import ServiceError, StaleAttempt
from regimex.storage import json_bytes, open_binary_input

PROGRESS_FILENAME = "training-progress.jsonl"
_ROW = TypeAdapter(dict[str, JsonValue])
_POLL_SECONDS = 1.0
_RETRY_SECONDS = 5.0
_FINAL_DRAIN_SECONDS = 2.0
_BATCH_SIZE = 256
_MAX_LINE_BYTES = 4096
_LOG = logging.getLogger("regimex.training")


@contextmanager
def record_training_progress(root: Path) -> Iterator[Callable[[dict[str, JsonValue]], None]]:
    stream: BinaryIO | None = None
    disabled = False
    written = 0

    def record(row: dict[str, JsonValue]) -> None:
        nonlocal stream, disabled, written
        if disabled or written >= MAX_PROGRESS_POINTS:
            return
        try:
            data = json_bytes(progress_measurement(row))
            if len(data) > _MAX_LINE_BYTES:
                return
            if stream is None:
                stream = (root / PROGRESS_FILENAME).open("xb", buffering=0)
            if stream.write(data) != len(data):
                disabled = True
            else:
                written += 1
        except ValueError, TypeError:
            return
        except OSError:
            # The model and its final history can still be saved if live reporting fails.
            disabled = True

    try:
        yield record
    finally:
        if stream is not None:
            with suppress(OSError):
                stream.close()


def _read_batch(path: Path, offset: int) -> tuple[list[dict[str, JsonValue]], int]:
    try:
        stream = open_binary_input(path)
    except FileNotFoundError:
        return [], offset
    with stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size < offset:
            raise ValueError("Training progress must be an append-only regular file.")
        stream.seek(offset)
        rows = []
        for _ in range(_BATCH_SIZE):
            line = stream.readline(_MAX_LINE_BYTES + 1)
            if len(line) > _MAX_LINE_BYTES:
                raise ValueError("Training progress row exceeds its size limit.")
            if not line.endswith(b"\n"):
                break
            rows.append(_ROW.validate_json(line, strict=True))
            offset += len(line)
        return rows, offset


@contextmanager
def relay_training_progress(
    root: Path,
    run_id: UUID,
    append: Callable[[int, list[dict[str, JsonValue]]], None],
    *,
    checkpoint: Callable[[], None] | None = None,
) -> Iterator[None]:
    import psycopg

    # Keep the supervisor's cancellation, deadline and scratch checks independent
    # of database I/O. The append transaction is bounded and fenced by the worker.
    stop = Event()

    def relay() -> None:
        path = root / PROGRESS_FILENAME
        offset, end, next_cursor = 0, 0, 1
        rows: list[dict[str, JsonValue]] = []
        delay = _POLL_SECONDS
        drain_until = None
        while True:
            # A fast fit can leave several batches before its first poll. Flush complete
            # rows, limiting how long a busy database can delay retiring the attempt.
            if stop.wait(delay) and drain_until is None:
                drain_until = monotonic() + _FINAL_DRAIN_SECONDS
            if drain_until is not None and monotonic() >= drain_until:
                return
            try:
                if checkpoint is not None:
                    try:
                        checkpoint()
                    except OSError, ValueError:
                        _LOG.warning("Could not read the training checkpoint for run %s", run_id)
                if not rows:
                    rows, end = _read_batch(path, offset)
                if rows:
                    append(next_cursor, rows)
                    # Keep the exact batch until its transaction is acknowledged.
                    next_cursor += len(rows)
                    offset = end
                delay = 0 if len(rows) == _BATCH_SIZE else _POLL_SECONDS
                rows = []
            except psycopg.OperationalError, psycopg.InterfaceError:
                if delay != _RETRY_SECONDS:
                    _LOG.warning("Live training metrics temporarily unavailable for run %s", run_id)
                delay = _RETRY_SECONDS
                if drain_until is not None:
                    # stop is already set, so Event.wait() would spin on a down database.
                    # Retry a lost acknowledgement with the same cursor within the drain budget.
                    sleep(min(0.1, max(0, drain_until - monotonic())))
                    continue
            except StaleAttempt:
                return
            except OSError, ValueError, psycopg.Error, ServiceError:
                _LOG.warning("Stopped relaying live training metrics for run %s", run_id)
                return
            if drain_until is not None and (delay != 0 or monotonic() >= drain_until):
                return

    thread = Thread(target=relay, name="regimex-training-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
