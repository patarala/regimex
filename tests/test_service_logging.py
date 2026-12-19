"""Structured logging through the standard handler and exception boundary."""

import io
import json
import logging

import pytest
from pydantic import SecretStr

from regimex.service_logging import RedactingJSONFormatter, service_logging
from regimex.service_settings import ServiceSettings


@pytest.mark.parametrize(
    "message",
    [
        "postgresql://account:prefix@HIDDEN_VALUE@db.example.org/regimex",
        "headers={'api_key': 'HIDDEN_VALUE', 'public': 'yes'}",
        "url=https://example.org/callback?access_token=HIDDEN_VALUE&state=public",
        'client_secret="prefix HIDDEN_VALUE"',
        "Authorization: Bearer HIDDEN_VALUE",
        "bAsIc\tHIDDEN_VALUE",
        "BEARER\u2003HIDDEN_VALUE",
        "token='HIDDEN_VALUE'",
        "password='several words HIDDEN_VALUE",
        "X-CSRF-Token: HIDDEN_VALUE",
        "request contained rgx_HIDDEN_VALUE",
        "rejected rgxs_HIDDEN_VALUE in login",
        "__Host-regimex_session=HIDDEN_VALUE",
    ],
)
def test_log_masks_sensitive_values_in_messages_and_allowed_fields(message: str) -> None:
    record = logging.LogRecord("example", logging.INFO, __file__, 1, "%s", (message,), None)
    record.action = message
    result = RedactingJSONFormatter(()).format(record)
    assert "HIDDEN_VALUE" not in result
    data = json.loads(result)
    assert "[redacted]" in data["message"] and data["action"] == data["message"]


def test_broken_log_format_does_not_send_raw_arguments_to_the_handler(
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(RedactingJSONFormatter(()))
    logger = logging.Logger("regimex.worker", logging.INFO)
    logger.addHandler(handler)
    logger.error("Storage returned %d bytes", "private-argument")
    assert capsys.readouterr().err == ""
    data = json.loads(output.getvalue())
    assert "private-argument" not in data["message"]
    assert data["level"] == "ERROR"


@pytest.mark.parametrize(
    ("message", "secrets"),
    [
        ("abcXYZrgx_token", ("abcXYZrgx_token",)),
        ("rgx_left_PRIVATE_right", ("PRIVATE",)),
        ("abcXYZdef", ("abcXYZ", "XYZdef")),
        ("abcabcabc", ("abcabc",)),
    ],
)
def test_log_masks_overlapping_secrets(message: str, secrets: tuple[str, ...]) -> None:
    record = logging.LogRecord("example", logging.INFO, __file__, 1, "%s", (message,), None)
    assert json.loads(RedactingJSONFormatter(secrets).format(record))["message"] == "[redacted]"


def test_broken_log_stream_emits_only_a_safe_diagnostic(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class BrokenOutput(io.StringIO):
        def write(self, text: str, /) -> int:
            raise OSError("private-storage-path")

    with service_logging(ServiceSettings(database_dsn=SecretStr("dbname=fixture"))):
        handler = logging.getLogger().handlers[0]
        assert isinstance(handler, logging.StreamHandler)
        handler.setStream(BrokenOutput())
        logging.getLogger("regimex.worker").error("failed %s", "private-argument")

    output = capsys.readouterr().err
    assert "private" not in output
    assert json.loads(output) == {"level": "ERROR", "message": "Could not write a log record."}


def test_long_identifier_before_a_url_preserves_the_public_message() -> None:
    record = logging.LogRecord(
        "regimex.http", logging.INFO, __file__, 1, "%s https://public.example/", ("a" * 8000,), None
    )
    line = json.loads(RedactingJSONFormatter(()).format(record))
    assert line["message"] == "a" * 4096


@pytest.mark.parametrize("exc_info", [False, None, True])
def test_successful_job_logging_without_an_exception(
    exc_info: bool | None, capsys: pytest.CaptureFixture[str]
) -> None:
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(RedactingJSONFormatter(("private-worker-identity",)))
    logger = logging.Logger("procrastinate.worker.maintenance", logging.INFO)
    logger.addHandler(handler)

    # Procrastinate supplies exc_info=False when a job completes successfully.
    logger.log(
        logging.INFO,
        "Job %s ended with status: Success; token=%s",
        "regimex.recover[1]",
        "private-job-token",
        exc_info=exc_info,
        extra={
            "action": "job_success",
            "worker_id": "private-worker-identity",
            "task_kwargs": {"payload": "private-job-payload"},
        },
    )

    captured = capsys.readouterr()
    assert captured.err == ""
    lines = output.getvalue().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["message"] == (
        "Job regimex.recover[1] ended with status: Success; token=[redacted]"
    )
    assert record["level"] == "INFO"
    assert record["action"] == "job_success"
    assert record["worker_id"] == "[redacted]"
    assert "exception_type" not in record
    assert "task_kwargs" not in record
    assert "private-" not in lines[0]


def test_failed_job_logging_preserves_exception_type_without_payload(
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(RedactingJSONFormatter(()))
    logger = logging.Logger("procrastinate.worker.maintenance", logging.INFO)
    logger.addHandler(handler)

    try:
        raise ValueError("private-exception-payload")
    except ValueError:
        logger.exception(
            "Job failed: Authorization: Bearer %s",
            "private-job-token",
            extra={"action": "job_error", "payload": "private-job-payload"},
        )

    captured = capsys.readouterr()
    assert captured.err == ""
    lines = output.getvalue().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["message"] == "Job failed: Authorization: [redacted]"
    assert record["exception_type"] == "ValueError"
    assert record["action"] == "job_error"
    assert record["level"] == "ERROR"
    assert "private-" not in lines[0]
    assert "Traceback" not in lines[0]
