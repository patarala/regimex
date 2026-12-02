"""The cross-node deployment check must fail on ambiguous evidence."""

from __future__ import annotations

import argparse
from email.message import Message
from http.client import HTTPResponse
from io import BytesIO
from typing import cast
from unittest.mock import Mock

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("psycopg")
from support.cluster_smoke import address, response_body


@pytest.mark.parametrize("value", ["host:0", "host:443#fragment", "user@host:443", "host:443/"])
def test_replica_addresses_require_one_socket(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        address(value)


def test_partial_or_misdirected_attachment_cannot_pass_cross_node_check() -> None:
    headers = Message()
    headers["Content-Type"] = "text/html"
    headers["Content-Disposition"] = 'attachment; filename="regimex-analysis-job.html"'
    response = Mock(status=200, headers=headers, length=40, read=BytesIO(b"short").read)
    with pytest.raises(RuntimeError, match="another analysis"):
        response_body(cast(HTTPResponse, response), "/api/v1/analyses/other/report")
    with pytest.raises(RuntimeError, match="Incomplete"):
        response_body(cast(HTTPResponse, response), "/api/v1/analyses/job/report")
