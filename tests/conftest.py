"""Support isolated database fixtures and optional parallel test runs."""

from typing import Any

import pytest
from support.postgres import postgres as postgres
from support.postgres import s3_coordinator as s3_coordinator


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: Any) -> None:
    # Each worker collects the whole suite, even when it runs only part of a file.
    node.workerinput["regimex_whole_files"] = node.config.getoption("dist") == "loadfile"
