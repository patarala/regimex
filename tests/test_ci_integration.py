"""Exercise the integration gate without installing dependencies or starting services."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci/check.sh"
pytestmark = pytest.mark.skipif(os.name != "posix", reason="the CI entry point uses POSIX sh")


@pytest.mark.parametrize("failure", ["mypy", "queue-test", "service", "ml", "playwright", None])
def test_parallel_checks_gate_the_full_suite(tmp_path: Path, failure: str | None) -> None:
    for command in ("uv", "npm", "node"):
        stub = tmp_path / command
        stub.write_text(
            r"""#!/bin/sh
printf '%s\n' "$*" >> "$CALLS"
case " $* " in
    *" $FAIL_CHECK "*) exit 7 ;;
esac
"""
        )
        stub.chmod(0o700)

    calls = tmp_path / "calls"
    result = subprocess.run(
        ["sh", str(SCRIPT), "integration"],
        env={
            "HOME": str(tmp_path),
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "CALLS": str(calls),
            "FAIL_CHECK": failure or "none",
            "PGDUMP_BIN": "true",
            "PGRESTORE_BIN": "true",
            "REGIMEX_TEST_DATABASE_DSN": "unused",
            "REGIMEX_TEST_INSTALL_CHROMIUM": "1",
            "REGIMEX_TEST_WORKERS": "auto",
        },
        timeout=10,
    )
    commands = calls.read_text()
    assert "mypy" in commands
    assert "queue-test" in commands
    assert commands.count("playwright install --with-deps --no-shell chromium") == 1
    if failure:
        assert failure in commands
        assert result.returncode != 0
        assert "run_storage_tests.py" not in commands
    else:
        assert result.returncode == 0
        assert commands.count("--collect-only") == 3
        assert "run_storage_tests.py" in commands
