"""Exercise the integration gate without installing dependencies or starting services."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci/check.sh"
pytestmark = pytest.mark.skipif(os.name != "posix", reason="the CI entry point uses POSIX sh")


def run_checks(tmp_path: Path, *args: str, failure: str | None = None) -> tuple[int, str]:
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
        ["sh", str(SCRIPT), *args],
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
    return result.returncode, calls.read_text() if calls.exists() else ""


@pytest.mark.parametrize("failure", ["mypy", "queue-test", "service", "ml", "playwright", None])
def test_parallel_checks_gate_the_full_suite(tmp_path: Path, failure: str | None) -> None:
    code, commands = run_checks(tmp_path, "integration", failure=failure)
    assert "mypy" in commands
    assert "queue-test" in commands
    assert commands.count("playwright install --with-deps --no-shell chromium") == 1
    if failure:
        assert failure in commands
        assert code != 0
        assert "run_storage_tests.py" not in commands
    else:
        assert code == 0
        assert commands.count("--collect-only") == 3
        assert "run_storage_tests.py" in commands
        assert "tests/browser" not in commands


@pytest.mark.parametrize("suite", ["browser", "backend"])
def test_ci_uses_complementary_directories_with_real_storage(tmp_path: Path, suite: str) -> None:
    code, commands = run_checks(tmp_path, suite)
    assert code == 0
    (run,) = [line for line in commands.splitlines() if "run_storage_tests.py" in line]
    assert "--tls -- python -m pytest" in run
    assert "--dist loadfile" in run
    if suite == "browser":
        assert run.endswith(" tests/browser")
        assert "playwright install" in commands and "build.mjs" in commands
        assert "mypy" not in commands and "--collect-only" not in commands
    else:
        assert run.endswith(" --ignore=tests/browser")
        assert "playwright install" not in commands and "build.mjs" not in commands
        assert "mypy" in commands and commands.count("--collect-only") == 3


@pytest.mark.parametrize(
    ("suite", "failure"),
    [("browser", "playwright"), ("browser", "ci"), ("backend", "mypy")],
)
def test_ci_cannot_pass_after_a_failed_prerequisite(
    tmp_path: Path, suite: str, failure: str
) -> None:
    code, commands = run_checks(tmp_path, suite, failure=failure)
    assert code != 0 and "run_storage_tests.py" not in commands


def test_targeting_a_test_cannot_change_a_full_ci_partition(tmp_path: Path) -> None:
    code, commands = run_checks(tmp_path, "backend", "tests/test_api.py")
    assert code == 2 and not commands
