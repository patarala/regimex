"""Regression cases for selecting the jobs that gate a pull request or release."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci/select_checks.py"
ALL = {"python", "integration", "container", "proofs", "workflows"}


@pytest.mark.parametrize(
    ("paths", "jobs"),
    [
        (["docs/usage.md", "README.md"], set()),
        (["proofs/Bounds.lean"], {"proofs"}),
        (["src/regimex/market.py", "docs/api.md"], {"python", "integration", "container"}),
        (["scripts/check.py", "tests/test_market.py"], {"python", "integration"}),
        (["deploy/init-db.sh"], {"python", "integration", "container"}),
        (["uv.lock"], {"python", "integration", "container"}),
        (["scripts/ci/check.sh"], ALL),
        ([".github/workflows/release.yml"], ALL),
    ],
)
def test_selected_checks_cover_all_changed_inputs(paths: list[str], jobs: set[str]) -> None:
    assert runpy.run_path(str(SCRIPT))["checks_for"](paths) == jobs


@pytest.mark.parametrize(
    ("options", "jobs"),
    [
        (["quick"], {"python", "workflows"}),
        (["full"], ALL),
        (["changed", "--base", "0" * 40], ALL),
    ],
)
def test_explicit_modes_and_missing_diff_base(options: list[str], jobs: set[str]) -> None:
    output = subprocess.check_output([sys.executable, SCRIPT, *options], text=True)
    enabled = {k for line in output.splitlines() for k, v in [line.split("=")] if v == "true"}
    assert enabled == jobs


def test_documentation_checks_links_as_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("markdown_it")
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / ".gitignore").write_text("local.md\n")
    (tmp_path / "local.md").write_text("# Local only\n")
    (tmp_path / "guide (draft).md").write_text("# First **heading**\n\n## Again\n\n## Again\n")
    (tmp_path / "README.md").write_text(
        "# Home\n\n"
        "See [details][guide] and [again](<guide (draft).md#again-1>).\n\n"
        "[guide]: <guide (draft).md#first-heading>\n\n"
        "`[sample](unavailable.md)`\n\n```md\n[example](absent.md)\n```\n\n"
        "[wrong heading](<guide (draft).md#missing>) and [local](local.md)\n"
    )
    check = runpy.run_path(str(SCRIPT.with_name("check_docs.py")))["check"]
    assert check(tmp_path) == 1
    failures = capsys.readouterr().err.splitlines()
    assert len(failures) == 2
    assert "missing" in failures[0] and "local.md" in failures[1]
