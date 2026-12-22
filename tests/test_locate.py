"""Resolve the registered entry points without running a user operation."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def locate(tmp_path: Path, *query: str, expected: int = 0) -> str:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "locate.py"), *query],
        cwd=tmp_path,
        env={
            **os.environ,
            "REGIMEX_DATABASE_DSN_FILE": str(tmp_path / "do-not-read"),
            "REGIMEX_OBJECT_ROOT": str(tmp_path / "objects"),
            "REGIMEX_WORK_ROOT": str(tmp_path / "work"),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == expected, result.stderr
    assert not list(tmp_path.iterdir())
    return result.stdout + result.stderr


def test_nested_command_finds_the_callback_without_calling_it(tmp_path: Path) -> None:
    output = locate(tmp_path, "regimex", "service", "connections", "key-create")
    assert "regimex service connections key-create" in output
    match = re.search(r"src/regimex/integration_cli.py:(\d+)", output)
    assert match
    lines = (ROOT / "src/regimex/integration_cli.py").read_text().splitlines()
    assert '@connections.command("key-create")' in lines[int(match[1]) - 1]


def test_miss_never_runs_the_nearest_command(tmp_path: Path) -> None:
    output = locate(tmp_path, "regimex", "service", "restor", expected=2)
    assert "restore" in output
    assert "Traceback" not in output


def test_locate_model_without_loading_weights(tmp_path: Path) -> None:
    output = locate(tmp_path, "model", "routed-experts")
    assert "src/regimex/model_registry.py:" in output
    assert "src/regimex/backends/routed_experts.py:" in output


def test_delegated_request_and_query_use_the_registered_handler(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    path = "/api/v1/integration/analyses/00000000-0000-0000-0000-000000000001/result"
    output = locate(tmp_path, "GET", path + "?hint=private")
    assert "GET /api/v1/integration/analyses/{analysis_id}/result" in output
    assert "src/regimex/api.py:" in output
    assert "src/regimex/application/service.py:" in output
    assert "AnalysisService.read_result" in output
    assert "private" not in output


@pytest.mark.parametrize(
    ("method", "path", "handler"),
    [
        ("GET", "model-versions/resolve", "AnalysisService.get_model"),
        ("POST", "models/publish", "AdminService.submit_publication"),
    ],
)
def test_model_version_queries_locate_the_handler_without_printing_the_id(
    tmp_path: Path, method: str, path: str, handler: str
) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    output = locate(tmp_path, method, f"/api/v1/{path}?model_version_id=desk%2FA%2BB")
    assert f"{method} /api/v1/{path} " in output
    assert handler in output and "desk" not in output


def test_http_method_filters_routes_on_the_same_path(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    output = locate(tmp_path, "post", "/api/v1/analyses")
    assert "POST /api/v1/analyses" in output
    assert "GET /api/v1/analyses" not in output
    assert "AnalysisService.accept_analysis" in output


@pytest.mark.parametrize("template", ["/training/{run_id}", "/connections/{integration_id}"])
def test_workspace_template_accepts_implicit_uuid(tmp_path: Path, template: str) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("psycopg")
    output = locate(tmp_path, "GET", template)
    assert "GET " + template.replace("}", ":uuid}") in output
    assert "src/regimex/web/__init__.py:" in output
