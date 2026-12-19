"""Check deferred imports in offline commands without opening their datasets."""

import ast
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import pytest


def test_scripts_import_existing_package_symbols() -> None:
    for dependency in ("torch", "sklearn", "plotly", "fastapi", "psycopg", "boto3"):
        pytest.importorskip(dependency)

    missing = []
    root = Path(__file__).parents[1]
    for path in sorted((root / "scripts").rglob("*.py")):
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.split(".")[0] != "regimex":
                continue
            module = import_module(node.module)
            for name in node.names:
                if hasattr(module, name.name):
                    continue
                qualified = f"{node.module}.{name.name}"
                if hasattr(module, "__path__") and find_spec(qualified) is not None:
                    continue
                missing.append(f"{path.relative_to(root)}:{node.lineno} {qualified}")
    assert not missing, "\n".join(missing)
