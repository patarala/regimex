"""Locate a materialized file in the completed computation's private workspace."""

from pathlib import Path
from typing import Literal

from pydantic import JsonValue


def private_computation_file(
    root: Path, value: JsonValue, *, directory: Literal["input", "output"]
) -> Path:
    if not isinstance(value, str):
        raise ValueError("A computation file requires a relative path.")
    relative = Path(value)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("A computation file must be inside the private scratch directory.")
    # Offline callers can pass an earlier computation's files anywhere in their workspace.
    if directory == "output" and relative.parts[0] != "output":
        raise ValueError("A computation result must be inside its output directory.")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("A private computation path cannot contain a symbolic link.")
    if not path.is_file():
        raise ValueError("A computation input or output must be a regular file.")
    return path
