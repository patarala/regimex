"""Decode JSON records whose exact bytes are retained as evidence."""

import json
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic import BaseModel


class DuplicateJSONField(ValueError):
    """Two members share a key in the same JSON object."""


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise DuplicateJSONField("Duplicate JSON field")
    return fields


def _finite_number(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("Invalid JSON number outside the finite range")
    return number


def _read_json(data: bytes, object_pairs_hook: Callable[[list[tuple[str, Any]]], Any]) -> Any:
    try:
        return json.loads(
            data,
            object_pairs_hook=object_pairs_hook,
            parse_float=_finite_number,
            parse_constant=_finite_number,
        )
    except RecursionError:
        raise ValueError("JSON exceeds the supported nesting depth") from None


def decode_json(data: bytes) -> Any:
    return _read_json(data, _unique_fields)


def check_json(data: bytes) -> None:
    """Scan original numbers and keys without retaining a second tree of objects."""

    def discard_object(pairs: list[tuple[str, Any]]) -> None:
        _unique_fields(pairs)

    _read_json(data, discard_object)


def parse_record[T: BaseModel](data: bytes, model: type[T]) -> T:
    """Check all original keys and numbers before strict JSON validation."""
    check_json(data)
    # Strict UUIDs and tuples accept their JSON representation but reject
    # the corresponding strings and lists in an already decoded dictionary.
    return model.model_validate_json(data)
