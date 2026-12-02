"""Decode JSON records whose exact bytes are retained as evidence."""

import json
import math
from typing import Any


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _finite_number(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("Invalid JSON number outside the finite range")
    return number


def decode_json(data: bytes) -> Any:
    try:
        return json.loads(
            data,
            object_pairs_hook=_unique_fields,
            parse_float=_finite_number,
            parse_constant=_finite_number,
        )
    except RecursionError:
        raise ValueError("JSON exceeds the supported nesting depth") from None
