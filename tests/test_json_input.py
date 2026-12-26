"""Contract checks shared by HTTP bodies, model metadata and files."""

from uuid import UUID

import pytest

from regimex.contracts import StrictModel
from regimex.json_input import DuplicateJSONField, check_json, decode_json, parse_record


class Batch(StrictModel):
    ids: tuple[UUID, ...]
    metrics: tuple[dict[str, float], ...]


def test_typed_input_uses_json_rules_and_preserves_numbers() -> None:
    data = (
        b'{"ids":["00000000-0000-0000-0000-000000000003"],"metrics":[{"loss":0.0123456789012345}]}'
    )
    batch = parse_record(data, Batch)
    assert batch.ids == (UUID(int=3),)
    assert batch.metrics == ({"loss": 0.0123456789012345},)


@pytest.mark.parametrize(
    ("measurements", "error"),
    [
        (b'{"loss":1,"lo\\u0073s":2}', DuplicateJSONField),
        (b'{"loss":1e999}', ValueError),
        (b'{"loss":NaN}', ValueError),
    ],
)
def test_all_decoders_reject_ambiguous_nested_records(
    measurements: bytes, error: type[ValueError]
) -> None:
    data = b'{"ids":[],"metrics":[' + measurements + b"]}"
    with pytest.raises(error):
        parse_record(data, Batch)
    with pytest.raises(error):
        check_json(data)
    with pytest.raises(error):
        decode_json(data)
