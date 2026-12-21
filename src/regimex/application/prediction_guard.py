"""Detect accidental backend mutations of a supervisor-verified snapshot."""

from collections.abc import Iterator
from contextlib import contextmanager
from itertools import chain
from operator import attrgetter, is_

from regimex.canonical_json import json_fragment
from regimex.exports import ExportObservation, ExportV2
from regimex.model_contracts import ObservationInputs

_fields = attrgetter(*ExportObservation.model_fields)


def _metadata(export: ExportV2, inputs: ObservationInputs) -> bytes:
    # The grouped views share the export's time grid, instruments and nested
    # units. Sequence identifiers are created during grouping and live separately.
    return json_fragment(
        (
            export.model_dump(exclude={"observations"}, warnings="error"),
            tuple(item.model_dump(warnings="error") for item in inputs.info),
        )
    )


@contextmanager
def guard_verified_inputs(export: ExportV2, inputs: ObservationInputs) -> Iterator[None]:
    """Check that the worker's verified rows and their grouping survive prediction.

    The supervisor checked the content digest. The child checked the exact
    object bytes before decoding these rows. Each field is an immutable JSON
    scalar, so retaining its reference distinguishes even True from 1 and
    negative zero from zero without serializing every observation again.
    """
    metadata = _metadata(export, inputs)
    groups = inputs.observations
    instruments = inputs.instruments
    grids = inputs.time_grids
    fields = tuple(map(_fields, export.observations))
    yield
    try:
        unchanged = (
            inputs.observations is groups
            and inputs.instruments is instruments
            and inputs.time_grids is grids
            and _metadata(export, inputs) == metadata
            and all(
                map(
                    is_,
                    chain.from_iterable(fields),
                    chain.from_iterable(map(_fields, export.observations)),
                    strict=True,
                )
            )
        )
    except AttributeError, TypeError, ValueError:
        unchanged = False
    if not unchanged:
        raise ValueError("the predictor modified the input snapshot")
