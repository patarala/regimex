"""Export validation at the upload boundary."""

from dataclasses import dataclass
from typing import final

from regimex.exports import ExportV2, parse_export_v2


@final
@dataclass(frozen=True, slots=True, init=False)
class SnapshotUpload:
    """Only original JSON bytes can construct a checked upload."""

    export: ExportV2

    def __init__(self, body: bytes) -> None:
        object.__setattr__(self, "export", parse_export_v2(body))
