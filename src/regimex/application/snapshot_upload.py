"""Export validation at the upload boundary."""

from dataclasses import dataclass
from typing import final

from regimex.exports import ExportV2, parse_snapshot_upload


@final
@dataclass(frozen=True, slots=True, init=False)
class SnapshotUpload:
    """Only original JSON bytes can construct a checked upload."""

    export: ExportV2
    canonical_bytes: bytes

    def __init__(self, body: bytes) -> None:
        export, canonical_bytes = parse_snapshot_upload(body)
        object.__setattr__(self, "export", export)
        object.__setattr__(self, "canonical_bytes", canonical_bytes)
