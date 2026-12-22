"""Verified worker output used for transactional publication."""

from dataclasses import dataclass, field

from regimex.analysis_result import AnalysisResult
from regimex.contracts import MAX_INPUT_BYTES
from regimex.storage import json_bytes


@dataclass(frozen=True, slots=True)
class ComputedResultDocument:
    """Canonical output of the current analysis worker, ready for publication."""

    payload: bytes = field(repr=False)
    result: AnalysisResult = field(init=False, repr=False)
    resource_identity: bytes = field(init=False)

    def __post_init__(self) -> None:
        if type(self.payload) is not bytes:
            raise TypeError("computed analysis result must be immutable bytes")
        if len(self.payload) > MAX_INPUT_BYTES:
            raise ValueError("analysis result exceeds the 16 MiB result limit")
        result = AnalysisResult.model_validate_json(self.payload)
        if result.statistics_version is None:
            raise ValueError("computed analysis result requires a statistics_version")
        # Exact byte equality also rules out duplicate fields, alternate numeric
        # spellings and values filled from defaults in a malformed child response.
        document = result.model_dump(mode="json")
        if json_bytes(document) != self.payload:
            raise ValueError("computed analysis result differs from its canonical representation")
        # Publication compares this immutable projection with the fenced operation.
        # It stays bound to the same bytes if the in-memory model is subsequently modified.
        keys = ("analysis_id", "snapshot_id", "snapshot_sha256", "source", "model")
        object.__setattr__(
            self, "resource_identity", json_bytes({key: document[key] for key in keys})
        )
        object.__setattr__(self, "result", result)
