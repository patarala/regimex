"""Immutable offline analysis report metadata, with no visualization imports."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Literal, get_args
from uuid import UUID

from pydantic import AwareDatetime, Field, JsonValue

from regimex.contracts import Identifier, StrictModel
from regimex.exports import SourceIdentity
from regimex.infrastructure.object_store import ObjectInfo
from regimex.operations import ResolvedModel, Sha256

if TYPE_CHECKING:
    from regimex.service_contracts import AnalysisSummary

MAX_REPORT_BYTES = 16 * 1024 * 1024
REPORT_RENDERER_VERSION: Literal["analysis-html/3.16"] = "analysis-html/3.16"
SavedReportRenderer = Literal[
    "analysis-html/3.0",
    "analysis-html/3.1",
    "analysis-html/3.2",
    "analysis-html/3.3",
    "analysis-html/3.4",
    "analysis-html/3.5",
    "analysis-html/3.6",
    "analysis-html/3.7",
    "analysis-html/3.8",
    "analysis-html/3.9",
    "analysis-html/3.10",
    "analysis-html/3.11",
    "analysis-html/3.12",
    "analysis-html/3.13",
    "analysis-html/3.14",
    "analysis-html/3.15",
    "analysis-html/3.16",
]
SAVED_REPORT_RENDERERS: tuple[str, ...] = get_args(SavedReportRenderer)


class AnalysisReportRecord(StrictModel):
    analysis_id: UUID
    owner_id: Identifier
    snapshot_id: UUID
    snapshot_sha256: Sha256
    source: SourceIdentity
    model: ResolvedModel
    result_sha256: Sha256
    renderer_version: SavedReportRenderer = REPORT_RENDERER_VERSION
    plotly_version: Annotated[str, Field(min_length=1, max_length=128)]
    object: ObjectInfo
    created_at: AwareDatetime

    def matches_analysis(self, analysis: AnalysisSummary) -> bool:
        operation = analysis.operation
        return (
            operation.state == "succeeded"
            and self.analysis_id == analysis.analysis_id
            and self.owner_id == operation.owner_id
            and self.snapshot_id == analysis.snapshot_id
            and self.snapshot_sha256 == analysis.snapshot_sha256
            and self.result_sha256 == operation.result_sha256
            and self.model == operation.model
            and (self.source.source_id, self.source.run_id, self.source.snapshot_id)
            == (analysis.source_id, analysis.run_id, analysis.source_snapshot_id)
            and self.object.size_bytes <= MAX_REPORT_BYTES
        )

    def matches_result(self, result: Mapping[str, JsonValue]) -> bool:
        return (
            result.get("analysis_id") == str(self.analysis_id)
            and result.get("snapshot_id") == str(self.snapshot_id)
            and result.get("snapshot_sha256") == self.snapshot_sha256
            and result.get("source") == self.source.model_dump(mode="json")
            and result.get("model") == self.model.model_dump(mode="json")
        )
