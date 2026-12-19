"""Small checked exports for service tests that don't simulate a market."""

from pathlib import Path

from regimex.exports import ExportPayloadV2, ExportV2, load_export_v2, seal_export

EXPERIMENT = Path(__file__).parents[1] / "fixtures" / "experiment-v2.json"


def export(run: str = "run-1", source: str = "test-simulator") -> ExportV2:
    experiment = load_export_v2(EXPERIMENT)
    if (run, source) == (experiment.source.run_id, experiment.source.source_id):
        return experiment
    identity = experiment.source.model_copy(update={"run_id": run, "source_id": source})
    return seal_export(
        ExportPayloadV2(
            schema_version=experiment.schema_version,
            producer=experiment.producer,
            source=identity,
            instruments=experiment.instruments,
            time_grid=experiment.time_grid,
            observations=experiment.observations,
            capabilities=experiment.capabilities,
        )
    )
