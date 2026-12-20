"""Observation checks and saved predictions for current immutable source snapshots."""

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from itertools import chain, repeat
from statistics import fmean

from pydantic import BaseModel, JsonValue

from regimex.analysis_result import AnalysisResult
from regimex.application.report import checked_report_export, verify_result_observations
from regimex.contracts import MAX_INPUT_BYTES, Observation
from regimex.data_catalog import (
    DatasetManifest,
    SourceSnapshot,
    content_hash,
    member_from_validated_snapshot,
)
from regimex.directions import DIRECTION_NAMES, AnalysisConfig, DirectionInterval, log_price_return
from regimex.exports import ExportObservation, ExportV2, SnapshotEncoding
from regimex.finite_statistics import population_std
from regimex.infrastructure.object_store import ObjectCapacityError
from regimex.json_input import decode_json
from regimex.market_identity import SplitGroup, imported_seed_group
from regimex.model_registry import canonical_architecture_id
from regimex.observation_availability import known_no_executions
from regimex.storage import json_bytes

REPORT_VERSION = "6.16"
OBSERVABLE_FIELDS = tuple(
    name for name in Observation.model_fields if name not in {"step", "instrument_id"}
)


def parse_report_snapshot(data: bytes) -> SourceSnapshot:
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("Report snapshot exceeds the 16 MiB input size limit")
    document = decode_json(data)
    if isinstance(document, dict) and document.get("version") == "raw-snapshot/1.0":
        snapshot = SourceSnapshot.model_validate_json(data)
        export = snapshot.export
        namespace = snapshot.source_namespace
        declared: SplitGroup | None = snapshot.split_group
    else:
        export = ExportV2.model_validate_json(data)
        namespace = export.source.source_id
        declared = None

    run_group = SplitGroup(namespace=export.source.source_id, group_id=export.source.run_id)
    # Older offline reports used this exact source namespace and run group for bare exports.
    if namespace == export.source.source_id and declared == run_group:
        declared = None
    return SourceSnapshot(
        source_namespace=namespace,
        split_group=imported_seed_group(export, declared, require_seed=False) or run_group,
        export=export,
    )


@dataclass(frozen=True)
class Series:
    experiment_id: str
    instrument_id: str
    initial_price: float
    base_asset: str
    quote_asset: str
    rows: tuple[ExportObservation, ...]
    regimes: tuple[str, ...]
    returns: tuple[float | None, ...]
    imbalance: tuple[float | None, ...]
    time_grid: dict[str, JsonValue]
    source: dict[str, JsonValue]
    analysis_config: AnalysisConfig
    direction_intervals: tuple[DirectionInterval, ...]
    prediction: dict[str, JsonValue]

    def payload(self) -> dict[str, object]:
        return {
            "experiment_id": self.experiment_id,
            "instrument_id": self.instrument_id,
            "initial_price": self.initial_price,
            "base_asset": self.base_asset,
            "quote_asset": self.quote_asset,
            "source": self.source,
            "time_grid": self.time_grid,
            "analysis_config": self.analysis_config.model_dump(mode="json"),
            "steps": [row.step for row in self.rows],
            "observations": {
                field: [getattr(row, field) for row in self.rows] for field in OBSERVABLE_FIELDS
            },
            "availability": {
                field: [getattr(row, field) for row in self.rows]
                for field in ("price_state", "bid_state", "ask_state")
            },
            "intervals": [
                interval.model_dump(mode="json") for interval in self.direction_intervals
            ],
            "prediction": self.prediction,
        }


def _observed_values(
    rows: tuple[ExportObservation, ...],
) -> tuple[
    tuple[float | None, ...],
    tuple[float | None, ...],
]:
    returns: list[float | None] = []
    imbalance: list[float | None] = []
    previous: float | None = None
    for row in rows:
        change = None
        if previous is not None and row.last_price is not None:
            change = log_price_return(previous, row.last_price)
        returns.append(change)
        previous = row.last_price
        buy, sell = row.buy_order_count, row.sell_order_count
        imbalance.append(
            None if buy is None or sell is None or buy + sell == 0 else (buy - sell) / (buy + sell)
        )
    return tuple(returns), tuple(imbalance)


def validate_series(series: Series) -> None:
    for row, change in zip(series.rows, series.returns, strict=True):
        if row.step == 0 and row.last_price is not None:
            change = log_price_return(series.initial_price, row.last_price)
        if row.trade_count == 0 and change is not None and abs(change) > 1e-12:
            raise ValueError(
                f"{series.experiment_id}/{series.instrument_id}: observed price changed "
                f"at step {row.step} while the observed trade count was zero"
            )


def result_document(result: AnalysisResult | bytes) -> object:
    # A saved file may use integer probabilities. Its digest and offline copy must preserve them.
    if isinstance(result, bytes):
        if len(result) > MAX_INPUT_BYTES:
            raise ValueError("Saved prediction exceeds the 16 MiB input size limit")
        return decode_json(result)
    return result.model_dump(mode="json")


def _checked_prediction(
    export: ExportV2, prediction: AnalysisResult | bytes
) -> tuple[AnalysisResult, str]:
    if not isinstance(prediction, bytes):
        prediction = AnalysisResult.checked_copy(prediction)
    payload = json_bytes(result_document(prediction))
    if len(payload) > MAX_INPUT_BYTES:
        raise ObjectCapacityError("analysis report inputs exceed their accepted size limits")
    if isinstance(prediction, bytes):
        prediction = AnalysisResult.model_validate_json(payload)
    verify_result_observations(export, prediction)
    return prediction, hashlib.sha256(payload).hexdigest()


def _checked_snapshot(snapshot: SourceSnapshot) -> SourceSnapshot:
    # The catalog wrapper and its nested export are untrusted, including model_copy inputs.
    encoding = SnapshotEncoding()
    checked = SourceSnapshot.checked_copy(snapshot, context=encoding)
    if encoding.sealed_size(checked.export.content_sha256) > MAX_INPUT_BYTES:
        raise ObjectCapacityError("analysis report inputs exceed their accepted size limits")
    return checked


class _ResultSnapshot(BaseModel):
    # Read only the routing key. Full validation follows against the matching snapshot.
    snapshot_sha256: str


def observed_series(
    export: ExportV2, prediction: AnalysisResult | bytes, experiment_id: str
) -> tuple[Series, ...]:
    checked = checked_report_export(export)
    result, digest = _checked_prediction(checked, prediction)
    return _observed_series(checked, result, experiment_id, digest)


def _observed_series(
    export: ExportV2, prediction: AnalysisResult, experiment_id: str, result_sha256: str
) -> tuple[Series, ...]:
    series = []
    for instrument, sequence in zip(export.instruments, prediction.sequences, strict=True):
        rows = tuple(
            row for row in export.observations if row.instrument_id == instrument.instrument_id
        )
        intervals = sequence.intervals
        labels = tuple(
            chain.from_iterable(
                repeat(
                    interval.direction.value if interval.direction is not None else "unclassified",
                    interval.stop - interval.start,
                )
                for interval in intervals
            )
        )
        returns, imbalance = _observed_values(rows)
        series.append(
            Series(
                experiment_id=experiment_id,
                instrument_id=instrument.instrument_id,
                initial_price=instrument.initial_price,
                base_asset=instrument.base_asset,
                quote_asset=instrument.quote_asset,
                rows=rows,
                regimes=labels,
                returns=returns,
                imbalance=imbalance,
                time_grid=export.time_grid.model_dump(mode="json"),
                source=export.source.model_dump(mode="json"),
                analysis_config=prediction.analysis,
                direction_intervals=intervals,
                prediction={
                    "analysis_id": str(prediction.analysis_id),
                    "snapshot_id": str(prediction.snapshot_id),
                    "result_sha256": result_sha256,
                },
            )
        )
    return tuple(series)


def _model_identity(result: AnalysisResult) -> dict[str, JsonValue]:
    return {
        **result.model.model_dump(mode="json"),
        "architecture_id": canonical_architecture_id(result.architecture_id),
        "implementation_version": result.implementation_version,
        "decoder_version": result.decoder_version,
        "analysis_profile_id": result.analysis_profile_id,
        "analysis_config": result.analysis.model_dump(mode="json"),
        "inference_runtime": result.inference_runtime.model_dump(mode="json"),
    }


@dataclass(frozen=True)
class Inspection:
    summary: dict[str, object]
    samples: tuple[Series, ...]
    result_order: tuple[int, ...] = dataclass_field(compare=False, repr=False)


def _distribution(values: list[float]) -> dict[str, object]:
    if not values:
        return {"observed": 0, "mean": None, "std": None, "quantiles": None}
    values.sort()
    quantiles = []
    for fraction in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        position = fraction * (len(values) - 1)
        left = math.floor(position)
        right = min(left + 1, len(values) - 1)
        quantiles.append(values[left] + (values[right] - values[left]) * (position - left))
    return {
        "observed": len(values),
        "mean": fmean(values),
        "std": 0.0 if values[0] == values[-1] else population_std(values),
        "quantiles": quantiles,
    }


def _select_samples(names: list[str], count: int, requested: str | None) -> list[str]:
    if requested is not None:
        if requested not in names:
            raise ValueError("requested experiment identifier is not in the dataset")
        return [requested]
    return [names[round(i * (len(names) - 1) / max(count - 1, 1))] for i in range(count)]


def inspect_snapshots(
    snapshots: tuple[SourceSnapshot, ...],
    *,
    results: tuple[AnalysisResult | bytes, ...],
    dataset: DatasetManifest | None = None,
    sample_count: int = 12,
    experiment_id: str | None = None,
) -> Inspection:
    """Validate all saved predictions before selecting examples for display."""
    if not snapshots:
        raise ValueError("a report requires at least one source snapshot")
    if type(sample_count) is not int or not 1 <= sample_count <= 100:
        raise ValueError("sample count must be between 1 and 100")
    checked = tuple(_checked_snapshot(item) for item in snapshots)
    names = [item.export.source.snapshot_id for item in checked]
    digests = [item.export.content_sha256 for item in checked]
    if len(set(digests)) != len(digests):
        raise ValueError("A report requires distinct input snapshots")
    if len(set(names)) != len(names):
        # Independent exporters can issue the same local ID. A content digest
        # also distinguishes raw exports from installations sharing a source name.
        names = digests
        if experiment_id is not None and experiment_id not in names:
            matches = [
                item.export.content_sha256
                for item in checked
                if item.export.source.snapshot_id == experiment_id
            ]
            if len(matches) > 1:
                raise ValueError("Ambiguous snapshot identifier. Select its export SHA-256.")
            if matches:
                experiment_id = matches[0]
    elif experiment_id in digests:
        # External snapshot IDs may themselves look like another export's digest.
        experiment_id = names[digests.index(experiment_id)]
    if dataset is not None:
        dataset = DatasetManifest.checked_copy(dataset)
        if len(dataset.members) != len(checked) or any(
            member_from_validated_snapshot(snapshot, member.partition) != member
            for snapshot, member in zip(checked, dataset.members, strict=True)
        ):
            raise ValueError("report snapshots differ from ordered dataset membership")
    if len(results) != len(checked):
        raise ValueError("a report requires exactly one saved result per source snapshot")
    by_hash: dict[str, int] = {}
    analysis_ids, snapshot_ids = set(), set()
    model = None
    model_sha256 = None
    for index, original in enumerate(results):
        # The full result is validated against its observations before using its intervals.
        if isinstance(original, bytes) and len(original) > MAX_INPUT_BYTES:
            raise ValueError("Saved prediction exceeds the 16 MiB input size limit")
        digest = (
            _ResultSnapshot.model_validate_json(original).snapshot_sha256
            if isinstance(original, bytes)
            else original.snapshot_sha256
        )
        if digest in by_hash:
            raise ValueError("a report requires exactly one saved result per source snapshot")
        by_hash[digest] = index
    if set(by_hash) != set(digests):
        raise ValueError("a report requires exactly one saved result per source snapshot")
    selected = _select_samples(
        names if experiment_id is not None else sorted(names),
        min(sample_count, len(names)),
        experiment_id,
    )
    samples: dict[str, tuple[Series, ...]] = {}
    prediction_identities: list[dict[str, JsonValue]] = []
    totals: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    regime_counts: Counter[str] = Counter()
    class_names = (*DIRECTION_NAMES, "unclassified")
    returns: dict[str, list[float]] = {name: [] for name in class_names}
    activity: dict[str, dict[str, list[float]]] = {
        name: {
            field: []
            for field in ("trade_count", "buy_order_count", "sell_order_count", "count_imbalance")
        }
        for name in class_names
    }
    lengths: dict[str, list[int]] = {name: [] for name in class_names}
    experiments: list[dict[str, object]] = []
    status_counts: Counter[str] = Counter()
    result_order = tuple(by_hash[digest] for digest in digests)
    for name, source, index in zip(names, checked, result_order, strict=True):
        result, result_sha256 = _checked_prediction(source.export, results[index])
        if result.analysis_id in analysis_ids or result.snapshot_id in snapshot_ids:
            raise ValueError(
                "different report snapshots require distinct saved resource identities"
            )
        analysis_ids.add(result.analysis_id)
        snapshot_ids.add(result.snapshot_id)
        settings = _model_identity(result)
        if model is None:
            model, model_sha256 = settings, content_hash(settings)
        elif content_hash(settings) != model_sha256:
            raise ValueError(
                "report results must use the same immutable model, profile and runtime"
            )
        series_group = _observed_series(source.export, result, name, result_sha256)
        if name in selected:
            samples[name] = series_group
        prediction_identities.append(
            {
                "snapshot_id": source.export.source.snapshot_id,
                "snapshot_sha256": source.export.content_sha256,
                "analysis_id": series_group[0].prediction["analysis_id"],
                "result_sha256": series_group[0].prediction["result_sha256"],
            }
        )
        totals[f"experiments_with_{len(series_group)}_instruments"] += 1
        trade_counts = [
            row.trade_count
            for series in series_group
            for row in series.rows
            if row.trade_count is not None
        ]
        experiments.append(
            {
                "experiment_id": name,
                "instrument_count": len(series_group),
                "observations": sum(len(series.rows) for series in series_group),
                "observed_trade_total": sum(trade_counts) if trade_counts else None,
                "steps_with_trade_count": len(trade_counts),
                "classified_steps": sum(
                    interval.stop - interval.start
                    for series in series_group
                    for interval in series.direction_intervals
                    if interval.direction is not None
                ),
                "interval_count": sum(len(series.direction_intervals) for series in series_group),
            }
        )
        for series in series_group:
            totals["instrument_sequences"] += 1
            totals["observations"] += len(series.rows)
            totals["steps_without_executions"] += sum(
                known_no_executions(row) for row in series.rows
            )
            validate_series(series)
            for i, (row, regime) in enumerate(zip(series.rows, series.regimes, strict=True)):
                for observation_field in OBSERVABLE_FIELDS:
                    if getattr(row, observation_field) is None:
                        missing[observation_field] += 1
                change = series.returns[i]
                if change is not None:
                    returns[regime].append(100 * change)
                for field in activity[regime]:
                    value = (
                        series.imbalance[i] if field == "count_imbalance" else getattr(row, field)
                    )
                    if value is not None:
                        activity[regime][field].append(float(value))
            for interval in series.direction_intervals:
                length = interval.stop - interval.start
                regime = (
                    interval.direction.value if interval.direction is not None else "unclassified"
                )
                regime_counts[regime] += length
                lengths[regime].append(length)
                status_counts[interval.status] += length
    identity = [
        {
            "source_namespace": source.source_namespace,
            "snapshot_id": source.export.source.snapshot_id,
            "export_sha256": source.export.content_sha256,
        }
        for source in checked
    ]
    versions = sorted({source.export.source.source_version for source in checked})
    summary: dict[str, object] = {
        "report_version": REPORT_VERSION,
        "source_content_sha256": content_hash(identity),
        "dataset_sha256": dataset.content_sha256 if dataset else None,
        "sources": [
            {**item, "experiment_id": name} for item, name in zip(identity, names, strict=True)
        ],
        "model": model,
        "results": prediction_identities,
        "generator_version": ", ".join(versions),
        "experiment_count": len(names),
        "totals": dict(totals),
        "regime_counts": dict(regime_counts),
        "class_names": list(class_names),
        "status_counts": dict(status_counts),
        "configuration_coverage": {
            "producers": sorted({source.export.producer.name for source in checked}),
            "source_versions": versions,
            "configuration_ids": sorted(
                {source.export.source.configuration_id for source in checked}
            ),
            "quote_capabilities": dict(
                Counter(source.export.capabilities.historical_quotes.mode for source in checked)
            ),
        },
        "experiments": experiments,
        "return_percent": {name: _distribution(values) for name, values in returns.items()},
        "activity": {
            name: {field: _distribution(values) for field, values in fields.items()}
            for name, fields in activity.items()
        },
        "segment_lengths": {
            name: _distribution([float(value) for value in values])
            for name, values in lengths.items()
        },
        "missing": {
            field: {"count": missing[field], "fraction": missing[field] / totals["observations"]}
            for field in OBSERVABLE_FIELDS
        },
        "sample_experiment_ids": selected,
        "selection": "explicit identifier"
        if experiment_id
        else "evenly spaced sorted snapshot identifiers, selected before examining directions",
    }
    return Inspection(
        summary, tuple(series for name in selected for series in samples[name]), result_order
    )
