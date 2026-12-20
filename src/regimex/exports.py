"""Observation-only exports with explicit source, model-time, and missingness semantics.

V2 records declarations about a completed source snapshot; it cannot authenticate
those declarations. Import ownership and immutable run identity must also be
enforced by the application. Its digest covers canonical content, not JSON layout.
"""

import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from itertools import chain
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, ValidationInfo, model_validator

from regimex.canonical_json import json_bytes, json_fragment
from regimex.contracts import (
    MAX_INPUT_BYTES,
    MAX_STEPS,
    Identifier,
    Instrument,
    Observation,
    Positive,
    Producer,
    StrictModel,
)
from regimex.json_input import check_json
from regimex.observation_availability import known_no_executions

SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Explanation = Annotated[str, Field(min_length=1, max_length=4096, pattern=r"\S")]
MAX_DECIMAL_PLACES = 18
DecimalPlaces = Annotated[int, Field(ge=0, le=MAX_DECIMAL_PLACES)]
Coverage = Literal["complete", "partial", "unavailable"]
PriceState = Literal["observed", "carried", "no_execution", "unknown"]
QuoteState = Literal["observed", "empty", "unknown"]

_SUPERVISOR_VERIFIED = object()


class SourceIdentity(StrictModel):
    source_id: Identifier
    source_version: Identifier
    configuration_id: Identifier
    run_id: Identifier
    snapshot_id: Identifier
    state_revision: Identifier
    run_status: Literal["completed"]
    consistency: Literal["atomic_completed_snapshot"]


class ModelTimeGrid(StrictModel):
    """Bin k spans [origin + k * width, min(origin + (k + 1) * width, horizon)).

    Horizon is an absolute coordinate in the declared model-time unit. Every bin
    is exported, including leading, internal, and trailing inactivity. A partial
    final bin is allowed only under the explicit include_partial_bin policy.
    """

    origin: float
    unit: Identifier
    bin_width: Positive
    completed_horizon: float
    step_count: Annotated[int, Field(ge=1, le=MAX_STEPS)]
    interval_bounds: Literal["[start,stop)"]
    terminal_bin: Literal["full_bins_only", "include_partial_bin"]

    @property
    def last_bin_fraction(self) -> Fraction:
        """Width of the terminal bin in bins, using the export's decimal coordinates."""
        origin, end, width = self.origin, self.completed_horizon, self.bin_width
        # Within the consecutive-integer range the shortest decimal represents
        # exactly the same integer. Form the residual before dividing.
        if all(v.is_integer() and abs(v) <= 2**53 for v in (origin, end, width)):
            return Fraction(int(end) - int(origin) - (self.step_count - 1) * int(width), int(width))
        duration = Fraction(str(self.completed_horizon)) - Fraction(str(self.origin))
        return duration / Fraction(str(self.bin_width)) - (self.step_count - 1)

    @model_validator(mode="after")
    def executed_horizon(self) -> Self:
        if self.completed_horizon <= self.origin:
            raise ValueError("completed horizon must be after the model-time origin")
        fraction = self.last_bin_fraction
        if self.terminal_bin == "full_bins_only" and fraction != 1:
            raise ValueError("full bins must cover the entire completed horizon exactly")
        if self.terminal_bin == "include_partial_bin" and not 0 < fraction <= 1:
            raise ValueError("terminal bin must contain the completed horizon without truncation")
        return self


class InstrumentUnits(StrictModel):
    """Asset identifiers on the instrument determine the actual unit names."""

    price_unit: Literal["quote_asset_per_base_asset"]
    volume_unit: Literal["base_asset"]
    price_decimal_places: DecimalPlaces
    volume_decimal_places: DecimalPlaces


def decimal_places(value: float) -> int:
    """Count fractional places in the decimal spelling used for this finite value."""
    if value.is_integer():
        return 0
    if not math.isfinite(value):
        raise ValueError("precision requires a finite number")
    spelling = str(value)
    if "e" not in spelling:
        # A non-integral float's shortest fixed-point spelling has no trailing zero.
        return len(spelling) - spelling.index(".") - 1
    coefficient, _, exponent = spelling.partition("e")
    places = len(coefficient.partition(".")[2].rstrip("0"))
    return max(0, places - int(exponent))


def _check_precision(value: float | None, places: int) -> None:
    if value is not None and decimal_places(value) > places:
        raise ValueError("observation exceeds its instrument's declared numeric precision")


class ExportInstrument(Instrument):
    units: InstrumentUnits

    @model_validator(mode="after")
    def initial_price_precision(self) -> Self:
        _check_precision(self.initial_price, self.units.price_decimal_places)
        return self


class ExportObservation(Observation):
    """Null quote sides require explicit unknown versus observed-empty states.

    A carried price is an available price, but is not evidence of an execution.
    Unknown aggregate values remain distinct from observed zeros.
    """

    price_state: PriceState
    bid_state: QuoteState
    ask_state: QuoteState

    @model_validator(mode="after")
    def explicit_missingness(self) -> Self:
        price_present = self.price_state in ("observed", "carried")
        if price_present != (self.last_price is not None):
            raise ValueError("last price must agree with its explicit price state")
        if self.price_state == "observed" and (self.trade_count == 0 or self.trade_volume == 0):
            raise ValueError("an observed execution price requires an execution")
        if self.price_state in ("carried", "no_execution") and (
            self.trade_count or self.trade_volume
        ):
            raise ValueError("a carried or absent execution price requires no executions")
        has_bid = self.best_bid is not None
        has_ask = self.best_ask is not None
        if has_bid != (self.bid_state == "observed") or has_ask != (self.ask_state == "observed"):
            raise ValueError("quote value must agree with its explicit quote-side state")
        return self


class HistoricalQuoteCapability(StrictModel):
    """Historical quotes refer to bin closes after all events in that bin.

    A present-day book is insufficient. Reconstruction requires an identified,
    complete event history and a documented replay policy; its hash is provenance
    rather than proof that the source actually retained every required event.
    """

    mode: Literal["unavailable", "retained_snapshots", "reconstructed_event_history"]
    coverage: Coverage
    provenance: Explanation
    complete_event_history_sha256: SHA256 | None
    reconstruction_policy: Identifier | None

    @model_validator(mode="after")
    def reconstructible_history(self) -> Self:
        if (self.mode == "unavailable") != (self.coverage == "unavailable"):
            raise ValueError("unavailable quote history must declare unavailable coverage")
        reconstruction = self.mode == "reconstructed_event_history"
        if reconstruction != (self.complete_event_history_sha256 is not None):
            raise ValueError("reconstructed quotes require the complete event-history digest")
        if reconstruction != (self.reconstruction_policy is not None):
            raise ValueError("reconstructed quotes require a documented reconstruction policy")
        return self


class SourceCapabilities(StrictModel):
    """Counts and volumes are per-bin totals, never resting order-book depth.

    Each partial execution counts once; trade volume sums its base quantity once.
    Accepted-order volumes sum submitted quantities, including immediate fills
    and excluding rejected submissions. Missing totals are null, inactivity zero.
    """

    execution_prices: Coverage
    trade_aggregates: Coverage
    accepted_order_aggregates: Coverage
    historical_quotes: HistoricalQuoteCapability
    price_policy: Literal["initial_then_carry", "execution_in_bin_only"]
    trade_count_policy: Literal["one_per_partial_execution"]
    order_count_policy: Literal["accepted_submissions_including_immediate_fills"]
    rejected_order_policy: Literal["excluded"]

    def observation_fields(self) -> set[str]:
        """Recorded capabilities differ from an occasional missing value in a field."""
        fields: set[str] = set()
        if self.execution_prices != "unavailable":
            fields.add("last_price")
        if self.trade_aggregates != "unavailable":
            fields.update(("trade_count", "trade_volume"))
        if self.accepted_order_aggregates != "unavailable":
            fields.update(
                ("buy_order_count", "buy_order_volume", "sell_order_count", "sell_order_volume")
            )
        if self.historical_quotes.coverage != "unavailable":
            fields.update(("best_bid", "best_ask"))
        return fields


@dataclass(slots=True)
class _InstrumentCursor:
    known_price: float | None
    price_places: int
    volume_places: int
    next_step: int = 0


@dataclass(slots=True)
class SnapshotValidation:
    """Remember immutable exports parsed within one nested validation."""

    _parsed: dict[int, ExportV2] = field(default_factory=dict, init=False, repr=False)

    def parse(self, data: bytes) -> ExportV2:
        export = parse_export_v2(data)
        self._parsed[id(export)] = export
        return export

    def check_copy[T: StrictModel](self, contract: type[T], value: T) -> T:
        fields = _SnapshotFields()
        result = contract.checked_copy(value, context=fields)
        self._parsed.update(fields._parsed)
        return result

    def contains(self, export: ExportPayloadV2) -> bool:
        # A copied model can retain the original digest while changing individual rows.
        return self._parsed.get(id(export)) is export


class _SnapshotFields(SnapshotValidation):
    """Only cache Python inputs rebuilt from fields, never existing model instances."""


def _already_verified(export: ExportPayloadV2, info: ValidationInfo) -> bool:
    context = info.context
    if context is _SUPERVISOR_VERIFIED:
        return True
    return isinstance(context, SnapshotValidation) and context.contains(export)


class ExportPayloadV2(StrictModel):
    schema_version: Literal["2.1"]
    source: SourceIdentity
    producer: Producer
    time_grid: ModelTimeGrid
    capabilities: SourceCapabilities
    instruments: Annotated[tuple[ExportInstrument, ...], Field(min_length=1, max_length=2)]
    observations: Annotated[
        tuple[ExportObservation, ...], Field(min_length=1, max_length=2 * MAX_STEPS)
    ]

    @model_validator(mode="after")
    def complete_observation_grid(self, info: ValidationInfo) -> Self:
        if _already_verified(self, info):
            return self
        cursors = {
            instrument.instrument_id: _InstrumentCursor(
                known_price=instrument.initial_price,
                price_places=instrument.units.price_decimal_places,
                volume_places=instrument.units.volume_decimal_places,
            )
            for instrument in self.instruments
        }
        if len(cursors) != len(self.instruments):
            raise ValueError("instrument identifiers must be unique")
        if len({instrument.quote_asset for instrument in self.instruments}) != 1:
            raise ValueError("instruments must share a quote asset")
        step_count = self.time_grid.step_count
        if len(self.observations) != step_count * len(cursors):
            raise ValueError("observations must cover the entire completed instrument/time grid")
        # A long run revisits prices and volumes after thousands of intervening values.
        # Bound the cache to one grid and release it as soon as validation finishes.
        check_precision = lru_cache(maxsize=MAX_STEPS)(_check_precision)
        validate_capabilities = self._validate_capabilities
        for row in self.observations:
            cursor = cursors.get(row.instrument_id)
            if cursor is None or row.step >= step_count:
                raise ValueError("observation references an unknown instrument or step")
            if row.step != cursor.next_step:
                raise ValueError("observation steps must be ordered, contiguous, and unique")
            cursor.next_step += 1
            validate_capabilities(row)
            for price in (row.last_price, row.best_bid, row.best_ask):
                check_precision(price, cursor.price_places)
            for volume in (row.trade_volume, row.buy_order_volume, row.sell_order_volume):
                check_precision(volume, cursor.volume_places)
            known_price = cursor.known_price
            if (
                row.price_state == "carried"
                and known_price is not None
                and row.last_price != known_price
            ):
                raise ValueError(
                    "carried price differs from the last known execution/initial price"
                )
            # Unknown observations may hide executions. Either known zero total
            # proves inactivity even when the other total and price are lost.
            if row.last_price is not None or not known_no_executions(row):
                cursor.known_price = row.last_price
        return self

    def _validate_capabilities(self, row: ExportObservation) -> None:
        capability = self.capabilities
        if capability.execution_prices == "unavailable" and row.price_state != "unknown":
            raise ValueError("unavailable execution prices must have unknown price states")
        if capability.execution_prices == "complete" and row.price_state == "unknown":
            raise ValueError("complete execution prices cannot contain unknown prices")
        if capability.price_policy == "execution_in_bin_only" and row.price_state == "carried":
            raise ValueError("execution-in-bin prices cannot be carried forward")
        if capability.price_policy == "initial_then_carry" and row.price_state == "no_execution":
            raise ValueError("initial/carry prices require a price or an explicit unknown state")
        for coverage, values in (
            (capability.trade_aggregates, (row.trade_count, row.trade_volume)),
            (
                capability.accepted_order_aggregates,
                (
                    row.buy_order_count,
                    row.buy_order_volume,
                    row.sell_order_count,
                    row.sell_order_volume,
                ),
            ),
        ):
            if coverage == "unavailable" and values.count(None) != len(values):
                raise ValueError("unavailable aggregate capabilities must contain only nulls")
            if coverage == "complete" and None in values:
                raise ValueError("complete aggregate capabilities cannot contain nulls")
        coverage = capability.historical_quotes.coverage
        if coverage == "unavailable" and (row.bid_state != "unknown" or row.ask_state != "unknown"):
            raise ValueError("unavailable historical quotes cannot claim an observed/empty side")
        if coverage == "complete" and (row.bid_state == "unknown" or row.ask_state == "unknown"):
            raise ValueError("complete historical quotes cannot contain unknown sides")


@dataclass(slots=True)
class SnapshotEncoding:
    """Retain the canonical export members while Pydantic verifies the content digest."""

    _encoded: tuple[str, dict[str, bytes]] | None = field(default=None, init=False, repr=False)

    @staticmethod
    def _chunks(values: dict[str, bytes]) -> Iterator[bytes]:
        yield b"{"
        for index, key in enumerate(sorted(values)):
            if index:
                yield b","
            yield json_fragment(key)
            yield b":"
            yield values[key]
        yield b"}"

    def digest(self, content: dict[str, object]) -> str:
        # The stored document inserts one sorted member into the hashed payload.
        # Retain the encoded values so the observations array is serialized once.
        self._encoded = None
        values = {key: json_fragment(value) for key, value in content.items()}
        digest = hashlib.sha256()
        for chunk in self._chunks(values):
            digest.update(chunk)
        computed = digest.hexdigest()
        self._encoded = computed, values
        return computed

    def sealed_chunks(self, verified_digest: str) -> Iterator[bytes]:
        encoded = self._encoded
        if encoded is None or encoded[0] != verified_digest:
            raise ValueError("Snapshot encoding does not match the verified digest.")
        sealed = encoded[1] | {"content_sha256": json_fragment(verified_digest)}
        return chain(self._chunks(sealed), (b"\n",))

    def sealed_size(self, verified_digest: str) -> int:
        return sum(map(len, self.sealed_chunks(verified_digest)))


def _digest_fields(content: dict[str, object], encoding: SnapshotEncoding | None) -> str:
    if encoding is not None:
        return encoding.digest(content)
    return hashlib.sha256(json_fragment(content)).hexdigest()


def export_content_sha256(
    payload: ExportPayloadV2, *, encoding: SnapshotEncoding | None = None
) -> str:
    """Hash the export fields and optionally retain their canonical representation."""
    # A predictor receives the typed rows. If it changes an integer to True,
    # Pydantic's JSON mode can convert it back to 1 before the integrity check.
    # The canonical encoder accepts the native tuples and preserves scalar types.
    content = payload.model_dump(exclude={"content_sha256"}, warnings="error")
    return _digest_fields(content, encoding)


class ExportV2(ExportPayloadV2):
    content_sha256: SHA256 = Field(
        description=(
            "SHA-256 of validated JSON-mode content without content_sha256, encoded as UTF-8 "
            "using json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=True, "
            "allow_nan=False), with no trailing newline. This is schema-specific canonicalization."
        )
    )

    @model_validator(mode="after")
    def immutable_content(self, info: ValidationInfo) -> Self:
        if _already_verified(self, info):
            return self
        encoding = info.context if isinstance(info.context, SnapshotEncoding) else None
        if info.mode == "json" and type(encoding) is SnapshotEncoding and type(self) is ExportV2:
            # Freshly decoded observations contain only validated JSON scalars.
            # Borrow their fields for this encoding instead of copying every row.
            # Python callers can supply unchecked model copies and need the strict dump.
            content = self.model_dump(exclude={"content_sha256", "observations"}, warnings="error")
            content["observations"] = list(map(vars, self.observations))
            digest = _digest_fields(content, encoding)
        else:
            digest = export_content_sha256(self, encoding=encoding)
        if self.content_sha256 != digest:
            raise ValueError("export content SHA-256 mismatch")
        if isinstance(info.context, SnapshotValidation) and (
            info.mode == "json" or isinstance(info.context, _SnapshotFields)
        ):
            info.context._parsed[id(self)] = self
        return self


@dataclass(frozen=True)
class SnapshotGrid:
    """Observation grid for interval validation and decoding, without generator metadata."""

    experiment_id: str
    step_count: int
    instruments: tuple[ExportInstrument, ...]
    observations: tuple[ExportObservation, ...]

    @classmethod
    def from_export(cls, export: ExportV2, *, experiment_id: str | None = None) -> SnapshotGrid:
        return cls(
            experiment_id=export.source.snapshot_id if experiment_id is None else experiment_id,
            step_count=export.time_grid.step_count,
            instruments=export.instruments,
            observations=export.observations,
        )


def seal_export(payload: ExportPayloadV2, *, encoding: SnapshotEncoding | None = None) -> ExportV2:
    """Check all supplied fields, including model copies, before deriving the digest."""
    fields = payload.model_dump(exclude={"content_sha256"})
    checked = ExportPayloadV2.model_validate(fields)
    # The digest is the only additional field. It is derived from these exact validated
    # rows, so there is no second checksum to verify or user-supplied value to trust.
    return ExportV2.model_construct(
        **dict(checked), content_sha256=export_content_sha256(checked, encoding=encoding)
    )


def matches_replay(export: ExportV2, expected: ExportPayloadV2) -> bool:
    """Require the complete native payload and digest before revealing latent labels."""
    encoding = SnapshotEncoding()
    digest = export_content_sha256(expected, encoding=encoding)
    if export.content_sha256 != digest:
        return False
    try:
        # Python equality treats True and 1 as equal. Serializing directly in JSON mode
        # can also cast an unvalidated boolean in an integer field to 1.
        actual = json_bytes(export.model_dump(warnings="error"))
    except ValueError, TypeError:
        return False
    return _matches_chunks(actual, tuple(encoding.sealed_chunks(digest)))


def load_export_v2(path: Path) -> ExportV2:
    from regimex.storage import read_file

    return parse_export_v2(read_file(path, MAX_INPUT_BYTES))


def _required_object_members(model: type[StrictModel]) -> int:
    """Lower bound on distinct names supplied for a record and its nested records."""
    count = 0
    for member in model.model_fields.values():
        if not member.is_required() or member.validation_alias is not None:
            continue
        count += 1
        nested = member.annotation
        if isinstance(nested, type) and issubclass(nested, StrictModel):
            count += _required_object_members(nested)
    return count


_EXPORT_MEMBERS = _required_object_members(ExportV2)
_INSTRUMENT_MEMBERS = _required_object_members(ExportInstrument)
_OBSERVATION_MEMBERS = _required_object_members(ExportObservation)


def _has_unique_export_keys(data: bytes, export: ExportV2) -> bool:
    required = _EXPORT_MEMBERS
    if "instruments" in export.model_fields_set:
        required += len(export.instruments) * _INSTRUMENT_MEMBERS
    if "observations" in export.model_fields_set:
        required += len(export.observations) * _OBSERVATION_MEMBERS
    if data.count(b":") == required:
        return True
    # Every JSON member's colon follows its closing quote or JSON whitespace.
    # Matches inside strings only increase this upper bound. Equality rules out
    # duplicates even when names are escaped or member order differs.
    return sum(data.count(end) for end in (b'":', b" :", b"\t:", b"\r:", b"\n:")) == required


def parse_export_v2(data: bytes) -> ExportV2:
    export, _ = parse_snapshot_upload(data)
    return export


def _matches_chunks(data: bytes, chunks: tuple[bytes, ...]) -> bool:
    if type(data) is not bytes or len(data) != sum(map(len, chunks)):
        return False
    offset = 0
    for chunk in chunks:
        if not data.startswith(chunk, offset):
            return False
        offset += len(chunk)
    return True


def _validate_and_encode_snapshot(data: bytes) -> tuple[ExportV2, bytes]:
    encoding = SnapshotEncoding()
    export = ExportV2.model_validate_json(data, context=encoding)
    chunks = tuple(encoding.sealed_chunks(export.content_sha256))
    return export, data if _matches_chunks(data, chunks) else b"".join(chunks)


def parse_snapshot_upload(data: bytes) -> tuple[ExportV2, bytes]:
    """Validate original JSON and produce the canonical bytes to persist."""
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("export exceeds the 16 MiB input size limit")
    try:
        export, canonical = _validate_and_encode_snapshot(data)
    except ValueError:
        # Report invalid JSON numbers and duplicate fields before schema errors.
        check_json(data)
        raise
    # Successful typed validation checked the syntax and all finite numeric fields.
    # A duplicate could have hidden another value from that validator.
    if data != canonical and not _has_unique_export_keys(data, export):
        check_json(data)
    return export, canonical


def _reopen_verified_snapshot(data: bytes, *, size_bytes: int, object_sha256: str) -> ExportV2:
    """Rebuild typed rows in a worker from the same bytes its supervisor fully validated."""
    if (
        len(data) != size_bytes
        or size_bytes > MAX_INPUT_BYTES
        or hashlib.sha256(data).hexdigest() != object_sha256
    ):
        raise ValueError("the materialized snapshot differs from its stored bytes")
    return ExportV2.model_validate_json(data, context=_SUPERVISOR_VERIFIED)
