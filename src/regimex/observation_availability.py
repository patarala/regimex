"""Execution evidence shared by export validation and interval availability."""

from regimex.contracts import Observation


def known_no_executions(row: Observation) -> bool:
    """A carried price can establish a pause even when trade totals are missing."""
    # Observation and export validation reject contradictory evidence, so
    # either reported total is decisive. Plain observations have no price state.
    if (count := row.trade_count) is not None:
        return count == 0
    if (volume := row.trade_volume) is not None:
        return volume == 0
    if type(row) is Observation:
        return False
    return getattr(row, "price_state", None) in ("carried", "no_execution")


def availability_masks(
    observations: tuple[Observation, ...], *, counts_only: bool
) -> tuple[bytes, bytes]:
    """Validate one original step grid and mark pauses and missing closes in one pass."""
    if not observations:
        raise ValueError("an instrument sequence must not be empty")
    instrument_id = observations[0].instrument_id
    no_trades = bytearray(len(observations))
    missing = bytearray(len(observations))
    for step, row in enumerate(observations):
        if row.instrument_id != instrument_id or row.step != step:
            raise ValueError("observations must be one complete ordered instrument sequence")
        no_trades[step] = row.trade_count == 0 if counts_only else known_no_executions(row)
        missing[step] = row.last_price is None
    return bytes(no_trades), bytes(missing)
