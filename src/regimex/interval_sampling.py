"""Whole-experiment resampling for interval scores and paired differences."""

from collections.abc import Callable, Iterable, Sequence
from math import ceil
from operator import itemgetter
from random import Random

from regimex.mixed_scores import REFERENCE_SOURCES, ReferenceSource
from regimex.score_contracts import scores_agree

type Groups = Sequence[Sequence[int]]
type Limits = tuple[float, float]
type SourceCounts = tuple[str, ReferenceSource | None, Sequence[Sequence[int]]]


def percentile_interval(ordered: Sequence[float]) -> Limits:
    # Interpolate both tails at the same distance from their nearest endpoint.
    position = (len(ordered) - 1) * 0.025
    low, high = int(position), ceil(position)
    fraction = position - low
    return (
        ordered[low] + fraction * (ordered[high] - ordered[low]),
        ordered[-low - 1] + fraction * (ordered[-high - 1] - ordered[-low - 1]),
    )


def check_saved_draws(draws: Sequence[float], interval: Sequence[float] | None) -> None:
    if not draws:
        return
    if interval is None or len(interval) != 2:
        raise ValueError("Cached draws require their reported percentile interval")
    measured = percentile_interval(sorted(draws))
    if any(
        not scores_agree(saved, calculated)
        for saved, calculated in zip(interval, measured, strict=True)
    ):
        raise ValueError(
            "Reported interval differs from the percentiles of the saved bootstrap draws"
        )


def pack_counts(experiments: Iterable[Iterable[Sequence[int]]]) -> tuple[list[int], int]:
    """Pack each experiment's matches and F1 denominators for one or two models."""
    rows = [
        tuple(value for tp, fp, fn in row for value in (tp, 2 * tp + fp + fn))
        for row in experiments
    ]
    # A draw can repeat the largest lane once per experiment. No carry
    # crosses its boundary, even when counts exceed a native integer.
    bits = max(1, (len(rows) * max(map(max, rows))).bit_length())
    return [sum(x << (i * bits) for i, x in enumerate(row)) for row in rows], bits


def pool(packed: list[int], indices: Sequence[int]) -> int:
    return sum(itemgetter(*indices)(packed)) if len(indices) > 1 else packed[indices[0]]


def unpack_score(pooled: int, bits: int) -> float:
    mask = (1 << bits) - 1
    scores = []
    for _ in range(3):
        hits = pooled & mask
        pooled >>= bits
        total = pooled & mask
        pooled >>= bits
        if total:
            scores.append(2 * hits / total)
    return sum(scores) / 3


def source_groups(sources: Sequence[ReferenceSource | None]) -> list[Sequence[int]]:
    return [
        [i for i, label in enumerate(sources) if label == source] for source in REFERENCE_SOURCES
    ]


def sample_interval(
    groups: Groups,
    statistic: Callable[[Groups], float],
    *,
    has_labels: Sequence[bool] | None,
    seed: int,
    repetitions: int,
) -> Limits | None:
    """Preserve group sizes and withhold the interval if any draw is undefined."""
    if not repetitions or any(len(group) < 2 for group in groups):
        return None
    if has_labels is not None and all(has_labels):
        has_labels = None
    rng = Random(seed)
    draws = []
    for _ in range(repetitions):
        samples = [rng.choices(group, k=len(group)) for group in groups]
        if has_labels is not None and any(
            not any(has_labels[i] for i in sample) for sample in samples
        ):
            return None
        draws.append(statistic(samples))
    return percentile_interval(sorted(draws))


def equal_source_interval(
    experiments: Iterable[SourceCounts], *, seed: int, repetitions: int
) -> Limits | None:
    """Pool within each source before averaging, with the same draws as a paired comparison."""
    rows = sorted(experiments, key=itemgetter(0))
    groups = source_groups([source for _, source, _ in rows])
    if sum(map(len, groups)) != len(rows) or any(len(group) < 2 for group in groups):
        return None
    has_labels = [any(tp + fn for tp, _, fn in table) for _, _, table in rows]
    packed, bits = pack_counts(table for _, _, table in rows)

    def score(samples: Groups) -> float:
        return sum(unpack_score(pool(packed, group), bits) for group in samples) / len(samples)

    return sample_interval(groups, score, has_labels=has_labels, seed=seed, repetitions=repetitions)


def check_equal_source_interval(
    experiments: Iterable[SourceCounts],
    bounds: Sequence[float],
    *,
    seed: int,
    repetitions: int,
) -> None:
    expected = equal_source_interval(experiments, seed=seed, repetitions=repetitions)
    if (
        expected is None
        or len(bounds) != 2
        or bounds[0] > bounds[1]
        or any(
            not scores_agree(saved, calculated)
            for saved, calculated in zip(bounds, expected, strict=True)
        )
    ):
        raise ValueError("Equal-source interval differs from the stratified experiment draws")
