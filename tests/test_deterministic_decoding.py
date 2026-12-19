"""Verify duration costs and tie breaking independently of the dynamic program."""

import math
from bisect import bisect_left
from fractions import Fraction

import pytest

from regimex.contracts import MAX_STEPS
from regimex.directions import DIRECTION_NAMES, AnalysisConfig

np = pytest.importorskip("numpy")
segmentation = pytest.importorskip("regimex.segmentation")
decoder = pytest.importorskip("regimex.duration_decoder")

type Path = tuple[tuple[int, int, int], ...]


def _enumerate_paths(
    losses: list[list[Fraction]], prefix: list[int], profile: AnalysisConfig
) -> Path:
    size = len(losses)
    penalty = Fraction(profile.decoder_switch_penalty)
    best: tuple[Fraction, int, tuple[tuple[int, int], ...]] | None = None
    result: Path = ()

    def visit(start: int, path: Path, cost: Fraction) -> None:
        nonlocal best, result
        if start == size:
            order = tuple((label, left) for left, _, label in reversed(path))
            key = cost, len(path), order
            if best is None or key < best:
                best, result = key, path
            return
        for stop in range(start + min(size, profile.min_duration), size + 1):
            count = prefix[stop] - prefix[start]
            if (
                count < profile.minimum_observations
                or count / (stop - start) < profile.minimum_price_coverage
            ):
                continue
            for label in range(len(DIRECTION_NAMES)):
                if path and path[-1][2] == label:
                    continue
                loss = sum(row[label] for row in losses[start:stop])
                visit(stop, (*path, (start, stop, label)), cost + loss + (penalty if path else 0))

    visit(0, (), Fraction(0))
    assert best is not None
    return result


@pytest.mark.parametrize("penalty", [0.0, 5e-324, 1e-16, 3.0, 1e300])
def test_equal_evidence_never_creates_switches(penalty: float) -> None:
    from test_segmentation import experiment

    rows = experiment([100.0] * 4096).observations
    profile = AnalysisConfig(
        version="2.3", min_duration=2, minimum_observations=2, decoder_switch_penalty=penalty
    )
    probabilities = np.full((len(rows), 3), 1 / 3)
    spans = segmentation.decode_spans(probabilities, rows, profile)
    assert [(s.start, s.stop, s.direction) for s in spans] == [(0, 4096, "sideways")]


def test_minimum_switch_count_precedes_class_order_and_cut_position() -> None:
    from test_segmentation import experiment

    config = AnalysisConfig(
        version="2.3", min_duration=2, minimum_observations=2, decoder_switch_penalty=0
    )
    growth, decline, tie = [0.01, 0.98, 0.01], [0.01, 0.01, 0.98], [1 / 3] * 3
    scores = np.asarray([growth] * 2 + [tie] * 4 + [decline] * 2)
    rows = experiment([100.0] * len(scores)).observations
    result = segmentation.decode(scores, rows, config)
    assert [(s.start, s.stop, s.direction) for s in result] == [
        (0, 2, "growth"),
        (2, 8, "decline"),
    ]
    prefix = segmentation.decode_spans(scores[:6], rows[:6], config)
    assert [(s.start, s.stop, s.direction) for s in prefix] == [(0, 6, "growth")]


def test_identical_weak_runs_have_identical_switch_decisions() -> None:
    from test_segmentation import experiment

    scores = np.tile([0.98, 0.01, 0.01], (127, 32, 1))
    scores[1::2] = [0.36260947841230895, 0.4373905215876911, 0.2]
    scores = scores.reshape(-1, 3)
    rows = experiment([100.0] * len(scores)).observations
    spans = segmentation.decode_spans(scores, rows, AnalysisConfig(version="2.3"))
    assert [(s.start, s.stop, s.direction) for s in spans] == [(0, len(scores), "sideways")]


def test_one_ulp_below_a_tied_switch_fee_preserves_a_real_improvement() -> None:
    scores = np.eye(3)[[0, 0, 1, 1, 0, 0]]
    tied = float(-np.log(np.maximum(scores, 1e-12))[2, 0])
    for penalty, expected in ((tied, [0]), (math.nextafter(tied, 0), [0, 2, 4])):
        profile = AnalysisConfig(
            version="2.3",
            min_duration=2,
            minimum_observations=2,
            decoder_switch_penalty=penalty,
        )
        spans = decoder.decode_block(scores, None, profile)
        assert [start for start, _, _ in spans] == expected


@pytest.mark.parametrize("penalty", [0.0, math.ulp(0.0)])
def test_smallest_loss_improvement_beats_a_long_chain_of_switches(penalty: float) -> None:
    config = AnalysisConfig(
        version="2.3", min_duration=2, minimum_observations=2, decoder_switch_penalty=penalty
    )
    labels = np.arange(MAX_STEPS) // 2 % len(DIRECTION_NAMES)
    losses = np.ones((MAX_STEPS, len(DIRECTION_NAMES)))
    losses[np.arange(MAX_STEPS), labels] = math.nextafter(1.0, 0.0)
    path = decoder.minimum_cost_path(losses, None, 2, config)
    assert path == [(i, i + 2, DIRECTION_NAMES[labels[i]]) for i in range(0, MAX_STEPS, 2)]


def test_no_cut_compares_exact_totals_when_coarse_costs_tie() -> None:
    losses = np.ones((32, len(DIRECTION_NAMES)))
    losses[0, 0] = math.nextafter(1.0, 2.0)
    losses[-1, 2] = math.nextafter(1.0, 2.0)
    # Even summing in binary64 loses the advantage of the second class.
    assert losses.sum(axis=0).tolist() == [32.0] * 3
    path = decoder.minimum_cost_path(losses, None, 32, AnalysisConfig(version="2.3"))
    assert path == [(0, 32, "growth")]


def test_fully_covered_cost_search_needs_no_rank_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object) -> None:
        pytest.fail("A single coverage rank requires no Fenwick tree")

    monkeypatch.setattr(decoder, "_PrefixMinima", unexpected)
    config = AnalysisConfig(version="2.3")
    losses = np.ones((128, len(DIRECTION_NAMES)))
    losses[:50, 0] = 0.5
    losses[50:, 1] = 0.5
    known = np.r_[0, np.cumsum(np.arange(128) != 67)]
    for counts in (None, known):
        assert decoder.minimum_cost_path(losses, counts, 32, config) == [
            (0, 50, "sideways"),
            (50, 128, "growth"),
        ]


def test_coverage_balance_preserves_both_sides_of_every_grid_length() -> None:
    from regimex.interval_coverage import coverage_balance

    # Multiplication and division can round in opposite directions. Search
    # the public count / length comparison independently of the integer weights.
    def first_accepted(size: int, threshold: float) -> int:
        return bisect_left(range(size + 1), threshold, key=lambda count: count / size)

    for threshold in (math.ulp(0.0), 1 / 3, 7 / 25, 0.8, math.nextafter(0.8, 1.0), 1.0):
        first = np.zeros(MAX_STEPS + 1, dtype=np.int64)
        for size in range(1, MAX_STEPS + 1):
            first[size] = first_accepted(size, threshold)
        # Both curves are realizable prefix counts. One has exactly enough
        # known prices at every length and the other always lacks a single price.
        assert np.all(coverage_balance(first, threshold)[1:] >= 0)
        first[1:] -= 1
        assert np.all(coverage_balance(first, threshold)[1:] < 0)


def test_permanent_coverage_matches_the_last_shortfall_on_every_small_grid() -> None:
    from regimex.interval_coverage import coverage_balance, permanent_coverage

    size = 8
    steps = np.arange(size)
    for mask in range(1 << size):
        prefix = np.r_[0, np.cumsum((mask >> steps) & 1)]
        for threshold in (0.5, 0.8, math.nextafter(0.8, 1.0), 1.0):
            after = permanent_coverage(coverage_balance(prefix, threshold))
            for start in range(size):
                last_failure = max(
                    (
                        end
                        for end in range(start + 1, size + 1)
                        if (prefix[end] - prefix[start]) / (end - start) < threshold
                    ),
                    default=start,
                )
                assert max(start + 1, after[start]) == last_failure + 1


def test_exact_costs_and_coverage_match_all_paths_on_short_grids() -> None:
    rng = np.random.default_rng(3492)
    for i in range(120):
        size = int(rng.integers(3, 10))
        minimum = int(rng.integers(2, 4))
        threshold = float(rng.choice([0.3, 0.5, 0.8, math.nextafter(0.8, 1), 2 / 3, 1.0]))
        config = AnalysisConfig(
            version="2.3",
            min_duration=int(rng.integers(2, 5)),
            minimum_observations=minimum,
            minimum_price_coverage=threshold,
            decoder_switch_penalty=float(rng.choice([0, 0, 0, 1e-16, 5e-324, 3, 1e300])),
        )
        known = np.r_[0, np.cumsum(rng.integers(0, 3, size) > 0)]
        if known[-1] < minimum or known[-1] / size < threshold:
            known = np.arange(size + 1)
        weights = rng.integers(1, 4, (size, 3)) if i % 2 else rng.random((size, 3))
        scores = weights / weights.sum(axis=1, keepdims=True)
        losses = -np.log(np.maximum(scores, 1e-12))
        exact = [[Fraction(float(v)) for v in row] for row in losses]
        expected = _enumerate_paths(exact, known.tolist(), config)
        actual = decoder.decode_block(scores, None if known[-1] == size else known, config)
        assert tuple((a, b, DIRECTION_NAMES.index(d)) for a, b, d in actual) == expected


@pytest.mark.parametrize("gap", ["isolated", "clustered", "none"])
def test_switch_screen_preserves_tied_cuts_and_original_steps(gap: str) -> None:
    from regimex.duration_decoder import minimum_cost_path

    labels = np.repeat([2, 1, 0, 2, 0, 1], 68)
    labels[6] = 0  # Forces a search despite the otherwise unambiguous runs.
    scores = np.full((len(labels), 3), 0.05)
    scores[np.arange(len(labels)), labels] = 0.90
    scores[67:69] = [0.02, 0.49, 0.49]
    profile = AnalysisConfig(version="2.3", min_duration=24)
    measured = np.ones(len(labels), dtype=np.int64)
    if gap == "isolated":
        measured[::16] = 0
    if gap == "clustered":
        measured[55:69] = 0
    known = np.r_[0, measured.cumsum()]
    losses = -np.log(scores)
    changes = np.flatnonzero(np.diff(scores.argmax(axis=1))) + 1
    possible = decoder._possible_switches(
        losses, known, changes, profile, profile.min_duration, 0.0
    )
    expected = minimum_cost_path(losses, known, profile.min_duration, profile)
    assert 0 < len(possible) < len(scores) // 2
    assert len(expected) == 6
    assert all(cut in possible for cut, _, _ in expected[1:])
    actual = decoder.decode_block(scores, None if gap == "none" else known, profile)
    assert actual == expected


def test_saved_profile_keeps_original_drift_projection() -> None:
    from regimex.controlled_drift import drift_annotations, drift_export

    export = drift_export(7, 96)
    for config, cut in (
        (AnalysisConfig(version="2.2", min_duration=34), 37),
        (AnalysisConfig(version="2.3", min_duration=34), 34),
    ):
        result = drift_annotations(export, config, policy="exchange-and-drift/2.2")
        assert [(s.start, s.stop, s.direction) for s in result.intervals] == [
            (0, cut, "growth"),
            (cut, 96, "decline"),
        ]
