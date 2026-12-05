"""Score installed candidate code on eight preregistered checks. Run outside the checkout."""

import json
import random
import sys
from pathlib import Path


def main(wheel: Path) -> None:
    sys.path.insert(0, str(wheel.resolve()))
    from regimex import mixed_scores

    assert str(wheel.resolve()) in mixed_scores.__file__
    sources = ("simulator", "known_direction")
    blank = ((0, 0, 0),) * 3
    good = ((16, 0, 0), (12, 0, 0), (22, 0, 0))
    poor = ((0, 3, 5), (1, 2, 6), (0, 4, 6))
    mixed = [(sources[0], good), (sources[1], poor)]

    def aggregate(rows):
        return [[sum(r[i][j] for _, r in rows) for j in range(3)] for i in range(3)]

    def score(counts):
        return sum(2 * t / (2 * t + f + n) if t + f + n else 0 for t, f, n in counts) / 3

    def payload(rows):
        record = {"pooled_macro_f1": score(aggregate(rows))}
        fs = []
        for source in sources:
            group = [r for r in rows if r[0] == source]
            counts = aggregate(group)
            f1 = score(counts) if any(t + n for t, _, n in counts) else None
            record[source] = {"group_count": len(group), "interval_macro_f1": f1} if group else None
            if f1 is not None:
                fs.append(f1)
        record["equal_source_macro_f1"] = sum(fs) / 2 if len(fs) == 2 else None
        return record

    def check(rows, transform=None, reject=False):
        data = payload(rows)
        if transform:
            transform(data)
        try:
            mixed_scores.MixedIntervalScores.model_validate(data).check_counts(iter(rows))
        except ValueError:
            return reject
        return not reject

    def fake_average(data):
        data["pooled_macro_f1"] = data["equal_source_macro_f1"]

    def fake_score(data):
        data["pooled_macro_f1"] = (data["pooled_macro_f1"] + 0.3) % 1

    def counterfeit_source(data):
        data[sources[0]]["interval_macro_f1"] = 0.5
        data["equal_source_macro_f1"] = (0.5 + data[sources[1]]["interval_macro_f1"]) / 2

    def randomized():
        rng = random.Random(731)
        for _ in range(80):
            rows = [
                (source, [[rng.randrange(20) for _ in range(3)] for _ in range(3)])
                for source in sources
                for _ in range(rng.randrange(1, 5))
            ]
            rng.shuffle(rows)
            if not (check(rows) and check(rows, fake_score, True)):
                return False
        return True

    probes = [
        lambda: check(mixed),
        lambda: check(mixed, fake_average, True),
        lambda: check(mixed, fake_score, True),
        lambda: all(check([(s, r)]) for s in sources for r in (good, blank)),
        lambda: all(
            check([(sources[0], blank), (sources[1], r)]) for r in (blank, poor, ((0, 4, 0),) * 3)
        ),
        lambda: (
            check(mixed, counterfeit_source, True)
            and check(mixed, lambda d: d[sources[0]].update(group_count=2), True)
        ),
        lambda: check([*mixed, mixed[0], mixed[0]]),
        randomized,
    ]
    results = []
    for probe in probes:
        try:
            results.append(bool(probe()))
        except Exception as exc:
            print(type(exc).__name__, file=sys.stderr)
            results.append(False)
    print(json.dumps(results))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
