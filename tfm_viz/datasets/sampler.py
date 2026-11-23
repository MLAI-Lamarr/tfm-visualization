"""Draws a spec's samples: a stream of points per source, then balancing, label noise, a split
with every class in train and test, and missing cells.

Order of random draws for one sample (a TypeScript port must keep it):
  1. points from the source's stream: synthetic = per point every feature expression in order,
     then the label expression; sklearn / csv = a lazy Fisher-Yates over the table's rows
     (one draw per point: row i swaps with a random one in [i, n)).
     Not balanced: the first `rows` points. Balanced: points are kept while their class is
     below its quota (rows // k, the first rows % k classes one more).
  2. label noise (only if label_noise > 0): per row one draw; if below label_noise, one more
     picks a random other class.
  If a class then has fewer than 2 rows, steps 1-2 repeat with a new stream (same rng).
  3. split: one shuffle of the row order. Test takes the first row of every class in that order,
     train the next one; the remaining rows fill test, then train, in that order. Each side
     keeps the shuffled order; train rows come first in the sample.
  4. missing (only if missing > 0): per row of the sample, per feature, one draw; below `missing`
     sets the cell to NaN.

Regression (the label is the target): 1. the first `rows` points (no balancing, no label noise, no
class check); 3. split: one shuffle of the row order, its first rows - train_size rows are test, the
rest train, each side in the shuffled order (train first in the sample); 4. missing as above.
"""
import math
from collections.abc import Iterator

from tfm_viz.datasets.errors import SpecError
from tfm_viz.datasets.prng import Rng
from tfm_viz.datasets.spec import Spec, check_sizes

MAX_ATTEMPTS = 100
DRAWS_PER_ROW = 1000  # balancing gives up after rows * DRAWS_PER_ROW synthetic points

Point = tuple[list[float], float]  # features, class index (an int) or target


def _synthetic_points(spec: Spec, rng: Rng) -> Iterator[Point]:
    k = len(spec.classes)
    while True:
        env: dict[str, float] = {}
        for name, expression in spec.features:
            value = expression(env, rng)
            if not math.isfinite(value):
                raise SpecError(f"feature {name} = {expression.source} gave {value} (at {env})")
            env[name] = value
        label = spec.label(env, rng)
        if spec.regression:
            if not math.isfinite(label):
                raise SpecError(f"label {spec.label.source} gave {label} at {env}; the target must be a finite number")
            yield list(env.values()), float(label)
            continue
        if not (float(label).is_integer() and 0 <= label < k):
            raise SpecError(f"label {spec.label.source} gave {label} at {env}; it must be a class "
                            f"index 0..{k - 1} (classes: {', '.join(spec.classes)})")
        yield list(env.values()), int(label)


def _table_points(spec: Spec, rng: Rng) -> Iterator[Point]:
    x, y = spec.table.features, spec.table.labels
    order = list(range(len(x)))
    for i in range(len(order)):
        j = i + rng.below(len(order) - i)
        order[i], order[j] = order[j], order[i]
        label = y[order[i]]
        yield x[order[i]].tolist(), float(label) if spec.regression else int(label)


def points(spec: Spec, rng: Rng) -> Iterator[Point]:
    return _synthetic_points(spec, rng) if spec.table is None else _table_points(spec, rng)


def _pool(spec: Spec, rng: Rng, names: list[str]) -> list[Point]:
    k = len(names)
    stream = points(spec, rng)
    if not spec.balanced:
        pool = [p for _, p in zip(range(spec.rows), stream)]
        if len(pool) < spec.rows:
            raise SpecError(f"the source has only {len(pool)} rows, the spec asks for {spec.rows}")
        return pool
    quota = [spec.rows // k + (c < spec.rows % k) for c in range(k)]
    counts = [0] * k
    pool: list[Point] = []
    limit = spec.rows * DRAWS_PER_ROW
    for drawn, point in enumerate(stream):
        if drawn >= limit:
            break
        if counts[point[1]] < quota[point[1]]:
            counts[point[1]] += 1
            pool.append(point)
            if len(pool) == spec.rows:
                return pool
    rare = ", ".join(f"'{names[c]}' ({counts[c]} of {quota[c]})" for c in range(k) if counts[c] < quota[c])
    raise SpecError(f"can't balance the classes: too rare after {min(drawn + 1, limit)} draws: {rare}")


def split(labels: list[int], train_size: int, rng: Rng) -> tuple[list[int], list[int]]:
    """Train and test row indices, every class on both sides (step 3 above)."""
    order = rng.shuffle(list(range(len(labels))))
    test: set[int] = set()
    train: set[int] = set()
    for side in (test, train):
        seen: set[int] = set()
        for i in order:
            if i not in test and i not in train and labels[i] not in seen:
                seen.add(labels[i])
                side.add(i)
    test_size = len(labels) - train_size
    for i in order:
        if i not in test and i not in train:
            (test if len(test) < test_size else train).add(i)
    return [i for i in order if i in train], [i for i in order if i in test]


def regression_split(rows: int, train_size: int, rng: Rng) -> tuple[list[int], list[int]]:
    """Train and test row indices of a regression sample: the shuffled order's first rows - train_size are test."""
    order = rng.shuffle(list(range(rows)))
    test_size = rows - train_size
    return order[test_size:], order[:test_size]


def draw_sample(spec: Spec, seed: int) -> tuple[list[list[float]], list[float]]:
    """One sample: rows (train first, NaN = missing) and class indices (or targets for regression)."""
    names = spec.class_names
    k = len(names)
    check_sizes(spec)
    rng = Rng(seed)
    if spec.regression:
        pool = _pool(spec, rng, names)
        train, test = regression_split(len(pool), spec.train_size, rng)
        return _missing(spec, [list(pool[i][0]) for i in train + test], rng), [pool[i][1] for i in train + test]
    for _ in range(MAX_ATTEMPTS):
        pool = _pool(spec, rng, names)
        labels = [label for _, label in pool]
        if spec.label_noise > 0:
            for i in range(len(labels)):
                if rng.next() < spec.label_noise:
                    labels[i] = (labels[i] + 1 + rng.below(k - 1)) % k
        counts = [labels.count(c) for c in range(k)]
        if min(counts) >= 2:
            break
    else:
        rare = ", ".join(f"'{names[c]}'" for c in range(k) if counts[c] < 2)
        raise SpecError(f"class {rare} has fewer than 2 rows in {MAX_ATTEMPTS} attempts; "
                        f"make it more likely, set balanced or use more rows")
    train, test = split(labels, spec.train_size, rng)
    order = train + test
    return _missing(spec, [list(pool[i][0]) for i in order], rng), [labels[i] for i in order]


def _missing(spec: Spec, rows: list[list[float]], rng: Rng) -> list[list[float]]:
    """Step 4: missing cells."""
    if spec.missing > 0:
        for row in rows:
            for c in range(len(row)):
                if rng.next() < spec.missing:
                    row[c] = math.nan
    return rows
