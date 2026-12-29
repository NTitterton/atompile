"""Select fixed-mass teeth at five angular resolutions from the same lag grid."""

from __future__ import annotations

from collections import Counter

from . import pattern_costs as cost

game, ring = cost.game, cost.ring
PER_PITCH = (16, 32, 64, 128, 256)
FINE = PER_PITCH[-1]
SIZE = 16 * FINE
LAGS = 1401
LEVELS = (925, -925, 750, -750, 1100, -1100)
INTERVALS = 512


def factor(row, i):
    if (
        set(row) != {"index", "teeth", "ticks"}
        or type(row["index"]) is not int
        or row["index"] != i
        or len(row["ticks"]) != 2
    ):
        raise ValueError("Unordered samples or missing sign")
    scope = tuple(row["teeth"])
    cost.expansion(scope)
    values = []
    for plus, minus in zip(*row["ticks"], strict=True):
        ticks = (cost.encode(plus), cost.encode(minus))
        missed = sum(x < -cost.MAX for x in ticks)
        values.append((missed, sum(x * x for x in ticks if x >= -cost.MAX)))
    return ring.Factor(scope, tuple(values))


def subset(rows, step):
    if len(rows) != SIZE or step not in PER_PITCH:
        raise ValueError("Incomplete grid or wrong resolution")
    return rows[:: FINE // step]


def compress(factors):
    """Sum costs with the same scope before expanding any short repeats."""
    tables = {}
    for f in factors:
        current = tables.setdefault(f.sites, [[0, 0] for _ in f.costs])
        for acc, (n, loss) in zip(current, f.costs, strict=True):
            acc[0] += n
            acc[1] += loss
    return [ring.Factor(key, tuple(map(tuple, entries))) for key, entries in sorted(tables.items())]


def matrices(rows):
    return [factor(row, i) for i, row in enumerate(rows)]


def at(rows, word):
    x = ring.digits(game.read(word))
    result = []
    for row in rows:
        pos = ring.index(x[k] for k in row["teeth"])
        result.append([cost.encode(v[pos]) for v in row["ticks"]])
    return result


def inventory(rows):
    factors = matrices(rows)
    if len(factors) != SIZE:
        raise ValueError("Missing angular records")
    counts = Counter(len(f.sites) for f in factors)
    return dict(
        angles=len(factors),
        readings=2 * sum(len(f.costs) for f in factors),
        scopes={str(k): v for k, v in sorted(counts.items())},
        missed=sum(n for f in factors for n, _ in f.costs),
    )


def optimize(tables, period, blocked, reverse):
    for skip, item in enumerate(ring.ordered(tables, period, reverse)):
        n, error, key = item
        if key in blocked:
            continue
        seq = ring.digits(key)
        if seq[:period] * (16 // period) != seq or ring.evaluate(tables, seq) != item:
            raise ValueError("Mismatch after ring elimination")
        return dict(word=game.name(key), misses=n, squared_ticks=error, skipped=skip)
    raise ValueError("No eligible pattern")


def resolved(factors, blocked, reverse):
    tables = compress(factors)
    best = {}
    previous = None
    for period in ring.PERIODS:
        item = optimize(tables, period, blocked, reverse)
        expected = (item["misses"], item["squared_ticks"], game.read(item["word"]))
        if previous is not None and previous < expected:
            raise ValueError("Worse result after relaxing the period")
        if ring.evaluate(factors, ring.digits(expected[2])) != expected:
            raise ValueError("Different score with the uncompressed grid")
        best[str(period)] = item
        previous = expected
    return best


def assignments(best):
    if set(best) != set(map(str, PER_PITCH)):
        raise ValueError("Incomplete optimization")
    result = dict(game.NOMINAL)
    for step in PER_PITCH:
        items = best[str(step)]
        if set(items) != set(map(str, ring.PERIODS)):
            raise ValueError("Missing periods")
        for period in ring.PERIODS:
            word = items[str(period)]["word"]
            game.read(word)
            if word[:period] * (16 // period) != word:
                raise ValueError("Period mismatch")
            if step == FINE or period in (1, 16):
                result[f"s{step}-p{period}"] = word
    return result
