"""Recombine signed torque error tables for any forward share or repeat length.

The local factors cover all 4**16 assignments. The much shorter candidate
list is sufficient only for the three recorded minimax comparisons.
"""

from __future__ import annotations

import re
from fractions import Fraction
from functools import cache

from . import guide, tables
from . import pattern_tables as original
from . import reversible_results as follow
from .snapshot import Snapshot

choose, results = follow.choices, follow.check
q = choose.q
ROOT = tables.DEFAULT / "tooth-directions"
QUESTIONS = [(n, p) for n in q.PER_PITCH for p in q.ring.PERIODS]
# (readings per gear, angular stride, initial angle, signed torques)
# Angle indices are in 1/1024 of an input pitch throughout.
GRIDS = {
    "previous": (1024, 16, 0, follow.LOADS),
    "interpolated": (4096, 4, 0, follow.LOADS),
    "refined": (8192, 2, 0, q.LEVELS),
    "quarter": (4096, 4, 1, follow.LOADS),
}
DESIGNS = dict(previous=2, interpolated=7, refined=7, quarter=9)
COUNTS = {k: original.COUNTS[k] for k in ("rotors", "edits", "layouts", "excluded")}
COUNTS.update(
    questions=dict(search=len(QUESTIONS)),
    solutions=dict(search=len(QUESTIONS)),
    contacts=dict(search=q.SIZE),
    candidates=dict(search=27851),
    roles=dict(search=4),
    changes=dict(search=19),
    settings=dict(verification=sum(DESIGNS.values())),
    signed={k: n * GRIDS[k][0] for k, n in DESIGNS.items()},
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("tooth-directions", {}).get("manifest")
    if type(sha256) is not str or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Need a trusted Tooth Directions manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected direction inventory")
    return db


def question(i):
    samples, period = QUESTIONS[q.game.integer(i, len(QUESTIONS))]
    span, axial, register, _ = q.game.PILOT
    return dict(
        id=i,
        per_pitch=samples,
        period=period,
        loads=list(follow.LOADS),
        span_mA=span,
        axial_mA=axial,
        register=register,
    )


def contact(row, i):
    # Both columns are dense, with the last named tooth varying fastest.
    if set(row) != {"turn1024", "teeth", "positive", "negative"} or (
        type(row["turn1024"]) is not int or row["turn1024"] != 4 * i
    ):
        raise ValueError("Unexpected contact order")
    terms = [row["positive"], row["negative"]]
    if len(row["teeth"]) not in (2, 3) or any(
        len(v) != 4 ** len(row["teeth"])
        or any(type(x) is not int or abs(x) > q.cost.MAX for x in v)
        for v in terms
    ):
        raise ValueError("Local contact must give both signs for every assignment")
    q.cost.expansion(tuple(row["teeth"]))
    return dict(index=i, teeth=row["teeth"], ticks=terms)


def problem(db):
    rows = [contact(row, i) for i, row in enumerate(original.rows(db, "contacts", "search"))]
    if q.inventory(rows) != dict(
        angles=4096, readings=500192, scopes={"2": 251, "3": 3845}, missed=0
    ):
        raise ValueError("Unexpected local contact inventory")
    return rows, original.exclusions(db)


def weighted(rows, positive):
    """Use integer costs even for a highly asymmetric duty cycle."""
    q.game.integer(positive, 101)
    factors = []
    for r in rows:
        scores = tuple(
            (0, positive * p**2 + (100 - positive) * m**2) for p, m in zip(*r["ticks"], strict=True)
        )
        factors.append(q.ring.Factor(tuple(r["teeth"]), scores))
    return factors


def evaluate(task, word, *, per_pitch=256):
    rows, blocked = task
    if q.game.read(word) in blocked:
        raise ValueError("Outside balance limit")
    if type(per_pitch) is not int:
        raise ValueError("Expected integer resolution")
    pairs = q.at(q.subset(rows, per_pitch), word)
    raw = results.checked(pairs, 16 * per_pitch, 2)
    return dict(
        positive=results.summary(raw[:, 0]),
        negative=results.summary(raw[:, 1]),
        combined=results.summary(raw),
    )


def solve(task, *, positive=50, period=16, per_pitch=256):
    """Find an exact optimum for one duty cycle, including ineligible-word filtering."""
    if type(period) is not int or period not in q.ring.PERIODS or type(per_pitch) is not int:
        raise ValueError("Unexpected resolution or period")
    rows, blocked = task
    terms = weighted(q.subset(rows, per_pitch), positive)
    item = q.optimize(q.compress(terms), period, blocked, False)
    result = evaluate(task, item["word"], per_pitch=per_pitch)
    cost = (
        positive * result["positive"]["squared_ticks"]
        + (100 - positive) * result["negative"]["squared_ticks"]
    )
    if item["misses"] or item["squared_ticks"] != cost:
        raise ValueError("Inconsistent weighted response")
    return dict(word=item["word"], skipped=item["skipped"], **result)


def shortlist(db):
    entries = []
    for r in original.rows(db, "candidates", "search"):
        key = q.game.read(r["word"])
        if entries and key <= entries[-1][0]:
            raise ValueError("Wrong candidate order")
        entries.append([key, r["positive_squared"], r["negative_squared"], r["eligible"]])
    if len(entries) != COUNTS["candidates"]["search"]:
        raise ValueError("Missing challenger")
    return entries


def settings(grid, index, word, delta, residual):
    if grid not in GRIDS:
        raise ValueError("Unknown signed series")
    q.game.integer(index, DESIGNS[grid])
    q.game.read(word)
    quarter = grid == "quarter"
    if (
        type(delta) is not int
        or delta != (follow.DELTAS[index // 3] if quarter else 0)
        or (
            grid in ("refined", "quarter")
            and (type(residual) not in (int, float) or not 0 <= residual <= 1e-5)
        )
        or (grid in ("previous", "interpolated") and residual != -1)
    ):
        raise ValueError("Invalid spacing or equilibrium residual")
    count, stride, first, loads = GRIDS[grid]
    span, axial, register, _ = q.game.PILOT
    return dict(
        series=grid,
        word=word,
        span_mA=span + delta,
        axial_mA=axial,
        register=register,
        delta_mA=delta,
        stride=stride,
        first=first,
        loads=list(loads),
        start=index * count,
        size=count,
        residual=residual,
    )


def roster(db):
    rows = list(original.rows(db, "settings", "verification"))
    if len(rows) != sum(DESIGNS.values()):
        raise ValueError("Missing measurement series")
    expected = {}
    k = 0
    for grid, n in DESIGNS.items():
        for i in range(n):
            row = rows[k]
            key = (grid, row["delta_mA"], row["word"])
            if key in expected or row != settings(grid, i, key[2], key[1], row["residual"]):
                raise ValueError("Duplicate or changed measurement series")
            expected[key] = row
            k += 1
    return expected


def unpack(table, job):
    import pyarrow as pa

    count, stride, first, loads = GRIDS[job["series"]]
    if (
        table.column_names != ["word", "delta_mA", "turn1024", "ticks"]
        or len(table) != count
        or any(col.null_count for col in table.columns)
        or table["ticks"].type != pa.list_(pa.int32())
        or table["turn1024"].to_pylist() != list(range(first, first + stride * count, stride))
        or table["word"].to_pylist() != [job["word"]] * count
        or table["delta_mA"].to_pylist() != [job["delta_mA"]] * count
    ):
        raise ValueError("Changed full-gear contacts")
    return results.checked(table["ticks"].to_pylist(), count, len(loads))


def direct(db, grid, word, delta=0, *, index=None):
    """Read exactly one signed grid. Use a cached roster to read several."""
    import pyarrow as pa

    if type(delta) is not int:
        raise ValueError("Expected integer offset in thousandths of an angstrom")
    entries = roster(db) if index is None else index
    key = (grid, delta, word)
    if key not in entries:
        raise ValueError("Unmeasured full drawing or offset")
    job = entries[key]
    batches = db.batches("signed", grid, offset=job["start"], take=job["size"])
    return unpack(pa.Table.from_batches(list(batches)), job)


def intersections(oracle):
    """All transitions of the minimum of lines, including ties resolved at just one point.

    The oracle returns (word, positive sum of squares, negative sum of squares)
    with a common tie order. A word minimizing at both ends wins in between.
    Otherwise intersect the two lines. If a third lies below that crossing,
    split the interval there and repeat. A tie confirms both adjoining pieces.
    """

    def cost(item, share):
        return share * item[1] + (1 - share) * item[2]

    lo, hi = Fraction(0), Fraction(1)
    turn = {lo: oracle(lo), hi: oracle(hi)}
    todo = [(lo, turn[lo], hi, turn[hi])]
    while todo:
        a, left, b, right = todo.pop()
        if left == right:
            continue
        diff = (left[1] - left[2]) - (right[1] - right[2])
        if diff <= 0:
            raise ValueError("Nondecreasing slopes for different winners")
        point = Fraction(right[2] - left[2], diff)
        if not a <= point <= b:
            raise ValueError("Optima must cross inside the interval")
        target = oracle(point)
        change = cost(target, point) - cost(left, point)
        if change > 0 or (change < 0 and point in (a, b)):
            raise ValueError("Inconsistent optimum at intersection")
        if not change:
            turn[point] = target
        else:
            todo.extend([(a, left, point, target), (point, target, b, right)])
    cuts = sorted(turn)
    entries = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        item = oracle((a + b) / 2)
        if any(cost(item, p) != cost(turn[p], p) for p in (a, b)):
            raise ValueError("Incomplete transition list")
        entries.append(
            dict(
                lo_n=a.numerator,
                lo_d=a.denominator,
                hi_n=b.numerator,
                hi_d=b.denominator,
                left_word=turn[a][0],
                right_word=turn[b][0],
                word=item[0],
                positive_squared=item[1],
                negative_squared=item[2],
            )
        )
    return entries


def envelope(task, *, period=16, per_pitch=256, reverse=False):
    """Find the best eligible drawing for every known positive share, using exact fractions."""
    if type(period) is not int or period not in q.ring.PERIODS or type(per_pitch) is not int:
        raise ValueError("Unexpected resolution or period")
    rows, blocked = task
    subset = q.subset(rows, per_pitch)
    # Aggregate the positive and negative squared ticks separately. Keep
    # arbitrary precision throughout the later products with rational shares.
    grouped = q.compress(
        q.ring.Factor(
            tuple(row["teeth"]), tuple((p**2, m**2) for p, m in zip(*row["ticks"], strict=True))
        )
        for row in subset
    )

    @cache
    def query(share):
        a = share.numerator
        b = share.denominator - a
        terms = [
            q.ring.Factor(t.sites, tuple((0, a * p + b * m) for p, m in t.costs)) for t in grouped
        ]
        picked = q.optimize(terms, period, blocked, reverse)
        word = picked["word"]
        seq = q.ring.digits(q.game.read(word))
        plus, minus, _ = q.ring.evaluate(grouped, seq)
        if picked["squared_ticks"] != a * plus + b * minus:
            raise ValueError("Different signed objective")
        return word, plus, minus

    return intersections(query)


def selection(rows, period, percent):
    """Look up a known mixture. Respect isolated boundary winners exactly."""
    if (
        type(period) is not int
        or period not in (1, 16)
        or type(percent) not in (int, Fraction)
        or not 0 <= percent <= 100
    ):
        raise ValueError("Request an exact percentage and period 1 or 16")
    share = Fraction(percent, 100)
    for r in rows:
        if r["period"] != period:
            continue
        a = Fraction(r["lo_n"], r["lo_d"])
        b = Fraction(r["hi_n"], r["hi_d"])
        if a <= share <= b:
            return r["left_word"] if share == a else r["right_word"] if share == b else r["word"]
    raise ValueError("Uncovered share")
