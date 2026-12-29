"""How often does a balanced pattern beat the best repeated tooth on the search grid?"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import tooth_counts as counts
from nanollm.workshop import tooth_scan as scan

p = scan.p
m, t = p.m, p.t
OUT = Path("reports/tooth-counts.json")


def illegal(offset, delta, cap):
    """Prune pairs of half sums with a separate upper bound for each left half.

    For each remaining pair evaluate the actual length. The public inventory
    fixes a digest of the sorted list and the extreme displacement.
    """
    a, b = m.sums(delta[:8]) + offset, m.sums(delta[8:])
    j = np.argsort(b[:, 0], kind="stable")
    x, y = a.T
    if x.min() + b[:, 0].min() <= 0:
        raise ValueError("Expected positive combined displacement on x")
    extent = np.maximum(abs(y + b[:, 1].min()), abs(y + b[:, 1].max()))
    lo = np.sqrt(np.maximum((cap - 1e-10) ** 2 - extent**2, 0)) - x - 1e-10
    start = np.searchsorted(b[j, 0], lo)
    bad = []
    for i in np.flatnonzero(start < len(b)):
        right = j[start[i] :]
        d = np.linalg.norm(a[i] + b[right], axis=1)
        if (abs(d - cap) < 1e-10).any():
            raise ValueError("Ambiguous balance")
        bad.extend((int(i) * len(b) + right[d > cap]).tolist())
    return np.array(sorted(bad), dtype="<u4")


def geometry(name):
    first = m.design(m.decode(p.number(name)))
    delta = m.moments(p.partition()) / m.c.mass(first.machine.follower.atoms)
    return m.total_shift(first), delta


def blocked():
    geom = m.s.read(t.INVENTORY)["balance"]
    req = geom["combined"]
    ids = illegal(*geometry("0" * 16), geom["maximum"])
    if (
        hashlib.sha256(ids.tobytes()).hexdigest() != req["exclusion_sha256"]
        or len(ids) != req["violations"]
        or len(set(ids)) != len(ids)
        or 4**16 - len(ids) != geom["within"]
        or req["worst"] not in ids
    ):
        raise ValueError("Balance list changed")
    return counts.patterns(ids)


def thresholds(base, best):
    # Integer lengths so exact ties stay out of a strict improvement.
    return {
        "better": base,
        "tied_or_better": base + 1,
        **{f"over_{i}pct": (base * (100 - i) ** 2 + 9999) // 10000 for i in (1, 2, 3)},
        "near_minimum": best * 1001**2 // 1000**2 + 1,
        "optimum": best + 1,
        "below_minimum": best,
    }


def by_period(terms, limits, excluded, all_counts):
    seq = np.tile(counts.patterns(np.arange(4**8))[:, 8:], (1, 2))
    losses = counts.losses(terms, seq)
    period = counts.periods(seq)
    removed = counts.periods(excluded)
    rejected = counts.losses(terms, excluded)
    rows = {}
    for p in (1, 2, 4, 8):
        r = losses[period == p]
        b = rejected[removed == p]
        data = {name: int((r < v).sum() - (b < v).sum()) for name, v in limits.items()}
        rows[str(p)] = dict(population=len(r) - len(b), excluded=len(b), **data)
    all_values = dict(
        population=4**16 - len(excluded),
        excluded=len(excluded),
        **{k: r["eligible"] for k, r in all_counts.items()},
    )
    rows["16"] = {k: v - sum(r[k] for r in rows.values()) for k, v in all_values.items()}
    for key, row in rows.items():
        if (
            not 0 <= row["better"] <= row["tied_or_better"] <= row["population"]
            or row["below_minimum"]
            or row["excluded"] < 0
            or sum(r["population"] + r["excluded"] for k, r in rows.items() if int(k) <= int(key))
            != 4 ** int(key)
        ):
            raise ValueError("Invalid population by period")
    return rows


def analyze(start):
    plan = p.restore(scan.PICK)
    tables = t.restore()
    terms = counts.compact(t.factor(row) for row in tables)
    winners = plan["best"]
    reference = winners["1"]["squared_ticks"]
    optimum = winners["16"]["squared_ticks"]
    for drawing, row in plan["drawings"].items():
        if drawing != p.ORIGINAL:
            v = int(counts.losses(terms, counts.patterns([p.number(drawing)]))[0])
            if row["score"] != dict(misses=0, squared_ticks=v):
                raise ValueError("Changed torque score")
    excluded = blocked()
    parts = counts.split(terms, start)
    limits = thresholds(reference, optimum)
    tally = counts.tally(parts, list(limits.values()), counts.losses(terms, excluded))
    totals = dict(zip(limits, tally, strict=True))
    groups = by_period(terms, limits, excluded, totals)
    response = {}
    for n in ("1", "16"):
        name = winners[n]["name"]
        keys = counts.deviations(terms, p.number(name))
        shifts = []
        offset, delta = geometry("0" * 16)
        for j in range(16):
            s = []
            for k in range(4):
                test = list(map(int, name))
                test[j] = k
                s.append(float(np.linalg.norm(offset + delta[np.arange(16), test].sum(0))))
            shifts.append(s)
        response[name] = dict(loss=keys, shift_A=shifts)
    if not totals["optimum"]["eligible"] or totals["below_minimum"]["eligible"]:
        raise ValueError("Optimum disagrees with named entry")
    return dict(
        version="tooth-counts-1",
        input=scan.PICK,
        contact=plan["summary"],
        specification=t.PIN,
        script=t.digest(Path(__file__)),
        implementation=t.digest(Path(counts.__file__)),
        cutoff_exclusive=limits,
        counts=totals,
        minimum_period=groups,
        single_edits=response,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = analyze(5 if args.verify else 0)
    if args.record:
        with args.out.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
            f.write("\n")
    if report != m.s.read(args.out):
        raise ValueError("Count depends on the partition")
    print("Verified counts", t.digest(args.out))


if __name__ == "__main__":
    main()
