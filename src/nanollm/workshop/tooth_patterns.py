"""Close the ring, check the mass shift and lock all controls before motion."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import tooth_loading as t

m, ring = t.m, t.ring
PICKS = Path("reports/tooth-patterns.json")
ORIGINAL = "mask963"


def label(key):
    return "".join(map(str, ring.digits(key)))


def number(name):
    if not isinstance(name, str) or len(name) != m.N or set(name) - set("0123"):
        raise ValueError("Invalid indexed pattern")
    return int(name, 4)


@lru_cache(maxsize=48)
def assembly(name):
    if name == ORIGINAL:
        ref, _, driver = m.base()
        _, rigs, desc = m.s.record(
            963, m.c.Body(ref.part), m.BODY, ref, m.s.deletion_ids()[m.BODY], driver, ref
        )
        return rigs["fixed"].machine, dict(
            **{k: v for k, v in desc.items() if k != "name"}, name=ORIGINAL
        )
    item = m.design(m.decode(number(name)))
    if item.name != name:
        raise ValueError("Changed tooth codes")
    m.verify_atoms(item, partition())
    return item.machine, item.description()


@lru_cache(maxsize=1)
def partition():
    return m.split()


def eligible(name):
    if name == ORIGINAL:
        return True
    desc = assembly(name)[1]
    return all(
        desc[k] <= t.settings()["max_shift_A"]
        for k in ("total_change_A", "tooth_change_A", "body_change_A")
    )


def exact_score(readings):
    count = loss = 0
    for x in readings:
        if type(x) is int:
            loss += x * x
        elif x in t.STOPS:
            count += 1
        else:
            raise ValueError("Invalid torque error")
    return count, loss


def entries(rows, name):
    codes = ring.digits(number(name))
    out = []
    for row in rows:
        k = ring.index(codes[j] for j in row["teeth"])
        out.extend(column[k] for column in row["ticks"])
    return out


def exhaustive(tables, period, accept=eligible):
    """Independent enumeration of every shorter repeat, including ties."""
    if type(period) is not int or period not in ring.PERIODS[:-1]:
        raise ValueError("Only the shorter periods can be enumerated")
    keys = np.arange(4**period, dtype=np.int64)
    seq = np.array([(keys >> (2 * (period - 1 - j % period))) & 3 for j in range(m.N)])
    losses = np.zeros(len(keys), dtype=object)
    misses = np.zeros(len(keys), dtype=object)
    for z in tables:
        k = np.zeros(len(keys), dtype=np.int64)
        for j in z.sites:
            k = 4 * k + seq[j]
        values = np.array(z.costs, dtype=object)
        misses += values[k, 0]
        losses += values[k, 1]
    ranking = sorted(range(len(keys)), key=lambda i: (misses[i], losses[i], i))
    for i in ranking:
        candidate = ring.code(seq[:, i].tolist())
        if accept(label(candidate)):
            return int(misses[i]), int(losses[i]), candidate
    raise ValueError("No admissible pattern")


def select(tables, period, accept=eligible):
    order = ring.ordered(tables, period)
    backward = ring.ordered(tables, period, True)
    skips = []
    for result in order:
        if next(backward) != result:
            raise ValueError("Different cyclic optima")
        name = label(result[2])
        if accept(name):
            if period < m.N and exhaustive(tables, period, accept) != result:
                raise ValueError("Exhaustive search disagrees")
            return dict(name=name, misses=result[0], squared_ticks=result[1], rejected=skips)
        skips.append(name)
    raise ValueError("No admissible pattern")


def lineup(best):
    """Named comparisons count even when they end up using the same gear."""
    if set(best) != set(ring.PERIODS):
        raise ValueError("Missing repeat family")
    for i, name in best.items():
        number(name)
        if name[:i] * (m.N // i) != name:
            raise ValueError("Different period")
    full = best[m.N]
    fixed = best[1][0]
    motion = {
        **{"uniform-" + str(i): str(i) * m.N for i in ring.LETTERS},
        **{"period-" + str(i): best[i] for i in ring.PERIODS},
        "left": full[1:] + full[:1],
        "reversed": full[::-1],
        "reference": ORIGINAL,
    }
    restore = {"reset-" + str(i): full[:i] + fixed + full[i + 1 :] for i in range(m.N)}
    return dict(motion=motion, stationary_only=restore)


def selection(rows):
    tables = [t.factor(row) for row in rows]
    best = {i: select(tables, i) for i in ring.PERIODS}
    if any(
        (x["misses"], x["squared_ticks"], x["name"]) < (y["misses"], y["squared_ticks"], y["name"])
        for x, y in zip(list(best.values())[:-1], list(best.values())[1:], strict=True)
    ):
        raise ValueError("Shorter repeat beat its superset")
    order = lineup({i: item["name"] for i, item in best.items()})
    drawings = {}
    for group in order.values():
        for name in group.values():
            if name in drawings:
                continue
            desc = assembly(name)[1]
            if name == ORIGINAL:
                score = None
            else:
                x = entries(rows, name)
                a, b = exact_score(x)
                if ring.evaluate(tables, ring.digits(number(name))) != (a, b, number(name)):
                    raise ValueError("Changed score at assembly")
                score = dict(misses=a, squared_ticks=b)
            drawings[name] = dict(eligible=eligible(name), drawing=desc, score=score)
    if not all(drawings[r["name"]]["eligible"] for r in best.values()):
        raise ValueError("Invalid winning assembly")
    return dict(best={str(i): item for i, item in best.items()}, **order, drawings=drawings)


def inputs(seal):
    if digest(t.SUMMARY) != seal:
        raise ValueError("Changed tables")
    return dict(
        version="tooth-patterns-1",
        specification=t.PIN,
        summary=seal,
        selector=digest(Path(__file__)),
        ring=digest(Path(ring.__file__)),
        loading=digest(Path(t.__file__)),
        assembly=digest(Path(m.__file__)),
        body=digest(Path(m.s.__file__)),
        small=digest(m.s.CONFIG),
    )


def generate(seal):
    plan = inputs(seal)
    return dict(**plan, **selection(t.restore()))


def restore(pin, path=PICKS):
    if path.is_symlink() or digest(path) != pin:
        raise ValueError("Changed list of patterns")
    plan = m.s.read(path)
    if any(plan[k] != v for k, v in inputs(plan["summary"]).items()):
        raise ValueError("Different study or eligibility check")
    order = lineup({i: plan["best"][str(i)]["name"] for i in ring.PERIODS})
    if any(plan[k] != v for k, v in order.items()) or {
        n for d in order.values() for n in d.values()
    } != set(plan["drawings"]):
        raise ValueError("Missing inspections")
    for name, r in plan["drawings"].items():
        if r["drawing"] != assembly(name)[1] or r["eligible"] != eligible(name):
            raise ValueError("Different drawing")
    return plan
