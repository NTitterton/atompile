"""Explore two cuts and one fill, then refine the new carbon surface."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path

from atompile import split_paths as s
from atompile.fetch import digest

from . import evolving_paths as old

p, elastic = old.p, old.old


def source():
    return old.source() | {
        s.__name__: digest(Path(s.__file__)),
        __name__: digest(Path(__file__)),
        "split_runner": digest(Path("scripts/workshop/split_paths.py")),
    }


def connected(a, b, adj):
    return bool(set(a) & set(b)) or any(j in b for i in a for j in adj[i])


def candidates(ids, offset):
    s.formula(offset)
    adj = p.graph()
    gaps = p.openings(ids)
    for a, b in combinations(p.removable(ids), 2):
        if connected(a, b, adj):
            continue
        for gap in gaps:
            if len(a) + len(b) == len(gap) + offset and not connected(a + b, gap, adj):
                yield [list(a), list(b)], list(gap)


def inspect(stock, prior, loss, remove, fill, seen):
    ids = sorted(prior.difference(fill).union(*remove))
    h = s.e.cut.edge.stamp(ids)
    if h in seen:
        raise p.c.Rejected("repeated")
    if not stock.witness(ids):
        raise p.c.Rejected("no witness")
    driver, body = p.c.stock()
    built = body.build(ids)
    gaps = p.openings(ids)
    if tuple(fill) not in p.removable(ids) or any(tuple(q) not in gaps for q in remove):
        raise p.c.Rejected("irreversible")
    if frozenset(ids).union(fill).difference(*remove) != prior or (
        *p.composition(built.part),
        p.c.mass(driver.atoms) + p.c.mass(built.part.atoms),
    ) != s.formula(loss):
        raise ValueError("Wrong reverse move or atom count")
    row = dict(
        carbon_sha256=h,
        caps=len(built.caps),
        center_change_A=built.checks["center_change_angstrom"],
        remove=remove,
        fill=fill,
        parent=s.e.cut.edge.stamp(sorted(prior)),
    )
    s.geometry(row)
    if s.change(stock, prior, row, loss, len(remove) == 2) != frozenset(ids):
        raise ValueError("Incorrect carbon identity")
    return row, ids


def menu(stock, parent, loss, reverse):
    moves = list(candidates(parent["removed"], loss))
    base = frozenset(parent["removed"])
    accepted = []
    skipped = Counter()
    track = []
    seen = set()
    for remove, fill in reversed(moves) if reverse else moves:
        try:
            row, _ = inspect(stock, base, loss, remove, fill, seen)
        except p.c.Rejected as exc:
            note = str(exc)
            if note not in s.MINUS or note == "repeated":
                raise
            skipped[note] += 1
        else:
            note = row["carbon_sha256"]
            seen.add(note)
            accepted.append(row)
        track.append([remove, fill, note])
    if reverse:
        track.reverse()
        accepted.reverse()
    return dict(
        start=parent["carbon_sha256"],
        count=len(moves),
        formula=list(s.formula(loss)),
        menu=s.stamp(track),
        accepted=accepted,
        rejections=dict(skipped),
    )


def prepare(reverse):
    stock, roots = s.inputs()
    out = {}
    for start, n in s.groups()[::-1] if reverse else s.groups():
        root = roots[start]["root"]
        name = s.key(start, n)
        out[name] = menu(stock, root, n, reverse)
    return dict(version="split-menus-1", protocol=s.PIN, source=source(), panels=out)


def stream(stock, loss, prior, order, est, log, index, seen):
    for rank, move in enumerate(order):
        log["examined"] += 1
        try:
            row, ids = inspect(stock, prior, loss, [list(move.remove)], list(move.fill), seen)
        except p.c.Rejected as exc:
            skip = str(exc)
            if skip not in s.MINUS:
                raise
            log["skipped"][skip] = log["skipped"].get(skip, 0) + 1
            continue
        seen.add(row["carbon_sha256"])
        log["sent"] += 1
        score, work = est[move]
        yield dict(row, stream=index, rank=rank, lower=list(work), estimate=score), ids


def next_batch(stock, root, loss, lookup, previous, depth):
    logs, streams = [], []
    seen = set(lookup)
    cache = {}
    for j, (anchor, parent) in enumerate(s.parents(previous, depth)):
        h = parent["carbon_sha256"]
        prior = lookup[h]
        if h not in cache:
            ids = sorted(prior)
            moves = p.choices(ids)
            pred = old.field.estimate(
                ids, parent["k_A2"], stock.features, moves, radius=s.e.RADIUS, outside=True
            )
            cache[h] = {m: t.lower for m, t in pred.items()}
        cal = root["calibration"][anchor]
        estimate = {m: (s.project(cal, b), b) for m, b in cache[h].items()}
        order = sorted(estimate, key=lambda m: (-estimate[m][0], m))
        trace = [[list(m.remove), list(m.fill), estimate[m][0]] for m in order]
        log = dict(
            parent=h,
            anchor=anchor,
            available=len(order),
            order=s.stamp(trace),
            examined=0,
            skipped={},
            sent=0,
        )
        logs.append(log)
        streams.append(stream(stock, loss, prior, order, estimate, log, j, seen))
    batch = []
    while len(batch) < s.COUNT:
        before = len(batch)
        for gen in streams:
            proposal = next(gen, None)
            if proposal is not None:
                batch.append(proposal)
                if len(batch) == s.COUNT:
                    break
        if len(batch) == before:
            break
    s.inspect_streams(logs, s.parents(previous, depth), [row for row, _ in batch])
    return logs, batch


def measure(stock, root, loss, lookup, prior, panel, depth, reverse):
    if depth:
        logs, batch = next_batch(stock, root, loss, lookup, prior, depth)
    else:
        original = frozenset(root["root"]["removed"])
        logs = []
        batch = [
            (row, sorted(s.change(stock, original, row, loss, True))) for row in panel["accepted"]
        ]
    solved = []
    driver, body = p.c.stock()
    for row, ids in reversed(batch) if reverse else batch:
        machine = body.build(ids)
        if (
            len(machine.caps) != row["caps"]
            or machine.checks["center_change_angstrom"] != row["center_change_A"]
            or (*p.composition(machine.part), p.c.mass(driver.atoms) + p.c.mass(machine.part.atoms))
            != s.formula(loss)
            or s.e.cut.edge.stamp(ids) != row["carbon_sha256"]
        ):
            raise ValueError("Different material, balance or layout")
        k = elastic.stiffness(machine.part)
        solved.append(dict(row, k_A2=k, margin=s.margins(root["calibration"], k)))
    if reverse:
        solved.reverse()
    return dict(round=depth, menus=logs, rows=solved)
