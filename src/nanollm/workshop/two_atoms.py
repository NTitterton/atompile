"""Enumerate reversible absolute refills and unequal exchanges on one parent."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from atompile import two_atoms as s
from atompile.fetch import digest

from . import second_split as prior

p, elastic = prior.p, prior.elastic


def source():
    return prior.source() | {
        s.__name__: digest(Path(s.__file__)),
        __name__: digest(Path(__file__)),
        "refill_runner": digest(Path("scripts/workshop/two_atoms.py")),
    }


def candidates(ids, k):
    s.formula(k)
    gaps = p.openings(ids)
    if k == "restore":
        for g in gaps:
            if len(g) == 2:
                yield [], list(g)
    else:
        adj = p.graph()
        for cut in p.removable(ids):
            for g in gaps:
                if len(g) - len(cut) == s.NET[k] and not prior.connected(cut, g, adj):
                    yield list(cut), list(g)


def inspect(stock, root, k, cut, gap):
    parent = root["root"]
    base = set(parent["removed"])
    ids = sorted(base.difference(gap).union(cut))
    h = s.e.cut.edge.stamp(ids)
    if h in root["known"]:
        raise p.c.Rejected("measured")
    driver, body = p.c.stock()
    built = body.build(ids)
    if (
        tuple(gap) not in p.removable(ids)
        or cut
        and tuple(cut) not in p.openings(ids)
        or set(ids).difference(cut).union(gap) != base
        or (*p.composition(built.part), p.c.mass(driver.atoms) + p.c.mass(built.part.atoms))
        != s.formula(k)
    ):
        raise ValueError("Inconsistent reverse edit or mass")
    row = dict(
        parent=parent["carbon_sha256"],
        carbon_sha256=h,
        remove=cut,
        fill=gap,
        caps=len(built.caps),
        center_change_A=built.checks["center_change_angstrom"],
        seen_spring=h in root["previous"],
    )
    if s.change(stock, root, k, row) != ids:
        raise ValueError("Reconstruction failed")
    return row


def menu(stock, root, k, reverse):
    parent = root["root"]
    moves = list(candidates(parent["removed"], k))
    accepted = []
    skipped = Counter()
    track = []
    for cut, gap in reversed(moves) if reverse else moves:
        try:
            row = inspect(stock, root, k, cut, gap)
        except p.c.Rejected as exc:
            note = str(exc)
            if note not in ("measured", "imbalance"):
                raise
            skipped[note] += 1
        else:
            note = row["carbon_sha256"]
            accepted.append(row)
        track.append([cut, gap, note])
    if reverse:
        track.reverse()
        accepted.reverse()
    return dict(
        start=parent["carbon_sha256"],
        count=len(moves),
        formula=list(s.formula(k)),
        menu=s.stamp(track),
        accepted=accepted,
        rejections=dict(skipped),
    )


def prepare(reverse):
    stock, roots = s.inputs()
    group = s.GROUPS[::-1] if reverse else s.GROUPS
    out = {k: menu(stock, roots[s.START], k, reverse) for k in group}
    return dict(version="two-atoms-menus-1", protocol=s.PIN, source=source(), panels=out)


def measure(stock, root, k, panel, reverse):
    out = []
    for row in reversed(panel["accepted"]) if reverse else panel["accepted"]:
        if inspect(stock, root, k, row["remove"], row["fill"]) != row:
            raise ValueError("New geometry")
        ids = s.change(stock, root, k, row)
        wheel = p.c.stock()[1].build(ids)
        values = elastic.stiffness(wheel.part)
        out.append(
            dict(
                carbon_sha256=row["carbon_sha256"],
                k_A2=values,
                margin=s.e.margin(root["calibration"], values),
            )
        )
    if reverse:
        out.reverse()
    return out
