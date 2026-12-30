"""Require the decisions for both gear studies before scoring any revision."""

from __future__ import annotations

from pathlib import Path

from atompile import one_tooth_scores as scoring
from atompile.fetch import digest

from . import combination_forces as tables
from . import one_tooth_players as players

b, g, q = players.b, scoring.g, scoring.q
OUT = Path("reports/one-tooth-results.json")
DETAIL = Path("reports/one-tooth-results.json.gz")


def locked(pin, seal, related):
    if len(related) != 2:
        raise ValueError("Commit both encodings before grading")
    book = b.sweep.verify_file(b.OBS, seal)
    if book["tables"] != digest(tables.REPORT) or book["plan"] != digest(b.PLAN):
        raise ValueError("Feedback came from different tables")
    note, probs, obs = players.locked(pin, seal)
    sealed = {}
    for order, key in zip(q.ORDERS, related, strict=True):
        other, _ = players.probes.locked(order, key, seal)
        if order == "ranked" and any(
            note["runs"][0]["prefix"][k] != other["runs"][0]["prefix"][k]
            for k in ("sha256", "plan", "torch", "cuda")
        ):
            raise ValueError("Not the same observations in the two experiments")
        sealed[order] = key
    meta = dict(
        version="one-tooth-scores-1",
        protocol=players.f.labels.PIN,
        study=b.PIN,
        plan=book["plan"],
        observations=seal,
        models=note["models"],
        choices=pin,
        related=sealed,
        tables=book["tables"],
        source={
            **players.source(),
            **b.a.modules(scoring, tables, q, q.c),
            __name__: digest(Path(__file__)),
        },
    )
    return meta, obs, note["picks"], probs


def rows(root, meta, probes, reverse):
    tables.validate(root, meta["plan"], meta["tables"])
    blocked = b.t.excluded()
    output = []
    for i in range(len(q.LOCATIONS))[:: (-1 if reverse else 1)]:
        pair = tables.measured(root, i)
        local = probes[i * q.BANDS : (i + 1) * q.BANDS]
        output.extend(scoring.measured(pair, i, local, blocked, reverse))
        if len(output) % 60 == 0:
            print("checked" if reverse else "measured", len(output), flush=True)
    return sorted(output, key=lambda k: k["id"])


def grade(pin, seal, related, root, verify, reserve):
    from . import cache

    meta, obs, picks, probs = locked(pin, seal, related)
    cache.budget(OUT.parent, reserve, 15_000_000)
    if root is None:
        if not verify:
            raise ValueError("Need force tables for the first measurement")
        data = b.restore(DETAIL)
    else:
        data = rows(root, meta, obs, verify)
    summary = scoring.grade(data, obs, b.t.excluded(), picks, probs)
    key = b.seal(data, DETAIL, verify)
    b.sweep.record(OUT, dict(**meta, raw=key, results=summary), verify)
    return digest(OUT)
