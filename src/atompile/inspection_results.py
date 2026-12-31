"""Grade one legal probe per edit, with the whole gear as the sampling unit."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from . import inspection_choices as c
from .fetch import digest

p = c.p
FILE = p.REPORT
DETAILS = FILE.with_name(FILE.name + ".gz")
LIMIT = 4_000_000


def total(x):
    return int(x.sum())


def rate(x):
    return dict(count=total(x), n=x.size, rate=total(x) / x.size)


def paired(left, right):
    if (
        left.dtype != bool
        or right.dtype != bool
        or left.shape != right.shape
        or left.ndim != 2
        or left.shape[1] != c.D
        or len(left) < 1
    ):
        raise ValueError("Expected a pair of hits for each proposal")
    difference = left.sum(1) - right.sum(1)
    return dict(
        a=total(left),
        b=total(right),
        n=left.size,
        both=total(left & right),
        neither=total(~(left | right)),
        a_only=total(left & ~right),
        b_only=total(right & ~left),
        drafts=dict(a=total(difference > 0), tie=total(difference == 0), b=total(difference < 0)),
        difference=total(difference) / left.size,
    )


def interval(changes, sampler):
    """Resample whole gears. Make all sums exact before converting to rates."""
    if (
        changes.shape != (p.EVAL,)
        or changes.dtype != np.int64
        or (np.abs(changes) > c.D).any()
        or sampler != p.BOOTSTRAP
    ):
        raise ValueError("Expected the frozen paired bootstrap")
    rng = np.random.default_rng(sampler["seed"])
    out = np.empty(sampler["draws"], np.int64)
    for j in range(0, len(out), sampler["block"]):
        part = out[j : j + sampler["block"]]
        sample = rng.integers(0, len(changes), size=(len(part), len(changes)), dtype=np.int64)
        part[:] = changes[sample].sum(axis=1)
    bounds = np.percentile(out, sampler["interval"], method=sampler["method"])
    return dict(
        n=len(out),
        seed=sampler["seed"],
        method=sampler["method"],
        unit="draft",
        bounds=(bounds / (p.EVAL * c.D)).tolist(),
        digest=c.dev.mark(out),
    )


def main_result(catches):
    a, b = p.PRIMARY
    left, right = catches[a], catches[b]
    return dict(
        left=a,
        right=b,
        **paired(left, right),
        bootstrap=interval(left.sum(1) - right.sum(1), p.BOOTSTRAP),
    )


def edits(matrix, ids):
    if (
        ids.shape != (len(matrix),)
        or ids.dtype != np.int64
        or matrix.shape != (len(ids), c.D)
        or ids.min() < 0
        or ids.max() >= c.D
    ):
        raise ValueError("A single legal edit is required")
    return matrix[np.arange(len(ids)), ids]


def design(added, removed, choices):
    good, bad = edits(added, choices), edits(removed, choices)
    net = good - bad
    return dict(
        strict=total((good > 0) & (bad == 0)),
        survives=total(bad == 0),
        unchanged=total((good == 0) & (bad == 0)),
        damaged=total(bad > 0),
        better=total(net > 0),
        tied=total(net == 0),
        worse=total(net < 0),
        restored=total(good),
        lost=total(bad),
        net=total(net),
        worst=int(net.min()),
        best=int(net.max()),
    )


def locations(ids):
    return dict(
        opening=np.bincount((ids // 8).ravel(), minlength=16).tolist(),
        condition=np.bincount((ids % 8).ravel(), minlength=8).tolist(),
    )


def inspection(seen, lost, chosen, hits):
    working = np.take_along_axis(seen, chosen, axis=1)
    if working.min() < 1 or working.max() > 2:
        raise ValueError("Cannot inspect a failed start")
    if (hits & ~lost.any(2)).any():
        raise ValueError("Spurious detection")
    return dict(
        **rate(hits),
        where=locations(chosen),
        thin=rate(working == 1),
        thin_hits=total((working == 1) & hits),
        reserve_hits=total((working == 2) & hits),
        mean_distinct=total(np.diff(np.sort(chosen, axis=1), axis=1) != 0) / len(seen) + 1,
    )


def write_hits(hits):
    return c.packed(np.packbits(hits, axis=1, bitorder="little"))


def read_hits(value, n):
    return np.unpackbits(
        c.unpacked(value, np.uint8, (n, c.D // 8)), axis=1, bitorder="little"
    ).astype(bool)


def changes(players):
    return {
        name: {other: total(ids != players[other]) for other in players if other != name}
        for name, ids in players.items()
    }


def evaluate(seen, proposals, lost, gained):
    """Evaluate both roles. Every cross-play result is on the designer's single edit."""
    removed = lost.sum(2)
    added = gained.sum(2)
    inspectors = proposals["tester"]
    actors = proposals["designer"]
    catches = {k: p.r.hits(lost, ids) for k, ids in inspectors.items()}
    designers = {k: design(added, removed, ids) for k, ids in actors.items()}
    tests = {k: inspection(seen, lost, ids, catches[k]) for k, ids in inspectors.items()}
    cross = {
        name: {k: total(edits(hit, ids)) for k, hit in catches.items()}
        for name, ids in actors.items()
    }
    for name, row in cross.items():
        if max(row.values()) > designers[name]["damaged"]:
            raise ValueError("More detections than damaging repairs")
    contrasts = {k: paired(catches["league"], catches[k]) for k in inspectors if k != "league"}
    report = dict(
        designers=designers,
        testers=tests,
        detected_in_play=cross,
        differences={role: changes(proposals[role]) for role in c.a.ROLES},
        league_versus=contrasts,
    )
    by_draft = dict(
        hits={k: write_hits(v) for k, v in catches.items()},
        restored={k: c.packed(edits(added, ids).astype(np.uint8)) for k, ids in actors.items()},
        lost={k: c.packed(edits(removed, ids).astype(np.uint8)) for k, ids in actors.items()},
    )
    return report, by_draft, catches


def grade(words, seen, votes, edited):
    p.r.check(words, seen, False)
    c.legal(votes, seen)
    if (
        len(words) != p.EVAL
        or edited.shape != (len(words), c.D, c.T)
        or edited.dtype != np.uint8
        or np.any(edited > 2)
    ):
        raise ValueError("All 48 alternatives required")
    lost = (seen[:, None] > 0) & (edited == 0)
    gained = (seen[:, None] == 0) & (edited > 0)
    possible = lost.any(2)
    strict = ~possible & gained.any(2)
    current = (seen > 0).sum(1)
    broken = lost.sum(2)
    marginal = broken / current[:, None]
    summary = dict(
        drafts=len(words),
        proposals=possible.size,
        eligible=total(current),
        uniform=float(marginal.mean()),
        strict=rate(strict),
        with_strict=rate(strict.any(1)),
        oracle=rate(possible),
        lost=total(lost),
        added=total(gained),
        original_minimum=int(current.min()),
        original_maximum=int(current.max()),
        starts_by_status={str(i): total(seen == i) for i in range(3)},
    )
    per_gear = dict(
        possible=write_hits(possible),
        strict=write_hits(strict),
        eligible=c.packed(current.astype(np.uint8)),
        broken=c.packed(broken.astype(np.uint8)),
    )
    runs = {}
    primary = None
    for mode in p.CASES:
        report, detail, hits = evaluate(seen, votes[mode], lost, gained)
        runs[mode] = report
        per_gear[mode] = detail
        if mode == "observed":
            primary = main_result(hits)
    changed = {
        k: {name: total(x != votes["shifted"][k][name]) for name, x in votes["observed"][k].items()}
        for k in c.a.ROLES
    }
    for role in ("testers", "designers"):
        for name in ("ridge", "margin", "binary", "binary-ridge", "neighbors"):
            if runs["observed"][role].get(name) != runs["shifted"][role].get(name):
                raise ValueError("A control changed under the reporting diagnostic")
    results = dict(panel=summary, primary=primary, changed_by_shift=changed, **runs)
    return results, per_gear


def read_detail(pin):
    if DETAILS.is_symlink() or DETAILS.stat().st_size > LIMIT or digest(DETAILS) != pin:
        raise ValueError("Edited grade archive")
    with gzip.open(DETAILS, "rb") as f:
        payload = f.read(LIMIT + 1)
    if len(payload) > LIMIT:
        raise ValueError("Oversized grade archive")
    return payload


def reconstruct(doc, details):
    """Recover counts, cross-play and the primary contrast from the per-draft file."""
    n = p.EVAL
    eligible = c.unpacked(details["eligible"], np.uint8, (n,))
    broken = c.unpacked(details["broken"], np.uint8, (n, c.D))
    possible = read_hits(details["possible"], n)
    strict = read_hits(details["strict"], n)
    if (
        np.any(eligible < 1)
        or np.any(eligible > c.T)
        or (broken > eligible[:, None]).any()
        or not np.array_equal(possible, broken > 0)
        or (possible & strict).any()
        or doc["panel"]["oracle"] != rate(possible)
        or doc["panel"]["strict"] != rate(strict)
        or doc["panel"]["uniform"] != float((broken / eligible[:, None]).mean())
    ):
        raise ValueError("Inconsistent oracle or expected rate")
    votes = c.bound(p.PICKS, doc["picks"])["decisions"]
    for mode in p.CASES:
        case = doc[mode]
        bits = details[mode]
        hits = {k: read_hits(v, n) for k, v in bits["hits"].items()}
        if set(hits) != set(c.ROSTERS["tester"]):
            raise ValueError("Missing tester")
        if mode == "observed" and doc["primary"] != main_result(hits):
            raise ValueError("Different primary interval")
        for name, mask in hits.items():
            if (mask & ~possible).any() or case["testers"][name]["count"] != total(mask):
                raise ValueError("Inconsistent detected losses")
        for name in c.ROSTERS["designer"]:
            ids = c.unpacked(votes[mode]["designer"][name], np.uint8, (n,)).astype(np.int64)
            lost = c.unpacked(bits["lost"][name], np.uint8, (n,))
            added = c.unpacked(bits["restored"][name], np.uint8, (n,))
            prop = case["designers"][name]
            row = {k: total(edits(h, ids)) for k, h in hits.items()}
            if (
                not np.array_equal(lost, edits(broken, ids))
                or prop["lost"] != total(lost)
                or prop["restored"] != total(added)
                or prop["net"] != total(added) - total(lost)
                or prop["strict"] != total(edits(strict, ids))
                or row != case["detected_in_play"][name]
            ):
                raise ValueError("Mismatched repairs or cross-play")
    return doc["primary"]


def study(panel_pin, picks, edited):
    p.settings()
    panel, seen, votes = c.verify_picks(panel_pin, picks)
    flags = c.measured(panel, "alternatives", edited, picks)
    stats, detail = grade(panel["drafts"], seen, votes, flags)
    seal = dict(
        version="inspection-grades-1",
        plan=panel_pin,
        picks=picks,
        initial=digest(p.INIT),
        alternatives=edited,
        study=p.PIN,
        decoder=c.source(),
        scorer=digest(Path(__file__)),
    )
    return dict(**seal, **stats), detail
