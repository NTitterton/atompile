"""Find efficient additions to two mass-preserving repairs of drawing 434."""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from atompile import reinforce as a
from atompile.fetch import digest

from . import regrow as r

p = r.q.p
c = r.c
SPEC = Path("configs/reinforce.json")
PIN = "28d89c8a2bfb0b9db1aa44498819681ecbacbf41480cc08ba731b4272ef0f215"
RESULT = Path("reports/reinforce.json")
HISTORY = Path("reports/reinforce.json.gz")
LOADS = Path("reports/reinforce-loads.json")
AUDIT = Path("reports/reinforce-audit.json")
GRADE = Path("reports/reinforce-results.json")


def settings():
    if digest(SPEC) != PIN:
        raise ValueError("Different reinforcement plan")
    cfg = r.read(SPEC)
    if any(digest(Path(path)) != h for path, h in cfg["sources"].items()):
        raise ValueError("Changed prior evidence")
    return cfg


def starting(cfg):
    grades = r.read(r.GRADE)
    selection = r.read(r.REPORT)
    earlier = r.read(Path("reports/lighter-response.json"))
    ordered = sorted((q["maximum_mdeg"], q["carbon_sha256"]) for q in grades["paths"].values())
    first = list(dict.fromkeys(uid for _, uid in ordered))
    best = min(
        earlier["drawings"][k]["pair_mDa"]
        for k, v in earlier["judgments"].items()
        if v["status"] == "passed"
    )
    if first[:2] != list(cfg["parents"].values()) or best != a.LIMIT:
        raise ValueError("Different nearest misses or previous lightest pass")
    out = {}
    for name, uid in cfg["parents"].items():
        path = selection["paths"][name]
        body = selection["finalists"][uid]["body"]
        grade = grades["paths"][name]
        if (
            grade["status"] != "failed"
            or grade["carbon_sha256"] != uid
            or not grade["maximum_mdeg"] > 40
            or body["pair_mDa"] != a.START
            or path["carbon_sha256"] != uid
        ):
            raise ValueError("Changed starting design")
        r.restore(body)
        out[name] = (body, path["final_A2"])
    return out


def restoration_estimate(ids, gaps):
    """Hold the entire retained network fixed. Relax only the extra sites."""
    net = p.links()
    stats, du = p.extension(c.stock()[1].build(ids))
    deleted = net.availability(ids)
    if not math.isclose(
        float(du[deleted == 0] @ du[deleted == 0]), stats["score_A2"], abs_tol=1e-7
    ):
        raise ValueError("Unexpected elastic response")
    added = {}
    for gap in gaps:
        index, change = net.terms(gap)
        active = index[deleted[index] == change]
        cols = (np.array(gap)[:, None] * 3 + np.arange(3)).ravel()
        mat = net.matrix[active][:, cols].toarray()
        d = du[active]
        x = np.linalg.lstsq(mat, -d, rcond=None)[0]
        remainder = d + mat @ x
        added[gap] = float(np.sum(remainder**2))
    return stats["score_A2"], added


def separate(gaps):
    """Exclude distance-one and distance-two interactions between restored sites."""
    graph = p.graph()
    neighbors = {h: set(h).union(*(graph[i] for i in h)) for h in gaps}
    for left, right in combinations(gaps, 2):
        if neighbors[left].isdisjoint(neighbors[right]):
            yield left, right


def proposal(remove, fill, estimate):
    if not math.isfinite(estimate):
        raise ValueError("Nonfinite estimate")
    info = dict(remove=list(remove), fill=list(map(list, fill)))
    m = a.deltas(**info)[3]
    return dict(**info, added_mDa=m, estimate_A2=estimate)


def rank(x):
    cost = x["added_mDa"] or 1
    return (-round(x["estimate_A2"] / cost, 14), x["remove"], x["fill"])


def menus(parent, trade):
    ids = np.asarray(parent["body_carbons"])
    if trade:
        moves = p.choices(ids)
        margins = p.estimate(ids, moves)
        group = [proposal(m.remove, (m.fill,), margins.delta(m)) for m in moves]
        return margins.score, dict(exchange=sorted(group, key=rank))
    gaps = p.openings(ids)
    base, gains = restoration_estimate(ids, gaps)
    options = [proposal((), (g,), v) for g, v in gains.items()]
    pairs = [proposal((), (g, h), gains[g] + gains[h]) for g, h in separate(gaps)]
    return base, dict(single=sorted(options, key=rank), double=sorted(pairs, key=rank))


def validate(parent, candidate, action, part):
    ids = np.asarray(candidate["body_carbons"])
    if action["remove"]:
        op = p.Exchange(tuple(action["remove"]), tuple(action["fill"][0]))
        if (
            op.reversed() not in p.choices(ids)
            or op.reversed().indices(ids).tolist() != parent["body_carbons"]
        ):
            raise ValueError("Irreversible exchange")
    else:
        reverse = set(p.removable(ids))
        restored = set(candidate["body_carbons"])
        for chain in action["fill"]:
            if tuple(chain) not in reverse:
                raise ValueError("Nonremovable addition")
            restored.update(chain)
        if sorted(restored) != parent["body_carbons"]:
            raise ValueError("Wrong original")
    if (
        list(p.composition(part)) != candidate["counts"]
        or c.mass(c.stock()[0].atoms) + c.mass(part.atoms) != candidate["pair_mDa"]
    ):
        raise ValueError("Incorrect chain mass or composition")


def measure(parent, move, base, guard):
    trial = a.apply(parent, move)
    part = c.stock()[1].build(np.asarray(trial["body_carbons"])).part
    validate(parent, trial, move, part)
    result = dict(move=move, carbon_sha256=trial["carbon_sha256"], score_A2=None, error=None)
    try:
        value = p.spring.screen(part)["score_A2"]
    except ValueError as exc:
        if str(exc) not in a.PERMITTED:
            raise
        result["error"] = str(exc)
    else:
        if value - base > move["estimate_A2"] + guard:
            raise ValueError("Optimistic spring estimate violated")
        result["score_A2"] = value
    return result


def step(parent, value, trade, cfg):
    base, groups = menus(parent, trade)
    if base != value:
        raise ValueError("Different previous score")
    trials = []
    meta = {}
    best = 0.0
    guard = cfg["bound_guard_A2"]
    cap = cfg["exchange_candidates"] if trade else cfg["addition_candidates_per_class"]
    for key, proposals in groups.items():
        skip = Counter()
        n = 0
        for i, move in enumerate(proposals):
            cost = move["added_mDa"]
            if n == cap:
                skip["class limit"] += len(proposals) - i
                break
            if cost + parent["pair_mDa"] > a.START + 1000 * a.CEILINGS[-1]:
                skip["over mass"] += 1
                continue
            if move["estimate_A2"] + guard < best * (cost or 1):
                skip["upper bound"] += 1
                continue
            try:
                record = measure(parent, move, base, guard)
            except c.Rejected as err:
                skip[str(err)] += 1
                continue
            n += 1
            trials.append(record)
            if record["score_A2"] is not None:
                best = max(best, float(a.rate(record["score_A2"], base, cost)) / a.SCALE)
        meta[key] = dict(
            sha256=a.fingerprint(proposals),
            available=len(proposals),
            solves=n,
            skipped=dict(sorted(skip.items())),
        )
    return dict(
        start=parent["carbon_sha256"],
        spring_A2=value,
        menu=meta,
        solves=trials,
        winner=a.winner(base, trials),
    )


def walk(state, cfg, trade, label):
    limit = cfg["exchange_steps"] if trade else cfg["addition_steps"]
    history = []
    for i in range(limit):
        s = step(*state, trade, cfg)
        history.append(s)
        selected = a.turn(*state, s, trade, cfg)
        print(label, i + 1, "solves", len(s["solves"]), flush=True)
        if selected is None:
            break
        state = selected
    return history, state


def search(args):
    cfg, name, state = args
    trade, end = walk(state, cfg, True, name + "/exchange")
    left, _ = walk(state, cfg, False, name + "/immediate")
    right, _ = walk(end, cfg, False, name + "/after_exchanges")
    return dict(
        start=state[0], spring_A2=state[1], exchange=trade, immediate=left, after_exchanges=right
    )


def report(histories):
    cfg = settings()
    expected = starting(cfg)
    for k, state in expected.items():
        h = histories[k]
        if (h["start"], h["spring_A2"]) != state:
            raise ValueError("Wrong original drawing or estimate")
    summary = a.nominees(cfg, histories)
    for v in summary["finalists"].values():
        r.restore(v["body"])
    return dict(
        version="reinforce-nominees-1",
        rules=PIN,
        sources={
            **r.sources(),
            a.__name__: digest(Path(a.__file__)),
            __name__: digest(Path(__file__)),
        },
        history=a.fingerprint(histories),
        **summary,
    )


def read(sha):
    if digest(RESULT) != sha or RESULT.is_symlink() or HISTORY.is_symlink():
        raise ValueError("Need sealed search results")
    with gzip.open(HISTORY, "rb") as stream:
        histories = json.loads(stream.read(15_000_001))
        if stream.read(1):
            raise ValueError("Unexpected history length")
    info = report(histories)
    if c.encode(info) != c.encode(r.read(RESULT)):
        raise ValueError("Changed choices or search history")
    return info
