"""Propose and screen unseen wheels without solving a single child response."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import bounded_chains as a
from atompile.fetch import digest

from . import body_topology as edit
from . import chain_pairs as cp
from . import exchange_forces as f
from . import tooth_scan

storage = tooth_scan


def generate(body, family, seed):
    rng = random.Random(seed)
    xy = body.xyz[body.sites, :2] - body.center[:2]
    x, y = xy.T
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    z = body.xyz[body.sites, 2] - body.center[2]
    h = z / np.max(np.abs(z))
    mode = rng.choice((4, 5, 6, 7))
    phase = rng.uniform(0, 2 * math.pi)
    offset = rng.uniform(0, 2 * math.pi)
    shift = rng.uniform(0, 2 * math.pi)
    radial = (r - rng.uniform(19.2, 22.8)) / 7.5
    tilt = rng.choice((-1, 1)) * rng.uniform(1.1, 2.2)
    waves = mode * theta + phase + 0.29 * np.sin(2 * theta + offset)
    if family == "spiral":
        energy = (
            0.85 * radial**2
            + 0.64 * np.cos(waves + tilt * radial + 0.16 * h)
            + 0.19 * np.sin((mode - 1) * theta + shift)
        )
    elif family == "vault":
        energy = (
            0.95 * radial**2
            + 0.55 * np.cos(waves + 0.47 * tilt * h)
            + 0.39 * np.cos(2 * theta + shift) * h
            + 0.14 * np.sin(5 * theta + offset)
        )
    elif family == "fork":
        side = 0.9 * np.cos(waves + tilt * radial)
        branches = 0.52 * np.cos(waves * 2 + shift - 0.29 * tilt)
        w = (np.clip(radial, -1, 1) + 1) / 2
        energy = (
            0.67 * radial**2
            + (1 - w) * side
            + w * branches
            + 0.13 * np.cos(theta * 3 + offset)
            + 0.08 * h
        )
    else:
        raise ValueError("Unexpected proposal family")
    count = rng.randint(960, 1940)
    chosen = edit.balance(xy, np.zeros(len(xy), bool), energy, count)
    return edit.project(body, np.empty(0, dtype=np.int64), body.sites[chosen])


t = a.t
SPEC = Path("configs/bounded-chains-3.json")
TRIM = Path("reports/trim-service-plan.json")
PLAN = Path("reports/new-wheels.json")
BODIES = Path("reports/new-wheels.json.gz")


def config():
    cfg = json.loads(SPEC.read_bytes())
    if (
        SPEC.is_symlink()
        or digest(SPEC) != a.RULES
        or tuple(cfg["families"]) != a.FAMILIES
        or tuple(cfg["seeds"]) != a.SEEDS
        or (
            cfg["amplitude"],
            cfg["scale"],
            cfg["pool"],
            cfg["per_family"],
            cfg["proposals"],
            cfg["moves"],
            cfg["top"],
        )
        != (a.AMP, a.SCALE, a.POOL, a.PER, a.BATCH, a.MOVES, 10)
        or any(Path(p).is_symlink() or digest(Path(p)) != v for p, v in cfg["sources"].items())
    ):
        raise ValueError("Unexpected bounded game or dependencies")
    return cfg


def proposal(rules, mode, seed):
    driver, body = cp.c.stock()
    try:
        ids = generate(body, mode, seed)
        if len(ids) < rules["min_carbons"]:
            return "small"
        rotor = body.build(ids).part
    except cp.c.Rejected as exc:
        return str(exc)
    return dict(
        family=mode,
        seed=seed,
        carbon_sha256=cp.c.stamp(ids),
        body_carbons=ids.tolist(),
        counts=list(cp.p.composition(rotor)),
        pair_mDa=cp.c.mass(driver.atoms) + cp.c.mass(rotor.atoms),
    )


def reserve(rules):
    old = [r for items in cp.originals().values() for r in items]
    trim = json.loads(TRIM.read_bytes())["drawings"]
    if len(old) != 1436 or len(trim) != 13:
        raise ValueError("Missing earlier comparison")
    masses = {r["pair_mDa"] for r in old} | {r["mass_mDa"] for r in trim.values()}
    for family in a.FAMILIES:
        for seed in range(9908871, 9908919):
            r = proposal(rules, family, seed)
            if isinstance(r, dict):
                masses.add(r["pair_mDa"])
    inventories = [r["body_carbons"] for r in old] + [
        trim[k]["removed"] for k in ("both-34", "both-39")
    ]
    return masses, inventories


def sample(rules, excluded):
    used = excluded.copy()
    pools = []
    history = []
    for family, start in zip(a.FAMILIES, rules["starts"], strict=True):
        reasons = []
        count = 0
        for seed in range(start, start + rules["attempts"]):
            parent = proposal(rules, family, seed)
            if isinstance(parent, str):
                reasons.append(parent)
                continue
            mass = parent["pair_mDa"]
            if mass in used:
                reasons.append("mass")
                continue
            available = len(cp.p.choices(parent["body_carbons"]))
            if not a.MOVES <= available <= rules["hard_limit"]:
                reasons.append("move count")
                continue
            used.add(mass)
            reasons.append("kept")
            parent.update(id=f"{family}.{count:03d}", available=available)
            pools.append(parent)
            count += 1
            if count == a.POOL:
                break
        if count != a.POOL:
            raise ValueError(f"Incomplete pool {family} {count}")
        history.append(reasons)
        print(family, len(reasons), count, "candidates", flush=True)
    return pools, history


def proposals(rules, parents, inventories, reverse):
    menus = [cp.p.choices(p["body_carbons"]) for p in parents]
    fresh = {cp.q.pair_key(e) for moves in menus for e in moves}
    for ids in reversed(inventories) if reverse else inventories:
        fresh.difference_update(cp.q.pair_key(m) for m in cp.p.choices(ids))
    for parent, moves in zip(parents, menus, strict=True):
        ranked = [i for i, m in enumerate(moves) if cp.q.pair_key(m) in fresh]

        def key(i, moves=moves, parent=parent):
            edge = moves[i]
            return a.ticket(rules, parent["carbon_sha256"], (edge.remove, edge.fill))

        ranked.sort(key=key)
        yield parent, len(ranked), t.fingerprint(ranked), ranked[: a.BATCH], reverse


def admissible(driver, body, parent, move, ids):
    other = move.indices(ids)
    try:
        gear = body.build(other).part
    except cp.c.Rejected as exc:
        return cp.REASONS[str(exc)]
    if (
        list(cp.p.composition(gear)) != parent["counts"]
        or cp.c.mass(gear.atoms) + cp.c.mass(driver.atoms) != parent["pair_mDa"]
    ):
        raise ValueError("Changed formula, mass or connectivity count")
    inverse = move.reversed()
    if inverse not in cp.p.choices(other):
        return "I"
    if not np.array_equal(inverse.indices(other), ids):
        raise ValueError("Failed exact reversal")
    return "+"


def valid_start(parent, ids, accepted):
    try:
        margins = cp.p.estimate(ids, accepted)
    except ValueError as err:
        if str(err) in ("Unrestrained mode", "Unbalanced linear solution"):
            return None, ["whole", str(err)]
        raise
    try:
        f.solve(parent, ids)
    except ValueError as err:
        if str(err) in f.NUMERICAL:
            return None, ["sector", str(err)]
        raise
    return margins, None


def packed(parent, accepted, flags, margins):
    """Only the locations of usable endpoints appear in the prompt."""
    key = parent["carbon_sha256"]
    needed = {(-1, m.remove) for m in accepted} | {(1, m.fill) for m in accepted}
    rows = sorted(needed, key=lambda e: t.order(key, *e))
    chains = []
    index = {}
    for sign, path in rows:
        change = (margins.gain if sign > 0 else margins.loss)[path]
        ppm = round(change * (1e6 / margins.score))
        index[sign, path] = len(chains)
        chains.append([sign, list(path), *cp.q.locations(path), ppm])
    pairs = [[index[-1, m.remove], index[1, m.fill]] for m in accepted]
    row = dict(id=parent["id"], parent=key, chains=chains, pairs=pairs, screen="".join(flags))
    a.geometry(row)
    return row


def screen(job):
    parent, n, order, ranked, reverse = job
    ids = np.asarray(parent["body_carbons"])
    moves = cp.p.choices(ids)
    driver, body = cp.c.stock()
    if len(moves) != parent["available"] or cp.c.stamp(ids) != parent["carbon_sha256"]:
        raise ValueError("Changed parent")
    flags = {
        i: admissible(driver, body, parent, moves[i], ids)
        for i in (reversed(ranked) if reverse else ranked)
    }
    accepted = [moves[i] for i in sorted(ranked) if flags[i] == "+"]
    values = {}
    if len(accepted) >= a.MOVES:
        margins, issue = valid_start(parent, ids, accepted)
        if issue:
            return dict(
                parent=parent,
                eligible=n,
                order=order,
                tried=[[i, flags[i], None] for i in ranked],
                selected=[],
                row=None,
                children=[],
                rejected=issue,
            )
        parent["spring_A2"] = float(margins.score)
        factor = 1e6 / margins.score
        values = {
            i: round(margins.gain[moves[i].fill] * factor)
            - round(margins.loss[moves[i].remove] * factor)
            for i in ranked
            if flags[i] == "+"
        }
    else:
        # No choice for an unqualified wheel. Keep exact eligibility without a false score.
        return dict(
            parent=parent,
            eligible=n,
            order=order,
            tried=[[i, flags[i], None] for i in ranked],
            selected=[],
            row=None,
            children=[],
        )
    tried = [[i, flags[i], values.get(i)] for i in ranked]
    selected = a.shortlist(tried)
    chosen = [moves[i] for i in selected]
    row = packed(parent, chosen, ["+" for _ in chosen], margins)
    if cp.moves(row) != chosen:
        raise ValueError("Changed selected exchanges")
    return dict(
        parent=parent,
        eligible=n,
        order=order,
        tried=tried,
        selected=selected,
        row=row,
        children=[cp.c.stamp(m.indices(ids)) for m in chosen],
    )


def produce(reverse, workers):
    rules = config()
    excluded, old = reserve(rules)
    parents, history = sample(rules, excluded)
    jobs = list(proposals(rules, parents, old, reverse))
    if (
        [len(seq) for seq in history] != [387, 879, 526]
        or sum(j[1] for j in jobs) != 83292
        or sum(len(j[3]) for j in jobs) != 17835
    ):
        raise ValueError("Changed original candidates or rebuild requests")
    print("eligible", sum(j[1] for j in jobs), "rebuilds", sum(len(j[3]) for j in jobs), flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        groups = []
        for i, row in enumerate(pool.map(screen, reversed(jobs) if reverse else jobs), 1):
            groups.append(row)
            if i % 8 == 0:
                print("geometry", i, "of", len(jobs), flush=True)
    if reverse:
        groups.reverse()
    data = dict(rules=a.RULES, excluded_mDa=sorted(excluded), history=history, pools=groups)
    return rules, data


def record(rules, data):
    _, _, info = a.inspect(rules, data)
    raw = t.canonical(data)
    if len(raw) > cp.LIMIT:
        raise ValueError("Over geometry budget")
    blob = gzip.compress(raw, compresslevel=6, mtime=0)
    return dict(
        version=rules["version"],
        rules=a.RULES,
        geometry=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        engine=digest(Path(__file__)),
        api=digest(Path(a.__file__)),
        **info,
    ), blob


def unpack(path, meta):
    if path.is_symlink() or not 0 < meta["bytes"] <= cp.LIMIT:
        raise ValueError("Bad inventory size")
    with gzip.open(path, "rb") as f:
        payload = f.read(meta["bytes"] + 1)
    if len(payload) != meta["bytes"] or hashlib.sha256(payload).hexdigest() != meta["geometry"]:
        raise ValueError("Unexpected inventory digest")
    return json.loads(payload)


def frozen(pin):
    if PLAN.is_symlink() or digest(PLAN) != pin:
        raise ValueError("Changed fresh inventory")
    report = json.loads(PLAN.read_bytes())
    rules = config()
    data = unpack(BODIES, report)
    parents, rows, stats = a.inspect(rules, data)
    if report != dict(
        version=rules["version"],
        rules=a.RULES,
        geometry=t.fingerprint(data),
        bytes=len(t.canonical(data)),
        engine=digest(Path(__file__)),
        api=digest(Path(a.__file__)),
        **stats,
    ):
        raise ValueError("Inconsistent fresh geometry")
    return parents, rows
