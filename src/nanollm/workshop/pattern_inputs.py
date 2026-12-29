"""Seal both request sets and audit all shapes without running contact simulations."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import whole_pattern as game
from atompile.fetch import digest

from . import tooth_scan as scan

t, p, m = scan.t, scan.p, scan.m
CFG = Path("configs/whole-pattern.json")
PIN = "621d019812a355fef35300e38a8edcfa1a5aa7b4ff3afb262933d44ca709dcda"
PLAN = Path("reports/pattern-inputs.json")
CONTROL = Path("reports/tooth-counts.json")
WRITE = m.c.encode


def stamp(value):
    return hashlib.sha256(WRITE(value)).hexdigest()


def modules(*items):
    return {module.__name__: digest(Path(module.__file__)) for module in items}


@lru_cache(maxsize=1)
def settings():
    if digest(CFG) != PIN:
        raise ValueError("Different pattern rules")
    a = json.loads(CFG.read_bytes())
    if (
        a["mixed_teeth"] != t.PIN
        or a["nominal"] != scan.PICK
        or digest(p.PICKS) != scan.PICK
        or a["landscape"] != digest(CONTROL)
        or game.MASKS != m.MASKS
        or game.STOPS != t.STOPS
        or a["registers"] != list(game.REGISTERS)
        or a["base_milliangstrom"] != list(game.PILOT[:2])
        or a["conditions"] != [list(x) for x in game.LEVELS]
        or a["load_step_pN_nm"] != game.STEP
        or a["fit"]["seeds"] != list(game.SEEDS)
        or t.settings()["load_pN_nm"] != 925
    ):
        raise ValueError("Different original experiment or rules")
    for part in game.PARTS:
        if a[part] != dict(
            offsets_milliangstrom=[list(x) for x in game.OFFSETS[part]],
            first_load_pN_nm=game.LOAD[part],
            bands=game.BANDS[part],
            phase_32=game.PHASE[part],
        ):
            raise ValueError("Different requests")
    return a


def rejected():
    """Use the measured center and per-tooth first moments to rematerialize drift exclusions."""
    ref = m.design(m.decode(0))
    delta = m.moments(p.partition()) / m.c.mass(ref.machine.follower.atoms)
    offset = m.total_shift(ref)
    limit = t.settings()["max_shift_A"]
    a = m.sums(delta[:8]) + offset
    b = m.sums(delta[8:])
    order = np.argsort(b[:, 0], kind="stable")
    if a[:, 0].min() + b[:, 0].min() <= 0:
        raise ValueError("Cannot prune on positive x")
    extreme = np.maximum(abs(b[:, 1].max() + a[:, 1]), abs(b[:, 1].min() + a[:, 1]))
    minx = np.sqrt(np.maximum(0, (limit - 1e-10) ** 2 - extreme**2)) - a[:, 0] - 1e-10
    first = np.searchsorted(b[order, 0], minx)
    codes = []
    for i in np.flatnonzero(first < len(b)):
        right = order[first[i] :]
        d = np.hypot(*(a[i] + b[right]).T)
        if np.any(abs(d - limit) < 1e-10):
            raise ValueError("Uncertain balance")
        codes.extend((i * len(b) + right[d > limit]).tolist())
    result = sorted(codes)
    game.balance(result)
    return result


def bounds():
    """Continuous radius bound for any lag. Ignore axial separation and driver orientation."""
    common, bands = t.split_mesh(p.partition())
    a, b = common.driver, common.follower
    if not np.isclose(a.period * 8, 2 * np.pi) or not np.isclose(b.period * 16, 2 * np.pi):
        raise ValueError("Unknown period")
    # Every registration is a shift by an integer input pitch. Check both angular phases together.
    span = (
        min(game.placement(part, s)[0] for part in game.PARTS for s in range(game.SIZE[part]))
        / 1000
    )
    pts = np.array([[q.follower.atoms.xyz[:, :2] for q in choices] for choices in bands])
    z = pts[..., 0] + 1j * pts[..., 1]
    limit = a.radius + 10.2 + 1e-8
    if (
        span - 32 <= limit
        or abs(z).max() >= span
        or abs(z).min() <= 0
        or pts.shape != (16, 4, 12, 2)
    ):
        raise ValueError("Core or patches outside the envelope")
    total = Counter()
    for i in range(512):
        angle = common.poses(i / 32, 0.0, span, 0.0)[1]
        # The closest approach occurs at the axis-facing angle, clipped to the allowed lag interval.
        theta = np.maximum(
            abs(np.angle(-np.exp(1j * (np.angle(z) + angle)))) - t.settings()["lag_max"] * b.period,
            0.0,
        )
        radius_sq = (span - abs(z)) ** 2 + 2 * span * abs(z) * (1 - np.cos(theta))
        sites = np.flatnonzero((radius_sq <= limit**2).any(axis=(1, 2)))
        width = min(max([(int(j) - k) % 16 + 1 for j in sites], default=0) for k in range(16))
        if width > 4:
            raise ValueError("Patch neighborhood exceeds four consecutive teeth")
        total[str(width)] += 1
    return dict(span_A=span, core_lower_A=span - a.radius - 32, cutoff_A=10.2, widths=dict(total))


def make():
    settings()
    picks = p.restore(scan.PICK)
    if {
        "nominal-uniform": picks["best"]["1"]["name"],
        "nominal-indexed": picks["best"]["16"]["name"],
    } != game.NOMINAL:
        raise ValueError("Changed nominal references")
    ids = rejected()
    inventory = m.s.read(t.INVENTORY)
    if (
        inventory["balance"] != m.balance(p.partition())
        or inventory["balance"]["combined"]["exclusion_sha256"] != game.EXCLUSION
    ):
        raise ValueError("Changed material or drift")
    tasks = {}
    placements = set()
    loads = set()
    for part in game.PARTS:
        req = game.requests(part)
        sites = {(r.span, r.axial, r.register) for r in req}
        levels = {v for r in req for v in r.loads}
        if (
            len(sites) != game.SIZE[part]
            or len(req) != len(set(req))
            or len(req) != game.SIZE[part] * game.BANDS[part]
            or len({game.prompt(q) for q in req}) != len(req)
            or not levels.isdisjoint(loads)
            or not sites.isdisjoint(placements)
            or game.PILOT[:3] in sites
        ):
            raise ValueError("Overlapping request sets")
        loads.update(levels)
        placements.update(sites)
        tasks[part] = dict(
            sites=len(sites),
            bands=game.BANDS[part],
            requests=[asdict(q) for q in req],
            prompts=stamp([game.prompt(q) for q in req]),
            signed=sorted(levels),
        )
    return dict(
        version="whole-pattern-inputs-1",
        spec=PIN,
        sources={**t.sources(), **modules(p, scan, game), "inputs": digest(Path(__file__))},
        original=scan.PICK,
        inventory=digest(t.INVENTORY),
        body=m.BODY,
        mass_mDa=m.MASS,
        nominal=game.NOMINAL,
        drift_ids=ids,
        neighborhoods=bounds(),
        nearest=[game.nearest(q) for q in game.requests("test")],
        tasks=tasks,
    )


def restore(pin):
    settings()
    if PLAN.is_symlink() or digest(PLAN) != pin:
        raise ValueError("Changed request receipt")
    d = m.s.read(PLAN)
    if (
        d["spec"] != PIN
        or d["sources"]
        != {**t.sources(), **modules(p, scan, game), "inputs": digest(Path(__file__))}
        or d["inventory"] != digest(t.INVENTORY)
    ):
        raise ValueError("Different pattern source")
    game.balance(d["drift_ids"])
    for part in game.PARTS:
        req = game.requests(part)
        if (
            d["tasks"][part]["requests"] != [asdict(q) for q in req]
            or stamp([game.prompt(q) for q in req]) != d["tasks"][part]["prompts"]
        ):
            raise ValueError("Changed questions")
    return d
