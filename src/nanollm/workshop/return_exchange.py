"""Reconstruct every legal fixed-mass exchange on the 96 percent gear."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atompile import return_exchange as task
from atompile.fetch import digest

from . import chain_pairs as cp
from . import path_search as search
from . import tooth_scan as storage

SPEC = Path("configs/return-exchange.json")
PLAN = Path("reports/return-exchange-plan.json")
SERVICE = Path("reports/service-loads.json")
PICKS = Path("reports/return-exchange-choices.json")
ROOT = Path("runs/return-exchange")
canonical = task.game.canonical


def settings():
    if SPEC.is_symlink() or digest(SPEC) != task.RULES:
        raise ValueError("Unexpected service transfer protocol")
    cfg = json.loads(SPEC.read_bytes())
    if (
        cfg["base"] != task.PARENT
        or cfg["mass_mDa"] != task.MASS
        or cfg["role"] != "service.free.96"
        or cfg["failed_load"] != dict(level="high", sectors="04", sign=-1, nominal_pN_nm=-1265)
        or cfg["levels_pN_nm"] != list(task.LEVELS.values())
        or any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items())
    ):
        raise ValueError("Changed inputs")
    task.identify(json.loads(SERVICE.read_bytes()))
    return cfg


def parent():
    cfg = settings()
    item = json.loads(search.PLAN.read_bytes())["nominees"][task.PARENT]
    ids = item["removed"]
    part = cp.c.stock()[1].build(ids).part
    moves = cp.p.choices(ids)
    return dict(
        id=cfg["role"],
        carbon_sha256=task.PARENT,
        body_carbons=ids,
        pair_mDa=item["mass_mDa"],
        counts=list(cp.p.composition(part)),
        available=len(moves),
        spring_A2=cp.p.estimate(ids, moves).score,
    )


def legal(base, reverse):
    """Account for invalid shapes before checking overlap with training."""
    raw = cp.screen(base, cp.Screen(set(), set(), set()), reverse)
    if raw["screen"].count("B") != 49 or len(raw["pairs"]) != 105:
        raise ValueError("Changed geometric pilot")
    banned = set()
    prior = cp.originals()["train"]
    if len(prior) != 996 or any(q["carbon_sha256"] == task.PARENT for q in prior):
        raise ValueError("Unknown training split or reused parent")
    for item in reversed(prior) if reverse else prior:
        banned.update(cp.q.pair_key(m) for m in cp.p.choices(item["body_carbons"]))
    offered = cp.moves(raw)
    overlaps = {cp.q.pair_key(m) for m in offered} & banned
    if len(overlaps) != 17:
        raise ValueError("Wrong number of overlaps")
    rules = cp.Screen(set(), overlaps, set())
    row = cp.screen(base, rules, reverse)
    _, _, moves, words = cp.inspect(base, row, rules)
    if any(cp.q.pair_key(m) in banned for m in moves):
        raise ValueError("Training action in transfer inventory")
    return row, words


def rotor(row, i, ids):
    driver, body = cp.c.stock()
    changed = task.game.edit(row, i, ids)
    part = body.build(changed).part
    if cp.c.mass(driver.atoms) + cp.c.mass(part.atoms) != task.MASS:
        raise ValueError("Changed pair mass")
    return cp.c.stamp(changed), part


def inventory(reverse):
    base = parent()
    row, words = legal(base, reverse)
    ids = base["body_carbons"]
    children = []
    for i in range(len(words))[:: -1 if reverse else 1]:
        uid, part = rotor(row, i, ids)
        if uid != words[i] or list(cp.p.composition(part)) != base["counts"]:
            raise ValueError("Different chemical composition")
        compliance, _ = search.spring.Network.build(part).solve()
        if not np.isfinite(compliance).all():
            raise ValueError("Invalid elasticity")
        children.append(dict(carbon_sha256=uid, k_A2=[round(float(v), 8) for v in 1 / compliance]))
    if reverse:
        children.reverse()
    plan = dict(
        version="return-exchange-plan-1",
        rules=task.RULES,
        deleted=ids,
        mass_mDa=task.MASS,
        counts=base["counts"],
        row=row,
        children=children,
        source=cp.sources(),
        runner=digest(Path(__file__)),
        api=digest(Path(task.__file__)),
    )
    task.inspect(plan)
    return plan


def frozen(pin):
    settings()
    if PLAN.is_symlink() or digest(PLAN) != pin:
        raise ValueError("Different inventory")
    plan = json.loads(PLAN.read_bytes())
    task.inspect(plan)
    if (
        plan["runner"] != digest(Path(__file__))
        or plan["api"] != digest(Path(task.__file__))
        or plan["source"] != cp.sources()
    ):
        raise ValueError("Changed training exclusion or geometry implementation")
    return plan


def publish(reverse, reserve):
    if not reverse:
        if PLAN.is_symlink() or PLAN.exists():
            raise ValueError("Use a fresh output path")
        cp.BUDGET(PLAN.parent, reserve, 2_000_000)
    result = inventory(reverse)
    storage.write_once(PLAN, canonical(result), reverse)
    print(digest(PLAN), len(result["row"]["chains"]), len(result["children"]), flush=True)
