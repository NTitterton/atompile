"""Measure each geometry in a surface-chain inventory using a fresh equilibrium solve."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atompile import edge_trimming as api
from atompile.fetch import digest

from . import patches as p
from . import path_search as s

SPEC = Path("configs/edge-trimming.json")
PLAN = Path("reports/edge-trimming-plan.json")
HISTORY = Path("reports/edge-trimming-search.json.gz")
RESULT = Path("reports/edge-trimming.json")
RAW = Path("reports/edge-trimming.json.gz")
ROOT = Path("runs/edge-trimming")
LIMIT = 12_000_000


def settings():
    cfg = json.loads(SPEC.read_bytes())
    if (
        SPEC.is_symlink()
        or digest(SPEC) != api.RULES
        or cfg["base"] != api.BASE
        or cfg["initial_mDa"] != api.START
        or cfg["stock_mDa"] != api.STOCK
        or tuple(cfg["paths"]) != api.PLANS
        or tuple(cfg["percent"]) != api.PERCENT
        or cfg["precision"] != api.PRECISION
        or cfg["steps"] != api.DEPTH
        or cfg["chain"] != [2, p.MAX_CHAIN]
        or cfg["matched"] != [100 - g for g in api.previous.TARGETS]
        or any(
            q.is_symlink() or digest(q) != cfg[k]
            for k, q in (("parent", s.PLAN), ("history", s.HISTORY), ("previous", s.RESULT))
        )
    ):
        raise ValueError("Wrong search or earlier results")
    return cfg


def evaluate(item):
    removed, mass, chain = item
    candidate = dict(chain=list(chain))
    ids = np.union1d(removed, chain)
    driver, body = s.c.stock()
    try:
        cut = body.build(ids)
    except s.c.Rejected as error:
        return dict(**candidate, status=str(error))
    if len(ids) != len(removed) + len(chain) or mass - (
        s.c.mass(driver.atoms) + s.c.mass(cut.part.atoms)
    ) != api.saved(candidate["chain"]):
        raise ValueError("Unexpected mass change")
    try:
        work, _ = s.spring.Network.build(cut.part).solve()
    except ValueError as error:
        if str(error) not in ("Unrestrained mode", "Invalid spring solution"):
            raise
        return dict(**candidate, status="unresolved")
    return dict(
        **candidate,
        status="measured",
        caps=len(cut.caps),
        k_A2=[round(float(k), 8) for k in 1 / work],
    )


def explore(plan, policy, mapper, reverse, *, keep=None, limit=api.DEPTH):
    parent = api.first(plan)
    if policy not in api.PLANS or not 1 <= limit <= api.DEPTH:
        raise ValueError("Unknown path")
    rows = []
    step = -1 if reverse else 1
    for i in range(limit):
        chains = p.removable(parent["removed"])
        items = [(parent["removed"], parent["mass_mDa"], path) for path in chains[::step]]
        options = list(mapper(evaluate, items))[::step]
        if [tuple(row["chain"]) for row in options] != chains:
            raise ValueError("Changed proposals")
        index = api.decide(policy, parent, options)
        record = dict(step=i, before=parent["carbon_sha256"], options=options, pick=index)
        rows.append(record)
        if keep is not None:
            keep(record)
        if index is not None:
            parent = api.next_body(parent, options[index])
        print(
            policy,
            i + 1,
            "chains",
            len(options),
            "mass",
            parent["mass_mDa"],
            "weakest",
            min(parent["k_A2"]),
            flush=True,
        )
        if api.finish(i + 1, parent, index):
            break
    return rows


def check(plan, policy, rows):
    stats, slate = api.replay(plan, policy, rows)
    parent = api.first(plan)
    for row in rows:
        if [tuple(x["chain"]) for x in row["options"]] != p.removable(parent["removed"]):
            raise ValueError("Missing removable chains")
        if row["pick"] is not None:
            parent = api.next_body(parent, row["options"][row["pick"]])
    return stats, slate
