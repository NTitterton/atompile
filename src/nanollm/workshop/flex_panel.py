"""Select the same two opposing arcs on all seven drawings in each family.

This module has no dependency on the fitted players or either split's scores.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import sector_results as ids
from atompile import sectors as game
from atompile.fetch import digest

from . import sector_inputs as data
from .sector_forces import Fixture

SPEC = Path("configs/sector-flex.json")
PLAN = Path("reports/sector-flex-plan.json")
MENUS = "1f54b4e4a22b90416dc58cd20aa29c4bdc74d960e889f7f1c5734d1b96bbdc5c"
ARMS = ("parent", *game.LETTERS)
SEED = 2731801


def code(uid):
    return hashlib.sha256(f"{SEED} {uid}".encode()).hexdigest()


def select(menus):
    """One independent draw by identifier from each of the six search histories."""
    bins = {(b, s): [] for b in ids.BRANCHES for s in ids.ORIGINS}
    for q in menus:
        k = q["branch"], q["seed"]
        if k not in bins:
            raise ValueError("Foreign search history")
        bins[k].append(q)
    rows = []
    for i, ((b, s), pool) in enumerate(bins.items()):
        if not pool or len(set(r["id"] for r in pool)) != len(pool):
            raise ValueError("Empty or repeated menu")
        chosen = min(pool, key=lambda r: code(r["id"]))
        j = i % 4
        rows.append(
            dict(
                branch=b,
                seed=s,
                group=len(pool),
                id=chosen["id"],
                rank=code(chosen["id"]),
                arcs=[j, j + 4],
                pair_mDa=chosen["pair_mDa"],
                counts=chosen["counts"],
                shapes={
                    k: r["carbon_sha256"]
                    for k, r in zip(ARMS, [chosen, *chosen["options"]], strict=True)
                },
            )
        )
    all_shapes = {s for r in rows for s in r["shapes"].values()}
    if len(all_shapes) != len(rows) * len(ARMS):
        raise ValueError("Repeated selected shape")
    return rows


def rotor(menu, arm):
    if arm not in ARMS:
        raise ValueError("Expected parent or physical edit A through F")
    driver, body = data.c.stock()
    ids = np.array(menu["body_carbons"])
    source = menu
    if arm != "parent":
        source = menu["options"][game.LETTERS.index(arm)]
        ids = data.edit(source).indices(ids)
    if data.c.stamp(ids) != source["carbon_sha256"]:
        raise ValueError("Changed drawing")
    r = body.build(ids).part
    if (
        list(data.p.composition(r)) != menu["counts"]
        or data.c.mass(r.atoms) + data.c.mass(driver.atoms) != menu["pair_mDa"]
    ):
        raise ValueError("Different composition")
    return r


def common(rig):
    """Hash of the actual support, the load sites and every applied unit vector."""
    keep = rig.load.any(1)
    if np.any(keep & rig.hub) or not keep.any():
        raise ValueError("Invalid applied sites")
    return dict(
        hub=int(rig.hub.sum()),
        rim=int(keep.sum()),
        support=data.fingerprint(rig.x[rig.hub].tolist()),
        sites=data.fingerprint(rig.x[keep].tolist()),
        vectors=data.fingerprint(rig.load[keep].tolist()),
    )


def group():
    menus = data.load_menus(MENUS)["test"]
    items = select(menus)
    by_name = {r["id"]: r for r in menus}
    return items, by_name


def plan():
    items, by_name = group()
    fixture = {}
    for q in items:
        menu = by_name[q["id"]]
        for arm in ARMS:
            part = rotor(menu, arm)
            for j in q["arcs"]:
                d = common(Fixture.build(part, j))
                if fixture.setdefault(str(j), d) != d:
                    raise ValueError("Different forces on paired gears")
    if set(fixture) != set(game.SECTORS):
        raise ValueError("Some sectors are missing")
    return dict(
        version="sector-flex-selection-v1",
        seed=SEED,
        menus=MENUS,
        source=digest(Path(__file__)),
        items=items,
        fixture=fixture,
    )


def checked(expected):
    if digest(PLAN) != expected:
        raise ValueError("Use the original public selection")
    v = json.loads(PLAN.read_bytes())
    if v != plan():
        raise ValueError("Changed parents or sectors")
    return v
