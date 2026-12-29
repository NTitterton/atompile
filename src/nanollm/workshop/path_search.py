"""Compare repeated openings and site edits in a common free-rim spring test."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import body_cuts as c
from . import body_topology as edit
from . import load_paths as spring

SPEC = Path("configs/load-paths.json")
PIN = "60a0c9e241e4bd7a05e14cbfdcc9192e1973bcb12ae886089343e7a3b68183c8"
OLD = "8f48bbe30e7a1acd515cfe9028d7137ff294f4bd4b399d46a6a4482b71917410"
SEEDS = (240417, 240418, 240419)
ARMS = ("ring", "free")
BUDGETS = (2, 4, 6, 8, 10)
N = 384
MASS = 136335168
PLAN = Path("reports/load-paths-plan.json")
HISTORY = Path("reports/load-paths-search.json.gz")
ROOT = Path("runs/load-paths")
RESULT = Path("reports/load-paths.json")
RAW = Path("reports/load-paths.json.gz")
CAP = 32000000
JOBS = tuple((label, seed) for label in ARMS for seed in SEEDS)


def settings():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Changed search settings")
    cfg = json.loads(SPEC.read_bytes())
    if (
        tuple(cfg["seeds"]) != SEEDS
        or tuple(cfg["arms"]) != ARMS
        or cfg["attempts"] != N
        or tuple(cfg["savings_percent"]) != BUDGETS
        or cfg["parents_per_bin"] != 4
        or cfg["pair_mDa"] != MASS
        or cfg["exponent"] != 8
        or cfg["positions"] != 4
        or cfg["parent_plan"] != OLD
    ):
        raise ValueError("Wrong search parameters")
    return cfg


@dataclass
class State:
    row: dict
    sites: np.ndarray
    field: np.ndarray


def eligible(row, target):
    return 100 * row["mass_mDa"] <= (100 - target) * MASS


def rank(row):
    return (-min(row["k_A2"]), row["mass_mDa"], row["seed"], row["id"])


def winner(rows, goal):
    if goal not in BUDGETS:
        raise ValueError("Unknown goal")
    return min(
        (r for r in rows if r["status"] == "measured" and eligible(r, goal)), key=rank, default=None
    )


def band(mass):
    if type(mass) is not int or not 0 < mass < MASS:
        raise ValueError("Bad moving mass")
    return (100 * (MASS - mass)) // MASS


def keep(bins, state):
    group = bins[band(state.row["mass_mDa"])]
    group.append(state)
    group.sort(key=lambda s: rank(s.row))
    del group[4:]


def parent_choice(rng, bins, goal, can_restore, reset):
    if rng.random() < reset:
        return None
    allowed = sorted(k for k in bins if 0 <= k <= goal - 1 + int(can_restore))
    if not allowed:
        return None
    if can_restore and goal in allowed and rng.random() < 0.4:
        key = goal
    else:
        key = allowed[-1] if rng.random() < 0.55 else rng.choice(allowed)
    return rng.choice(bins[key])


def ring_sites(rng, bins, goal, body, row):
    state = parent_choice(rng, bins, goal, True, 0.35)
    row["parent"] = -1 if state is None else state.row["id"]
    if state is None or rng.random() < 0.12:
        n = rng.randint(4, 12)
        offset = rng.randrange(360000 // n)
        dist = rng.randint(1550, 2650)
        desired = goal * MASS / 100 / 12011
        radius = 100 * math.sqrt(desired * (30**2 - 12**2) / (n * len(body.sites)))
        size = round(radius * rng.uniform(0.83, 1.36))
    else:
        n, offset, dist, w = state.row["circle"]
        offset = (offset + rng.randint(-4500, 4500)) % (360000 // n)
        dist = min(2700, max(1500, dist + rng.randint(-190, 190)))
        saved = (MASS - state.row["mass_mDa"]) / MASS
        multiplier = min(1.4, max(0.84, math.sqrt(goal / (100 * saved))))
        size = round(w * multiplier) + rng.randint(-54, 54)
    size = min(1150, max(300, size))
    row["circle"] = [n, offset, dist, size]
    slots = tuple(
        c.Slot(round(360000 * i / n + offset) % 360000, dist, size, size, 0) for i in range(n)
    )
    return body.project(slots)


def free_sites(rng, bins, goal, body, root, row, xy):
    restore = rng.random() < 0.35
    state = parent_choice(rng, bins, goal, restore, 0.08) or root
    missing = state.field < 0
    if not np.array_equal(state.sites, body.sites[missing]):
        raise ValueError("Changed parent")
    width = rng.choice(edit.WIDTHS)
    axial = rng.choice(edit.AXIAL)
    cost = edit.smooth(state.field, width, axial)
    reach = round(
        (100 * state.row["mass_mDa"] - (100 - goal) * MASS) / (100 * 12011)
    ) + rng.randint(10, 88)
    change = min(rng.randint(72, 244), reach)
    row.update(parent=state.row["id"], smoothing=[width, axial])
    if restore and len(state.sites):
        # Reconsider the current holes. Surface sites with high interpolated
        # strain may grow back. Favor retention of previous holes by a log bias.
        bias = rng.choice((0.0, 0.15, 0.4, 0.8))
        n = max(1, min(len(missing), len(state.sites) + change))
        selection = edit.balance(xy, np.zeros_like(missing), cost - bias * missing, n)
        proposed = body.sites[selection]
        old = root.sites
        row["bias"] = bias
    else:
        count = max(1, min(change, int((~missing).sum())))
        selection = edit.balance(xy, missing, cost, count)
        proposed = body.sites[selection]
        old = state.sites
    row.update(requested=len(proposed), request=c.stamp(proposed))
    return edit.project(body, old, proposed)


def propose(arm, seed, *, attempts=N, progress=False):
    if (arm, seed) not in JOBS or type(attempts) is not int or not 1 <= attempts <= N:
        raise ValueError("Unexpected search")
    driver, body = c.stock()
    fixed = c.mass(driver.atoms)
    if fixed + c.mass(body.base.atoms) != MASS:
        raise ValueError("Unexpected stock")
    xy = body.xyz[body.sites, :2] - body.center[:2]
    _, field = spring.field(body)
    root = State(dict(id=-1, mass_mDa=MASS), np.empty(0, dtype=np.int64), field)
    bins = defaultdict(list)
    rng = random.Random(seed)
    rows = []
    seen = set()
    for i in range(attempts):
        if progress and i % 32 == 0:
            print(arm, seed, i, "of", attempts, flush=True)
        goal = BUDGETS[(3 * i + seed) % len(BUDGETS)]
        row = dict(id=i, seed=seed, target_percent=goal)
        rows.append(row)
        try:
            ids = (
                ring_sites(rng, bins, goal, body, row)
                if arm == "ring"
                else free_sites(rng, bins, goal, body, root, row, xy)
            )
            if not len(ids):
                raise c.Rejected("empty")
            key = c.stamp(ids)
            row["carbon_sha256"] = key
            if key in seen:
                raise c.Rejected("duplicate")
            seen.add(key)
            cut = body.build(ids)
            total = fixed + c.mass(cut.part.atoms)
            if total >= MASS:
                raise c.Rejected("no mass saving")
        except c.Rejected as error:
            row["status"] = str(error)
            continue
        row.update(mass_mDa=total, removed=ids.tolist(), caps=len(cut.caps))
        try:
            stiffness, guide = spring.field(body, cut)
        except ValueError as error:
            if str(error) not in ("Unrestrained mode", "Invalid spring solution"):
                raise
            row.update(status="unresolved", fault=str(error))
            continue
        if not np.array_equal(ids, body.sites[guide < 0]):
            raise ValueError("Wrong field indexing")
        row.update(status="measured", k_A2=[round(float(v), 8) for v in stiffness])
        keep(bins, State(row, ids, guide))
    return dict(arm=arm, seed=seed, rows=rows)


def validate(history, *, attempts=N):
    arm = history["arm"]
    seed = history["seed"]
    rows = history["rows"]
    if (arm, seed) not in JOBS or len(rows) != attempts or not 0 < attempts <= N:
        raise ValueError("Missing search attempts")
    seen = set()
    for i, r in enumerate(rows):
        parent = r["parent"]
        if (
            r["id"] != i
            or r["seed"] != seed
            or r["target_percent"] != BUDGETS[(3 * i + seed) % len(BUDGETS)]
            or type(parent) is not int
            or not -1 <= parent < i
            or parent >= 0
            and rows[parent]["status"] != "measured"
        ):
            raise ValueError("Bad search lineage")
        if ("circle" in r) != (arm == "ring"):
            raise ValueError("Different proposal type")
        if r["status"] == "measured":
            k = r["k_A2"]
            key = r["carbon_sha256"]
            changes = r["removed"]
            if (
                key in seen
                or not changes
                or changes != sorted(set(changes))
                or not all(type(j) is int and j >= 0 for j in changes)
                or c.stamp(changes) != key
                or len(k) != 4
                or not all(math.isfinite(v) and v > 0 for v in k)
                or not 0 < r["mass_mDa"] < MASS
            ):
                raise ValueError("Invalid spring record")
            seen.add(key)
    return rows


def nominees(histories):
    if set(histories) != {f"{a}.{s}" for a, s in JOBS}:
        raise ValueError("Missing run")
    proposed, all_slots, states = {}, {}, {}
    for arm in ARMS:
        pool = []
        for seed in SEEDS:
            key = f"{arm}.{seed}"
            run = histories[key]
            if (run["arm"], run["seed"]) != (arm, seed):
                raise ValueError("Wrong seed or search")
            cases = validate(run)
            pool.extend(cases)
            states[key] = dict(
                counts=dict(Counter(r["status"] for r in cases)),
                winners={str(p): winner(cases, p) for p in BUDGETS},
            )
        slots = {}
        for goal in BUDGETS:
            selected = winner(pool, goal)
            if selected is None:
                slots[str(goal)] = None
                continue
            tag = selected["carbon_sha256"]
            slots[str(goal)] = dict(tag=tag, seed=selected["seed"], id=selected["id"])
            previous = proposed.setdefault(tag, selected)
            if any(previous[k] != selected[k] for k in ("k_A2", "removed", "mass_mDa")):
                raise ValueError("Inconsistent score")
        all_slots[arm] = slots
    return proposed, all_slots, states
