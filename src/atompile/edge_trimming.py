"""Replay both sequences of surface chain removals from measured spring stiffnesses."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from fractions import Fraction

import numpy as np

from . import path_results as previous

RULES = "124548adecde4e05c7618d824bf655057ff5f6458754bc697cfda02d336125ca"
BASE = "189b405f79e01a5a68564a0e404a89d2bc81d7fb21e0989b5902c8f983090557"
STOCK = previous.REFERENCE
START = 125_077_509
PLANS = ("weakest", "mean")
PERCENT = (91, 90, 89, 88)
DEPTH = 96
PRECISION = 100_000_000
REASONS = (
    "imbalance",
    "converging caps",
    "terminal carbon",
    "protected site",
    "cap clearance",
    "changed valence",
    "disconnected",
    "unresolved",
)


def stamp(ids):
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or not 0 <= i < 50_000 for i in ids)
        or sorted(set(ids)) != ids
    ):
        raise ValueError("Need sorted original sites")
    return hashlib.sha256(np.array(ids, dtype="<i8").tobytes()).hexdigest()


def units(row):
    vals = row["k_A2"]
    previous.stiffness(vals)
    scaled = tuple(round(k * PRECISION) for k in vals)
    if any(
        not 0 < k < 10_000 * PRECISION or k / PRECISION != v
        for k, v in zip(scaled, vals, strict=True)
    ):
        raise ValueError("Unquantized stiffness")
    return scaled


def saved(chain):
    if not 2 <= len(chain) <= 10:
        raise ValueError("Unsupported chain")
    stamp(chain)
    return 12011 * len(chain) + 2 * 1008


def rank(policy, parent, child):
    if policy not in PLANS:
        raise ValueError("Unknown decision rule")
    before, after = units(parent), units(child)
    if any(v > u + 1 for u, v in zip(before, after, strict=True)):
        raise ValueError("Removing unloaded springs cannot increase stiffness")
    saving = saved(child["chain"])
    metric = min if policy == "weakest" else sum
    return (Fraction(metric(before) - metric(after), saving), -saving, child["chain"])


def decide(policy, parent, candidates):
    if policy not in PLANS or type(candidates) is not list:
        raise ValueError("Unknown policy or inventory")
    previous_chain = None
    best = None
    for i, child in enumerate(candidates):
        chain = child["chain"]
        saved(chain)
        if previous_chain is not None and not previous_chain < chain:
            raise ValueError("Duplicate or unordered chain")
        previous_chain = chain
        if child["status"] == "measured":
            if (
                set(child) != {"chain", "status", "caps", "k_A2"}
                or type(child["caps"]) is not int
                or child["caps"] < 1
            ):
                raise ValueError("Invalid capped surface")
            score = rank(policy, parent, child)
            if best is None or score < best[0]:
                best = score, i
        elif child["status"] not in REASONS or set(child) != {"chain", "status"}:
            raise ValueError("Unknown rejected move")
    return None if best is None else best[1]


def next_body(parent, child):
    if child["status"] != "measured" or not set(parent["removed"]).isdisjoint(child["chain"]):
        raise ValueError("Invalid removal")
    ids = sorted(parent["removed"] + child["chain"])
    return dict(
        removed=ids,
        carbon_sha256=stamp(ids),
        mass_mDa=parent["mass_mDa"] - saved(child["chain"]),
        caps=child["caps"],
        k_A2=child["k_A2"],
    )


def allowed(row, cap):
    return 100 * row["mass_mDa"] <= cap * STOCK


def first(plan):
    previous.verify(plan)
    row = plan["nominees"][BASE]
    if (
        plan["slots"]["free"]["8"]["tag"] != BASE
        or row["mass_mDa"] != START
        or stamp(row["removed"]) != BASE
    ):
        raise ValueError("Wrong starting gear")
    units(row)
    return row


def finish(depth, parent, last):
    if last is None:
        return "no solution"
    if allowed(parent, PERCENT[-1]):
        return "last cap"
    if depth >= DEPTH:
        return "step limit"
    return None


def replay(plan, policy, steps):
    parent = first(plan)
    if policy not in PLANS or not 1 <= len(steps) <= DEPTH:
        raise ValueError("Incomplete trimming search")
    slots = {str(x): None for x in PERCENT}
    chosen = {}
    status = Counter()
    stop = None
    for i, r in enumerate(steps):
        if (
            stop is not None
            or r["before"] != parent["carbon_sha256"]
            or r["step"] != i
            or type(r["step"]) is not int
        ):
            raise ValueError("Wrong position or continued past stopping rule")
        options = r["options"]
        if any(not set(x["chain"]).isdisjoint(parent["removed"]) for x in options):
            raise ValueError("Already removed")
        index = decide(policy, parent, options)
        if r["pick"] != index or type(r["pick"]) is not type(index):
            raise ValueError("Wrong winning cut")
        status.update(x["status"] for x in options)
        if index is not None:
            parent = next_body(parent, options[index])
            for level in PERCENT:
                key = str(level)
                if slots[key] is None and allowed(parent, level):
                    tag = parent["carbon_sha256"]
                    slots[key] = dict(tag=tag, cuts=i + 1)
                    chosen[tag] = parent
        stop = finish(i + 1, parent, index)
    if stop is None:
        raise ValueError("Early stop")
    details = dict(
        slots=slots,
        stop=stop,
        removed_chains=len(steps) - (stop == "no solution"),
        counts=dict(status),
        mass_mDa=parent["mass_mDa"],
    )
    return details, chosen


def matched(plan, runs):
    previous.verify(plan)
    rows = [
        row
        for run in runs.values()
        if run["arm"] == "free"
        for row in run["rows"]
        if row["status"] == "measured"
    ]
    out, chosen = {}, {}
    for level in previous.TARGETS:
        regular = plan["slots"]["ring"][str(level)]["tag"]
        mass = plan["nominees"][regular]["mass_mDa"]
        entries = [row for row in rows if row["mass_mDa"] <= mass]
        best = min(
            entries, key=lambda r: (-min(units(r)), r["mass_mDa"], r["seed"], r["id"]), default=None
        )
        free = None
        if best:
            free = best["carbon_sha256"]
            if stamp(best["removed"]) != free or not math.isfinite(best["mass_mDa"]):
                raise ValueError("Invalid control")
            chosen[free] = {
                k: best[k] for k in ("removed", "carbon_sha256", "mass_mDa", "k_A2", "caps")
            }
        out[str(100 - level)] = dict(
            regular=regular,
            free=free,
            limit_mDa=mass,
            eligible=len(entries),
            seed=best["seed"] if best else None,
            id=best["id"] if best else None,
        )
    return out, chosen


def nominations(plan, runs, searches):
    if set(searches) != set(PLANS):
        raise ValueError("Need both policies")
    controls, rows = matched(plan, runs)
    paths = {}
    for mode in PLANS:
        paths[mode], chosen = replay(plan, mode, searches[mode])
        for key, value in chosen.items():
            if rows.setdefault(key, value) != value:
                raise ValueError("Different scores for the same body")
    if set(plan["roster"]) & set(rows):
        raise ValueError("Previous gear in the fresh slate")
    return dict(nominees=rows, matched=controls, paths=paths)
