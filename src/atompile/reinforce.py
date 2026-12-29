"""Replay accepted carbon changes and score the Reinforce engineering exercise.

The code here does not call a spring solver, a force field or a language model.
Use nanollm.workshop.reinforce to reproduce the candidate lists and solves.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from fractions import Fraction

import numpy as np

from . import regrow_results

SCALE = 10_000_000
START = 113_514_414
LIMIT = 115_154_128
STOCK = 136_335_168
CEILINGS = (0, 100, 200, 300, 400, 550, 750, 1000, 1250, 1500)
TYPES = ("exchange", "single", "double")
LANES = ("immediate", "after_exchanges")
MAX_LINKS = 10
PERMITTED = ("Unrestrained mode", "Unbalanced linear solution")


def stamp(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def sites(ids, least=1):
    if (
        type(ids) is not list
        or len(ids) < least
        or any(type(i) is not int or not 0 <= i < 11_274 for i in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError("Unordered or invalid carbon sites")
    return set(ids)


def deltas(remove, fill):
    """Carbon, hydrogen, C-C edges and total mass change, including regenerated caps."""
    if not isinstance(remove, list) or not isinstance(fill, list) or len(fill) not in (1, 2):
        raise ValueError("Unknown chain operation")
    if remove and (len(fill) != 1 or len(remove) != len(fill[0])):
        raise ValueError("Unequal exchange")
    seen = set()
    for group in ([remove] if remove else []) + fill:
        block = sites(group, 2)
        if len(block) > MAX_LINKS or block & seen:
            raise ValueError("Overlapping or oversized chains")
        seen.update(block)
    if fill != sorted(fill):
        raise ValueError("Unordered pair")
    n = sum(len(h) for h in fill) - len(remove)
    m = len(fill) - int(bool(remove))
    return n, 2 * m, 2 * n - m, 12_011 * n + 2016 * m


def apply(parent, entry):
    remove, fill = entry["remove"], entry["fill"]
    dc, dh, de, dm = deltas(remove, fill)
    x = sites(parent["body_carbons"])
    restored = {k for h in fill for k in h}
    if (
        stamp(parent["body_carbons"]) != parent["carbon_sha256"]
        or x.intersection(remove)
        or not restored <= x
        or entry["added_mDa"] != dm
    ):
        raise ValueError("Different edit sites or mass")
    ids = sorted(x.difference(restored).union(remove))
    counts = [v + d for v, d in zip(parent["counts"], (dc, dh, de), strict=True)]
    return dict(
        body_carbons=ids,
        carbon_sha256=stamp(ids),
        pair_mDa=parent["pair_mDa"] + dm,
        counts=counts,
    )


def scaled(score):
    if type(score) not in (int, float) or not 0 < score < 1e9:
        raise ValueError("Expected finite positive score")
    units = round(score * SCALE)
    if units / SCALE != score:
        raise ValueError("Changed precision")
    return units


def rate(child, start, cost):
    return Fraction(scaled(child) - scaled(start), cost or 1)


def winner(base, proposals):
    """Use exact ratios of integer spring gains and millidaltons. No rounding of ties."""
    options = []
    for i, v in enumerate(proposals):
        if v["error"] is not None:
            if v["error"] not in PERMITTED or v["score_A2"] is not None:
                raise ValueError("Unexpected solver status")
            continue
        m = v["move"]
        gain = rate(v["score_A2"], base, m["added_mDa"])
        if gain > 0:
            options.append((-gain, m["remove"], m["fill"], i))
    return min(options)[-1] if options else None


def turn(parent, value, step, trade, cfg):
    if step["start"] != parent["carbon_sha256"] or step["spring_A2"] != value:
        raise ValueError("Unexpected parent")
    options = step["solves"]
    choices = TYPES[:1] if trade else TYPES[1:]
    if list(sorted(step["menu"])) != sorted(choices):
        raise ValueError("Unexpected menu")
    by = Counter()
    seen = set()
    selected = None
    for i, trial in enumerate(options):
        m = trial["move"]
        group = "exchange" if m["remove"] else ("double" if len(m["fill"]) == 2 else "single")
        by[group] += 1
        body = apply(parent, m)
        if (
            group not in choices
            or body["carbon_sha256"] != trial["carbon_sha256"]
            or trial["carbon_sha256"] in seen
            or body["pair_mDa"] > START + 1000 * CEILINGS[-1]
        ):
            raise ValueError("Different candidate")
        seen.add(trial["carbon_sha256"])
        if step["winner"] == i:
            selected = (body, trial["score_A2"])
    for key, meta in step["menu"].items():
        cap = cfg["exchange_candidates"] if trade else cfg["addition_candidates_per_class"]
        if (
            by[key] != meta["solves"]
            or by[key] > cap
            or meta["available"] != by[key] + sum(meta["skipped"].values())
            or any(type(c) is not int or c < 0 for c in meta["skipped"].values())
        ):
            raise ValueError("Incorrect menu accounting")
    pick = step["winner"]
    if (pick is not None and type(pick) is not int) or winner(value, options) != pick:
        raise ValueError("Different winning step")
    return selected


def replay(parent, score, path, trade, cfg):
    scaled(score)
    history = [(parent, score)]
    limit = cfg["exchange_steps"] if trade else cfg["addition_steps"]
    if not 1 <= len(path) <= limit:
        raise ValueError("Unexpected step count")
    for i, step in enumerate(path):
        change = turn(*history[-1], step, trade, cfg)
        if change:
            history.append(change)
        elif i + 1 != len(path):
            raise ValueError("Unexpected restart")
    if len(path) < limit and path[-1]["winner"] is not None:
        raise ValueError("Incomplete path")
    return history


def nominees(cfg, logs):
    if (
        tuple(cfg["ceilings_Da"]) != CEILINGS
        or cfg["pair_mDa"] != START
        or cfg["incumbent_mDa"] != LIMIT
        or cfg["reference_mDa"] != STOCK
        or set(logs) != set(cfg["parents"])
    ):
        raise ValueError("Unexpected study")
    slots, drawings, counts = {}, {}, {}
    for name, uid in cfg["parents"].items():
        q = logs[name]
        start, value = q["start"], q["spring_A2"]
        if (
            start["carbon_sha256"] != uid
            or start["pair_mDa"] != START
            or stamp(start["body_carbons"]) != uid
        ):
            raise ValueError("Unexpected start")
        states = replay(start, value, q["exchange"], True, cfg)
        for stage in ("exchange", *LANES):
            steps = q[stage]
            counts[name + "/" + stage] = dict(
                menus=len(steps),
                solves=sum(len(s["solves"]) for s in steps),
                failures=sum(r["error"] is not None for s in steps for r in s["solves"]),
                accepted=sum(s["winner"] is not None for s in steps),
                considered=sum(m["available"] for s in steps for m in s["menu"].values()),
            )
        for lane, seed in zip(LANES, (states[0], states[-1]), strict=True):
            grown = replay(*seed, q[lane], False, cfg)
            key = name + "/" + lane
            ordered = {}
            for limit in CEILINGS:
                best = next(t for t in reversed(grown) if t[0]["pair_mDa"] <= START + 1000 * limit)
                body, score = best
                index = body["carbon_sha256"]
                description = dict(body=body, spring_A2=score)
                entry = drawings.setdefault(index, dict(**description, slots=[]))
                if entry["body"] != body or entry["spring_A2"] != score:
                    raise ValueError("Conflicting drawing")
                entry["slots"].append([key, limit])
                ordered[str(limit)] = index
            slots[key] = ordered
    return dict(slots=slots, finalists=dict(sorted(drawings.items())), costs=counts)


def standings(plan, judgments):
    if set(judgments) != set(plan["finalists"]) or not judgments:
        raise ValueError("Missing finalist")
    rows = {}
    for uid, entry in plan["finalists"].items():
        body, result = entry["body"], judgments[uid]
        mass = body["pair_mDa"]
        role = result["status"]
        if (
            uid != body["carbon_sha256"]
            or not START <= mass < LIMIT
            or role not in regrow_results.STATES
            or (role == "passed" and (result["invalid"] or result["failed"]))
        ):
            raise ValueError("Invalid submission")
        angles = result["loaded_mdeg"]
        if role != "unresolved" and len(angles) != 4:
            raise ValueError("Missing deflection")
        rows[uid] = dict(
            pair_mDa=mass,
            added_mDa=mass - START,
            status=role,
            maximum_mdeg=max(angles, default=None),
            minimum_mdeg=min(angles, default=None),
            spring_A2=entry["spring_A2"],
        )

    def best(items):
        eligible = [(rows[k]["pair_mDa"], k) for k in items if rows[k]["status"] == "passed"]
        return min(eligible)[1] if eligible else None

    champion = best(rows)
    summary = {}
    for key, lineup in plan["slots"].items():
        if (
            set(lineup) != set(map(str, CEILINGS))
            or not set(lineup.values()) <= rows.keys()
            or any(rows[v]["added_mDa"] > int(k) * 1000 for k, v in lineup.items())
        ):
            raise ValueError("Incorrect ceiling")
        summary[key] = best(lineup.values())
    if set(rows) != {s for q in plan["slots"].values() for s in q.values()}:
        raise ValueError("Unlisted finalist")
    return dict(
        drawings=rows,
        status=dict(sorted(Counter(q["status"] for q in rows.values()).items())),
        lightest=champion,
        saving_mDa=None if champion is None else LIMIT - rows[champion]["pair_mDa"],
        per_path=summary,
    )
