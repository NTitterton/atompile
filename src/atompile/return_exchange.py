"""A single interior trade for a missed return. No extra atoms or preparation."""

from __future__ import annotations

import hashlib

import numpy as np

from . import flexible_exchange as contest

game, choices = contest.game, contest.choices
RULES = "94430069c02327f081a1d77fae46fc4077fcc69a340b7098f708f53e2fbb95ea"
PARENT = "4835ab90a956524039d39da00cb2226fb5c9ca9854c978b8dacf7be32af8d621"
MASS = 130_736_706
TOTAL = 88
FAILED = ("high", "04-")
LEVELS = dict(low=875, middle=1070, high=1265)


def identify(baseline):
    if baseline["torques"] != LEVELS:
        raise ValueError("Different operating levels")
    original = baseline["bodies"][PARENT]
    lost = [
        (level, k)
        for level in LEVELS
        for k, v in original["levels"][level]["directions"].items()
        if not v["passed"]
    ]
    r = original["levels"]["high"]["directions"]["04-"]
    if (
        lost != [FAILED]
        or r["returns"]
        or not r["valid"]
        or r["margin_mdeg"] < 0
        or original["mass_mDa"] != MASS
    ):
        raise ValueError("Changed untreated result")
    return original


def stamp(ids):
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or not 0 <= i < 65536 for i in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError("Need sorted unique carbon indices")
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def inspect(plan):
    row = plan["row"]
    game.check(row)
    if (
        plan["version"] != "return-exchange-plan-1"
        or plan["rules"] != RULES
        or row["parent"] != PARENT
        or row["id"] != "service.free.96"
        or stamp(plan["deleted"]) != PARENT
        or plan["mass_mDa"] != MASS
        or len(row["pairs"]) != TOTAL
        or len(plan["children"]) != TOTAL
        or len(row["screen"]) != 154
        or row["screen"].count("T") != 17
        or row["screen"].count("B") != 49
    ):
        raise ValueError("Unexpected parent or exchange inventory")
    words = []
    for i, k in enumerate(plan["children"]):
        word = stamp(game.edit(row, i, plan["deleted"]))
        if (
            k["carbon_sha256"] != word
            or len(k["k_A2"]) != 4
            or any(type(v) is not float or not 0 < v < 10000 for v in k["k_A2"])
        ):
            raise ValueError("Changed child drawing or stiffness")
        words.append(word)
    if len(set(words)) != TOTAL:
        raise ValueError("Duplicate exchange")
    return row


def nominate(row, linear, raw):
    """Give each of three designers one vote. Report sensitivity to inventory order."""
    ctrl = {k: [v] for k, v in choices.a.recommend(row, linear).items()}
    answers, _ = choices.commit(raw, [row], ctrl)
    note = dict(ids=[row["id"]], linear=linear, **answers)
    orders = note["answers"]
    primary = contest.choose(row, 0, note, raw)
    # Express the reversed inventory in physical coordinates before voting.
    restored = {}
    for k, values in raw["reverse"].items():
        n = len(row["chains"]) if k in contest.t.DESIGNERS else 0
        (z,) = values
        restored[k] = [list(reversed(z[:n])) + z[n:]]
    second = contest.choose(
        row,
        0,
        {**note, "answers": {**orders, "original": orders["reverse"]}},
        {"original": restored},
    )
    return dict(
        **answers, primary=primary, reversed=second, unique=sorted(set(primary["moves"].values()))
    )


def additions(plan, submitted, results):
    if set(results) != set(range(TOTAL)) or not submitted or not set(submitted) <= set(results):
        raise ValueError("All loads and committed choices required")
    remaining = {i for i, d in results.items() if d["passed"] and i not in submitted}
    if any(
        d["passed"] and (not d["returns"] or not d["valid"] or d["margin_mdeg"] < 0)
        for d in results.values()
    ):
        raise ValueError("Invalid service pass")
    criteria = {
        "margin": lambda i: -results[i]["margin_mdeg"],
        "return": lambda i: results[i]["back"]["max_A"],
        "stiffness": lambda i: -min(plan["children"][i]["k_A2"]),
    }
    extra = {}
    for criterion, key in criteria.items():
        if remaining:
            i = min(remaining, key=lambda i: (key(i), i))
            extra[criterion] = i
            remaining.remove(i)
    return extra
