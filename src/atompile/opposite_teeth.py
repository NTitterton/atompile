"""Test whether reversing the register also reverses which tooth to repair."""

from __future__ import annotations

import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

from . import brake_design as d
from .fetch import digest

CFG = Path("configs/opposite-teeth.json")
PIN = "8fd140d5332039a47ca36a6f62e66fac0f8ba070546b784684a9334de241dc7f"
PLAN = Path("reports/opposite-teeth-plan.json")
OUT = Path("reports/opposite-teeth.json")
RAW = d.archive(OUT)
ORIGIN = Path("reports/common-gains-plan.json")
NOMINAL = Path("reports/common-gains.json")
TARGETS = (244, 1739)
PAIR = (1, 9)
CODES = ("11", "10", "01", "00")
STEPS = ("5fs", "1.25fs")
OPENINGS = (0, 8)
LOADS = (920.375, 924.075, 925, 925.925, 929.625)
CENTER = 2
DRAW = 64
GRID = tuple(product(range(len(LOADS)), OPENINGS, STEPS))


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed experiment")
    cfg = json.loads(CFG.read_bytes())
    for name, key in cfg["sources"].items():
        if Path(name).is_symlink() or digest(Path(name)) != key:
            raise ValueError(f"Changed input {name}")
    if (
        tuple(cfg["pair"]) != PAIR
        or tuple(cfg["completions"]) != CODES
        or tuple(cfg["timesteps"]) != STEPS
        or tuple(cfg["openings"]) != OPENINGS
        or tuple(cfg["ratings_pN_nm"]) != LOADS
        or cfg["draws"] != DRAW
        or cfg["entries"] != DRAW * len(CODES) + 2 * len(TARGETS)
        or cfg["entries"] * len(GRID) != cfg["trials_per_pass"]
        or cfg["min_successes"] != DRAW // 2 + 1
    ):
        raise ValueError("Incompatible design")
    return cfg


def controls(plan):
    found = {}
    for r in plan["cases"]:
        j = r["index"]
        if j not in TARGETS:
            continue
        a, b = r["original"], r["edited"]
        if (
            a[9] != "1"
            or a[:9] + "0" + a[10:] != b
            or a[1] != "2"
            or str(j) in found
            or not {a, b} <= set(plan["names"])
        ):
            raise ValueError("Different repair")
        found[str(j)] = [a, b]
    if tuple(found) != tuple(map(str, TARGETS)):
        raise ValueError("Missing historical controls")
    return found


def expand(drafts):
    return [[d.complete(row, k) for k in CODES] for row in drafts]


def inventory(drafts, past, blocked):
    """Independently test all sixteen completions, including twelve we never launch."""
    seen = set()
    if len(drafts) != DRAW:
        raise ValueError("Expected 64 pairs of sites")
    for line in drafts:
        if d.holes(line) != PAIR or line.count("0") >= 12:
            raise ValueError("Wrong background")
        for a, b in product("0123", repeat=2):
            w = line[:1] + a + line[2:9] + b + line[10:]
            key = int(min(w[j:] + w[:j] for j in range(16)), 4)
            if key in seen or key in past or int(w, 4) in blocked:
                raise ValueError("Repeated, related or rejected design")
            seen.add(key)
    return dict(rotations=len(seen), hash=d.stamp(sorted(seen)))


def choose(cfg, old, past, blocked, first):
    if (
        d.stamp(sorted(past)) != old["excluded"]
        or d.stamp(sorted(blocked)) != old["balance"]
        or d.encode(d.audit(old["drafts"], past, blocked)) != d.encode(old["inventory"])
    ):
        raise ValueError("Changed exclusion list")
    excluded = set(past)
    for split in d.PANELS:
        excluded.update(d.previous.cycle(w) for w in d.names(old["drafts"][split], split))
    excluded.update(d.previous.cycle(w) for w in first["names"])
    rng = random.Random(cfg["seed"])
    used, rejected = set(), Counter()
    drafts = [d.propose(rng, PAIR, excluded, blocked, used, rejected) for _ in range(DRAW)]
    checked = inventory(drafts, excluded, blocked)
    if checked["hash"] != d.stamp(sorted(used)):
        raise ValueError("Disagreement on rotations")
    return dict(
        version="opposite-teeth-plan-1",
        experiment=PIN,
        sampler=digest(Path(__file__)),
        historical=len(past),
        rejected_balance=len(blocked),
        exclusions=len(excluded),
        excluded=d.stamp(sorted(excluded)),
        rejected=dict(rejected),
        inventory=checked,
        controls=controls(first),
        drafts=drafts,
        assignments=expand(drafts),
    )


def names(plan):
    return [w for words in (*plan["controls"].values(), *plan["assignments"]) for w in words]


def status(bits):
    if len(bits) != 2 or any(type(x) is not bool for x in bits):
        raise ValueError("Expected two binary grades")
    return ("pass" if bits[0] else "fail") if bits[0] == bits[1] else "split"


def contrast(before, after):
    if "split" in (before, after):
        return "unsettled"
    if before == after:
        return "both_" + before
    return "gain" if after == "pass" else "loss"


def classify(left, right):
    """Each tuple contains two timestep decisions. Left edits 9, right edits 1."""
    a, b = status(left), status(right)
    if "split" in (a, b):
        return "split"
    if a == b:
        return "both_" + a
    return "9" if a == "pass" else "1"


def reversal(pair):
    if tuple(pair) == ("9", "1"):
        return "predicted"
    if tuple(pair) == ("1", "9"):
        return "opposite"
    if "split" in pair:
        return "split"
    if pair[0] == pair[1] and pair[0] in ("1", "9"):
        return "same"
    return "tie"


def tally(table, drawings, rating):
    outcome = Counter()
    gains = {str(j): {k: Counter() for k in CODES[1:]} for j in OPENINGS}
    wins = {str(j): Counter() for j in OPENINGS}
    codes = {str(j): {k: Counter() for k in CODES} for j in OPENINGS}
    details = []
    for words in drawings:
        pair = []
        for j in OPENINGS:
            bits = {
                k: [table[w, rating, j, t] for t in STEPS]
                for k, w in zip(CODES, words, strict=True)
            }
            label = classify(bits["10"], bits["01"])
            pair.append(label)
            wins[str(j)][label] += 1
            for k in CODES:
                codes[str(j)][k][status(bits[k])] += 1
                if k != "11":
                    gains[str(j)][k][contrast(status(bits["11"]), status(bits[k]))] += 1
        kind = reversal(pair)
        details.append(dict(openings=pair, kind=kind))
        outcome[kind] += 1
    return dict(
        rating_pN_nm=LOADS[rating],
        outcomes=dict(outcome),
        winners=wins,
        versus_11=gains,
        states=codes,
        details=details,
    )


def summary(table, plan):
    entries = names(plan)
    if (
        len(plan["assignments"]) != DRAW
        or len(entries) != len(set(entries))
        or plan["assignments"] != expand(plan["drafts"])
        or len(table) != len(entries) * len(GRID)
        or any(type(table.get((w, *key))) is not bool for w in entries for key in GRID)
    ):
        raise ValueError("Missing or mismatched experiments")
    by_load = [tally(table, plan["assignments"], i) for i in range(len(LOADS))]
    primary = by_load[CENTER]["outcomes"].get("predicted", 0)
    consistent = [
        i for i in range(DRAW) if all(x["details"][i]["kind"] == "predicted" for x in by_load)
    ]
    old = {}
    for tag, words in plan["controls"].items():
        old[tag] = {
            w: {
                str(j): [status([table[w, i, j, t] for t in STEPS]) for i in range(len(LOADS))]
                for j in OPENINGS
            }
            for w in words
        }
    return dict(
        primary=primary,
        majority=primary > DRAW // 2,
        all_five=consistent,
        by_load=by_load,
        controls=old,
    )
