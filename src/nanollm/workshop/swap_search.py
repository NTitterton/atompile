"""Choose the order of equal-composition exchanges and replay all decisions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import body_topology as topology
from . import patches as p

RULES = Path("configs/material-swaps.json")
PIN = "dbe9e0a010b7a057968a7841618d5b75b10f1cb94c1f35b9e86b2acbe343b1a7"


@lru_cache(maxsize=1)
def settings():
    if digest(RULES) != PIN:
        raise ValueError("Unexpected objectives")
    cfg = json.loads(RULES.read_bytes())
    if (
        cfg["chain_max"] != p.MAX_CHAIN
        or cfg["seeds"] != list(topology.SEEDS)
        or digest(Path(cfg["origins"])) != cfg["original_sha256"]
        or digest(Path(cfg["measurements"])) != cfg["measured_sha256"]
    ):
        raise ValueError("Unexpected origin")
    return cfg


def origin(seed):
    cfg = settings()
    if type(seed) is not int or seed not in cfg["seeds"]:
        raise ValueError("Unknown search")
    first = json.loads(Path(cfg["origins"]).read_bytes())
    return first["searches"][cfg["arm"]][str(seed)]["choice"], first["proxy"]["score_A2"]


def order(seed, trial, policy, moves, estimate):
    if policy not in settings()["ordering"]:
        raise ValueError("Bad order")

    def key(move):
        delta = round(estimate.delta(move), 7) if policy == "local" else 0.0
        coin = hashlib.sha256(p.c.encode([seed, trial, move.remove, move.fill])).digest()
        return -delta, coin, move

    return sorted(moves, key=key)


def proposal(ids, edit, gains):
    sites = edit.indices(ids)
    score = dict(
        remove=list(edit.remove),
        fill=list(edit.fill),
        carbon_sha256=p.c.stamp(sites),
        lost_A2=round(gains.loss[edit.remove], 7),
        added_A2=round(gains.gain[edit.fill], 7),
        delta_A2=round(gains.delta(edit), 7),
    )
    return sites, score


def score(part, detail):
    if detail is not None:
        if detail["result"] == "solver":
            return None
        value = detail["score_A2"]
    else:
        try:
            value = p.spring.screen(part)["score_A2"]
        except ValueError as err:
            if str(err) not in ("Unbalanced linear solution", "Unrestrained mode"):
                raise
            return None
    if type(value) is not float or not 0 < value <= 500 or round(value, 7) != value:
        raise ValueError("Invalid spring score")
    return value


def step(seed, trial, policy, seen, ids, bank, cost, composition, gains, score0, stored=None):
    """Restore and check attempts in order up to the common solve budget."""
    if score0 != gains.score:
        raise ValueError("Changed incumbent score")
    moves = order(seed, trial, policy, bank, gains)
    driver, body = p.c.stock()
    keep, new_best, choice = ids, score0, None
    attempts = []
    charged = 0
    for edit in moves:
        before = None if stored is None else stored["attempts"][len(attempts)]
        sites, entry = proposal(ids, edit, gains)
        attempts.append(entry)
        key = entry["carbon_sha256"]
        if key in seen:
            entry["result"] = "repeat"
            continue
        seen.add(key)
        try:
            cut = body.build(sites)
        except p.c.Rejected as e:
            entry["result"] = str(e)
            continue
        if (
            p.c.mass(driver.atoms) + p.c.mass(cut.part.atoms) != cost
            or p.composition(cut.part) != composition
            or edit.reversed() not in p.choices(sites)
            or not np.array_equal(edit.reversed().indices(sites), ids)
        ):
            raise ValueError("Irreversible or unequal-mass exchange")
        charged += 1
        value = score(cut.part, before)
        if value is None:
            entry["result"] = "solver"
        else:
            if value - score0 > entry["delta_A2"] + 3e-7:
                raise ValueError("Improvement exceeds local bound")
            entry.update(result="scored", score_A2=value)
            if value > new_best:
                keep, new_best, choice = sites, value, len(attempts) - 1
        if charged == settings()["batch"]:
            break
    result = dict(
        round=trial,
        before=p.c.stamp(ids),
        initial_A2=score0,
        available=len(moves),
        charged=charged,
        attempts=attempts,
        chosen=choice,
        after=p.c.stamp(keep),
        score_A2=new_best,
    )
    if stored is not None and p.c.encode(stored) != p.c.encode(result):
        raise ValueError("Unexpected exchange record")
    return result, keep


def run(seed, policy, *, history=None, rounds=None):
    start, baseline = origin(seed)
    n = settings()["rounds"] if rounds is None else rounds
    if (
        type(n) is not int
        or not 1 <= n <= settings()["rounds"]
        or (history is not None and len(history) != n)
    ):
        raise ValueError("Different number of rounds")
    ids = np.array(start["removed_carbon_ids"])
    driver, body = p.c.stock()
    original = body.build(ids)
    mass = start["pair_mDa"]
    composition = p.composition(original.part)
    value = start["proxy"]["score_A2"]
    if (
        mass != p.c.mass(driver.atoms) + p.c.mass(original.part.atoms)
        or p.c.stamp(ids) != start["carbon_sha256"]
    ):
        raise ValueError("Changed starting shape")
    seen = {start["carbon_sha256"]}
    trace = []
    need = True
    ranking_calls = 0
    local_fits = 0
    for i in range(n):
        if need:
            bank = p.choices(ids)
            gains = p.estimate(ids, bank)
            ranking_calls += 1
            local_fits += len(gains.gain)
        recorded = None if history is None else history[i]
        report, ids = step(
            seed, i, policy, seen, ids, bank, mass, composition, gains, value, recorded
        )
        value = report["score_A2"]
        need = report["chosen"] is not None
        trace.append(report)
    cut = body.build(ids)
    if p.spring.screen(cut.part)["score_A2"] != value:
        raise ValueError("Unreproducible final score")
    counts = Counter(x["result"] for r in trace for x in r["attempts"])
    finalist = dict(
        seed=seed,
        policy=policy,
        original=start["carbon_sha256"],
        pair_mDa=mass,
        composition=list(composition),
        original_A2=start["proxy"]["score_A2"],
        carbon_sha256=p.c.stamp(ids),
        removed_carbon_ids=ids.tolist(),
        score_A2=value,
        predicted=value / baseline,
        new_caps=len(cut.caps),
        rounds=n,
        accepted=sum(r["chosen"] is not None for r in trace),
        charged=sum(r["charged"] for r in trace),
        short_rounds=sum(r["charged"] < settings()["batch"] for r in trace),
        attempts=dict(sorted(counts.items())),
        ranking_calls=ranking_calls,
        local_fits=local_fits,
        unique_proposals=len(seen) - 1,
    )
    return finalist, trace


def recover(final):
    """Restore a fully saturated pair and check the recorded composition."""
    seed = final["seed"]
    start, reference = origin(seed)
    driver, body = p.c.stock()
    ids = np.asarray(final["removed_carbon_ids"])
    result = body.build(ids)
    parent = body.build(start["removed_carbon_ids"])
    actual = p.spring.screen(result.part)["score_A2"]
    if not (
        start["carbon_sha256"] == final["original"]
        and start["proxy"]["score_A2"] == final["original_A2"]
        and final["policy"] in settings()["ordering"]
        and final["rounds"] == settings()["rounds"]
        and start["pair_mDa"]
        == final["pair_mDa"]
        == p.c.mass(driver.atoms) + p.c.mass(result.part.atoms)
        and p.composition(result.part) == p.composition(parent.part) == tuple(final["composition"])
        and final["carbon_sha256"] == p.c.stamp(ids)
        and final["new_caps"] == len(result.caps)
        and actual == final["score_A2"]
        and actual / reference == final["predicted"]
    ):
        raise ValueError("Changed final shape")
    return driver, result.part
