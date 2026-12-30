"""Rebuild the two compact followers and filter whole edits against every training menu."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import trim_exchange as api
from atompile.fetch import digest

from . import return_exchange as prior

cp = prior.cp
f = cp.c
encode = api.game.canonical
RULE = Path("configs/trim-exchange.json")
SOURCE = Path("reports/trim-service-plan.json")
PLAN = Path("reports/trim-exchange-plan.json")
PICKS = Path("reports/trim-exchange-choices.json")
CALIBRATION = Path("reports/service-loads-plan.json")


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Need regular comparison input")
    return json.loads(path.read_bytes())


def inputs():
    cfg = read(RULE)
    if digest(RULE) != api.RULES or any(
        Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items()
    ):
        raise ValueError("Changed experiment rules or references")
    parents = read(SOURCE)
    api.check_rules(cfg, parents)
    return cfg, parents


def filter_moves(source, reverse):
    training = cp.originals()["train"]
    forbidden = {v["carbon_sha256"] for v in source["drawings"].values()}
    if len(training) != 996 or len(forbidden) != len(api.trim.NAMES):
        raise ValueError("Wrong source population")
    # The earlier trades conserve pair mass. Neither new mass appears in training.
    if any(x["pair_mDa"] in api.MASSES for x in training):
        raise ValueError("Possible overlap with a training child")
    eligible = {
        cp.q.pair_key(m)
        for k in api.PARENTS
        for m in cp.p.choices(source["drawings"][k]["removed"])
    }
    banned = set()
    for old in reversed(training) if reverse else training:
        candidates = cp.p.choices(old["body_carbons"])
        if old["available"] != len(candidates):
            raise ValueError("Changed potential training pairs")
        banned.update(eligible.intersection(map(cp.q.pair_key, candidates)))
    if len(banned) != api.SHARED:
        raise ValueError("Unexpected overlap")
    return cp.Screen(forbidden, banned, set())


def prepare(source, rules, name, reverse):
    item = source["drawings"][name]
    ids = item["removed"]
    _, body = f.stock()
    rotor = body.build(ids).part
    counts = list(cp.p.composition(rotor))
    moves = cp.p.choices(ids)
    base = dict(
        id=name,
        carbon_sha256=item["carbon_sha256"],
        pair_mDa=item["mass_mDa"],
        counts=counts,
        body_carbons=ids,
        available=len(moves),
        spring_A2=cp.p.estimate(ids, moves).score,
    )
    row = cp.screen(base, rules, reverse)
    _, _, actions, words = cp.inspect(base, row, rules)
    if not actions or any(cp.q.pair_key(m) in rules.train for m in actions):
        raise ValueError("No untrained moves or incomplete filter")
    print(name, api.game.check(row), len(row["chains"]), flush=True)
    return dict(
        row=row, composition=counts, mass_mDa=item["mass_mDa"], follower_atoms=len(rotor.atoms)
    ), words


def solve(job):
    ids, uid, mass, counts = job
    driver, body = f.stock()
    gear = body.build(ids).part
    if (
        f.stamp(ids) != uid
        or list(cp.p.composition(gear)) != counts
        or f.mass(gear.atoms) + f.mass(driver.atoms) != mass
    ):
        raise ValueError("Changed composition")
    try:
        work, _ = prior.search.spring.Network.build(gear).solve()
    except ValueError as error:
        if str(error) not in ("Unrestrained mode", "Invalid spring solution"):
            raise
        return dict(carbon_sha256=uid, k_A2=None)
    if not np.isfinite(work).all() or np.min(work) <= 0:
        raise ValueError("Invalid spring response")
    return dict(carbon_sha256=uid, k_A2=[round(float(v), 8) for v in 1 / work])


def stamp():
    return dict(
        version="trim-exchange-plan-1",
        rules=api.RULES,
        source=cp.sources(),
        code={
            m.__name__: digest(Path(m.__file__))
            for m in (api, api.earlier, api.game, prior, prior.search.spring)
        },
        runner=digest(Path(__file__)),
    )


def build(reverse, workers):
    cfg, source = inputs()
    rules = filter_moves(source, reverse)
    cases = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for name in reversed(api.PARENTS) if reverse else api.PARENTS:
            case, words = prepare(source, rules, name, reverse)
            ids = source["drawings"][name]["removed"]
            jobs = [
                (api.game.edit(case["row"], i, ids), uid, case["mass_mDa"], case["composition"])
                for i, uid in enumerate(words)
            ]
            step = -1 if reverse else 1
            children = []
            for i, row in enumerate(pool.map(solve, jobs[::step]), 1):
                if i % 20 == 0 or i == len(words):
                    print(
                        "reverse" if reverse else "forward", name, i, "of", len(words), flush=True
                    )
                children.append(row)
            cases[name] = dict(**case, children=children[::step])
    report = dict(**stamp(), cases=cases)
    api.inventory(cfg, source, report)
    return report


def frozen(pin):
    cfg, parents = inputs()
    if PLAN.is_symlink() or digest(PLAN) != pin:
        raise ValueError("Need verified transfer inventory")
    study = read(PLAN)
    if any(study[k] != v for k, v in stamp().items()):
        raise ValueError("Earlier geometry implementation differs")
    rows = api.inventory(cfg, parents, study)
    return study, rows
