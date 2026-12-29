"""Resolve the two starting gears and the exact exclusions from Sectors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import regrow as m
from atompile.fetch import digest

from . import sector_answers as a

q = a.inputs
c = q.c
SPEC = Path("configs/regrow.json")
PIN = "ec5feab0ad921f4f41e6ecc15bfc8f99104a0925a02902182d05fa94de32cb5c"
ROOT = Path("reports/regrow-start.json")
REPORT = Path("reports/regrow-choices.json")
PATHS = Path("reports/regrow-paths.json.gz")
OUTPUT = Path("runs/regrow")
LOADED = Path("reports/regrow.json")
AUDIT = Path("reports/regrow-audit.json")
GRADE = Path("reports/regrow-results.json")


def read(path):
    return json.loads(path.read_bytes())


def settings():
    if digest(SPEC) != PIN:
        raise ValueError("Changed repair brief")
    cfg = read(SPEC)
    if (
        cfg["learned"] != list(m.policies.LEARNED)
        or cfg["training_seeds"] != list(m.policies.SEEDS)
        or tuple(cfg["rules"]) != m.RULES
        or cfg["rounds"] != m.BUDGET
        or cfg["modes"] != ["ordered"]
        or tuple(r["id"] for r in cfg["parents"]) != m.STARTS
        or any(digest(Path(k)) != v for k, v in cfg["sources"].items())
    ):
        raise ValueError("Changed Regrow protocol or source")
    return cfg


@dataclass(frozen=True)
class Exclusions:
    shapes: frozenset
    trades: frozenset

    def check(self, body, menu):
        if body["carbon_sha256"] in self.shapes:
            raise ValueError("Training parent or child")
        for option in menu["options"]:
            if option["carbon_sha256"] in self.shapes or q.pair_key(q.edit(option)) in self.trades:
                raise ValueError("Training child or exchange")


@lru_cache(maxsize=1)
def exclusions():
    rows = a.menus("train")
    shapes, trades = q.used(rows)
    shapes.update(r["carbon_sha256"] for r in rows)
    return Exclusions(frozenset(shapes), frozenset(trades))


def rules():
    record = read(a.FIT)
    if record["training"] != digest(a.TRAIN) or record["menus"] != a.MENUS:
        raise ValueError("Changed ridge inputs")
    return m.Registered(record["ridge"])


def restore(record):
    return a.drawing(
        np.asarray(record["body_carbons"]),
        record["carbon_sha256"],
        record["pair_mDa"],
        record["counts"],
    )


def parents(cfg):
    old = read(Path("reports/lighter-gears.json"))
    loads = read(Path("reports/lighter-response.json"))
    starts = {}
    for r in cfg["parents"]:
        name, seed, guide, floor = (r[k] for k in ("id", "seed", "guide", "floor"))
        entry = old["selection"][str(seed)][guide]["choices"][str(floor)]
        ids = entry["removed_carbon_ids"]
        signs = loads["judgments"][name]
        if (
            name != f"{seed}-{guide}-{entry['proposal']:03d}"
            or entry["carbon_sha256"] != c.stamp(ids)
            or r["pair_mDa"] != entry["pair_mDa"]
            or loads["drawings"][name]["carbon_sha256"] != entry["carbon_sha256"]
            or signs["status"] != "failed"
            or signs["invalid"]
            or signs["failed"] != [[j, "deflection"] for j in (1, 3, 5, 7)]
            or len(signs["loaded_mdeg"]) != 4
            or min(signs["loaded_mdeg"]) <= 40
        ):
            raise ValueError("Unexpected reference problem")
        cut = c.stock()[1].build(np.asarray(ids))
        body = dict(
            body_carbons=ids,
            carbon_sha256=c.stamp(ids),
            pair_mDa=r["pair_mDa"],
            counts=list(q.p.composition(cut.part)),
        )
        m.drawings.apply(body)
        restore(body)
        starts[name] = body
    return starts


def offer(body, seen, skip):
    if body["carbon_sha256"] not in seen or body["carbon_sha256"] in skip.shapes:
        raise ValueError("Invalid path history")
    parent = {k: v for k, v in body.items() if k != "counts"}
    raw = q.menu(parent, skip.shapes.union(seen), skip.trades)
    if raw["counts"] != body["counts"]:
        raise ValueError("Different initial composition")
    menu = {k: v for k, v in raw.items() if k not in ("body_carbons", "pair_mDa", "counts")}
    skip.check(body, menu)
    return menu


def measure(body, menu, ch):
    """Rebuild the submitted drawing before isolating any numerical failure."""
    ids = m.drawings.apply({**body, **menu}, ch)
    opt = menu["options"][m.drawings.action(ch)]
    child = restore(dict(body, body_carbons=ids, carbon_sha256=opt["carbon_sha256"]))
    try:
        value = q.p.spring.screen(child)
    except ValueError as exc:
        if str(exc) not in m.ERRORS:
            raise
        return dict(error=str(exc))
    if value["direct"] != body["counts"][2]:
        raise ValueError("Different number of carbon bonds")
    return dict(score_A2=m.rating(value["score_A2"]))


def sources():
    sealed = read(a.inputs.PLAN)["sources"]
    for lib in (q, c, q.p, q.p.spring, q.p.caps):
        name = Path(lib.__file__)
        if digest(name) != sealed[name.name]:
            raise ValueError("Different menu or solver code")
    return {
        **{s.__name__: digest(Path(s.__file__)) for s in (a, m, m.drawings, m.game, m.policies)},
        __name__: digest(Path(__file__)),
    }


def opening():
    """No candidate solve here. Keep the complete initial legal menus."""
    cfg = settings()
    avoid = exclusions()
    starts = parents(cfg)
    first = {}
    for name, body in starts.items():
        item = offer(body, {body["carbon_sha256"]}, avoid)
        trial = m.Trajectory(name, "first", body, item["spring_A2"])
        if trial.options(item) is None:
            raise ValueError("Incomplete opening")
        first[name] = item
    return dict(
        version="regrow-start-1",
        specification=PIN,
        sources=sources(),
        starts=starts,
        initial=first,
        excluded_shapes=len(avoid.shapes),
        excluded_trades=len(avoid.trades),
        ridge=rules().weights.tolist(),
        policies=list(m.ALL),
    )


def frozen(stamp):
    cfg = settings()
    if digest(ROOT) != stamp:
        raise ValueError("Unsealed repair inputs")
    doc = read(ROOT)
    if (
        doc["specification"] != PIN
        or doc["sources"] != sources()
        or doc["starts"] != parents(cfg)
        or doc["ridge"] != rules().weights.tolist()
        or doc["policies"] != list(m.ALL)
    ):
        raise ValueError("Different starting conditions")
    return doc
