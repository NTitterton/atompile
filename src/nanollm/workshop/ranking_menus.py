"""New Sectors menus on withheld lighter gear bodies, excluding all earlier exchanges."""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from atompile import edit_ranking as rank
from atompile.fetch import digest

from . import lighter as light
from . import sector_answers as a

q = a.inputs
c = q.c
SPEC = Path("configs/edit-ranking.json")
PIN = "2e470d0f07fd365dfe218a05fe1a97618a186c7bc897c742b5f096bb1b79e1d8"
HISTORY = Path("reports/lighter-paths.json.gz")
NOMINATED = Path("reports/lighter-gears.json")
PLAN = Path("reports/ranking-menus.json")
OFFERS = Path("reports/ranking-menus.json.gz")
FIT = Path("reports/ranking-fit.json")
DECISIONS = Path("reports/ranking-choices.json")
MEASURES = Path("reports/ranking-test.json")
RECORDS = Path("reports/ranking-test.json.gz")
REPORT = Path("reports/edit-ranking.json")
ROOT = Path("runs/edit-ranking")


def read(path):
    return json.loads(path.read_bytes())


def settings():
    if digest(SPEC) != PIN:
        raise ValueError("Different ranking comparison")
    cfg = read(SPEC)
    if (
        cfg["views"] != list(rank.VIEWS)
        or cfg["parents"] != 335
        or cfg["train"] != 996
        or cfg["microbatch"] != 6
        or cfg["width"] != 208
        or any(digest(Path(k)) != v for k, v in cfg["sources"].items())
    ):
        raise ValueError("Changed ranking protocol inputs")
    return cfg


def previous(rows):
    shapes = {r["carbon_sha256"] for r in rows}
    children, trades = q.used(rows)
    return shapes | children, trades


def eligible(history, drawings, earlier):
    """Replay every accepted deletion from its accepted predecessor."""
    selected = drawings["nominations"]
    masses = {v["pair_mDa"] for v in selected.values()}
    seen = set()
    tally = Counter()
    offers = []
    cfg = light.settings()
    if q.fingerprint(history) != drawings["history_sha256"] or set(history) != set(
        map(str, cfg["seeds"])
    ):
        raise ValueError("Different lighter search history")
    for seed in cfg["seeds"]:
        root = light.roots(seed, False)[-1]
        for branch in cfg["guide"]:
            raw = history[str(seed)][branch]
            if len(raw) != cfg["proposals_per_search"]:
                raise ValueError("Missing proposals")
            sites = {-1: set(root.tolist())}
            for i, r in enumerate(raw):
                if r["id"] != i or r["parent"] not in sites:
                    raise ValueError("Changed ancestry")
                if r["result"] != "scored":
                    continue
                parent = sites[r["parent"]]
                if (
                    not r["new"]
                    or not parent.isdisjoint(r["new"])
                    or r["new"] != sorted(set(r["new"]))
                ):
                    raise ValueError("Not a fresh site cut")
                updated = sites[i] = parent.union(r["new"])
                ids = sorted(updated)
                key = r["carbon_sha256"]
                if key != c.stamp(ids):
                    raise ValueError("Wrong deletion set")
                reason = (
                    "previous"
                    if key in earlier
                    else "nominated"
                    if key in selected
                    else "same mass"
                    if r["pair_mDa"] in masses
                    else "duplicate"
                    if key in seen
                    else "eligible"
                )
                seen.add(key)
                tally[reason] += 1
                if reason == "eligible":
                    offers.append(
                        dict(
                            id=f"{branch}.{seed}.{i:04d}",
                            branch=branch,
                            seed=seed,
                            body_carbons=ids,
                            carbon_sha256=key,
                            pair_mDa=r["pair_mDa"],
                            original_A2=r["proxy"]["score_A2"],
                        )
                    )
    return offers, seen, dict(sorted(tally.items()))


@lru_cache(maxsize=1)
def pool():
    cfg = settings()
    earlier = q.load_menus(a.MENUS)
    known, edits = previous(earlier["train"] + earlier["test"])
    places, bodies, tally = eligible(q.read(HISTORY, 20_000_000), read(NOMINATED), known)
    if len(places) != cfg["parents"] or len(bodies) != 351 or len(known) != 10049:
        raise ValueError("Unexpected set of new parents")
    return places, frozenset(known | bodies), frozenset(edits), tally


def make(parent, shapes, edits):
    return q.menu(parent, shapes, edits)


def qualify(row):
    if len(row["options"]) < 6:
        return "too few choices"
    if len(row["options"]) != 6:
        raise ValueError("Wrong number of choices")
    if len({tuple(m["features"]) for m in row["options"]}) < 6:
        return "identical description"
    rank.ordering(rank.game.observe(row))
    return "eligible"


def inventory(rows):
    expected, shapes, trades, tally = pool()
    eligible = []
    excluded = {}
    rejections = Counter()
    groups = Counter()
    probes = 0
    for parent, row in zip(expected, rows, strict=True):
        if (
            any(row[k] != v for k, v in parent.items())
            or row["spring_A2"] != parent["original_A2"]
            or row["available"] < len(row["options"]) + sum(row["rejections"].values())
        ):
            raise ValueError("Different physical parent or history")
        probes += row["available"]
        rejections.update(row["rejections"])
        keys = set()
        for option in row["options"]:
            key = option["carbon_sha256"]
            if (
                key in shapes
                or key in keys
                or key != c.stamp(q.edit(option).indices(row["body_carbons"]))
                or q.pair_key(q.edit(option)) in trades
            ):
                raise ValueError("Wrong shape or repeated exchange")
            keys.add(key)
        status = qualify(row)
        if status != "eligible":
            excluded[row["id"]] = status
            continue
        if sum(m["ranked"] for m in row["options"]) != 3:
            raise ValueError("Different mixture")
        groups[row["branch"] + "." + str(row["seed"])] += 1
        eligible.append(row)
    occupied, used = q.used(eligible)
    if not eligible or len({r["carbon_sha256"] for r in eligible}) != len(eligible):
        raise ValueError("Expected distinct, complete evaluation menus")
    return dict(
        inputs=tally,
        parents=len(expected),
        rows=len(eligible),
        omitted=excluded,
        available=probes,
        blocked_drawings=len(shapes),
        blocked_trades=len(trades),
        rejections=dict(sorted(rejections.items())),
        choices=6 * len(eligible),
        distinct_children=len(occupied),
        distinct_trades=len(used),
        groups=dict(sorted(groups.items())),
    )


def report(rows):
    return dict(
        version="ranking-menus-v1",
        specification=PIN,
        inputs=digest(HISTORY),
        source={
            mod.__name__: digest(Path(mod.__file__))
            for mod in (q, c, q.p, q.p.spring, q.p.caps, light, rank, rank.game)
        }
        | {__name__: digest(Path(__file__))},
        summary=inventory(rows),
        payload=q.fingerprint(rows),
    )


def load(pin):
    if digest(PLAN) != pin:
        raise ValueError("Use the frozen ranking menus")
    rows = q.read(OFFERS)
    if c.encode(report(rows)) != c.encode(read(PLAN)):
        raise ValueError("Different ranking menu contents")
    return [row for row in rows if qualify(row) == "eligible"]
