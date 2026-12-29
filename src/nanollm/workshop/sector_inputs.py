"""Generate balanced exchanges on intact public drawings before measuring them."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import body_archive as archive
from . import patches as p

c = p.c
RULES = Path("configs/sectors.json")
PIN = "15f8040d7d5b95cde1384436198d25b71f91bd3de29600f441889b555554221c"
PLAN = Path("reports/sector-menus.json")
MOVES = Path("reports/sector-menus.json.gz")
LIMIT = 28_000_000
PARTS = ("train", "test")


@lru_cache(maxsize=1)
def settings():
    if digest(RULES) != PIN:
        raise ValueError("Different sector brief")
    data = json.loads(RULES.read_bytes())
    if (
        data["primary_ppm"] != 2000
        or data["other_ppm"] != [500, 5000]
        or any(digest(Path(k)) != v for k, v in data["sources"].items())
    ):
        raise ValueError("Changed sector conditions")
    return data


def fingerprint(x):
    return hashlib.sha256(c.encode(x)).hexdigest()


def inventory():
    """Resolve the editing histories back to distinct eligible drawings."""
    cfg = settings()
    fields = ["id", "branch", "body_carbons", "carbon_sha256", "pair_mDa", "seed"]
    raw = archive.proposals().select([*fields, "result", "selected_body"]).to_pylist()
    chosen = {x["carbon_sha256"] for x in raw if x["selected_body"]}
    seen = set(chosen)
    tasks = {name: [] for name in PARTS}
    for r in raw:
        k = r["carbon_sha256"]
        if r["result"] != "eligible" or k in seen:
            continue
        seen.add(k)
        if k != c.stamp(r["body_carbons"]):
            raise ValueError("Changed carbon indices")
        name = "train" if r["id"].startswith("opening.") else "test"
        if (r["branch"] in ("fixed", "updated")) != (name == "test"):
            raise ValueError("Wrong split by origin")
        tasks[name].append({i: r[i] for i in fields})
    if len(chosen) != 10 or {k: len(v) for k, v in tasks.items()} != cfg["pools"]:
        raise ValueError("Wrong source population")
    return tasks, seen


def pair_key(move):
    return tuple(sorted((move.remove, move.fill)))


def edit(item):
    return p.Exchange(tuple(item["remove"]), tuple(item["fill"]))


def locations(path):
    x, y, z = c.stock()[1].xyz[list(path)].mean(0)
    return [
        round(math.degrees(math.atan2(y, x))) % 360,
        round(math.hypot(x, y) * 10),
        round(z * 10),
    ]


def observation(move, estimate):
    unit = 1e6 / estimate.score
    loss = round(estimate.loss[move.remove] * unit)
    gain = round(estimate.gain[move.fill] * unit)
    return [
        len(move.remove),
        *locations(move.remove),
        *locations(move.fill),
        loss,
        gain,
        gain - loss,
    ]


def sort_key(parent, operation, move):
    return fingerprint(
        [settings()["seed"], operation, parent["carbon_sha256"], move.remove, move.fill]
    )


def arrange(parent, options, margins):
    """Prefer distinct restored sites before revisiting highly ranked fills."""
    random = sorted(options, key=lambda m: sort_key(parent, "mix", m))
    ranked = sorted(random, key=lambda m: -round(margins.delta(m), 7))
    first = {}
    for move in ranked:
        first.setdefault(move.fill, move)
    leaders = set(first.values())
    return list(first.values()) + [m for m in ranked if m not in leaders], random


def menu(parent, avoid_shapes=frozenset(), avoid_edits=frozenset()):
    ids = np.asarray(parent["body_carbons"])
    driver, body = c.stock()
    rotor = body.build(ids).part
    if (
        c.stamp(ids) != parent["carbon_sha256"]
        or c.mass(driver.atoms) + c.mass(rotor.atoms) != parent["pair_mDa"]
    ):
        raise ValueError("Wrong starting body")
    composition = p.composition(rotor)
    available = p.choices(ids)
    margins = p.estimate(ids, available)
    first, others = arrange(parent, available, margins)
    examined = set()
    reason = Counter()
    chosen = []
    for batch, limit in ((first, 3), (others, 6)):
        for m in batch:
            if len(chosen) == limit:
                break
            if m in examined:
                continue
            examined.add(m)
            if pair_key(m) in avoid_edits:
                reason["training exchange"] += 1
                continue
            new = m.indices(ids)
            stamp = c.stamp(new)
            if stamp in avoid_shapes:
                reason["known drawing"] += 1
                continue
            try:
                result = body.build(new)
            except c.Rejected as err:
                reason[str(err)] += 1
                continue
            if (
                m.reversed() not in p.choices(new)
                or not np.array_equal(m.reversed().indices(new), ids)
                or p.composition(result.part) != composition
                or c.mass(result.part.atoms) != c.mass(rotor.atoms)
            ):
                raise ValueError("Irreversible exchange")
            chosen.append(
                dict(
                    remove=list(m.remove),
                    fill=list(m.fill),
                    carbon_sha256=stamp,
                    features=observation(m, margins),
                    ranked=limit == 3,
                )
            )
    options = sorted(chosen, key=lambda q: sort_key(parent, "label", edit(q)))
    if len(examined) != len(options) + sum(reason.values()) or len(
        {q["carbon_sha256"] for q in options}
    ) != len(options):
        raise ValueError("Incomplete move accounting")
    return dict(
        **parent,
        available=len(available),
        rejections=dict(sorted(reason.items())),
        spring_A2=margins.score,
        counts=list(composition),
        options=options,
    )


def used(rows):
    return (
        {o["carbon_sha256"] for r in rows for o in r["options"]},
        {pair_key(edit(o)) for r in rows for o in r["options"]},
    )


def check(catalogue):
    if set(catalogue) != set(PARTS):
        raise ValueError("Unexpected sector split")
    summary = {}
    all_shapes = set()
    all_edits = set()
    for split in PARTS:
        rows = catalogue[split]
        good = [q for q in rows if len(q["options"]) == 6]
        rejected = [q["id"] for q in rows if len(q["options"]) < 6]
        if (
            len(rows) != settings()["pools"][split]
            or len(good) + len(rejected) != len(rows)
            or not good
            or len(set(q["id"] for q in rows)) != len(rows)
        ):
            raise ValueError("Invalid menu count")
        parents = {r["carbon_sha256"] for r in rows}
        children, edits = used(rows)
        if (
            len(parents) != len(rows)
            or parents & children
            or (parents | children) & all_shapes
            or edits & all_edits
        ):
            raise ValueError("Overlapping groups or exchange")
        all_shapes.update(parents | children)
        all_edits.update(edits)
        for r in good:
            ids = np.asarray(r["body_carbons"])
            if (
                c.stamp(ids) != r["carbon_sha256"]
                or sum(o["ranked"] for o in r["options"]) != 3
                or len({o["carbon_sha256"] for o in r["options"]}) != 6
                or any(c.stamp(edit(o).indices(ids)) != o["carbon_sha256"] for o in r["options"])
            ):
                raise ValueError("Wrong sector menu")
        counts = Counter()
        for q in rows:
            counts.update(q["rejections"])
        summary[split] = dict(
            rows=len(good),
            skipped=rejected,
            parents=len(rows),
            children=len(children),
            exchanges=len(edits),
            rejections=dict(sorted(counts.items())),
            moves=sum(len(q["options"]) for q in rows),
            available=sum(q["available"] for q in rows),
            groups=dict(sorted(Counter(r["branch"] + "." + str(r["seed"]) for r in good).items())),
            lengths=dict(
                sorted(Counter(str(len(o["remove"])) for r in good for o in r["options"]).items())
            ),
        )
    return summary


def read(path, limit=LIMIT):
    if path.is_symlink() or path.stat().st_size > limit:
        raise ValueError("Unexpected compressed sector file")
    with gzip.open(path, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit or c.encode(json.loads(raw)) != raw:
        raise ValueError("Different or oversized records")
    return json.loads(raw)


def load_menus(pin):
    if digest(PLAN) != pin:
        raise ValueError("Expected the frozen sector menus")
    record = json.loads(PLAN.read_bytes())
    data = read(MOVES)
    if (
        record["protocol"] != PIN
        or record["payload"] != fingerprint(data)
        or record["summary"] != check(data)
    ):
        raise ValueError("Unexpected source drawings")
    return {k: [r for r in data[k] if len(r["options"]) == 6] for k in PARTS}
