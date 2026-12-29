"""Continue a common H16 starting geometry to lower masses.

Selection uses the spring proxy alone. No static force or launch result
is an input to the search. Every attempted edit has an outcome.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import body_cuts as c
from . import body_topology as t

CONFIG = Path("configs/lighter-gears.json")
PIN = "eac88cebd74d53ca83a4a4b34d78c7bd423c698d66c44241671d00f5f0213e88"
START = Path("reports/body-topology.json")
CYCLE = Path("configs/compliance.json")


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Unexpected search")
    cfg = json.loads(CONFIG.read_bytes())
    if (
        digest(START) != cfg["stock"]
        or digest(CYCLE) != cfg["cycle"]
        or cfg["seeds"] != list(t.SEEDS)
    ):
        raise ValueError("Changed controls")
    return cfg


@dataclass
class Node:
    id: int
    total: int
    score: float
    field: np.ndarray | None

    def key(self):
        return self.total, -self.score, self.id


def roots(seed, with_field=True):
    cfg = settings()
    if type(seed) is not int or seed not in cfg["seeds"]:
        raise ValueError("Unexpected trial")
    report = json.loads(START.read_bytes())
    original = report["proxy"]["score_A2"]
    start = report["searches"]["updated"][str(seed)]["choice"]
    ids = np.array(start["removed_carbon_ids"])
    driver, body = c.stock()
    item = body.build(ids)
    score = start["proxy"]
    if (
        c.stamp(ids) != start["carbon_sha256"]
        or c.mass(driver.atoms) + c.mass(item.part.atoms) != start["pair_mDa"]
    ):
        raise ValueError("Changed starting body")
    if with_field:
        proxy, field = t.shares(body, item)
        if proxy != score or not np.array_equal(ids, body.sites[field < 0]):
            raise ValueError("Different initial field")
    else:
        field = None
    return original, Node(-1, start["pair_mDa"], score["score_A2"], field), ids


def bands():
    return {n: [] for n in settings()["minimum_retention_percent"]}


def insert(options, current, reference):
    cfg = settings()
    for minimum, group in options.items():
        if (
            minimum * reference
            <= 100 * current.score
            <= cfg["maximum_retention_percent"] * reference
        ):
            group.append(current)
            group.sort(key=Node.key)
            del group[cfg["maximum_parents"] :]


def choose(rng, start, options):
    cfg = settings()
    a, b, w, z, d = [rng.random() for _ in range(5)]
    minimum = list(options)[int(a * len(options))]
    elite = options[minimum]
    parent = start if b < 0.10 or not elite else elite[int(((b - 0.1) / 0.9) * len(elite))]
    n = cfg["minimum_cut"] + int(d * (cfg["maximum_cut"] - cfg["minimum_cut"] + 1))
    return parent, dict(
        parent=parent.id,
        minimum=minimum,
        width=t.WIDTHS[int(w * len(t.WIDTHS))],
        axial=t.AXIAL[int(z * len(t.AXIAL))],
        target=n,
    )


def generator(seed):
    return random.Random(seed + settings()["search_seed_offset"])


def run(seed, guide, *, limit=None):
    cfg = settings()
    if limit is None:
        limit = cfg["proposals_per_search"]
    if (
        type(limit) is not int
        or not 1 <= limit <= cfg["proposals_per_search"]
        or guide not in cfg["guide"]
    ):
        raise ValueError("Invalid run")
    rng = generator(seed)
    base, start, initial = roots(seed)
    driver, body = c.stock()
    m = c.mass(driver.atoms)
    xy = body.xyz[body.sites, :2] - body.center[:2]
    choices = bands()
    insert(choices, start, base)
    seen = {c.stamp(initial)}
    out = []
    for i in range(limit):
        parent, request = choose(rng, start, choices)
        row = dict(id=i, **request)
        out.append(row)
        missing = parent.field < 0
        guide_field = start.field if guide == "once" else parent.field
        rank = t.smooth(guide_field, request["width"], request["axial"])
        add = t.balance(xy, missing, rank, request["target"])
        old = body.sites[missing]
        row["requested"] = body.sites[add].tolist()
        try:
            ids = t.project(body, old, body.sites[add])
            row["new"] = np.setdiff1d(ids, old, assume_unique=True).tolist()
            stamp = c.stamp(ids)
            row["carbon_sha256"] = stamp
            if not row["new"]:
                raise c.Rejected("no change")
            if stamp in seen:
                raise c.Rejected("duplicate")
            seen.add(stamp)
            cut = body.build(ids)
            mass = m + c.mass(cut.part.atoms)
            row["pair_mDa"] = mass
            if mass >= parent.total:
                raise c.Rejected("no mass gain")
        except c.Rejected as err:
            row["result"] = str(err)
            continue
        try:
            proxy, field = t.shares(body, cut)
        except ValueError as err:
            row.update(result="solver error", error=str(err))
            continue
        if not np.array_equal(body.sites[field < 0], ids):
            raise ValueError("Wrong spring field")
        row.update(result="scored", proxy=proxy)
        insert(choices, Node(i, mass, proxy["score_A2"], field), base)
    return out


def resolve(seed, records, *, full=True):
    """Replay parent assignments, restored site IDs, mass cuts and nominations."""
    cfg = settings()
    if (
        not records
        or len(records) > cfg["proposals_per_search"]
        or full
        and len(records) != cfg["proposals_per_search"]
    ):
        raise ValueError("Wrong proposal count")
    reference, start, ids = roots(seed, False)
    driver, body = c.stock()
    rng = generator(seed)
    choices = bands()
    insert(choices, start, reference)
    history = {-1: ids}
    seen = {c.stamp(ids)}
    for i, row in enumerate(records):
        parent, request = choose(rng, start, choices)
        if row["id"] != i or any(row[k] != v for k, v in request.items()):
            raise ValueError("Different parent or draw")
        old = history[parent.id]
        target = row["requested"]
        if target != sorted(set(target)) or len(target) != row["target"]:
            raise ValueError("Wrong request")
        cause = row["result"]
        try:
            removed = t.project(body, old, np.asarray(target))
        except c.Rejected as err:
            if cause != str(err) or "new" in row:
                raise ValueError("Different edit failure") from err
            continue
        key = c.stamp(removed)
        fresh = np.setdiff1d(removed, old, assume_unique=True).tolist()
        if key != row["carbon_sha256"] or fresh != row["new"]:
            raise ValueError("Changed projection")
        skip = "no change" if not fresh else "duplicate" if key in seen else None
        seen.add(key)
        if skip is not None:
            if cause != skip or "proxy" in row:
                raise ValueError("Repeated edit")
            continue
        try:
            cut = body.build(removed)
        except c.Rejected as err:
            if cause != str(err) or "proxy" in row:
                raise ValueError("Different geometry outcome") from err
            continue
        mass = c.mass(driver.atoms) + c.mass(cut.part.atoms)
        if mass != row["pair_mDa"]:
            raise ValueError("Different pair mass")
        if mass >= parent.total or cause == "solver error":
            if "proxy" in row or cause != (
                "no mass gain" if mass >= parent.total else "solver error"
            ):
                raise ValueError("Different screening result")
            continue
        if cause != "scored":
            raise ValueError("Missing spring score")
        value = row["proxy"]["score_A2"]
        if not 0 < value <= reference * 1.00001:
            raise ValueError("Invalid spring score")
        history[i] = removed
        insert(choices, Node(i, mass, value, None), reference)

    def selection(group):
        if not group:
            return None
        q = group[0]
        carbon = history[q.id]
        cut = body.build(carbon)
        response, _ = t.shares(body, cut)
        if response["score_A2"] != q.score:
            raise ValueError("Changed stiffness estimate")
        path = []
        qid = q.id
        while qid != -1:
            path.append(qid)
            qid = records[qid]["parent"]
        return dict(
            path=path[::-1],
            proposal=q.id,
            pair_mDa=q.total,
            carbon_sha256=c.stamp(carbon),
            removed_carbon_ids=carbon.tolist(),
            new_caps=len(cut.caps),
            predicted=q.score / reference,
        )

    return dict(
        counts=dict(sorted(Counter(row["result"] for row in records).items())),
        start_mDa=start.total,
        initial_sha256=c.stamp(ids),
        choices={str(k): selection(items) for k, items in choices.items()},
    )
