"""Verify every printed address against both the field rows and the original CAD grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import check_coordinates as original
import field_summary as source
import numpy as np

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.posttrain.moving_arena import MovingBrief

cf = source.cf
store = original.store
panel = original.panel
NAME = "contact-addresses.json"


def compare(rows, fields):
    located = []
    reference = []
    for r in rows:
        q, _ = original.verify(r)
        b = MovingBrief(**json.loads(r["details"]))
        x, y, k = b.points.T
        keys = cf.index(q)
        i = cf.PAIRS.index(b.mesh)
        if not np.array_equal(keys, np.ravel_multi_index((i, x, y, k), cf.SHAPE)):
            raise ValueError("Contact and physical placement disagree")
        reference.append(fields.data[i, x, y, k])
        located.append(keys)
    stack = np.stack(reference)
    locations = np.stack(located)
    if not np.array_equal(stack, fields.data.reshape(-1, cf.WIDTH)[locations]):
        raise ValueError("Misplaced contact fields")
    return locations, dict(
        requests=len(rows),
        placements=locations.size,
        mountings=len(np.unique(locations)),
        keys=ta.array_key(locations.astype(np.int32)),
        millionths=ta.array_key(stack),
    )


def audit(cache, reports):
    grid = source.check(source.DEST, reports / source.REPORT.name)
    if digest(cache / "states.json") != digest(reports / "full-states.json"):
        raise ValueError("Changed input order")
    info = store.report(cache, "states")
    base = panel.read(reports / original.AUDIT)
    locations = {}
    stats = {}
    for role in ta.ROLES:
        prompt = info["roles"][role]["prompts"]
        rows = store.load(cache, role, "prompts", prompt).to_pylist()
        places, stat = compare(rows, grid)
        locations[role] = set(np.unique(places).tolist())
        if stat["mountings"] != sum(r["poses"] for r in base["roles"][role]["meshes"].values()):
            raise ValueError("Different number of mountings")
        stats[role] = stat
    x = locations
    train = x["train"] | x["play"]
    if train & (x["validation"] | x["test"]) or x["validation"] & x["test"]:
        raise ValueError("Invalid split of rotor pairs")
    return dict(
        script=digest(Path(__file__)),
        config=source.PIN,
        fields=digest(reports / source.REPORT.name),
        inputs=digest(reports / original.AUDIT),
        states=digest(cache / "states.json"),
        roles=stats,
        placements=sum(r["placements"] for r in stats.values()),
        unique=len(set.union(*locations.values())),
        shared_fitting=len(x["play"] & x["train"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=store.menu.REPORTS)
    a = p.parse_args()
    report = audit(a.cache, a.reports)
    panel.source.write_once(a.reports / NAME, report)
    print(report["placements"], report["unique"], report["shared_fitting"])
