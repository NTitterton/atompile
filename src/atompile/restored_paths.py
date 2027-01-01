"""The finite design space for five removals and one restoration at fixed mass."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from . import four_cuts as cut
from .fetch import digest

PIN = "709b4997fc610247b0fb1779b2b0433fb26cb2b093146dfbbc783f2d46be1688"
CFG = Path("configs/restored-paths.json")
LIST = Path("reports/restored-paths-list.json")
RAW = Path("reports/restored-paths-list.json.gz")
PICKS = Path("reports/restored-paths-choices.json")
COUNT = 34_319
REMOVALS, RESTORES = 20, 77
BLOCK = 128
BOUNDS = (500_000, 18_000_000)
LOSS = (24, 8, 44)
MASS = cut.GROUPS["four"][-1]
REJECTED = (
    "imbalance",
    "protected site",
    "changed valence",
    "disconnected",
    "cap clearance",
    "converging caps",
    "terminal carbon",
)
SIZES = {2: 3348, 4: 155, 5: 385, 6: 2827, 7: 957, 8: 25492, 10: 1155}


def encode(x):
    return (json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def stamp(x):
    return hashlib.sha256(encode(x)).hexdigest()


def config():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Different restoration rules")
    cfg = json.loads(CFG.read_bytes())
    if (
        cfg["version"] != "restored-paths-1"
        or cfg["parent"] != cut.START
        or cfg["parent_mass_mDa"] != cut.MASS
        or cfg["mass_mDa"] != MASS
        or tuple(cfg["net_loss"][k] for k in ("carbon", "hydrogen", "carbon_bonds")) != LOSS
        or cfg["nominal_pN_nm"] != cut.TORQUE
        or (cfg["remove"], cfg["restore"]) != (5, 1)
        or cfg["available"] != [REMOVALS, RESTORES]
        or cfg["non_touching"] != COUNT
        or tuple(cfg["players"]) != cut.PLAYERS
        or cfg["weights"] != cut.MODEL
        or tuple(cfg["seeds"]) != cut.policies.SEEDS
        or cfg["budgets"] != [1, 4]
        or cfg["refinement"] != 32
        or cfg["shortlist"] != ["league", "prior", "springs"]
        or cfg["refine"] != ["league", "prior", "unrounded"]
    ):
        raise ValueError("Unregistered comparison")
    for name, pin in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or digest(path) != pin:
            raise ValueError("Unpinned input " + name)
    return cfg


def signature():
    paths = [
        Path(x)
        for x in (
            "src/atompile/restored_paths.py",
            "src/nanollm/workshop/restored_paths.py",
            "scripts/workshop/restored_paths.py",
        )
    ]
    if any(f.is_symlink() or not f.is_file() for f in paths):
        raise ValueError("Expected real source files")
    return {f.as_posix(): digest(f) for f in paths}


def panel(features):
    paths = features["chains"]
    if (
        len(paths) != REMOVALS + RESTORES
        or [x[0] for x in paths] != [-1] * REMOVALS + [1] * RESTORES
        or any(
            not math.isfinite(v) or v < 0 or row[-1] != round(v)
            for row, v in zip(paths, features["ppm"], strict=True)
        )
    ):
        raise ValueError("Changed path bank")
    tags = [cut.policies.marker(ch) for ch in paths]
    codes = tuple(sorted(set(tags)))
    loc = np.array([[codes.index(k) for k in tags]], dtype=np.int64)
    loc.flags.writeable = False
    return cut.policies.game.Catalog(codes, loc)


def enumerate_moves(features):
    """A removal and a restoration cannot have a common carbon or a bond."""
    rows = features["chains"]
    if len(rows) != REMOVALS + RESTORES:
        raise ValueError("Missing paths")
    blocked = {tuple(x) for x in features["conflicts"]}
    clash = {tuple(x) for x in features["touches"]}
    fill = rows[REMOVALS:]
    groups = []
    for ix in combinations(range(REMOVALS), 5):
        if not blocked.isdisjoint(combinations(ix, 2)):
            continue
        remaining = sum(len(rows[i][1]) for i in ix) - LOSS[0]
        groups.extend(
            (*ix, j)
            for j, row in enumerate(fill)
            if len(row[1]) == remaining and all((i, j) not in clash for i in ix)
        )
    if (
        len(groups) != COUNT
        or groups != sorted(set(groups))
        or Counter(len(fill[x[-1]][1]) for x in groups) != SIZES
    ):
        raise ValueError("Changed path combinations")
    return groups


def paths(features, action):
    if (
        len(action) != 6
        or any(type(i) is not int for i in action)
        or tuple(action[:5]) != tuple(sorted(set(action[:5])))
        or not 0 <= action[0] <= action[4] < REMOVALS
        or not 0 <= action[5] < RESTORES
    ):
        raise ValueError("Use five ordered removal IDs and one restoration ID")
    bank = features["chains"]
    remove = [j for i in action[:5] for j in bank[i][1]]
    add = bank[REMOVALS + action[-1]][1]
    if (
        len(remove) != len(set(remove))
        or len(remove) - len(add) != 24
        or not set(remove).isdisjoint(add)
        or any(i in action[:5] and j in action[:5] for i, j in features["conflicts"])
        or any(i in action[:5] and j == action[-1] for i, j in features["touches"])
    ):
        raise ValueError("Not a valid simultaneous edit")
    return remove, add


def sites(old, features, action):
    removed, added = paths(features, action)
    if not set(old).isdisjoint(removed) or not set(added).issubset(old):
        raise ValueError("Restore missing carbons and remove existing ones")
    out = sorted(set(old).difference(added).union(removed))
    if len(out) != len(old) + 24:
        raise ValueError("Changed carbon count")
    return out


def inspect(row, action, features):
    if row["paths"] != list(action):
        raise ValueError("Reordered candidate")
    if row["status"] != "eligible":
        if set(row) != {"paths", "status"} or row["status"] not in REJECTED:
            raise ValueError("Unexplained rejection")
        return
    key = row["carbon_sha256"]
    if (
        set(row) != {"paths", "status", "carbon_sha256", "caps", "drift_A", "k_A2", "margin"}
        or len(key) != 64
        or any(x not in "0123456789abcdef" for x in key)
        or type(row["caps"]) is not int
        or row["caps"] < 1
        or not 0 <= row["drift_A"] <= 0.05
        or row["margin"]
        != cut.minimum_margin(features["angles_mdeg"], features["k_A2"], row["k_A2"])
    ):
        raise ValueError("Incorrect record for restored drawing")


def summary(features, rows):
    codes = panel(features)
    if list(codes.labels) != features["labels"]:
        raise ValueError("Changed model inputs")
    actions = enumerate_moves(features)
    for action, row in zip(actions, rows, strict=True):
        inspect(row, action, features)
    ok = [r for r in rows if r["status"] == "eligible"]
    if len(ok) < 32 or len({x["carbon_sha256"] for x in ok}) != len(ok):
        raise ValueError("Duplicate drawing or insufficient designs")
    groups = {}
    for n in SIZES:
        items = [x for x in ok if len(features["chains"][REMOVALS + x["paths"][-1]][1]) == n]
        m = [x["margin"] for x in items if x["margin"] is not None]
        groups[str(n)] = dict(
            eligible=len(items),
            solved=len(m),
            in_band=sum(i >= 0 for i in m),
            best=max(m, default=None),
        )
    return dict(
        geometries=len(rows),
        outcomes=dict(Counter(x["status"] for x in rows)),
        by_length=groups,
        labels=len(codes.labels),
        mass_mDa=MASS,
    )


def report(features, rows, pin):
    return dict(
        version="restored-paths-list-1",
        protocol=PIN,
        code=signature(),
        features=features,
        summary=summary(features, rows),
        raw=pin,
    )


def read(path, sha, limit, archive=False):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > limit
        or digest(path) != sha
    ):
        raise ValueError("Invalid restoration record")
    with gzip.open(path, "rb") if archive else path.open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Oversized restoration record")
    return json.loads(raw)


def locked(pin):
    config()
    doc = read(LIST, pin, BOUNDS[0])
    rows = read(RAW, doc["raw"], BOUNDS[1], True)
    if encode(report(doc["features"], rows, doc["raw"])) != LIST.read_bytes():
        raise ValueError("Different restoration table")
    return doc["features"], rows
