"""Re-evaluate the five-edit rim at the same held poses as the six-edit gear."""

from __future__ import annotations

import json
from pathlib import Path

from . import five_edits as drive
from . import flexible_finals as old
from .fetch import digest

SPEC = Path("configs/loaded-edit.json")
PIN = "2fd2009066eb04b658ae0d0c7a99942d6667bde77e4a11df8fe1b291bd84cc7c"
PLAN = Path("reports/loaded-edit-plan.json")
REPORT = Path("reports/loaded-edit.json")
RAW = old.d.archive(REPORT)
LIMIT = 4_000_000
VERSION = "loaded-edit-1"
d = old.d
FIVE, SIX, UNIFORM = drive.FIVE, drive.SIX, drive.REF
CONTROLS = drive.CONTROLS
POSES, SITES, LOAD = old.POSES, old.SITES, old.LOAD


def settings():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Different loaded edit protocol")
    cfg = json.loads(SPEC.read_bytes())
    prior = old.settings()
    drive.settings()
    if (
        cfg["version"] != VERSION
        or any(
            cfg[k] != prior[k]
            for k in ("indices", "signs", "load_pN_nm", "atoms", "binary", "potential", "lammps")
        )
        or [cfg[k] for k in ("proposal", "parent", "uniform")] != [FIVE, SIX, UNIFORM]
    ):
        raise ValueError("Different sample or finalist")
    for name, pin in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed evidence " + name)
    return cfg


def grid(name=FIVE):
    if name not in drive.WORDS:
        raise ValueError("Outside the three specified gears")
    for i, sign in POSES:
        yield dict(key=f"{old.code(i, sign)}-{name}", drawing=name, index=i, sign=sign, turn=i / 16)


def geometry(name, row, trial):
    expected = dict(
        driver=trial["driver"],
        follower=trial["follower"],
        driver_atoms=trial["driver_atoms"],
        follower_atoms=trial["follower_atoms"],
        pair_mDa=trial["mass_mDa"],
    )
    if (
        trial["name"] != name
        or name not in drive.WORDS
        or row != expected
        or row["driver_atoms"] + row["follower_atoms"] != SITES
        or row["pair_mDa"] != drive.loads.MASS
    ):
        raise ValueError("Changed geometry from the direct motion test")


def comparison(a, b):
    result = old.comparison(a, b)
    success = old.decision(result)
    # In the original test Uniform was always the reference. Here it can be the parent.
    for section in result.values():
        section["reference"] = section.pop("uniform")
        for key in ("rigid", "relaxed"):
            stats = section[key]
            if stats is not None:
                stats["reference"] = stats.pop("uniform")
    return dict(success=success, **result)


def grade(controls, edited):
    if set(controls) != {SIX, UNIFORM} or any(
        set(row) != set(POSES) for row in (*controls.values(), edited)
    ):
        raise ValueError("Each wheel needs every signed position")
    rows = {**controls, FIVE: edited}
    comparisons = {k: comparison(controls[w], edited) for k, w in CONTROLS.items()}
    return dict(
        coverage={w: old.coverage(rows[w]) for w in drive.WORDS},
        complete=all(old.usable(x) for x in edited.values()),
        decisions=comparisons,
        common=old.common(rows),
        primary=comparisons["parent"]["success"],
        secondary=comparisons["uniform"]["success"],
    )


def classify(cases, entries, base):
    rows = {}
    for key, case, item in zip(grid(), cases, entries, strict=True):
        row, check = item["record"], item["check"]
        if (
            d.encode(key) != d.encode({k: case[k] for k in key})
            or case["source_key"] is not None
            or key["key"] != item["key"]
            or any(
                d.encode(row[k]) != d.encode(case[k]) for k in ("turn", "sign", "drawing", "rigid")
            )
            or row["load_pN_nm"] != key["sign"] * LOAD
            or check["stop"] != row["stop"]
        ):
            raise ValueError("Changed pose or source")
        if row["stop"] is None:
            if not d.fingerprint(row["state"]) or check["sites"] != SITES:
                raise ValueError("Missing coordinates or forces")
        elif row["state"] is not None or check != {"stop": row["stop"]}:
            raise ValueError("Unexpected data on a stopped attempt")
        result = old.mesh.classify(base, row, check)
        if old.usable(result):
            old.mesh.delta(result["rigid"], result["flex"])
        rows[key["index"], key["sign"]] = result
    return rows
