"""Test the three nominees from wheel 032 and two controls on neighboring loads."""

from __future__ import annotations

import math
from pathlib import Path

from . import light_drive as light
from . import split_paths as split
from .fetch import digest

CONFIG = Path("configs/split-window.json")
PIN = "6b6d2c0cdead6e923f858e99094fa99c67afd96c4e097abb14d7d5dabbb7ecab"
OUT = Path("reports/split-window.json")
RAW = OUT.with_suffix(".json.gz")
PHASES = {"low": 1065, "middle": 1070, "high": 1075}
NEW = ("low", "high")
CONTROL, PARENT = "one-02", "grown-032"
MASS = {CONTROL: 122196375, PARENT: 121998151}
LIMIT = 122000000
TAGS = tuple(f"{pair}{direction}" for pair in ("04", "15", "26", "37") for direction in "+-")


def settings():
    cfg = light.read(CONFIG, PIN)
    if (
        cfg["version"] != "split-window-1"
        or cfg["levels_pN_nm"] != list(PHASES.values())
        or cfg["mass_limit_mDa"] != LIMIT
        or cfg["band_mdeg"] != [20, 40]
        or set(PHASES) != set(split.e.cut.service.LEVELS)
    ):
        raise ValueError("Changed load or mass rule")
    for f, pin in cfg["sources"].items():
        path = Path(f)
        if path.is_symlink() or not path.is_file() or digest(path) != pin:
            raise ValueError("Changed source " + f)
    return cfg


def roster(cfg, search):
    """Apply the selection rule to forecasts alone."""
    eligible = []
    for start in split.STARTS:
        if all(
            search["panels"][split.key(start, n)]["choices"][k]["margin"][k] > 0
            for n in split.OFFSETS
            for k in split.ANCHORS
        ):
            eligible.append(start)
    if eligible != [PARENT]:
        raise ValueError("Expected exactly one qualifying lineage")
    budget = dict(MASS)
    for n in split.OFFSETS:
        group = split.key(PARENT, n)
        tickets = search["tickets"][group]
        name = tickets["parent"]
        job = search["jobs"][name]
        if (
            name in budget
            or tickets["reference"] != name
            or cfg["sha256"].get(name) != job["carbon_sha256"]
            or job["loss"] != n
            or search["panels"][group]["mass_mDa"] != split.formula(n)[3]
            or any(
                search["panels"][group]["choices"][k]["carbon_sha256"] != job["carbon_sha256"]
                for k in split.ANCHORS
            )
        ):
            raise ValueError("Unexpected assignment")
        budget[name] = split.formula(n)[3]
    if set(budget) != set(cfg["sha256"]) or len(set(cfg["sha256"].values())) != 5:
        raise ValueError("Wrong number of nominees")
    return budget


def outcomes(record, n, mass):
    if (
        type(n) is not int
        or n not in PHASES.values()
        or record["mass_mDa"] != mass
        or record["fallback"] is not False
        or record["nominal_pN_nm"] != n
        or set(record["directions"]) != set(TAGS)
    ):
        raise ValueError("Missing signed test or changed wheel")
    ok = []
    margins = []
    valid = returned = 0
    for tag in TAGS:
        item = record["directions"][tag]
        good = item["valid"]
        recovered = item["returns"]
        if (
            type(good) is not bool
            or type(recovered) is not bool
            or good != (record["zero"] == "resolved" and item["status"] == "resolved")
            or (not good and recovered)
            or item["load"] != (n if tag.endswith("+") else -n)
        ):
            raise ValueError("Invalid force or status")
        angle = item["along_mdeg"]
        if good:
            if type(angle) not in (float, int) or not math.isfinite(angle):
                raise ValueError("Invalid twist")
            margins.append(min(angle - 20, 40 - angle))
        if item["margin_mdeg"] != (margins[-1] if good else None):
            raise ValueError("Wrong signed margin")
        passed = good and recovered and 20 <= angle <= 40
        if item["passed"] is not passed:
            raise ValueError("Inconsistent signed test result")
        if passed:
            ok.append(tag)
        valid += good
        returned += recovered
    if (
        any(type(record[f]) is not int for f in ("valid", "returned", "successes"))
        or (valid, returned, len(ok)) != (record["valid"], record["returned"], record["successes"])
        or record["passed"] is not (len(ok) == 8)
        or record["margin_mdeg"] != (min(margins) if valid == 8 else None)
    ):
        raise ValueError("Inconsistent level totals")
    return set(ok)


def grade(budget, table):
    if (
        len(budget) != 5
        or any(budget.get(k) != v for k, v in MASS.items())
        or sorted(budget.values()) != [121972113, 121984124, 121996135, 121998151, 122196375]
        or set(table) != set(PHASES)
        or any(set(rows) != set(budget) for rows in table.values())
    ):
        raise ValueError("Incomplete load window")
    by_wheel = {}
    for name, mass in budget.items():
        passed = {k: outcomes(table[k][name], n, mass) for k, n in PHASES.items()}
        through = set.intersection(*passed.values())
        nominal = passed["middle"]
        levels = [n for k, n in PHASES.items() if len(passed[k]) == 8]
        by_wheel[name] = dict(
            mass_mDa=mass,
            within_budget=mass <= LIMIT,
            passes=sum(map(len, passed.values())),
            through=sorted(through),
            levels_pN_nm=levels,
            full=len(through) == 8,
            changes={
                k: dict(gained=sorted(passed[k] - nominal), lost=sorted(nominal - passed[k]))
                for k in NEW
            },
        )
    successes = sorted(
        (
            name
            for name in budget
            if name not in MASS and by_wheel[name]["full"] and budget[name] <= LIMIT
        ),
        key=budget.get,
    )
    return dict(
        by_wheel=by_wheel,
        qualified=successes,
        primary=bool(successes),
        lightest=next(iter(successes), None),
        passing={k: sum(row["passed"] for row in rows.values()) for k, rows in table.items()},
        attempts=8 * len(budget) * len(PHASES),
    )
