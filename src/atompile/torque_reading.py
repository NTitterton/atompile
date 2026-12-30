"""Can one fixed, angle-only observation tell which way a torque acts?"""

from __future__ import annotations

import math
from functools import lru_cache

from . import rim_traces as traces
from . import warm_rim as origin

RULES = "7a06b242f81a204717890c5196ab1257f3cdab512e519b702cd5906db484ca13"
PERIODS = (4000, 3110, 4520)
PRIMARY = "fit-4000"
METHODS = ("tail", PRIMARY, "fit-3110", "fit-4520", "quadratic", "positive", "negative")
TIMES = tuple(range(0, 1501, 10))
DIRECTIONS = {"positive": 1, "negative": -1}


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


@lru_cache(maxsize=4)
def basis(period_fs):
    """Linear weights for the coefficient on the second column, with no intercept."""
    if period_fs is None:
        u = [t / TIMES[-1] for t in TIMES]
        v = [t * t for t in u]
    elif period_fs in PERIODS:
        phase = [math.tau * t / period_fs for t in TIMES]
        u = list(map(math.sin, phase))
        v = [1 - math.cos(t) for t in phase]
    else:
        raise ValueError("Choose a registered period")
    c = dot(u, v) / dot(u, u)
    residue = [y - c * x for x, y in zip(u, v, strict=True)]
    scale = dot(residue, v)
    if not scale > 0:
        raise ValueError("Indistinguishable regressors")
    return tuple(x / scale for x in residue)


def signal(obs, method=PRIMARY):
    """A bounded observation interface. No absolute angle, identity, load or history."""
    y = obs.angles_mdeg
    if (
        tuple(obs.times_fs) != TIMES
        or len(y) != len(TIMES)
        or any(not math.isfinite(k) for k in y)
        or y[0] != 0
    ):
        raise ValueError("Expected one complete relative angle history")
    if method not in METHODS:
        raise ValueError("Unknown observer")
    if method in DIRECTIONS:
        return float(DIRECTIONS[method])
    if method == "tail":
        return math.fsum(y[-40:]) / 40
    period = None if method == "quadratic" else int(method.removeprefix("fit-"))
    return dot(basis(period), y)


def predict(obs, method=PRIMARY):
    y = signal(obs, method)
    return int(y > 0) - int(y < 0)


def one(arms, cfg):
    """Do not provide the paired observation to the rule."""
    data = {}
    for arm in DIRECTIONS:
        branch = arms.get(arm)
        data[arm] = (
            None if branch is None or branch["stop"] is not None else traces.observe(branch, cfg)
        )
    scores = {}
    for method in METHODS:
        values = {
            name: None if observation is None else signal(observation, method)
            for name, observation in data.items()
        }
        choice = {k: 0 if v is None else int(v > 0) - int(v < 0) for k, v in values.items()}
        correct = sum(choice[k] == sign for k, sign in DIRECTIONS.items())
        scores[method] = dict(signal=values, choice=choice, correct=correct, both=correct == 2)
    return scores


def pair(rows, method):
    """Matched changes in correct signs and in starts getting both signs right."""
    gained = lost = both = good = improved = worse = 0
    for row in rows:
        a = row["scores"]["tail"]
        b = row["scores"][method]
        good += b["correct"]
        both += b["both"]
        improved += b["both"] and not a["both"]
        worse += a["both"] and not b["both"]
        for k, s in DIRECTIONS.items():
            gained += a["choice"][k] != s and b["choice"][k] == s
            lost += a["choice"][k] == s and b["choice"][k] != s
    return dict(
        starts=len(rows),
        directions=len(rows) * 2,
        both=both,
        correct=good,
        gains_both=improved,
        losses_both=worse,
        delta_both=improved - worse,
        gains_sign=gained,
        losses_sign=lost,
        delta_sign=gained - lost,
    )


def panel(rows):
    return {method: pair(rows, method) for method in METHODS}


def summarize(cfg, plan, rows):
    main = [row for row in rows if row["seed"] and row["step_fs"] == cfg["step_fs"]]
    gears = [f["name"] for f in plan["fixtures"]]
    keys = {(name, seed) for name in gears for seed in cfg["seeds"]}
    if len(main) != len(keys) or {(r["gear"], r["seed"]) for r in main} != keys:
        raise ValueError("Missing or duplicate thermal start")
    other = [row for row in rows if row not in main]
    expected = {
        (name, seed, step)
        for name in gears
        for seed, step in (
            (0, cfg["step_fs"]),
            (0, cfg["check_step_fs"]),
            (cfg["seeds"][0], cfg["check_step_fs"]),
        )
    }
    if (
        len(other) != len(expected)
        or {(r["gear"], r["seed"], r["step_fs"]) for r in other} != expected
    ):
        raise ValueError("Different set of controls")
    controls = {
        "cold": panel([r for r in other if r["step_fs"] == cfg["step_fs"]]),
        "cold_fine": panel(
            [r for r in other if r["step_fs"] == cfg["check_step_fs"] and not r["seed"]]
        ),
        "first_fine": panel([r for r in other if r["seed"]]),
        "first": panel([r for r in main if r["seed"] == cfg["seeds"][0]]),
    }
    return dict(
        primary=panel(main),
        gears={k: panel([r for r in main if r["gear"] == k]) for k in gears},
        without={str(s): panel([r for r in main if r["seed"] != s]) for s in cfg["seeds"]},
        controls=controls,
    )


def report(records, grade):
    cfg, plan, cases = records
    base = origin.report(cfg, plan, cases)
    if any(grade[k] != v for k, v in base.items()):
        raise ValueError("Different original score")
    rows = []
    for reference, case in zip(base["cases"], cases, strict=True):
        job = case["job"]
        results = one(case["arms"], cfg)
        tail = results["tail"]
        if (reference["hits"], reference["both"]) != (tail["correct"], tail["both"]):
            raise ValueError("Changed late observation")
        rows.append(
            dict(
                id=job["id"],
                gear=job["gear"],
                seed=job["seed"],
                step_fs=job["step_fs"],
                scores=results,
            )
        )
    result = summarize(cfg, plan, rows)
    for method in METHODS:

        def vote(x, key=method):
            return predict(x, key)

        summary = traces.assess(records, vote)
        for name, v in summary.items():
            score = result["gears"][name][method]
            if (score["directions"], score["correct"], score["starts"], score["both"]) != (
                v["directions"],
                v["correct"],
                v["preparations"],
                v["both"],
            ):
                raise ValueError("Portable observer differs")
    return dict(**result, rows=rows)
