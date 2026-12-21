"""Paired outcomes of three nominal revolutions after commissioning the same motor."""

from collections import Counter

import numpy as np

from nanollm.transmission.commission import CODES
from nanollm.transmission.commission_choices import COHORTS

from .large_motor import contrast, mean

MODES = ("warm", "half", "cold")


def summary(rows):
    return dict(
        count=len(rows),
        passes=sum(r["admissible"] for r in rows),
        mean_credit=mean(r["credit"] for r in rows),
        mean_utility=mean(r["utility"] for r in rows),
        delivery_zero=mean(r["delivery_fraction"] if r["admissible"] else 0.0 for r in rows),
        turns=mean(abs(r["follower_turns"] or 0) for r in rows),
        codes=dict(Counter(r["code"] for r in rows)),
        failures=dict(Counter(x for r in rows for x in r["failures"])),
    )


def expectation(cases, grid, choices):
    """Exact mean if a choice is drawn independently of the current reading."""
    if not choices or not cases:
        raise ValueError("Need observations and codes")
    credit = np.array([[grid[i, c]["credit"] for c in choices] for i in cases])
    success = np.array([[grid[i, c]["admissible"] for c in choices] for i in cases])
    return dict(mean_credit=float(credit.mean()), expected_passes=float(success.mean(1).sum()))


def resample(p, rows):
    opt = p["bootstrap"]
    rng = np.random.default_rng(opt["seed"])
    pools = []
    for load in p["test"]["loads"]:
        ix = [i for i, row in enumerate(rows) if row["load_pn_nm"] == load]
        if len(ix) != 16:
            raise ValueError("Expected 16 warm installations per signed load")
        pools.append(rng.choice(ix, (opt["draws"], len(ix))))
    return np.hstack(pools)


def summarize(spec, motion, fit, seal):
    p = spec["plan"]
    holdout = spec["windows"]["test"]
    fixed = seal["inputs"]["fixed"]
    by_mode = {}
    chosen = {}
    for mode in MODES:
        ids = [c["window"] for c in holdout if mode == "warm" or c["repeated"]]
        cases = {
            (r["setup"], r["code"]): r for r in motion if r["split"] == "test" and r["mode"] == mode
        }
        if set(cases) != {(i, k) for i in ids for k in CODES}:
            raise ValueError("Incomplete commissioning grid")
        labels = {name: [seal["predictions"][name][i] for i in ids] for name in COHORTS}
        labels.update(
            control=[p["control"]] * len(ids),
            fixed=[fixed] * len(ids),
            oracle=[max(CODES, key=lambda k: cases[i, k]["credit"]) for i in ids],
        )
        arms = {
            name: [cases[i, c] for i, c in zip(ids, a, strict=True)] for name, a in labels.items()
        }
        chosen[mode] = arms
        by_mode[mode] = dict(
            policies={name: summary(rows) for name, rows in arms.items()},
            uniform=expectation(ids, cases, CODES),
            shuffled=expectation(ids, cases, labels["recommended"]),
        )
    warm = chosen["warm"]
    sample = resample(p, warm["recommended"])
    paired = {
        k: contrast(warm["recommended"], warm[k], sample)
        for k in ("control", "fixed", "parent", "supervised", "self_play", "oracle")
    }
    repeat_ids = [c["window"] for c in holdout if c["repeated"]]
    paired["league_vs_supervised"] = contrast(warm["self_play"], warm["supervised"], sample)
    sensitivity = {}
    for k in warm:
        main = [warm[k][i] for i in repeat_ids]
        sensitivity[k] = {"warm": summary(main)}
        for mode in ("half", "cold"):
            if k == "oracle":
                continue
            replay = chosen[mode][k]
            if any(a["code"] != b["code"] for a, b in zip(main, replay, strict=True)):
                raise ValueError("A stress test changed decisions")
            sensitivity[k][mode] = dict(
                same_verdict=sum(
                    a["admissible"] == b["admissible"] for a, b in zip(main, replay, strict=True)
                ),
                credit_change=mean(
                    b["credit"] - a["credit"] for a, b in zip(main, replay, strict=True)
                ),
            )
    updates = fit["history"][1:]
    return dict(
        plan=p,
        fit=seal["fit"],
        designer=seal["designer"],
        fixed=fixed,
        choice=seal["choice"],
        trials=len(motion),
        steps=sum(r["steps"] for r in motion),
        stages={
            r: sum(1 for m in motion if m["split"] == r)
            for r in sorted({m["split"] for m in motion})
        },
        fitting=dict(
            updates=sum(h["training"]["updates"] for h in updates),
            tokens=sum(h["training"]["tokens"] for h in updates),
            parameters=fit["cache"]["parameters"],
            duels=sum(h["training"]["duels"] for h in updates),
            validation={h["name"]: h["utility"] for h in fit["history"]},
        ),
        primary=paired["control"]["credit"],
        paired=paired,
        by_mode=by_mode,
        agreement=sensitivity,
        credit_over_random={
            k: summary(warm["recommended"])["mean_credit"] - by_mode["warm"][k]["mean_credit"]
            for k in ("uniform", "shuffled")
        },
        by_load={
            str(q): {k: summary([r for r in warm[k] if r["load_pn_nm"] == q]) for k in warm}
            for q in p["test"]["loads"]
        },
    )
