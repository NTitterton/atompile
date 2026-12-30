"""Choose Open Exchange finalists before observing any changed response."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import exchange_choices as choices
from . import rim_recovery as returns
from . import sector_flex as flex

a, t, game = choices.a, choices.t, choices.api
ROLES = t.ARMS[:3]
METHODS = ("base", *ROLES, "estimate", "linear")


def vote(scores):
    """Prefer multiple nominations, then the sum of logits at nominated moves."""
    z = np.asarray(scores)
    if (
        z.ndim != 2
        or z.shape[0] != 3
        or not 1 <= z.shape[1] <= game.MAX_PAIRS
        or z.dtype != np.float64
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected finite scores from three seeds")
    nominees = z.argmax(1).tolist()
    counts = Counter(nominees)
    with np.errstate(over="raise", invalid="raise"):
        total = z.sum(0)
    winner = min(counts, key=lambda i: (-counts[i], -float(total[i]), i))
    return dict(
        move=winner,
        nominations=nominees,
        votes=counts[winner],
        summed_logits=[float(total[i]) for i in nominees],
    )


def choose(row, i, note, raw):
    """Only the original presentation and trained controls may nominate edits."""
    if type(i) is not int or not 0 <= i < len(note["ids"]) or note["ids"][i] != row["id"]:
        raise ValueError("Unmatched evaluation row")
    decisions = note["answers"]
    offered = decisions["original"]["designers"]
    if set(offered) != set(t.DESIGNERS):
        raise ValueError("Incomplete trained controls")
    result = {name: decisions["controls"][name][i] for name in ("linear", "estimate")}
    if any(a.recommend(row, note["linear"])[k] != v for k, v in result.items()):
        raise ValueError("Different engineering control")
    result["base"] = offered["base"][i]

    def scores(name):
        x = np.asarray(raw["original"][name][i], dtype=np.float64)
        n = len(row["chains"])
        if x.shape != (n + 8 * (name == "base"),):
            raise ValueError("Unmatched chains")
        z = a.joint(x[:n], row["pairs"])
        if int(z.argmax()) != offered[name][i]:
            raise ValueError("Different submission")
        return z

    scores("base")
    proof = {}
    for role in ROLES:
        outcome = vote(np.stack([scores(f"{role}-{seed}") for seed in t.SEEDS]))
        result[role] = outcome["move"]
        proof[role] = outcome
    for k in METHODS:
        game.exchange(row, result[k])
    return dict(moves={k: result[k] for k in METHODS}, votes=proof)


def decision(anchor, arcs, measured, releases, limits, forecast):
    """Score the same two arcs and both amplitudes. Keep all unavailable cases."""
    if (
        len(arcs) != 2
        or arcs[0] not in range(4)
        or arcs[1] != arcs[0] + 4
        or set(anchor) != set(map(str, arcs))
        or any(v["status"] != "resolved" for v in anchor.values())
    ):
        raise ValueError("Expected the original pair of resolved sectors")
    predicted = t.validate(np.asarray(forecast)[None, :], 1)[0]
    result = dict(
        spring=predicted.tolist(),
        spring_both=bool((predicted[arcs] >= flex.TARGET).all()),
        spring_all=bool((predicted[:8] >= flex.TARGET).all()),
        spring_shift=bool((predicted[8:] >= flex.TARGET).all()),
    )
    if measured is None:
        if releases is not None:
            raise ValueError("Unexpected releases after a stop")
        return dict(
            **result,
            status="stopped",
            gains=None,
            min_gain_ppm=None,
            stiff=False,
            returned=False,
            passed=False,
            arcs={},
            releases={},
        )
    if set(measured["arcs"]) != set(anchor) or set(releases) != {
        f"{j}.{v}" for j in arcs for v in flex.LOADS[1:]
    }:
        raise ValueError("Incomplete signed tests")
    outcomes = {}
    for j in arcs:
        sector = str(j)
        response = flex.stiffness([measured["zero"], *measured["arcs"][sector]["rows"]], limits)
        check = flex.compare(anchor[sector], response, int(predicted[j]))
        outcomes[sector] = dict(response=response, comparison=check)
    checks = {name: returns.decision(item, limits) for name, item in releases.items()}
    states = {v["response"]["status"] for v in outcomes.values()}
    status = next((k for k in ("unresolved", "damaged") if k in states), "resolved")
    gains = None
    if status == "resolved":
        gains = [v["comparison"]["ppm"][str(n)] for v in outcomes.values() for n in flex.LEVELS]
    stiff = gains is not None and min(gains) >= flex.TARGET
    returned = all(v["passes"][1] for v in checks.values())
    return dict(
        **result,
        status=status,
        gains=gains,
        min_gain_ppm=min(gains) if gains is not None else None,
        stiff=bool(stiff),
        returned=returned,
        passed=bool(stiff and returned),
        arcs=outcomes,
        releases=checks,
    )


def compare(values, reference, indices):
    better = [i for i in indices if values[i]["passed"] and not reference[i]["passed"]]
    worse = [i for i in indices if not values[i]["passed"] and reference[i]["passed"]]
    return dict(
        cases=len(indices),
        passed=sum(values[i]["passed"] for i in indices),
        reference=sum(reference[i]["passed"] for i in indices),
        difference=len(better) - len(worse),
        better=better,
        worse=worse,
        tied=[i for i in indices if i not in better + worse],
    )


def summary(rows, parents):
    if (
        len(rows) != 6
        or len(parents) != 6
        or any(type(x) is not bool for x in parents)
        or any(set(row) != set(METHODS) for row in rows)
    ):
        raise ValueError("Need all six parent decisions")
    by_method = {k: [r[k] for r in rows] for k in METHODS}
    original = [i for i, v in enumerate(parents) if v]
    changed = [i for i, v in enumerate(parents) if not v]
    methods = {}
    for k, values in by_method.items():
        complete = [r["min_gain_ppm"] for r in values if r["min_gain_ppm"] is not None]
        methods[k] = dict(
            **{
                item: sum(v[item] for v in values)
                for item in (
                    "spring_both",
                    "spring_all",
                    "spring_shift",
                    "stiff",
                    "returned",
                    "passed",
                )
            },
            outcomes=dict(sorted(Counter(v["status"] for v in values).items())),
            min_gain_ppm=min(complete) if complete else None,
            passes=[i for i, v in enumerate(values) if v["passed"]],
            return_states=dict(
                sorted(Counter(s["status"] for v in values for s in v["releases"].values()).items())
            ),
            comparisons={
                group: compare(values, by_method["estimate"], indices)
                for group, indices in (
                    ("all", list(range(6))),
                    ("recovered", original),
                    ("changed", changed),
                )
            },
        )
    return dict(primary=methods["league"]["comparisons"]["all"], methods=methods)
