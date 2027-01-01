"""Score the locked repair choices on complete pairs, including ties and missing solves."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from . import support_decisions as g
from .fetch import digest

p = g.p
PAIR = ("all", "different_best", "shared_best")


def average(x):
    """Integer margin sums keep scoring independent of the vector library."""
    return int(x.sum()) / (p.SCALE * x.size)


def compare(x, y):
    if x.shape != y.shape or x.ndim != 1 or not len(x) or len(x) % 2:
        raise ValueError("Expected pairs of observations")
    d = x - y
    return dict(
        mean_mdeg=average(d),
        better=int((d > 0).sum()),
        tied=int((d == 0).sum()),
        worse=int((d < 0).sum()),
    )


def interval(d, cfg):
    """Equal-tailed percentile interval on complete pairs, with linear interpolation."""
    if d.ndim != 1 or not len(d) or len(d) % 2 or d.dtype != np.int64:
        raise ValueError("Resample whole pairs")
    rng = random.Random(cfg["seed"])
    pair = d.reshape(-1, 2).sum(axis=-1).tolist()
    draws = cfg["n"]
    k = len(pair)
    values = sorted(sum(pair[rng.randrange(k)] for _ in range(k)) for _ in range(draws))

    def quantile(num):
        a, b = divmod(num * (draws - 1), 40)
        v = values[a] * (40 - b) + values[min(a + 1, draws - 1)] * b
        return v / (40 * p.SCALE * len(d))

    return [quantile(1), quantile(39)]


def assign(test, decisions):
    if len(test) != len(decisions):
        raise ValueError("Missing repair selection")
    cols = []
    for query, x in zip(test, decisions, strict=True):
        if type(x) is not int or x not in query["menu"]:
            raise ValueError("Invalid repair ID")
        cols.append(query["menu"].index(x))
    return np.array(cols, np.int64)


def match(scores, cols):
    return scores[np.arange(len(scores)), cols]


def designer(worst, sel):
    n = len(worst)
    best = worst.max(-1)
    if sel is None:
        return dict(
            mean_mdeg=average(worst),
            regret_mdeg=average(best[:, None] - worst),
            optimal=float((worst == best[:, None]).sum() / 4),
            in_band=float((worst >= 0).sum() / 4),
            pair_changes=0.75 * (n // 2),
            swap_delta_mdeg=0.0,
        )
    chosen = match(worst, sel)
    exchanged = match(worst, sel[np.arange(n) ^ 1])
    return dict(
        mean_mdeg=average(chosen),
        regret_mdeg=average(best - chosen),
        optimal=int((chosen == best).sum()),
        in_band=int((chosen >= 0).sum()),
        pair_changes=int((sel[::2] != sel[1::2]).sum()),
        swap_delta_mdeg=average(chosen - exchanged),
        swapped=compare(chosen, exchanged),
        both_optimal=int(((chosen == best).reshape(-1, 2).all(-1)).sum()),
    )


def challenger(m, sel):
    worst = m.min(-1)
    if sel is None:
        return dict(
            hit=float((m == worst[:, :, None]).sum() / 4),
            extra_mdeg=average(m - worst[:, :, None]),
            missed_failure=float(((m >= 0) & (worst[:, :, None] < 0)).sum() / 4),
        )
    if sel.shape != worst.shape or sel.dtype.kind != "i" or np.min(sel) < 0 or np.max(sel) > 3:
        raise ValueError("Invalid direction")
    chosen = np.take_along_axis(m, sel[:, :, None], axis=2)[:, :, 0]
    return dict(
        hit=int((chosen == worst).sum()),
        extra_mdeg=average(chosen - worst),
        missed_failure=int(((chosen >= 0) & (worst < 0)).sum()),
    )


def ceilings(worst):
    """Two hindsight limits. First constrain both repairs to use one common site."""
    if (
        worst.ndim != 2
        or len(worst) % 2
        or worst.shape[1] != 4
        or len(worst) == 0
        or worst.dtype != np.int64
    ):
        raise ValueError("Expected two aligned menus per pair")
    common = (worst[::2] + worst[1::2]).max(axis=1)
    free = worst.max(axis=1).reshape(-1, 2).sum(axis=1)
    gap = free - common
    if (gap < 0).any():
        raise ValueError("A common repair exceeded independent optima")
    passes = worst >= 0
    return dict(
        best_common_mdeg=int(common.sum()) / (p.SCALE * len(worst)),
        independent_gain_mdeg=int(gap.sum()) / (p.SCALE * len(worst)),
        independent_gain_pairs=int((gap > 0).sum()),
        both_possible=int(passes.any(axis=1).reshape(-1, 2).all(axis=1).sum()),
        both_possible_with_same_repair=int((passes[::2] & passes[1::2]).any(axis=1).sum()),
    )


def analyze(m, decisions, signs):
    worst = m.min(-1)
    best = worst.max(-1)
    a, b = (worst == best[:, None]), (m == worst[:, :, None])
    return dict(
        layouts=len(m),
        pairs=len(m) // 2,
        repairs=worst.size,
        best_mdeg=average(best),
        hindsight=ceilings(worst),
        solvable=int((best >= 0).sum()),
        repairs_outside_band=int((worst < 0).sum()),
        repairs_in_band=int((worst >= 0).sum()),
        tied_best=int((a.sum(-1) > 1).sum()),
        tied_axes=int((b.sum(-1) > 1).sum()),
        repair={k: designer(worst, x) for k, x in {**decisions, "uniform": None}.items()},
        direction={k: challenger(m, x) for k, x in {**signs, "uniform": None}.items()},
        comparisons={
            f"league/{k}": compare(match(worst, decisions["league"]), match(worst, decisions[k]))
            for k in decisions
            if k != "league"
        },
    )


def grade(test, targets, votes, cfg):
    n = len(test)
    if (
        not n
        or n % 2
        or len(targets) != n
        or votes["order"] != [x["id"] for x in test]
        or votes["order"] != [x["id"] for x in targets]
        or len(set(votes["order"])) != n
        or set(votes["restoration"]) != set(g.DESIGN)
        or set(votes["diameter"]) != set(g.CHALLENGE)
        or any(
            row["menu"] != test[i ^ 1]["menu"]
            or len(set(row["menu"])) != 4
            or not row["id"].startswith("test-")
            or p.part(row["removed"]) != "test"
            for i, row in enumerate(test)
        )
    ):
        raise ValueError("Different pairs or policy lists")
    m = np.asarray([t["margins"] for t in targets])
    if m.shape != (n, 4, 4) or m.dtype.kind != "i" or m.min() < p.FLOOR or m.max() > -p.FLOOR:
        raise ValueError("Expected clipped directional margin units")
    m = m.astype(np.int64)
    selections = {k: assign(test, v) for k, v in votes["restoration"].items()}
    loads = {k: np.asarray(v) for k, v in votes["diameter"].items()}
    if any(v.shape != (n, 4) or v.dtype.kind != "i" for v in loads.values()):
        raise ValueError("Missing direction choices")
    worst = m.min(-1)
    opt = worst == worst.max(-1, keepdims=True)
    same = (opt[::2] & opt[1::2]).any(-1)
    ids = np.repeat(same, 2)
    panels = {}
    for label, mask in zip(PAIR, (np.ones(n, dtype=bool), ~ids, ids), strict=True):
        if mask.any():
            panels[label] = analyze(
                m[mask],
                {k: v[mask] for k, v in selections.items()},
                {k: v[mask] for k, v in loads.items()},
            )
        else:
            panels[label] = None
    first = match(worst, selections["league"])
    other = match(worst, selections["gain"])
    score = compare(first, other)
    if score != panels["all"]["comparisons"]["league/gain"]:
        raise ValueError("Different primary comparison")
    primary = dict(
        **score,
        interval95_mdeg=interval(first - other, cfg["bootstrap"]),
        resampling=cfg["bootstrap"],
        pairs=n // 2,
    )
    return dict(primary=primary, by_pair=panels, shared_best=same.tolist())


def outcomes(plan, picks):
    """Open the scored inventory only after verifying the frozen choices."""
    board, votes = g.verify(plan, picks)
    inputs = p.inventory.read(p.QUESTIONS, plan, p.LIMIT)
    inventory = inputs["inventory"]
    f, rows = p.inventory.locked(inventory)
    if p.stamp(f) != p.SOURCE or p.encode(f) != p.encode(inputs["features"]):
        raise ValueError("Changed parent drawing")
    cases, counts = p.project(f, rows)
    if p.encode(cases) != p.encode(inputs["panels"]) or counts != inputs["counts"]:
        raise ValueError("The solved layouts do not reproduce the question set")
    if p.encode(p.labels(rows, cases["train"], f, "train")) != p.encode(board["labels"]):
        raise ValueError("Different training labels")
    return inputs, board, votes, f, rows


def report(plan, picks):
    inp, board, votes, f, rows = outcomes(plan, picks)
    test = board["test"]
    targets = p.labels(rows, test, f, "test")
    solved = {
        tuple(row["paths"]): row["k_A2"] is not None for row in rows if row["status"] == "eligible"
    }
    missing = [
        dict(id=r["id"], repair=i)
        for r in test
        for i in r["menu"]
        if not solved[(*r["removed"], i)]
    ]
    return dict(
        version="paired-supports-1",
        protocol=p.PIN,
        questions=plan,
        choices=picks,
        inventory=inp["inventory"],
        source=digest(Path(__file__)),
        missing=missing,
        targets=targets,
        **grade(test, targets, votes, p.settings()),
    )


def locked(plan, picks, sha):
    doc = p.inventory.read(p.RESULT, sha, p.LIMIT)
    if p.encode(report(plan, picks)) != p.encode(doc):
        raise ValueError("Changed match results")
    return doc
