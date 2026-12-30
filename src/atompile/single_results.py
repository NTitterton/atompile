"""Paired tests of independent chain policies, using only the complete Open Exchange table."""

from __future__ import annotations

from itertools import product

import numpy as np

from . import exchange_results as old
from . import single_choices as q

task, t, api = q.task, q.t, q.api
FAMILIES = (*task.BRANCHES, "ordered", "reversed", "combined")
LEARNED = tuple(f"{name}-{phase}" for name in FAMILIES for phase in old.METHODS) + tuple(
    f"native-{name}-{phase}" for name in task.BRANCHES for phase in old.METHODS
)
PRIMARY = "guided-league"
RIVALS = (
    "prior",
    "guided-supervised",
    "guided-direct",
    "isolated-league",
    "base",
    "ordered-league",
    "reversed-league",
    "combined-league",
    "estimate",
    "binned",
    "linear",
    "uniform",
    "native-guided-league",
)
PAIRS = tuple((PRIMARY, key) for key in RIVALS) + (
    ("isolated-league", "isolated-supervised"),
    ("isolated-league", "isolated-direct"),
    ("isolated-league", "ordered-league"),
    ("isolated-league", "prior"),
    ("prior", "estimate"),
    ("native-guided-league", "prior"),
    ("native-isolated-league", "prior"),
)


def crossed(differences, sources):
    """All 27 x 27 draws of training seeds and entire search histories.

    A search seed carries both search policies and every associated drawing. Keep
    its original sample size on each occurrence. The two axes are sampled jointly
    across both contenders and independently of one another.
    """
    z = np.asarray(differences, dtype=np.float64)
    seeds = sorted(set(sources))
    if (
        z.shape != (3, len(sources))
        or len(seeds) != 3
        or not np.isfinite(z).all()
        or any(type(k) is not int for k in sources)
    ):
        raise ValueError("Expected complete paired observations for three seeds per axis")
    membership = np.asarray(sources)[None, :] == np.array(seeds)[:, None]
    counts = membership.sum(1)
    sums = np.stack([z[:, idx].sum(1) for idx in membership], axis=1)
    # Retain every ordered draw, including draws where all three seeds agree.
    orders = np.array(list(product(range(3), repeat=3)))
    models = sums[orders].mean(1)
    complete = models[:, orders].sum(axis=-1) / counts[orders].sum(axis=-1)[None, :]
    lo, mid, hi = np.quantile(complete, [0.025, 0.5, 0.975], method="linear")
    return dict(
        draws=complete.size,
        lower=float(lo),
        median=float(mid),
        upper=float(hi),
        leave_history={
            str(s): float(z[:, ~mask].mean()) for s, mask in zip(seeds, membership, strict=True)
        },
        leave_model={str(s): float(np.delete(z, j, axis=0).mean()) for j, s in enumerate(t.SEEDS)},
        minimum=float(complete.min()),
        maximum=float(complete.max()),
    )


def subgroups(parents, rows):
    if (
        not parents
        or len(rows) != len(parents)
        or len({p["id"] for p in parents}) != len(rows)
        or any(p["id"] != r["id"] for p, r in zip(parents, rows, strict=True))
    ):
        raise ValueError("Need one ordered inventory per parent")
    groups = {"all": list(range(len(rows))), "aliases": [], "distinct": []}
    for i, (p, row) in enumerate(zip(parents, rows, strict=True)):
        family = p["branch"]
        if family not in old.ARMS or type(p["seed"]) is not int:
            raise ValueError("Unexpected source of gear")
        groups.setdefault(family, []).append(i)
        groups.setdefault(family + "." + str(p["seed"]), []).append(i)
        groups["aliases" if task.prompt.collisions(row)[1] else "distinct"].append(i)
    return groups


def submissions(rows, submitted, earlier, pooled):
    ids = [row["id"] for row in rows]
    if (
        submitted["ids"] != ids
        or earlier["ids"] != ids
        or pooled["ids"] != ids
        or set(submitted["answers"]) != set(q.WAYS)
    ):
        raise ValueError("Different parent ordering")
    answers = earlier["answers"]
    t.deployed(answers, rows)
    limits = [len(row["pairs"]) for row in rows]
    picks = dict(answers["controls"])
    for way, label in (("shared", ""), ("unshared", "native-")):
        part = submitted["answers"][way]
        t.check_group(part["designers"], q.DESIGNERS, limits)
        t.check_group(part["testers"], q.TESTERS, [8] * len(rows))
        for key, action in part["designers"].items():
            picks[label + key] = action
    for view, label in zip(t.VIEWS, ("ordered", "reversed"), strict=True):
        for name, action in answers[view]["designers"].items():
            picks[f"{label}-{name}"] = action
    combined = {name: x["moves"] for name, x in pooled["decisions"].items()}
    t.check_group(combined, t.DESIGNERS, limits)
    picks.update({"combined-" + k: v for k, v in combined.items()})
    if picks["prior"] != picks["native-prior"]:
        raise ValueError("A fixed physical control depends on implementation")
    return picks


def by_seed(scores, name):
    if name in LEARNED:
        return np.stack([scores[f"{name}-{seed}"] for seed in t.SEEDS])
    return np.stack([scores[name]] * 3)


def effect(diff, idx):
    if not len(idx):
        return dict(drawings=0)
    z = diff[:, idx].mean(axis=0)
    values = z[:, 0]
    return dict(
        drawings=len(idx),
        mean=float(values.mean()),
        pass_change=float(z[:, 1].mean()),
        higher=int((values > 0).sum()),
        same=int((values == 0).sum()),
        lower=int((values < 0).sum()),
        seeds={str(s): float(diff[i, idx, 0].mean()) for i, s in enumerate(t.SEEDS)},
    )


def pair(scores, left, right, groups, seeds):
    delta = by_seed(scores, left) - by_seed(scores, right)
    result = {name: effect(delta, idx) for name, idx in groups.items()}
    return dict(
        **result.pop("all"),
        groups=result,
        score_range=crossed(delta[:, :, 0], seeds),
        pass_range=crossed(delta[:, :, 1], seeds),
    )


def replies(gains, submitted, attacks):
    """Pressure from each tester on the move made by its own training partner."""
    result = {}
    for way in q.WAYS:
        a = submitted["answers"][way]
        if set(attacks[way]) != set(q.TESTERS):
            raise ValueError("Missing adversary")
        result[way] = {}
        for player in q.TESTERS:
            logits = attacks[way][player]
            if logits.shape != (len(gains), 8) or not np.isfinite(logits).all():
                raise ValueError("Unexpected tester dimensions")
            name = player.replace("-tester-", "-league-")
            records = []
            for matrix, i, j, z in zip(
                gains, a["designers"][name], a["testers"][player], logits, strict=True
            ):
                d = np.exp(q.a.logsoftmax(z))
                if j != int(d.argmax()):
                    raise ValueError("Incorrect sector submission")
                v = t.bounded(matrix[i])
                pay = (v + v.min()) * 0.5
                records.append(
                    [
                        pay[j],
                        d @ pay,
                        pay.mean(),
                        pay.min(),
                        int(pay[j] == pay.min()),
                        float(d.max()),
                    ]
                )
            names = ("selected", "mixed", "uniform", "worst", "found_weakest", "peak")
            result[way][player] = dict(zip(names, np.mean(records, axis=0).tolist(), strict=True))
    return result


def outcomes(gains, picks):
    data = []
    for i, matrix in enumerate(gains):
        data.append(old.pick(matrix, {key: actions[i] for key, actions in picks.items()}))
    return {key: np.stack([x[key] for x in data]) for key in data[0]}


def scan(scores):
    summary = {name: old.averaged(block) for name, block in scores.items()}
    for name in LEARNED:
        block = by_seed(scores, name)
        summary[name] = dict(
            **old.averaged(block.mean(axis=0)),
            passes=int(block[:, :, 1].sum()),
            failed_total=int(block[:, :, 5].sum()),
            decisions=block.shape[0] * block.shape[1],
        )
    return summary


def per_parent(parents, rows, grades, picks):
    """Compact aligned grade subset. All other physical reactions are in the original release."""
    subjects = sorted(picks)
    records = []
    for j, (p, row, gains) in enumerate(zip(parents, rows, grades, strict=True)):
        chosen = [int(picks[key][j]) for key in subjects]
        active = sorted(set(chosen))
        records.append(
            dict(
                id=p["id"],
                branch=p["branch"],
                seed=p["seed"],
                moves=len(row["pairs"]),
                selected=chosen,
                measured=[[i, *gains[i].tolist()] for i in active],
            )
        )
    return dict(version="single-drawings-1", players=subjects, drawings=records)


def grade(cases, grades, submitted, earlier, pooled, attacks):
    parents, rows = zip(*cases, strict=True)
    groups = subgroups(parents, rows)
    seeds = [p["seed"] for p in parents]
    picks = submissions(rows, submitted, earlier, pooled)
    validated = [t.validate(x, len(row["pairs"])) for x, row in zip(grades, rows, strict=True)]
    if set(attacks) != set(q.WAYS):
        raise ValueError("Missing implementation")
    details = per_parent(parents, rows, validated, picks)
    result = {}
    for i, grid in enumerate(old.GRIDS):
        gains = [v[:, i * 8 : i * 8 + 8] for v in validated]
        scores = outcomes(gains, picks)
        comparisons = {a + " vs " + b: pair(scores, a, b, groups, seeds) for a, b in PAIRS}
        result[grid] = dict(
            players=scan(scores), paired=comparisons, testers=replies(gains, submitted, attacks)
        )
    return dict(
        drawings=len(rows),
        trades=sum(map(len, validated)),
        unresolved=sum(int((m[:, 0] == t.FAILED).sum()) for m in validated),
        groups={k: len(idx) for k, idx in groups.items()},
        primary=result["original"]["paired"][PRIMARY + " vs prior"],
        grids=result,
    ), details
