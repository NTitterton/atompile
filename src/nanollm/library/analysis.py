"""Paired whole-assembly comparisons and exact uniform expectations."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

LABELS = ("nominal", "misaligned", "overload", "reverse")
ARMS = (
    "original",
    "adjusted",
    "restricted",
    "supervised",
    "self_play",
    "recommended",
    "fixed",
    "center",
    "uniform",
    "oracle",
)


def action_weights(action, utility, n):
    count = len(utility)
    if count < n or not 0 <= min(action.values()) <= max(action.values()) < count:
        raise ValueError("Test decisions disagree with the table")
    ids = dict(action, oracle=int(np.argmax(utility[:n])))
    if set(ids) != set(ARMS) - {"uniform"} or any(
        t >= n for k, t in ids.items() if k not in {"original", "adjusted"}
    ):
        raise ValueError("Unexpected method or index")
    weights = np.eye(count, dtype=float)
    return {**{k: weights[i] for k, i in ids.items()}, "uniform": (np.arange(count) < n) / n}


def metrics(trial):
    outcomes = trial["outcomes"]
    if len(outcomes) != len(LABELS):
        raise ValueError("Four challenge results required")
    by_case = {k: int(y["admissible"]) for k, y in zip(LABELS, outcomes, strict=True)}
    passes = sum(by_case.values())
    return dict(
        score=trial["utility"],
        pass_rate=passes / len(outcomes),
        pass_count=passes,
        all_pass=int(passes == len(outcomes)),
        accurate=sum(y["accurate"] for y in outcomes),
        completed=sum(y["status"] == "completed" for y in outcomes),
        delivered_credit=sum(y["delivery_fraction"] if y["admissible"] else 0.0 for y in outcomes)
        / len(outcomes),
        edited=int(any(trial["program"][:2])),
        **by_case,
    )


def rewards(row, selected, n):
    choices = [metrics(a) for a in row["attempts"]]
    fields = list(choices[0])
    x = np.array([[v[k] for k in fields] for v in choices])
    if not np.isfinite(x).all():
        raise ValueError("Missing measurements")
    weights = action_weights(selected, x[:, 0], n)
    return {k: dict(zip(fields, (weights[k] @ x).tolist(), strict=True)) for k in ARMS}


def samples(cfg, requests):
    """Paired bootstrap within each ordered mesh, signed load and pitch time."""
    groups = defaultdict(list)
    for i, r in enumerate(requests):
        groups[(r.window.pair, r.load, r.pitch)].append(i)
    count = cfg["test"]["per_cell"]
    if not groups or any(len(v) != count for v in groups.values()):
        raise ValueError("Unbalanced bootstrap cells")
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    n = cfg["bootstrap"]["draws"]
    return np.concatenate([rng.choice(v, size=(n, count)) for v in groups.values()], axis=1)


def contrast(a, b, sample, quantiles):
    delta = a - b
    if (
        delta.ndim != 1
        or not len(delta)
        or not np.isfinite(delta).all()
        or sample.shape[1] != len(delta)
    ):
        raise ValueError("Paired comparisons require complete finite data")
    boot = delta[sample].mean(axis=1)
    return dict(
        difference=float(delta.mean()),
        interval=np.quantile(boot, quantiles).tolist(),
        wins=int(np.sum(delta > 1e-12)),
        losses=int(np.sum(delta < -1e-12)),
        ties=int(np.sum(np.abs(delta) <= 1e-12)),
    )


def common(left, right, rows):
    a, b = [], []
    for r, indices in rows:
        arms = action_weights(indices, [t["utility"] for t in r["attempts"]], r["library_size"])
        x, y = [r["attempts"][int(np.argmax(arms[k]))]["outcomes"] for k in (left, right)]
        for v, w in zip(x, y, strict=True):
            if v["admissible"] and w["admissible"]:
                a.append(v)
                b.append(w)
    fields = ("delivery_fraction", "peak_reaction_nn", "peak_phase_teeth")
    return dict(
        conditions=len(a),
        **{
            field: [float(np.mean([z[field] for z in g])) for g in (a, b)] if a else None
            for field in fields
        },
    )


def describe(cfg, requests, rows, actions):
    n = len(requests)
    if len(actions) != n or len(rows) != n:
        raise ValueError("Incomplete test panel")
    trials = [rewards(r, a, cfg["size"]) for r, a in zip(rows, actions, strict=True)]
    vectors = {k: {f: np.array([r[k][f] for r in trials]) for f in trials[0][k]} for k in ARMS}
    totals = {}
    for k, v in vectors.items():
        totals[k] = {
            f: float(x.mean())
            if f in {"score", "pass_rate", "delivered_credit"}
            else float(x.sum())
            if k == "uniform"
            else int(x.sum())
            for f, x in v.items()
        }
        if k not in ("uniform", "oracle"):
            slots = [(req.window.pair, a[k]) for req, a in zip(requests, actions, strict=True)]
            totals[k]["different_from_restricted"] = sum(a[k] != a["restricted"] for a in actions)
            if k not in ("original", "adjusted"):
                totals[k]["distinct_mesh_entries"] = len(set(slots))
    draw = samples(cfg, requests)
    comparisons = {}
    for left, right in cfg["contrasts"]:
        key = left + "-" + right
        compared = {
            field: contrast(
                vectors[left][field], vectors[right][field], draw, cfg["bootstrap"]["interval"]
            )
            for field in ("score", "pass_rate", "all_pass", "delivered_credit")
        }
        if "uniform" not in (left, right):
            compared["common_pass"] = common(
                left,
                right,
                [
                    (dict(**r, library_size=cfg["size"]), a)
                    for r, a in zip(rows, actions, strict=True)
                ],
            )
        comparisons[key] = compared
    return dict(requests=n, conditions=n * len(LABELS), methods=totals, comparisons=comparisons)


def report(cfg, prior, records, rows, decisions):
    groups = dict(familiar=prior["training_pairs"], reversed=prior["transfer_pairs"])
    result = {}
    for key, pairs in groups.items():
        ids = [i for i, r in enumerate(records) if r.request.window.pair in pairs]
        result[key] = describe(
            cfg,
            [records[i].request for i in ids],
            [rows[i] for i in ids],
            [decisions[i]["actions"] for i in ids],
        )
    by_mesh = {}
    for k in prior["training_pairs"] + prior["transfer_pairs"]:
        ids = [i for i, r in enumerate(records) if r.request.window.pair == k]
        study = describe(
            dict(cfg, contrasts=[]),
            [records[i].request for i in ids],
            [rows[i] for i in ids],
            [decisions[i]["actions"] for i in ids],
        )
        by_mesh[k] = study["methods"]
    return dict(**result, by_mesh=by_mesh)
