"""Turn independently scored endpoints into legal trades, without any spring outcomes."""

from __future__ import annotations

import numpy as np

from . import single_chains as task

a, api = task.previous, task.a
t = a.t
WAYS = ("shared", "unshared")
VIEWS = ("original", "reverse", "interleave")
ROLES = {
    f"{branch}-{arm}-{seed}": (branch, arm, seed)
    for branch in task.BRANCHES
    for seed in t.SEEDS
    for arm in t.ARMS
}
READS = {
    "base": 2,
    "sectors": 8,
    **{key: 8 if role == "tester" else 2 for key, (_, role, _) in ROLES.items()},
}
DESIGNERS = ("base", "prior", *(key for key, (_, arm, _) in ROLES.items() if arm != "tester"))
TESTERS = tuple(key for key, (_, arm, _) in ROLES.items() if arm == "tester")


def check(x, n, name):
    if (
        name not in READS
        or x.shape != (n, READS[name])
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected one row of finite float32 logits per distinct code")


def encode(raw, n):
    if not 1 <= n <= task.SHAPE["test"][2] or set(raw) != set(READS):
        raise ValueError("Wrong prediction inventory")
    for name, x in raw.items():
        check(x, n, name)
    return {k: raw[k].tolist() for k in READS}


def decode(raw, n):
    if not 1 <= n <= task.SHAPE["test"][2] or set(raw) != set(READS):
        raise ValueError("Wrong player set")
    values = {}
    for key, size in READS.items():
        rows = raw[key]
        if (
            not isinstance(rows, list)
            or len(rows) != n
            or any(
                not isinstance(row, list)
                or len(row) != size
                or any(type(v) is not float for v in row)
                for row in rows
            )
        ):
            raise ValueError("Malformed logit row")
        with np.errstate(over="ignore"):
            values[key] = np.array(rows, dtype=np.float32)
        check(values[key], n, key)
        if not np.array_equal(values[key].astype(np.float64), rows):
            raise ValueError("Rounding would change a score")
    return values


def policies(panel, values):
    base = values["base"]
    design = {"base": (base[:, 0] - base[:, 1]).astype(np.float64), "prior": panel.fixed()}
    test = {}
    for name, (branch, arm, _) in ROLES.items():
        if arm == "tester":
            test[name] = a.test_logits(values[name], values["sectors"])
        else:
            design[name] = task.policy(panel, branch, values[name], base)
    return design, test


def decide(rows, panels, values):
    """Present a descriptor many times but always restore physical order before voting."""
    panel = panels["original"]
    design, test = policies(panel, values)
    projections, attacks = {}, {}
    for view in VIEWS:
        alt = panels[view]
        if alt.labels != panel.labels:
            raise ValueError("Dictionary changed with list order")
        for name, z in design.items():
            restored = task.back(rows, alt.project(z), view)
            if not np.array_equal(projections.setdefault(name, restored), restored):
                raise ValueError("Order changed physical endpoint scores")
        for name, z in test.items():
            mean = alt.adversary(z)
            if not np.array_equal(attacks.setdefault(name, mean), mean):
                raise ValueError("Order changed tester scores")
    moves, weak, ties = {}, {}, {}
    for name, matrix in projections.items():
        scores = [a.logits(r, v) for r, v in zip(rows, matrix, strict=True)]
        ties[name] = sum(int((v == v.max()).sum() > 1) for v in scores)
        moves[name] = [int(v.argmax()) for v in scores]
    for name, matrix in attacks.items():
        ties[name] = int(((matrix == matrix.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum())
        weak[name] = matrix.argmax(axis=1).tolist()
    t.check_group(moves, DESIGNERS, [len(r["pairs"]) for r in rows])
    t.check_group(weak, TESTERS, [8] * len(rows))
    return dict(designers=moves, testers=weak, tied=ties), attacks, design


def compare(rows, raw):
    """Compare all physical decisions, including those on a BF16 rounding boundary."""
    if not rows or len(rows) > 440 or set(raw) != set(WAYS):
        raise ValueError("Need two complete implementations")
    panels = {v: task.catalog(rows, order=v) for v in VIEWS}
    labels = panels["original"].labels
    n = len(labels)
    matrices = {way: decode(raw[way], n) for way in WAYS}
    results = {way: decide(rows, panels, matrices[way]) for way in WAYS}
    first, other = WAYS
    differences = {}
    for k in READS:
        left, right = (matrices[way][k].astype(np.float64) for way in WAYS)
        delta = np.abs(left - right)
        differences[k] = dict(
            changed=int(np.count_nonzero(delta)),
            size=delta.size,
            maximum=float(delta.max()),
            absolute_mean=float(delta.mean()),
            different_top=int((left.argmax(1) != right.argmax(1)).sum()),
        )
    decisions = {way: results[way][0] for way in WAYS}
    changed = {}
    for role, names in (("designers", DESIGNERS), ("testers", TESTERS)):
        for name in names:
            j = 1 if role == "testers" else 2
            scores = [results[way][j][name] for way in WAYS]
            x, y = (np.array(decisions[way][role][name], dtype=np.int64) for way in WAYS)
            changed[name] = dict(
                different=int(np.count_nonzero(x != y)),
                maximum=float(np.abs(scores[0] - scores[1]).max()),
            )
    if changed["prior"]["different"] or changed["prior"]["maximum"]:
        raise ValueError("A fixed score depended on model logits")
    count = n * sum(READS.values())
    receipt = dict(
        ids=[r["id"] for r in rows],
        distinct=n,
        labels=api.fingerprint(list(labels)),
        orders=list(VIEWS),
        per_method=count,
        readouts=2 * count,
        answers=decisions,
        logit_differences=differences,
        policy_differences=changed,
    )
    return receipt, {way: results[way][1] for way in WAYS}


def verify(rows, raw, record):
    receipt, attacks = compare(rows, raw)
    if any(api.canonical(record[k]) != api.canonical(v) for k, v in receipt.items()):
        raise ValueError("Recorded choices do not follow from the logits")
    return attacks
