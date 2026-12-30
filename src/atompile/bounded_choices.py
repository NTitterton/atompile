"""Nominate trades from frozen logits, with no access to the new gains."""

from __future__ import annotations

import numpy as np

from . import bounded_chains as b
from . import single_choices as q

task = b.game
a, api, t = q.a, q.api, q.t
VIEWS, WAYS = q.VIEWS, q.WAYS
ARMS = t.ARMS
KINDS = ("guided", "post", "bounded")
DESIGNERS = (
    "base",
    "prior",
    *(f"{kind}-{role}-{s}" for kind in KINDS for s in b.SEEDS for role in ARMS[:3]),
)
TESTERS = tuple(f"{kind}-tester-{s}" for kind in ("guided", "bounded") for s in b.SEEDS)


def translate(key):
    """The original scorer has two adapter slots. The first now loads the bounded player."""
    if key not in q.READS:
        raise ValueError("Unknown score key")
    return key.replace("isolated-", "bounded-")


READS = {translate(k): v for k, v in q.READS.items()}


def standard(values):
    if set(values) != set(READS):
        raise ValueError("Wrong player roster")
    return {k: values[translate(k)] for k in q.READS}


def encode(values, n):
    return {translate(k): v for k, v in q.encode(standard(values), n).items()}


def decode(values, n):
    return {translate(k): v for k, v in q.decode(standard(values), n).items()}


def policies(panel, values):
    base = values["base"]
    design = dict(base=(base[:, 0] - base[:, 1]).astype(np.float64), prior=panel.fixed())
    test = {name: a.test_logits(values[name], values["sectors"]) for name in TESTERS}
    for key in DESIGNERS[2:]:
        branch = key.split("-")[0]
        scores = values[key.replace("post-", "guided-")]
        design[key] = (
            task.policy(panel, "guided", scores, base)
            if branch == "guided"
            else b.policy(panel, scores, base)
        )
    return design, test


def estimate(row):
    b.geometry(row)
    net = [row["chains"][j][-1] - row["chains"][i][-1] for i, j in row["pairs"]]
    return int(np.argmax(net))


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
    if not rows or len(rows) > 96 or set(raw) != set(WAYS):
        raise ValueError("Need two complete implementations")
    panels = {v: b.catalog(rows, order=v) for v in VIEWS}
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
        estimate=[estimate(r) for r in rows],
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
