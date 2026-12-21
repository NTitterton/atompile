"""Seven choices with no repeated full-turn simulations for each reserved request."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import resources

from . import turn_arrays as ta
from . import turn_exam as exam
from . import turn_models as models

MENU = resources.SNAPSHOTS.with_name("disjoint-menu.json")
PIN = "6dba20236f4d1a9a2f222cb58b04467a077f9e2da6f380f0b1b7b5715a0c4d34"
WIDTH = 7


def questions():
    rows = [q for q in exam.questions() if q["cohort"] == "reserved"]
    raw = MENU.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Unexpected disjoint placement menu")
    choices = json.loads(raw)["moves"]
    if set(choices) != {r["id"] for r in rows}:
        raise ValueError("Wrong set of reserved requests")
    result = [dict(r, codes=choices[r["id"]]) for r in rows]
    mask(result)
    return result


def mask(rows):
    """Return the admitted columns in the original action coordinates."""
    yes = np.zeros((len(rows), ta.N), dtype=bool)
    for i, row in enumerate(rows):
        keys = [ta.CODES.index(c) for c in row["codes"]]
        if len(keys) != WIDTH or sorted(set(keys)) != keys:
            raise ValueError("Expected seven different codes in menu order")
        yes[i, keys] = True
    return yes


def select(scores, allowed):
    p = np.asarray(scores, dtype=np.float64)
    if (
        p.ndim != 2
        or p.shape[1] != ta.N
        or allowed.shape != p.shape
        or allowed.dtype != bool
        or not allowed.any(-1).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Expected finite scores and at least one legal placement per request")
    return np.where(allowed, p.round(10), -np.inf).argmax(-1)


def parse(raw, rows):
    idx = exam.parse(raw, rows)
    if not mask(rows)[np.arange(len(rows)), idx].all():
        raise ValueError("A placement was outside the seven allowed codes for its request")
    return idx


def decisions(rows, policy=None):
    allowed = mask(rows)
    cols = (
        allowed.argmax(-1)
        if policy is None
        else select(models.load(policy).predict([r["prompt"] for r in rows]), allowed)
    )
    return {r["id"]: ta.CODES[i] for r, i in zip(rows, cols, strict=True)}


def write(path, policy=None, *, prompts=False):
    rows = questions()
    if prompts:
        content = "".join(
            json.dumps({k: r[k] for k in ("id", "prompt", "codes")}, ensure_ascii=False) + "\n"
            for r in rows
        )
    else:
        content = json.dumps(decisions(rows, policy), indent=2, allow_nan=False) + "\n"
        parse(content, rows)
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        f.write(content)


def subset(measured, panel):
    """Project onto the reserved requests while retaining the 75-way code coordinates."""
    members = {q["id"]: i for i, q in enumerate(measured.questions)}
    if measured.delivery.shape[-1] != 4 or not set(r["id"] for r in panel) <= set(members):
        raise ValueError("Expected the full cycle tests")
    idx = np.asarray([members[q["id"]] for q in panel])
    if any(
        q["cohort"] != "reserved"
        or measured.questions[i] != {k: v for k, v in q.items() if k != "codes"}
        for i, q in zip(idx, panel, strict=True)
    ):
        raise ValueError("Wrong set of test requests")
    return ta.Game(tuple(panel), measured.delivery[idx], measured.passed[idx])


def compare(game, left, right, *, interval=exam.INTERVAL):
    allowed = mask(game.questions)
    p = exam.tm.Panel.create(game, interval)
    for pick in (left, right):
        if not allowed[exam.tm.choices(game, pick)].all():
            raise ValueError("Invalid placement for this menu")
    _, x = p.outcome(left)
    _, y = p.outcome(right)
    reward = ta.duel(x, y)
    return dict(
        conditions=list(ta.CASES),
        interval=interval,
        reserved=dict(
            candidate=p.summary(left),
            opponent=p.summary(right),
            difference=p.compare(left, right),
            matches=dict(
                wins=int((reward > 0).sum()),
                ties=int((reward == 0).sum()),
                losses=int((reward < 0).sum()),
                mean_reward=float(reward.mean()),
            ),
            attainable=exam.tm.baseline(game, allowed=allowed),
        ),
    )
