"""Measure the effect of averaging over partners at a stated inference budget."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import compact_scores as previous
from . import partner_choices as q
from .fetch import digest

N, p, s, d = q.N, q.p, q.s, q.d
UNIT = previous.UNIT
FULL = 16 * UNIT
old = previous.old


def interval(questions, delta, cfg):
    """Differences are in sixteenths of a work-credit unit. Keep the draw paired."""
    if (
        delta.shape != (N,)
        or delta.dtype != np.int64
        or (delta > FULL).any()
        or (delta < -FULL).any()
        or len(set(questions)) != N
        or [d.holes(k) for k in questions] != [k for k in d.PAIRS for _ in range(4)]
        or cfg["draws"] != 20000
        or cfg["seed"] != 270102907
        or cfg["ranks"] != [500, 19501]
    ):
        raise ValueError("Expected the registered sample of four drawings per site pair")
    rng = np.random.default_rng(cfg["seed"])
    result = np.empty(cfg["draws"], np.int64)
    for batch in np.split(result, 80):
        ix = rng.integers(4, size=(len(batch), len(d.PAIRS), 4), dtype=np.int64)
        batch[:] = delta[4 * np.arange(len(d.PAIRS))[None, :, None] + ix].sum((1, 2))
    sorted_totals = np.sort(result)
    limits = [int(sorted_totals[k - 1]) for k in cfg["ranks"]]
    total = int(delta.sum())
    return dict(
        seed=cfg["seed"],
        draws=len(result),
        ranks=cfg["ranks"],
        divisor=FULL * N,
        net=total,
        mean=total / (FULL * N),
        limits=limits,
        interval=[v / (FULL * N) for v in limits],
        higher=int((delta > 0).sum()),
        lower=int((delta < 0).sum()),
        equal=int((delta == 0).sum()),
        sha256=hashlib.sha256(result.astype("<i8").tobytes()).hexdigest(),
        benefit=total > 0 and limits[0] > 0,
    )


def by_budget(records):
    if set(records) != set(map(str, q.BUDGETS)):
        raise ValueError("Missing inference budget")
    out = {}
    for size in q.BUDGETS:
        values = records[str(size)]["winners"]
        if len(values) != 16 // size:
            raise ValueError("Different number of blocks")
        out[size] = np.stack([old.original.vector(v) for v in values])
    return out


def assignment(team, credit, counts, loss):
    if credit.shape != (N, 16) or counts.shape != (N, 16) or loss.shape != (N, 16):
        raise ValueError("Missing score, coverage or inspector data")
    ix = np.arange(N)
    scores = {}
    weighted = {}
    starts = {}
    design = by_budget(team["designer"])
    inspect = by_budget(team["inspector"])
    for size in q.BUDGETS:
        actions = design[size]
        openings = inspect[size]
        reward = credit[ix, actions]
        n = counts[ix, actions]
        found = loss[ix, openings]
        weighted[size] = size * reward.sum(axis=0)
        starts[size] = size * n.sum(axis=0)
        scores[str(size)] = dict(
            prompts_per_question=size,
            blocks=len(actions),
            credit=int(reward.sum()),
            mean=int(reward.sum()) / (reward.size * UNIT),
            passes=int(n.sum()),
            expected_robust=int(n.sum()) / len(actions),
            best=int((reward == credit.max(1)).sum()),
            best_fraction=int((reward == credit.max(1)).sum()) / reward.size,
            regret=int(found.sum()),
            exposed=int(found.sum()) / (found.size * p.DIVISOR),
        )
    return scores, weighted[16] - weighted[1], starts[16] - starts[1]


def analyze(choices, games, counts):
    if (
        set(choices) != set(p.ROLES)
        or any(set(choices[k]) != set(q.ARMS) for k in p.ROLES)
        or games.shape != (N, 16, 16)
        or games.dtype != np.int64
        or (games < 0).any()
        or (games > p.DIVISOR).any()
        or counts.shape != (N, 16)
        or counts.dtype != np.int64
        or (counts < 0).any()
        or (counts > 128).any()
        or (games.sum(2) > counts * d.SCALE).any()
    ):
        raise ValueError("Incomplete or invalid evaluation panel")
    answers = by_budget(choices["designer"]["league"]["budgets"])[16][0]
    loss = games.max(1) - games[np.arange(N), answers]
    teams = {}
    primary = None
    for key in q.ARMS:
        budgets = {k: choices[k][key]["budgets"] for k in p.ROLES}
        details, change, launches = assignment(budgets, games.sum(2), counts, loss)
        if key == "league":
            primary = change
        teams[key] = dict(
            by_cost=details,
            increase=int(change.sum()) / (N * FULL),
            additional_starts=int(launches.sum()) / 16,
        )
    return teams, primary


def grade(pin, reference):
    cfg = q.settings()
    doc = q.locked(pin)
    compact = d.read(q.old.SCORES, reference)
    if d.encode(compact) != d.encode(previous.grade(doc["reference"])):
        raise ValueError("Different compact control")
    controls = q.old.settings(grading=True)["grading"]
    source = controls[str(s.GEARS)]
    first = controls[str(s.original.PRED)]
    ballots = old.voting.locked(first)
    _, forms, rows = old.read(source, first, ballots)
    if ballots["plan"] != doc["plan"]:
        raise ValueError("Different physical drawings")
    games = s.task.matrix(forms, rows)
    counts = np.asarray(
        [[rows[word].robust.bit_count() for word in d.choices(x)] for x in forms], np.int64
    )
    choices = doc["choices"]
    teams, paired = analyze(choices, games, counts)
    for index, view in q.ENDS.items():
        for key in q.ARMS:
            a, b = (choices[role][key]["budgets"]["1"]["winners"][index] for role in p.ROLES)
            earlier = compact["compact"]["views"][view][key]
            if d.encode(earlier) != d.encode(old.original.performance(a, b, games, counts)):
                raise ValueError("Original score changed")
    primary = interval(forms, paired, cfg["primary"])
    if primary["mean"] != teams["league"]["increase"]:
        raise ValueError("Inconsistent effect")
    return dict(
        version=q.VERSION,
        protocol=q.PIN,
        reader=digest(Path(__file__)),
        choices=pin,
        control=reference,
        plan=doc["plan"],
        simulation=source,
        primary=primary,
        paired=paired.tolist(),
        teams=teams,
        baselines=compact["compact"]["controls"],
    )
