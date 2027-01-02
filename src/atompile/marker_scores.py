"""Retain physical and ordinal agreement and score each order on the original grid."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import marker_order as m
from .fetch import digest

p, d, t = m.p, m.d, m.prior.tasks
REPORT = Path("reports/marker-scores.json")
N = m.N
ORDERS = (*m.ORDERS, "average")


def vector(seq):
    if len(seq) != N or any(type(i) is not int or i not in range(16) for i in seq):
        raise ValueError("Each question needs one physical choice")
    return np.array(seq, dtype=np.int64)


def retention(original, actual, name, role):
    """If the labels did not move, physical identity and position are synonymous."""
    a, b = vector(original), vector(actual)
    if name not in ORDERS or role not in p.ROLES:
        raise ValueError("Unknown list or player")
    preserved = b == a
    moved = name != "average" and m.moved(name, role)
    same = int(preserved.sum())
    result = dict(
        same=same,
        changed=N - same,
        distinct=len(set(actual)),
        counts=np.bincount(b, minlength=16).tolist(),
    )
    if not moved:
        return result, None
    marker = b == 15 - a
    delta = preserved.astype(np.int64) - marker.astype(np.int64)
    kept = int(marker.sum())
    return dict(
        **result, marker=kept, neither=N - kept - same, net=same - kept, mean=(same - kept) / N
    ), delta


def sensitivity(questions, delta):
    cfg = m.settings()["primary"]
    if cfg["role"] != "designer" or cfg["policy"] != "league" or cfg["change"] != "cuts":
        raise ValueError("Changed target")
    if delta.dtype != np.int64 or delta.shape != (N,) or not np.isin(delta, [-1, 0, 1]).all():
        raise ValueError("Expected one signed value per question")
    if len(questions) != N or len(set(questions)) != N:
        raise ValueError("Missing or repeated prompt")
    groups = {q: [] for q in d.PAIRS}
    for i, prompt in enumerate(questions):
        groups[d.holes(prompt)].append(i)
    if any(len(v) != 4 for v in groups.values()) or list(groups) != sorted(groups):
        raise ValueError("Need four drawings for every pair")
    arr = delta[np.array(list(groups.values()), np.int64)]
    gen = np.random.default_rng(cfg["resample"])
    values = np.empty(cfg["draws"], np.int64)
    for start in range(0, len(values), 200):
        block = values[start : start + 200]
        picked = gen.integers(4, size=(len(block), 120, 4), dtype=np.int64)
        block[:] = arr[np.arange(120)[None, :, None], picked].sum((1, 2))
    order = np.sort(values)
    a, b = [int(order[j - 1]) for j in cfg["ranks"]]
    finding = "physical" if a > 0 else "position" if b < 0 else "unresolved"
    return dict(
        sha256=hashlib.sha256(values.astype("<i8").tobytes()).hexdigest(),
        seed=cfg["resample"],
        draws=len(values),
        ranks=cfg["ranks"],
        limits=[a, b],
        interval=[a / N, b / N],
        below=int((values < 0).sum()),
        zero=int((values == 0).sum()),
        above=int((values > 0).sum()),
        finding=finding,
    )


def performance(actions, openings, games, coverage):
    """Uniform-action regret holds the distribution of designs fixed for inspectors."""
    x = vector(actions)
    y = vector(openings)
    if (
        games.dtype != np.int64
        or games.shape != (N, 16, 16)
        or np.any(games < 0)
        or np.any(games > p.DIVISOR)
        or coverage.dtype != np.int64
        or coverage.shape != (N, 16)
        or np.any(coverage < 0)
        or np.any(coverage > 128)
        or np.any(games.sum(2) > coverage * d.SCALE)
    ):
        raise ValueError("Invalid measurements")
    row = np.arange(N)
    credits = games.sum(2)
    selected = credits[row, x]
    sampled = games[row, :, y]
    best = sampled.max(1)
    team_loss = best - sampled[row, x]
    loss = best * 16 - sampled.sum(1)
    return dict(
        credit=int(selected.sum()),
        mean=int(selected.sum()) / (N * 16 * p.DIVISOR),
        robust=int(coverage[row, x].sum()),
        optimal=int((selected == credits.max(1)).sum()),
        team_total=int(team_loss.sum()),
        team_regret=int(team_loss.sum()) / (N * p.DIVISOR),
        uniform_total=int(loss.sum()),
        uniform_regret=int(loss.sum()) / (N * 16 * p.DIVISOR),
    )


def compare(questions, answers, games, coverage):
    if set(answers) != set(ORDERS) or any(
        set(roles) != set(p.ROLES)
        or any(set(methods) != set(m.TEAMS) for methods in roles.values())
        for roles in answers.values()
    ):
        raise ValueError("Missing presentation, model or player")
    choices = {}
    rewards = {}
    primary = None
    for key in ORDERS:
        choices[key] = {}
        rewards[key] = {}
        for role in p.ROLES:
            decisions = {}
            for method in m.TEAMS:
                decisions[method], delta = retention(
                    answers["original"][role][method], answers[key][role][method], key, role
                )
                if (key, role, method) == ("cuts", "designer", "league"):
                    primary = dict(**decisions[method], resampling=sensitivity(questions, delta))
            choices[key][role] = decisions
        for method in m.TEAMS:
            rewards[key][method] = performance(
                answers[key]["designer"][method], answers[key]["inspector"][method], games, coverage
            )
    if primary is None:
        raise ValueError("Missing primary endpoint")
    return dict(primary=primary, choices=choices, payoffs=rewards)


def grade(pin, reference):
    ballot = m.locked(pin)
    spec = m.settings()["sources"]
    base = d.read(p.RESULTS, reference)
    if (
        base["votes"] != spec[str(p.PRED)]
        or base["design"] != spec[str(d.PLAN)]
        or base["challenges"] != spec[str(p.TASKS)]
        or base["fit"] != spec[str(p.FIT)]
    ):
        raise ValueError("Different original test")
    prompts = p.design(base["design"])["test"]
    rows = t.load_rows("test", base["design"], base["test"], prompts, base["votes"])
    games = t.matrix(prompts, rows)
    coverage = np.asarray(
        [[rows[w].robust.bit_count() for w in d.choices(q)] for q in prompts], np.int64
    )
    stats = compare(prompts, ballot["choices"], games, coverage)
    archived = base["panels"]["test"]
    for method, scores in stats["payoffs"]["original"].items():
        if any(archived["actors"][method][k] != scores[k] for k in ("credit", "robust", "mean")):
            raise ValueError("Different original work or coverage")
        if (
            method in p.STAGES
            and archived["inspectors"][method]["policies"][method]["total"] != scores["team_total"]
        ):
            raise ValueError("Changed original inspector regret")
    return dict(
        version="marker-scores-1",
        rules=m.PIN,
        predictions=pin,
        original=reference,
        simulation=base["test"],
        source=digest(Path(__file__)),
        **stats,
    )
