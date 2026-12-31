"""Hold one test condition fixed and count failures exposed on the same proposals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import protected_choices as play
from . import protected_results as grade
from .fetch import digest

p, g, s = play.p, play.g, play.s
CONDITION = 5
RULE = Path("configs/one-challenge.json")
PIN = "6b46683516cca63767a85b7092e8241e9ffea3059ec222b1f7363069dcb26b27"
FIT = Path("reports/one-challenge-fit.json")
PICKS = Path("reports/one-challenge-choices.json")
TAPE = PICKS.with_name(PICKS.name + ".gz")
OUT = Path("reports/one-challenge.json")
COMPARE = (("league", "fixed"), ("fixed", "uniform"))
SEEDS = play.SEEDS


def settings():
    if RULE.is_symlink() or digest(RULE) != PIN:
        raise ValueError("Changed one-challenge protocol")
    cfg = json.loads(RULE.read_bytes())
    if (
        cfg["condition"] != CONDITION
        or cfg["label"] != g.CONDITIONS[CONDITION]
        or tuple(cfg["seeds"]) != tuple(SEEDS)
        or cfg["training"] != p.TRAIN
        or cfg["population"] != p.N
        or tuple(map(tuple, cfg["comparisons"])) != COMPARE
        or cfg["batch"] != p.GROUP
        or cfg["epochs"] != 6
        or cfg["bootstrap"] != p.SAMPLING
    ):
        raise ValueError("Different experiment or control")
    for name, sha in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != sha:
            raise ValueError("Different input " + name)
    return cfg


def fixed(payoff):
    if (
        payoff.ndim != 3
        or not 0 < len(payoff) <= p.TRAIN
        or payoff.shape[1:] != (g.ACTIONS, 8)
        or payoff.dtype != np.int64
        or not np.isin(payoff, [-4, 0, 8]).all()
        or np.any((payoff == 8).any(2) != (payoff == 8).all(2))
    ):
        raise ValueError("Expected strict wins and condition penalties")
    return np.repeat(payoff[:, :, CONDITION : CONDITION + 1], 8, axis=2)


def catches(lost):
    return np.asarray([bool(lost & k) for k in s.TYPES], dtype=bool)


def exposure(fail, probabilities):
    if (
        not 0 < len(fail) <= p.N
        or fail.dtype != bool
        or fail.shape != (len(fail), 8)
        or probabilities.dtype != np.float64
        or probabilities.shape != fail.shape
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(1), 1, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("Expect one distribution and eight failure flags per draft")
    mass = probabilities.mean(0)
    adaptive = float((fail * probabilities).sum(1).mean())
    pooled = float((fail * mass).sum(1).mean())
    return dict(
        frequency=fail.sum(0).tolist(),
        most_frequent=int(fail.sum(0).argmax()),
        learned=adaptive,
        pooled=pooled,
        conditional_difference=adaptive - pooled,
        fixed=float(fail[:, CONDITION].mean()),
        uniform=float(fail.mean()),
        possible=float(fail.any(1).mean()),
        mean_distribution=mass.tolist(),
        first_choice=np.bincount(probabilities.argmax(1), minlength=8).tolist(),
    )


def distribution(data):
    rows = play.unpack(data)
    qs = []
    for seed in SEEDS:
        delta = play.m.old.difference(rows[f"new-tester-{seed}"], rows["base"][:, 64:])
        qs.append(np.exp(play.m.a.logp(delta.astype(float))))
    return np.stack(qs).mean(0)


def ensemble(words, base, designers, prior):
    if set(designers) != set(SEEDS) or len(words) != len(prior):
        raise ValueError("Missing players or estimates")
    cols = play.m.legal(words)
    frozen = np.take_along_axis(base[:, :64], cols, axis=1)
    votes = []
    for seed in SEEDS:
        legal = np.take_along_axis(designers[seed], cols, axis=1)
        change = play.m.old.difference(legal, frozen)
        z, _ = play.c.correction(change, prior, True)
        votes.append(z)
    return np.mean(votes, axis=0).argmax(1).tolist()


def summary(initial, rows, choices, distribution):
    if (
        set(choices) != {"fixed", "uniform", "league"}
        or len(initial) != p.N
        or len(rows) != p.N
        or any(len(a) != p.N for a in choices.values())
        or any(type(i) is not int or not 0 <= i < g.ACTIONS for a in choices.values() for i in a)
    ):
        raise ValueError("Need all three policy choices")
    results = {k: [] for k in choices}
    failures = []
    for j, (source, options) in enumerate(zip(initial, rows, strict=True)):
        if len(source) != 1 or len(options) != g.ACTIONS:
            raise ValueError("One draft and all its possible edits")
        board = source[0].passed
        for k, actions in choices.items():
            other = options[actions[j]].passed
            results[k].append(p.compare(board, other))
            if k == "league":
                failures.append(catches(board & ~other))
    contrasts = grade.contrasts(results, COMPARE)
    for a, b in COMPARE:
        contrasts[grade.delta_name(a, b)]["same_action"] = sum(
            i == j for i, j in zip(choices[a], choices[b], strict=True)
        )
    return dict(
        policies={k: grade.summary(v) for k, v in results.items()},
        contrasts=contrasts,
        risk=exposure(np.stack(failures), distribution),
        scorer=digest(Path(__file__)),
        study=PIN,
        version="one-challenge-1",
    )
