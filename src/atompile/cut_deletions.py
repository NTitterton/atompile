"""Combine independent removal logits without showing one cut to another."""

from __future__ import annotations

import math

import numpy as np

from . import four_cuts as trial

roles = trial.policies
ARMS = trial.PLAYERS[:3]
TRAINED = {f"bounded-{arm}-{seed}": ("bounded", arm, seed) for seed in roles.SEEDS for arm in ARMS}
READS = ("base", *TRAINED)


def decode(data, n):
    if set(data) != set(READS) or type(n) is not int or not 1 <= n <= trial.COUNT:
        raise ValueError("Expected the base and all three seeds in each arm")
    result = {}
    for key in READS:
        x = data[key]
        if (
            not isinstance(x, list)
            or len(x) != n
            or any(
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(v) is not float or not math.isfinite(v) or abs(v) > 1e6 for v in pair)
                for pair in x
            )
        ):
            raise ValueError("Expected two finite logits per code")
        mat = np.array(x, np.float32)
        if mat.tolist() != x:
            raise ValueError("Logits changed precision")
        result[key] = mat
    return result


def combine(features, data):
    index = trial.panel(features["chains"])
    if list(index.labels) != features["labels"]:
        raise ValueError("Changed physical coding")
    logits = decode(data, len(index.labels))
    frozen = logits["base"]
    labels = index.index[0, : trial.COUNT]
    losses = np.asarray(features["loss_ppm"], np.float64)
    if losses.shape != (trial.COUNT,) or not np.isfinite(losses).all() or np.min(losses) < 0:
        raise ValueError("Invalid removal cost")
    scores = {
        "base": (frozen[:, 0] - frozen[:, 1]).astype(np.float64)[labels],
        "prior": index.fixed()[labels],
        "unrounded": -losses,
    }
    individual = {}
    for arm in ARMS:
        group = []
        for seed in roles.SEEDS:
            name = f"bounded-{arm}-{seed}"
            individual[name] = roles.policy(index, logits[name], frozen)[labels]
            group.append(individual[name])
        scores[arm] = np.mean(np.stack(group), axis=0, dtype=np.float64)
    if set(scores) != set(trial.PLAYERS) - {"springs"} or set(individual) != set(TRAINED):
        raise ValueError("Unknown strategy")
    return scores, individual


def decisions(plan, data):
    scores, individual = combine(plan["features"], data)
    choices = {}
    seeds = {}
    for name in trial.GROUPS:
        panel = plan["drawings"][name]
        choices[name] = {
            k: trial.winner(panel, None if k == "springs" else scores[k]) for k in trial.PLAYERS
        }
        seeds[name] = {k: trial.winner(panel, z) for k, z in individual.items()}
    return dict(
        predictions=choices,
        individual=seeds,
        scores={k: v.tolist() for k, v in scores.items()},
    )


def nominated(plan, choices):
    """A seed's choice is diagnostic. Measure only one nomination per method."""
    if set(choices) != set(trial.GROUPS):
        raise ValueError("Missing mass")
    jobs = {}
    for name, players in choices.items():
        if set(players) != set(trial.PLAYERS):
            raise ValueError("Missing method")
        rows = plan["drawings"][name]
        physical = {tuple(r["paths"]): r for r in rows if r["status"] == "eligible"}
        for player, choice in players.items():
            if not physical and choice is None:
                continue
            if choice is None:
                raise ValueError("Skipped eligible machine")
            indices = tuple(choice["paths"])
            if (
                indices not in physical
                or physical[indices]["carbon_sha256"] != choice["carbon_sha256"]
            ):
                raise ValueError("Unknown nomination")
            key = name + "-" + "-".join(f"{i:02d}" for i in indices)
            row = jobs.setdefault(key, dict(group=name, paths=list(indices), players=[]))
            row["players"].append(player)
    for row in jobs.values():
        row["players"].sort()
    return dict(sorted(jobs.items()))
