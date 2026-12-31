"""Recover new repair submissions from exact float32 scores without Torch or a simulator."""

from __future__ import annotations

import numpy as np

from . import launch_choices as old
from . import neighbor_panels as panel

a = old.a
game = panel.game
CASES = ("observed", "swapped")
FAMILIES = ("original", "corrected")
ARMS = old.ARM
SEEDS = old.SEEDS
RAW = ("base", *(f"{f}-{k}" for f in FAMILIES for k in old.PLAYERS if k != "base"))
TESTERS = tuple(f"{f}-{k}" for f in FAMILIES for k in old.TESTERS)
MODELS = (
    "base",
    *(
        f"{f}-{x}"
        for f in (*FAMILIES, "alone")
        for role in ARMS
        for x in (*[a.label(seed, role) for seed in SEEDS], role)
    ),
)
RULES = ("table", *panel.OFFSETS)
DESIGNERS = (*MODELS, *RULES)
SELECTED = ("table", "neighbors", "corrected-league")
PAIRINGS = (
    ("neighbors", "table"),
    ("corrected-league", "neighbors"),
    ("corrected-league", "original-league"),
    ("corrected-league", "corrected-direct"),
    ("corrected-league", "corrected-supervised"),
)
WIDTH = panel.DRAWS


def legal(words):
    if not words or len(set(words)) != len(words) or len(words) > WIDTH:
        raise ValueError("Use distinct drawings from one panel")
    return np.vstack([old.inputs(words[i : i + old.N]) for i in range(0, len(words), old.N)])


def controls(words, estimates, table):
    """Only the original training report and proposed drawings enter the rule."""
    if (
        estimates["rules"] != panel.PIN
        or estimates["coefficient_scale"] != panel.model.SCALE
        or set(estimates["weights"]) != set(panel.OFFSETS)
    ):
        raise ValueError("Use the declared trained estimates")
    decisions = {"table": [game.suggest(table, w) for w in words]}
    for name, offsets in panel.OFFSETS.items():
        fitted = panel.model.Prior(offsets, tuple(estimates["weights"][name]))
        z = fitted.scores(words)
        decisions[name] = z.argmax(1).tolist()
        if name == "neighbors":
            local = z
    return decisions, local


def read(data, n):
    if set(data) != set(RAW) or type(n) is not int or not 1 <= n <= WIDTH:
        raise ValueError("Missing or unexpected launch players")
    return {
        name: old.raw.values(name.partition("-")[2] if "-" in name else name, data[name], n)
        for name in RAW
    }


def decode(words, data, prior):
    """Reconstruct choices. In the diagnostic arm strip the prior only at readout."""
    cols = legal(words)
    n = len(words)
    table = read(data, n)
    if (
        prior.shape != (n, game.ACTIONS)
        or prior.dtype != np.int64
        or np.max(prior) > 20_000 * panel.model.SCALE
        or np.min(prior) < -20_000 * panel.model.SCALE
    ):
        raise ValueError("Expected quantized estimates")
    base = table["base"]
    atomic = np.take_along_axis(base[:, :64], cols, axis=1)
    fixed = 2.0 * prior / panel.model.SCALE
    decisions = {}
    testers = {}
    logp = {}
    ties = {}

    def choose(name, values):
        target = testers if name in TESTERS else decisions
        if name in logp or not np.isfinite(values).all():
            raise ValueError("Repeated name or invalid logits")
        logp[name] = a.logp(values)
        picked = values.argmax(1)
        target[name] = picked.tolist()
        ties[name] = int(((values == values.max(1, keepdims=True)).sum(1) > 1).sum())
        if (
            name.startswith("corrected-")
            and name not in TESTERS
            and np.any(prior.max(1) - prior[np.arange(n), picked] > panel.model.SCALE)
        ):
            raise ValueError("A correction reversed more than one predicted start")

    choose("base", atomic)
    for name in TESTERS:
        choose(name, old.difference(table[name], base[:, 64:]))
    for role in ARMS:
        labels = [a.label(seed, role) for seed in SEEDS]
        for key in labels:
            for family in FAMILIES:
                name = f"{family}-{key}"
                act = np.take_along_axis(table[name], cols, axis=1)
                value = old.difference(act, atomic).astype(np.float64)
                if family == "corrected":
                    residual = np.tanh(value)
                    choose(f"alone-{key}", residual)
                    value = fixed + residual
                choose(name, value)
        for family in (*FAMILIES, "alone"):
            mixture = np.stack([logp[f"{family}-{k}"] for k in labels]).mean(0)
            choose(f"{family}-{role}", mixture)
    if set(decisions) != set(MODELS) or set(testers) != set(TESTERS):
        raise ValueError("Different submission roster")
    return dict(
        actions=decisions, testers=testers, ties=ties, logits=sum(x.size for x in table.values())
    ), logp


def propose(words, estimates, table, data):
    if len(words) != WIDTH or set(data) != set(CASES):
        raise ValueError("Expected two complete panels")
    controls_by_name, prior = controls(words, estimates, table)
    records = {}
    logp = {}
    for mode in CASES:
        records[mode], logp[mode] = decode(words, data[mode], prior)
    return dict(
        controls=controls_by_name,
        local=game.stamp(prior.tolist()),
        cases=records,
        logits=sum(case["logits"] for case in records.values()),
    ), logp


def verify(note, words, estimates, table, data):
    picks, logp = propose(words, estimates, table, data)
    if (
        game.stamp(note["picks"]) != game.stamp(picks)
        or note["rules"] != panel.PIN
        or note["questions"] != WIDTH
        or note["payload"] != game.stamp(data)
        or note["words"] != game.stamp(words)
    ):
        raise ValueError("Different choices, drawing order or raw scores")
    return logp


def choices(picks, case="observed"):
    if case not in CASES:
        raise ValueError("Unknown feedback source")
    decisions = {**picks["controls"], **picks["cases"][case]["actions"]}
    if set(decisions) != set(DESIGNERS) or any(
        len(row) != WIDTH or any(type(i) is not int or i not in range(game.ACTIONS) for i in row)
        for row in decisions.values()
    ):
        raise ValueError("Wrong number or type of submitted moves")
    return decisions
