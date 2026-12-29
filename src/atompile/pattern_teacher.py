"""Exact mean-cost demonstration policy and pre-test controls for Whole Pattern."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import pattern_costs as c

game = c.game
RULES = (*game.NOMINAL, "nearest", "mode", "register-mode", "register-optimum")
AFTER = ("uniform", "period-four", "hindsight")


def solve(panel, blocked, reverse=False):
    terms = panel.sums()
    windows = c.windows(terms)
    output = []
    aggregate = []
    for i in range(game.BANDS[panel.part]):
        losses = c.summed(terms, i)
        answer = c.optimum(losses, blocked, reverse=reverse)
        word = answer["word"]
        # A third route evaluates the chosen pattern directly on all 256 ungrouped angles.
        entries = c.at_band(panel, word, i, blocked)
        reduced = c.band(windows, i)[:, np.arange(16), c.selected(word)].sum(1)
        if (
            sum(entries["cost"]) != answer["cost"]
            or entries["cost"] != reduced.tolist()
            or entries["illegal"]
        ):
            raise ValueError("Unverified pattern cost")
        output.append(
            dict(**answer, missed=sum(entries["missed"]), clipped=sum(entries["clipped"]))
        )
        aggregate.append(losses)
    return output, c.merged(aggregate)


def mode(words):
    if not words:
        raise ValueError("Empty training group")
    for word in words:
        game.read(word)
    return "".join(
        str(max(range(4), key=lambda k: col.count(str(k)))) for col in zip(*words, strict=True)
    )


def by_register(words):
    requests = game.requests("train")
    return {
        str(k): mode([w for w, q in zip(words, requests, strict=True) if q.register == k])
        for k in game.REGISTERS
    }


def summarize(targets, register):
    train = game.requests("train")
    if len(targets) != len(train) or set(register) != set(map(str, game.REGISTERS)):
        raise ValueError("Missing labeled requests or register controls")
    words = [row["word"] for row in targets]
    for row in register.values():
        game.read(row["word"])
    return dict(
        targets=targets,
        register=register,
        mode=mode(words),
        by_register=by_register(words),
        unique=len(set(words)),
        imbalance_skips=sum(r["skipped"] for r in targets),
        incomplete=sum(r["missed"] > 0 for r in targets),
        positions=[dict(sorted(Counter(q).items())) for q in zip(*words, strict=True)],
    )


def controls(report):
    test = game.requests("test")
    s = report["solutions"]
    if s != summarize(s["targets"], s["register"]):
        raise ValueError("Changed teacher or mode")
    words = [row["word"] for row in s["targets"]]
    return {
        **{k: [word] * len(test) for k, word in game.NOMINAL.items()},
        "nearest": [words[game.nearest(q)] for q in test],
        "mode": [s["mode"]] * len(test),
        "register-mode": [s["by_register"][str(q.register)] for q in test],
        "register-optimum": [s["register"][str(q.register)]["word"] for q in test],
    }


def hindsight(terms, blocked, reverse=False):
    """Solve each mean-score problem separately. Fully enumerate every four-tooth string too."""
    results = {}
    for name, period in zip(AFTER, (1, 4, 16), strict=True):
        choice = c.optimum(terms, blocked, period, reverse)
        results[name] = choice
    small = []
    for k in range(4**4):
        seq = c.ring.digits(k)[-4:] * 4
        number = c.ring.code(seq)
        if number in blocked:
            continue
        loss = sum(v[c.ring.index(seq[j] for j in scope)] for scope, v in terms.items())
        small.append((loss, game.name(number), len(set(seq))))
    for label, entries in (
        ("uniform", [row for row in small if row[2] == 1]),
        ("period-four", small),
    ):
        r = results[label]
        if (r["cost"], r["word"]) != min(entries)[:2]:
            raise ValueError("Disagreement on repeated pattern")
    if (
        not results["hindsight"]["cost"]
        <= results["period-four"]["cost"]
        <= results["uniform"]["cost"]
    ):
        raise ValueError("Wrong ordering")
    return results
