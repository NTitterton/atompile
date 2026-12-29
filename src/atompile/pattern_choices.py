"""Check the saved readouts and recover complete Whole Pattern player actions on CPU."""

from __future__ import annotations

import numpy as np

from . import pattern_strategy as a
from . import pattern_teacher as teacher

game = a.game
PLAYERS = a.DESIGNERS + a.TESTERS
ALL = (*a.DESIGNERS, *teacher.RULES)
N = game.SIZE["test"] * game.BANDS["test"]


def width(name):
    if name not in PLAYERS:
        raise ValueError("Unknown participant")
    if name == "base":
        return 72
    return 8 if name in a.TESTERS else 64


def values(name, raw, n):
    shape = (n, width(name))
    if isinstance(raw, list) and (
        len(raw) != n
        or any(
            not isinstance(row, list)
            or len(row) != shape[1]
            or any(type(x) not in (float, int) for x in row)
            for row in raw
        )
    ):
        raise ValueError("Expected numerical rows")
    array = np.asarray(raw)
    if array.dtype.kind not in "ifu" or array.shape != shape:
        raise ValueError("Wrong readout shape or type")
    with np.errstate(over="ignore"):
        z = array.astype(np.float32)
    if not np.isfinite(z).all() or not np.array_equal(z, array):
        raise ValueError("Expected exact finite float32 scores")
    return z


def decode(raw, n):
    if type(n) is not int or n <= 0 or n > N or set(raw) != set(PLAYERS):
        raise ValueError("Wrong number of games or players")
    scores = {k: values(k, raw[k], n) for k in PLAYERS}
    designs, loads, ties, probabilities = {}, {}, {}, {}
    for key, z in scores.items():
        if key in a.TESTERS:
            with np.errstate(over="ignore", invalid="ignore"):
                view = a.attack(z, scores["base"][:, 64:])
            loads[key] = view.argmax(-1).tolist()
            probabilities[key] = np.exp(a.logp(view))
        else:
            view = z[:, :64].reshape(n, 16, 4)
            designs[key] = a.choice(view)
        ties[key] = int(((view == view.max(-1, keepdims=True)).sum(-1) > 1).sum())
    return dict(
        designs=designs,
        testers=loads,
        ties=ties,
        logits=sum(z.size for z in scores.values()),
        unique={k: len(set(v)) for k, v in designs.items()},
    ), probabilities


def verify(report, raw, control):
    expected, probes = decode(raw, N)
    canonical = teacher.controls(control)
    if (
        type(report["questions"]) is not int
        or report["questions"] != N
        or report["picks"] != expected
        or report["controls"] != canonical
        or control["controls"] != canonical
        or any(report[k] != control[k] for k in ("spec", "ledger", "training"))
    ):
        raise ValueError("Different commitments, proposals or training controls")
    designs = {**expected["designs"], **canonical}
    if set(designs) != set(ALL):
        raise ValueError("Unexpected design control")
    for words in designs.values():
        if len(words) != N:
            raise ValueError("Missing proposal")
        for word in words:
            game.read(word)
    for draws in report["picks"]["testers"].values():
        for k in draws:
            game.integer(k, 8)
    return designs, expected["testers"], probes
