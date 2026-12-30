"""Generate one-tooth labels on training conditions and check every angular cost."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import one_tooth as game
from atompile.fetch import digest

from . import combination_controls as b

RULES = Path("configs/one-tooth.json")
PIN = "bdf636d43a8a8d07d90693ea3d136a173b1fc6c6142648882dc118f97005e1a0"
TRAIN = Path("reports/one-tooth-training.json")
RAW = Path("reports/one-tooth-training.json.gz")
N = 1024
q, c = game.q, game.c


@lru_cache(maxsize=1)
def settings():
    rules = b.sweep.verify_file(RULES, PIN)
    if (
        rules["study"] != b.PIN
        or rules["ledger"] != digest(b.PLAN)
        or rules["feedback"] != digest(b.REPORT)
        or tuple(rules["controls"]) != game.BASELINES
        or tuple(rules["layouts"]) != game.MODES
        or rules["prior_temperature"] != game.TEMP
        or rules["prior_floor"] != game.FLOOR
        or rules["payoff_scale"] != game.SCALE
    ):
        raise ValueError("Unexpected comparison")
    return rules


def provenance():
    return dict(
        version=settings()["version"],
        protocol=PIN,
        feedback=settings()["feedback"],
        training=b.settings()["lineage"]["training"],
        source={
            **b.source(),
            **b.a.modules(game, game.strategy, b),
            __name__: digest(Path(__file__)),
        },
    )


def stamp(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<i8").tobytes()).hexdigest()


def baseline(y, predicted):
    target = game.candidates(y, 1)
    additive = predicted.max(2).argmin(1)
    controls = {"keep": np.zeros_like(target), "additive": additive, "best": target}
    return dict(
        measured=stamp(y),
        estimates=stamp(predicted),
        labels=stamp(target),
        controls={k: game.summary(ids, y, 1) for k, ids in controls.items()},
    )


def labels(root, reverse):
    spec = settings()
    probes = b.observations("train", spec["feedback"])
    b.sweep.validate(root, "train", b.settings()["lineage"]["training"])
    data = np.zeros((N, game.COUNT, 8), dtype=np.int64)
    predictions = np.zeros_like(data)
    blocked = b.t.excluded()
    n = q.game.BANDS["train"]
    clips = misses = invalid = 0
    if len(probes) != N or n * q.game.SIZE["train"] != N:
        raise ValueError("Wrong training count")
    step = -1 if reverse else 1
    for i in range(N // n)[::step]:
        panel = b.t.panel(root, i)
        windows = c.windows(panel.sums())
        for j in range(n)[::step]:
            k = i * n + j
            y, z, ill, skipped, capped = game.response(probes[k], blocked, [panel], j, [windows])
            data[k] = z
            predictions[k] = y
            invalid += int(ill.sum())
            clips += int(capped.sum())
            misses += int(skipped.sum())
        if i % 8 == 0:
            print("cross-checked", i, flush=True)
    key = b.seal(data.tolist(), RAW, reverse)
    return dict(
        **provenance(),
        **baseline(data, predictions),
        raw=key,
        rows=N,
        drawings=N * game.COUNT,
        readings=data.size * c.ANGLES,
        clipped=clips,
        missed=misses,
        unbalanced=invalid,
    )


def training(pin):
    info = b.sweep.verify_file(TRAIN, pin)
    if (
        any(info[k] != v for k, v in provenance().items())
        or info["raw"] != digest(RAW)
        or info["rows"] != N
        or info["drawings"] != N * game.COUNT
        or info["readings"] != N * game.COUNT * 8 * c.ANGLES
    ):
        raise ValueError("Different single-edit labels")
    probes = b.observations("train", info["feedback"])
    blocked = b.t.excluded()
    expected = np.stack([game.guess(p, blocked)[0] for p in probes])
    measured = np.asarray(b.restore(RAW))
    if measured.shape != (N, game.COUNT, 8) or any(
        info[k] != v for k, v in baseline(measured, expected).items()
    ):
        raise ValueError("Inconsistent label table or observations")
    return expected, measured, game.candidates(measured, 1)
