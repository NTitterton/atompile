"""Use frozen testers to vary installation errors at a requested load and speed."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from . import bench, game


def menu(request, trial):
    """Generate in the order of the original game. Evaluate the physical requests as written."""
    if type(trial) is not int or trial < 0:
        raise ValueError("Choose a nonnegative integer trial seed")
    parent, duty = bench.request(request)
    count = game.settings()["training"]["offers"]
    rows = []
    for draw in game.draw(trial, count=count):
        install = replace(draw, load=duty.load, pitch=duty.pitch)
        doc = bench.brief(parent, install)
        for field in ("load_pn_nm", "pitch_ps"):
            doc["installation"][field] = request["installation"][field]
        rows.append(doc)
    return parent, rows


def rank(probabilities, count):
    values = np.asarray(probabilities, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[0] < 1
        or values.shape[1] != count
        or not np.isfinite(values).all()
        or (values <= 0).any()
        or not np.allclose(values.sum(1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Expected one positive probability distribution per tester")
    logp = np.log(values)
    return (logp - logp.mean(axis=1, keepdims=True)).mean(axis=0)


def select(request, trial, testers):
    """Score 32 unmeasured alternatives. Slot zero is the uniform control, even on a tie."""
    parent, rows = menu(request, trial)
    conditions = [bench.request(r)[1] for r in rows]
    seeds = game.settings()["training"]["seeds"]
    if set(testers) != set(seeds):
        raise ValueError("Supply each trained tester once")
    prob = [testers[seed].offers(parent, conditions) for seed in seeds]
    score = rank(prob, len(rows))
    index = int(score.argmax())
    return (
        dict(
            trial=trial,
            seeds=seeds,
            choice=index,
            probabilities=prob,
            scores=score.tolist(),
            installations=[r["installation"] for r in rows],
        ),
        rows[index],
        rows[0],
    )


def verify(saved, expected):
    """Host math libraries can differ slightly. Require the same menu, winner and inputs."""
    if type(saved) is not dict or saved.keys() != expected.keys():
        raise ValueError("Different fixed-duty test")
    for key, value in expected.items():
        if key in ("probabilities", "scores"):
            a = np.asarray(saved[key])
            if (
                a.dtype.kind != "f"
                or a.shape != np.shape(value)
                or not np.allclose(a, value, atol=1e-11, rtol=0)
            ):
                raise ValueError("Tester predictions changed")
        elif json.dumps(saved[key], sort_keys=True, allow_nan=False) != json.dumps(
            value, sort_keys=True, allow_nan=False
        ):
            raise ValueError(f"Different {key}")
    index = saved["choice"]
    scores = rank(saved["probabilities"], len(saved["installations"]))
    if (
        index != int(scores.argmax())
        or index != int(np.argmax(saved["scores"]))
        or not np.allclose(scores, saved["scores"], rtol=0, atol=1e-12)
    ):
        raise ValueError("The stored choice does not follow the ranking rule")
