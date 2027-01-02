"""Verify every prediction twice without regenerating weights."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import paired_queries as q


def example():
    n = 32
    players = ["base", "designer-league-1"]
    job = {"trial": True}
    groups = [{"tokens": {"rows": n}, "group": i} for i in range(2)]
    raw = {}
    checks = {"forward": {}, "reverse": {}}
    for i, g in enumerate(groups):
        key = str(i)
        raw[key] = q.pack(
            {name: np.full((n, 32), i + j, np.float32) for j, name in enumerate(players)},
            players,
            n,
        )
        for flag, phase in enumerate(("forward", "reverse")):
            checks[phase][key] = dict(
                index=i,
                job=q.d.stamp(job),
                players=q.order(players, bool(flag)),
                batches=q.offsets(n, bool(flag)),
                prefix=dict(plan=g, sha256="a" * 64),
                seconds=1.0,
                reverse=bool(flag),
                scores=q.d.stamp(raw[key]),
            )
    return job, groups, players, raw, checks


def test_scores_are_lossless():
    job, groups, players, raw, checks = example()
    x = q.verify(job, groups, players, raw, checks)
    assert x["base"].shape == (64, 32)
    assert np.all(x["base"][:32] == 0) and np.all(x[players[1]][32:] == 2)
    assert q.offsets(32, True) == [16, 0]
    with pytest.raises(ValueError):
        q.offsets(33, False)
    with pytest.raises(ValueError):
        q.pack(x, players, 32)
    x["base"][0, 0] = np.nan
    with pytest.raises(ValueError):
        q.pack(x, players, 64)


def test_inconsistent_rerun():
    data = example()
    for key, value in (
        ("index", 1),
        ("reverse", False),
        ("batches", [0, 16]),
        ("scores", "a" * 64),
        ("players", data[2]),
    ):
        job, groups, players, raw, checks = deepcopy(data)
        checks["reverse"]["0"][key] = value
        with pytest.raises(ValueError):
            q.verify(job, groups, players, raw, checks)
    data[-1]["reverse"]["0"]["prefix"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="activations"):
        q.verify(*data)
