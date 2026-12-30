"""Synthetic paired experiments. No trial result is needed for these checks."""

import copy
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from atompile import pair_results as s

g = s.g


@lru_cache(maxsize=1)
def fabricated():
    scale = s.SCALE
    p = g.q.Feedback("0" * 16, 2, np.full((16, 4, 8), 100 * scale, dtype=np.int64))
    all_words = g.catalog(p.draft)
    alt = all_words[s.K + g.order(p)[1]]
    cost = np.full((len(all_words), 8), 100 * scale, dtype=np.int64)
    cost[s.K :] = 120 * scale
    cost[s.K] = 90 * scale
    cost[s.K, 0] = 95 * scale
    cost[s.K + 1] = 80 * scale
    actual = cost, np.zeros(len(cost), dtype=bool), np.zeros_like(cost), np.zeros_like(cost)
    actions = {k: [0] * s.N for k in s.m.METHODS}
    actions["nearest"] = [1] * s.N
    actions["median"] = [2] * s.N
    for j, key in enumerate(s.GROUPS["league"]):
        actions[key] = [j] * s.N
    words = {k: [g.q.encode(alt[j]) for j in seq] for k, seq in actions.items()}
    picks = dict(
        incumbent=[0] * s.N,
        actions=actions,
        words=words,
        testers={k: [0] * s.N for k in s.a.TESTERS},
    )
    probs = {k: np.full((s.N, 8), 1 / 8) for k in s.a.TESTERS}
    row = s.measure(0, p, actual, picks)
    return p, row, picks, probs


def test_fallback_and_seed_pairing():
    p, row, picks, probs = fabricated()
    assert row["helpful"] == 2 and row["oracle"] == 1
    rows = [dict(row, id=i) for i in range(s.N)]
    out = s.grade(rows, [p] * s.N, set(), picks, probs)
    assert out["methods"]["additive"]["fraction"] == 0.25
    assert out["methods"]["nearest"]["fraction"] == 1.0
    assert out["methods"]["median"]["harm_if_forced"] == s.N
    assert out["methods"]["median"]["peak"] == 100
    primary = out["paired"]["additive"]
    assert primary["better"] == s.N and primary["mean"] == pytest.approx(-10 / 3)
    assert primary["seed"] == [0, -15, 5]
    assert primary["omitted"] == pytest.approx([-10 / 3] * 4)
    assert out["testers"][s.a.TESTERS[0]]["uniform"] == s.N / 8


def test_modified_physics_and_mappings():
    p, row, picks, _ = fabricated()
    for bad in (
        dict(row, incumbent=1),
        dict(row, oracle=0),
        dict(row, helpful=0),
        dict(row, illegal=1),
        dict(row, clipped=-1),
        dict(row, records=row["records"][:-1]),
    ):
        with pytest.raises(ValueError):
            s.checked(bad, p, set(), picks)
    corrupt = copy.deepcopy(row)
    corrupt["records"][0]["cost"][1] += 1
    with pytest.raises(ValueError, match="angular"):
        s.checked(corrupt, p, set(), picks)
    corrupt = copy.deepcopy(picks)
    corrupt["words"]["additive"][0] = p.draft
    with pytest.raises(ValueError, match="gear"):
        s.checked(row, p, set(), corrupt)


def test_paired_counts_ties_and_offset_weight():
    first = np.zeros(s.N, dtype=np.int64)
    second = first.copy()
    first[: s.q.BANDS] = s.SCALE
    second[2 * s.q.BANDS : 4 * s.q.BANDS] = s.SCALE
    result = s.compare(dict(a=first, b=second), "a", "b")
    assert result["better"] == 30 and result["worse"] == 15 and result["tied"] == 435
    assert result["omitted"][0] == 0
    assert result["offsets"] == [-0.125, 0, 0, 0]


def test_recorded_outcomes():
    report = Path("reports/pair-trial-results.json")
    if not report.exists():
        pytest.skip("Awaiting trial grades")
    from atompile.fetch import digest
    from nanollm.workshop import pair_trial_inputs as data

    meta = json.loads(report.read_text())
    picks = json.loads(Path("reports/pair-trial-choices.json").read_text())
    assert meta["choices"] == digest(Path("reports/pair-trial-choices.json"))
    details = Path("reports/pair-trial-results.json.gz")
    assert meta["raw"] == digest(details)
    rows = data.b.restore(details)
    obs = data.feedback("test")
    scores = Path("reports/pair-trial-logits.json.gz")
    assert picks["payload"] == digest(scores)
    with gzip.open(scores, "rb") as stream:
        raw = s.m.unpack(json.loads(stream.read(22_000_000)))
    probs = {k: np.exp(s.a.logp(raw[k] - raw["base"][:, g.ACTIONS :])) for k in s.a.TESTERS}
    result = s.grade(rows, obs, data.b.t.excluded(), picks["picks"], probs)
    assert result == meta["results"]
