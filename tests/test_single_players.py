"""Check every learned role, exact repeats and invariance without a checkpoint."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanollm.workshop import single_players as p

q, s = p.choices, p.task


def example(i):
    parent = "3" * 64
    candidates = [
        [-1, [1, 3], 0, 261, 12, 300],
        [-1, [1, 5], 0, 261, 12, 1500 + i],
        [1, [7, 8], 30, 255, 42, 1800],
    ]
    if i % 3:
        candidates.append([1, [9, 10], 30, 255, 42, 1800])
    chains = sorted(candidates, key=lambda c: s.a.order(parent, c[0], c[1]))
    pairs = [[chains.index(x), chains.index(y)] for x in candidates[:2] for y in candidates[2:]]
    return dict(id=str(i), parent=parent, chains=chains, pairs=pairs, screen="+" * len(pairs))


def fixtures():
    rows = [example(0), example(1)]
    panel = s.catalog(rows)
    n = len(panel.labels)
    x = {k: np.ones((n, w), dtype="f") for k, w in q.READS.items()}
    hit = panel.index[0, rows[0]["pairs"][-1][0]]
    name = "isolated-league-2731503"
    tester = "guided-tester-2731505"
    x[name][hit, 0] = 5
    x[tester][:, 6] = 10
    first = q.encode(x, n)
    x[name][hit, 0] = 0
    x[tester][hit, 1] = 100
    other = q.encode(x, n)
    return rows, dict(shared=first, unshared=other), name, tester


def test_full_readout():
    rows, raw, name, tester = fixtures()
    report, attacks = q.compare(rows, raw)
    assert len(q.DESIGNERS) == 20 and len(q.TESTERS) == 6
    assert report["readouts"] == 2 * report["distinct"] * 94
    assert report["policy_differences"][name] == dict(different=2, maximum=5)
    assert report["policy_differences"][tester]["different"] == 2
    assert report["logit_differences"][name]["changed"] == 1
    first = report["answers"]["shared"]
    assert first["designers"][name] == [1, 2]
    assert first["designers"]["prior"] == [0, 0]
    assert first["designers"]["guided-direct-2731503"] == [0, 0]
    assert first["tied"][name] == 1
    assert first["testers"][tester] == [6, 6]
    assert first["tied"][tester] == 0
    assert attacks["shared"][tester][1, 6] == 9
    assert attacks["unshared"][tester][1, 1] == 99 / 4
    q.verify(rows, raw, report)
    first["testers"][tester][0] = 5
    with pytest.raises(ValueError):
        q.verify(rows, raw, report)


@pytest.mark.parametrize("change", [0, 0.1, 1e90, False, float("nan")])
def test_exact_scores(change):
    rows, raw, name, tester = fixtures()
    raw["shared"][tester][0][0] = change
    with pytest.raises(ValueError):
        q.compare(rows, raw)


def test_missing_view_player_or_order(monkeypatch):
    rows, raw, name, tester = fixtures()
    with pytest.raises(ValueError):
        q.compare(rows, {"shared": raw["shared"]})
    with pytest.raises(ValueError):
        q.compare([rows[0]] * 2, raw)
    broken = deepcopy(raw)
    del broken["unshared"][name]
    with pytest.raises(ValueError):
        q.compare(rows, broken)
    original = s.back

    def misplaced(rows, projected, order):
        return original(rows, projected, order) + int(order == "reverse")

    monkeypatch.setattr(s, "back", misplaced)
    with pytest.raises(ValueError, match="physical"):
        q.compare(rows, raw)


def test_exact_repeats_and_native_inputs():
    rows, *_ = fixtures()
    panel = s.catalog(rows)
    n = len(panel.labels)
    batch = SimpleNamespace(
        header=torch.arange(127)[None], tails=torch.arange(9 * n).reshape(n, 9), panel=panel
    )
    full = p.full_ids(batch)
    assert full.shape == (n, 136)
    assert full[:, :127].equal(batch.header.expand(n, -1)) and full[:, 127:].equal(batch.tails)
    batch.header = batch.header.expand(2, -1)
    with pytest.raises(ValueError):
        p.full_ids(batch)
    runs = {
        k: dict(
            phase=k,
            prefix=dict(sha256="A", plan="X", torch="C", cuda="d", differences=[1, 2]),
            native_sha256="Q",
        )
        for k in p.STAGES
    }
    p.repeated(runs)
    for key in runs["first"]["prefix"]:
        changed = deepcopy(runs)
        changed["first"]["prefix"][key] = "other"
        with pytest.raises(ValueError):
            p.repeated(changed)
    runs["repeat"]["native_sha256"] = "bad"
    with pytest.raises(ValueError):
        p.repeated(runs)


def test_approval_order():
    assert list(q.READS)[:2] == ["base", "sectors"]
    assert list(q.READS)[2:] == list(q.ROLES)
    assert set(q.ROLES.values()) == {
        (b, a, i) for b in s.BRANCHES for a in p.r.ARMS for i in p.r.SEEDS
    }
    assert {k for k, n in q.READS.items() if n == 8} == {"sectors", *q.TESTERS}
