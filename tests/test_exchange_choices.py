"""Recover both presentations from compact floats using only legal trades."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import exchange_choices as c
from nanollm.workshop import exchange_players as p


def inputs():
    key = "7" * 64
    raw = [
        [-1, [0, 1], 220, 100, 9, 735],
        [-1, [0, 2], 0, 231, 10, 48],
        [1, [4, 5], 0, 109, 18, 79],
    ]
    chain = sorted(raw, key=lambda e: c.api.order(key, *e[:2]))
    i, j, k = [chain.index(x) for x in raw]
    row = dict(id="a", parent=key, chains=chain, pairs=[[i, k], [j, k]], screen="B++")
    data = {}
    for view in c.t.VIEWS:
        z = {name: np.zeros((1, c.width(name, c.a.WIDTH)), dtype=np.float32) for name in c.PLAYERS}
        for name in c.t.DESIGNERS:
            z[name][0, j if view == "original" else 2 - j] = 1.0
        z["base"][0, -8] = 50.0
        for name in c.t.TESTERS:
            z[name][0, 0] = 50.2
            z[name][0, 1] = 1.0
        data[view] = c.compact(z, [row])
    response = np.vstack([np.zeros((1, 16), np.int64), np.full((1, 16), 2, np.int64)])
    note, q = c.from_training(data, [row], [row], [response])
    return data, row, dict(**note, version="exchange-choices-1", protocol=c.api.SPEC), q


def test_both_presentations():
    raw, row, report, attacks = inputs()
    assert report["diagnostics"]["scores"] == 2 * (3 * 10 + 8 * 4)
    assert report["diagnostics"]["submitted"] == 26
    assert set(report["diagnostics"]["same"].values()) == {1}
    assert report["diagnostics"]["direct_rebuilds"] == 2
    got = c.verify(report, raw, [row])
    for mode in c.t.VIEWS:
        assert c.compact(c.expand(raw[mode], [row]), [row]) == raw[mode]
        for group, player in report["answers"][mode].items():
            assert all(x == [1] for x in player.values())
            if group == "testers":
                for name in player:
                    np.testing.assert_array_equal(got[mode][name], attacks[mode][name])
                    assert np.allclose(got[mode][name].sum(axis=1), 1.0)
    stale = deepcopy(report)
    stale["answers"]["reverse"]["designers"]["base"][0] = 0
    with pytest.raises(ValueError):
        c.verify(stale, raw, [row])


def test_tie_break():
    raw, row, _, _ = inputs()
    for view in c.t.VIEWS:
        v = raw[view]
        v["base"][0][:3] = [0.0, 0.0, 0.0]
        result, diag, _ = c.decode(v, [row], view)
        assert result["designers"]["base"] == [0]
        assert diag["tied"]["base"] == 1


@pytest.mark.parametrize("what", ["missing", "count", "nan", "precision", "type", "padding"])
def test_corruption(what):
    raw, row, _, _ = inputs()
    bad = raw["original"]
    if what == "missing":
        del bad[c.t.TESTERS[0]]
    if what == "count":
        bad["base"][0].pop()
    if what == "nan":
        bad["base"][0][0] = float("nan")
    if what == "precision":
        bad["base"][0][0] = 0.1
    if what == "type":
        bad["base"][0][0] = 0
    with pytest.raises(ValueError):
        if what == "padding":
            z = c.expand(bad, [row])
            z["base"][0, 3] = 1
            c.compact(z, [row])
        else:
            c.expand(bad, [row])


def test_repeat(tmp_path):
    raw, _, _, _ = inputs()
    meta = {q: dict(prefix=dict(sha256="same", plan={}, torch="a", cuda="x")) for q in c.t.VIEWS}
    history = {k: deepcopy((meta, raw)) for k in p.STAGES}
    assert p.compare_runs(history) == raw
    history["repeat"][0]["original"]["prefix"]["sha256"] = "other"
    with pytest.raises(ValueError):
        p.compare_runs(history)
    path = tmp_path / "answers.gz"
    path.write_bytes(p.gzip.compress(p.api.canonical(raw), mtime=0))
    assert p.read_raw(path) == raw
    path.write_bytes(p.gzip.compress(p.api.canonical(raw) + b" ", mtime=0))
    with pytest.raises(ValueError):
        p.read_raw(path)


def test_public_proposals():
    if not p.j.DECISIONS.is_file():
        pytest.skip("Waiting for published answers")
    doc, raw, cases, attacks = p.locked(p.digest(p.j.DECISIONS))
    assert len(cases) * 26 == doc["diagnostics"]["submitted"]
    assert set(raw) == set(attacks) == set(c.t.VIEWS)
    assert doc["inventory"] == p.digest(p.j.g.PLAN)
