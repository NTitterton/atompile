"""Do not inflate the estimates by averaging pass counts at two step sizes."""

import json

import numpy as np
import pytest

from nanollm.workshop import launch_refinement as f

r = f.assess


def example():
    names = json.loads(f.io.PLAN.read_bytes())
    words = r.c.batch(names)
    actions = {
        "table": [i % 48 for i in range(len(words))],
        "ensemble": [(2 * i) % 48 for i in range(len(words))],
    }
    targets = {
        k: [r.g.edits(w)[j + 1] for w, j in zip(words, line, strict=True)]
        for k, line in actions.items()
    }
    return names, dict(picks=dict(moves=actions, edited=targets))


def test_panels():
    panel, note = example()
    cases = r.requested(panel, note)
    assert len(cases) == 129 and cases[-1]["draft"] == r.REFERENCE
    assert cases[0]["draft"] == r.FIRST and cases[0]["table"] == cases[0]["ensemble"]
    assert len(r.unique(cases)) == 3 * 129 - 3
    names = r.unique(cases)
    assert [w for part in f.blocks(names).values() for w in part] == names
    with pytest.raises(ValueError):
        f.blocks(names[::-1])
    note["picks"]["edited"]["ensemble"][8] = cases[8]["draft"]
    with pytest.raises(ValueError):
        r.requested(panel, note)


def test_signed_pairing():
    cases = [dict(draft="0", table="1", ensemble="2")]
    masks = {"5fs": {"0": 3, "1": 31, "2": 7}, "1.25fs": {"0": 7, "1": 30, "2": 56}}
    parts, counts = r.paired(cases, masks)
    assert counts["matched"] == 6 and counts["changed"] == 8
    body = parts["both"][0]
    assert body["initial"] == 2 and body["methods"]["table"]["gain"] == 2
    assert body["methods"]["ensemble"]["gain"] == 0
    assert body["methods"]["ensemble"]["change"] == -2
    assert body["methods"]["table"]["speed"] == 1
    assert body["methods"]["table"]["torque"] == 1


def test_known_outcome_masks_and_exclusions():
    cases = r.requested(*example())
    x = r.s.Outcome(0, 0, "b" * 64).pack()
    y = r.s.Outcome((1 << 128) - 1, 0, "a" * 64).pack()
    target = {case["table"] for case in cases[:128]}
    records = [[w, y, y] if w in target else [w, x, x] for w in r.unique(cases)]
    result = r.summary(cases, records)
    assert result["same_repair"] == 3
    score = result["results"]["both"]
    assert score["example"]["methods"]["table"]["gain"] == 0
    assert score["methods"]["table"]["mean"] == 128
    assert score["methods"]["ensemble"]["better"] == 3
    assert score["paired"]["mean"] == -125
    with pytest.raises(ValueError):
        r.summary(cases, records[::-1])
    with pytest.raises(ValueError):
        f.validate_controls({records[0][0]: [None] * 4}, records)


def test_both_steps_reuse_full_parameters(monkeypatch):
    calls = []
    names = [r.FIRST, r.REFERENCE]

    class Surface:
        def prepare(self, w):
            return w

    def params(name, rebuild=False):
        calls.append((name, rebuild))
        return name

    def drive(grid, parameters, step, index):
        assert parameters == grid and step == 5 and index == list(reversed(range(128)))
        return np.arange(128)[::-1]

    def fine(grid, parameters, reverse):
        assert parameters == grid and reverse
        return np.arange(128)

    def tally(data):
        assert np.array_equal(data, np.arange(128))
        return r.s.Outcome(1, 0, "d" * 64)

    monkeypatch.setattr(f.search.x, "params", params)
    monkeypatch.setattr(f.search.sim, "drive", drive)
    monkeypatch.setattr(f.search.paired, "trace", fine)
    monkeypatch.setattr(f.s, "tally", tally)
    actual = f.compute(names, Surface(), {}, 1, True)
    assert calls == [(k, True) for k in names]
    assert [a[0] for a in actual] == names
    assert all(x == y for w, x, y in actual)


def test_recomputed_masks():
    if not f.OUT.exists():
        pytest.skip("Before actual repair proposals")
    result = f.archive("check", f.digest(f.p.PICKS), f.digest(f.SCORES), None, 0)
    assert result["measurements"] == result["repeats"] == 256 * result["drawings"]
    for s in result["results"]["both"]["methods"].values():
        assert s["total"] == s["accepted_speed"] + s["accepted_torque"]
        assert s["total"] == s["accepted_new"] - s["accepted_lost"]
