"""Paired initialization and selection without using actual response labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import lighter as m


def test_bands():
    groups = m.bands()
    for i, (cost, score) in enumerate(
        [(100, 86), (99, 85), (99, 85), (97, 70), (99, 65), (95, 60), (91, 49.99), (93, 50)]
    ):
        m.insert(groups, m.Node(i, cost, score, None), 100)
    assert [q.id for q in groups[70]] == [3, 1, 2]
    assert groups[60][0].id == 5 and groups[50][0].id == 7
    for k in groups:
        assert len(groups[k]) <= 6
        assert all(k <= r.score <= 85 for r in groups[k])


def test_same_first_edit():
    a, b = [m.run(240317, arm, limit=4) for arm in ("once", "refresh")]
    assert a[0] == b[0]
    assert m.resolve(240317, a, full=False)["start_mDa"] == 122698396
    with pytest.raises(ValueError, match="count"):
        m.resolve(240317, a)
    b[0]["parent"] = 987
    with pytest.raises(ValueError, match="parent"):
        m.resolve(240317, b, full=False)


def test_prefix_recovery():
    records = m.run(240317, "refresh", limit=32)
    out = m.resolve(240317, records, full=False)
    assert sum(out["counts"].values()) == 32
    _, _, initial = m.roots(240317, False)
    driver, body = m.c.stock()
    for selected in out["choices"].values():
        if selected is None:
            continue
        ids = set(map(int, initial))
        for j in selected["path"]:
            assert not ids.intersection(records[j]["new"])
            ids.update(records[j]["new"])
        assert sorted(ids) == selected["removed_carbon_ids"]
        rotor = body.build(np.array(sorted(ids))).part
        assert m.c.mass(rotor.atoms) + m.c.mass(driver.atoms) == selected["pair_mDa"]
    one = next(v for v in records if v["result"] == "scored")
    one["pair_mDa"] += 1
    with pytest.raises(ValueError, match="mass"):
        m.resolve(240317, records, full=False)


def test_nominees(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import lighter_gears as procedure

    example = dict(pair_mDa=123, carbon_sha256="a")
    saved = {
        "240317": {
            "once": {"choices": {"50": example, "60": None}},
            "refresh": {"choices": {"50": example, "60": dict(example)}},
        }
    }
    out = procedure.nominees(saved)
    assert len(out) == 1 and len(out["a"]["entries"]) == 3
    saved["240317"]["refresh"]["choices"]["60"]["pair_mDa"] = 121
    with pytest.raises(ValueError, match="drawing"):
        procedure.nominees(saved)


@pytest.mark.parametrize(
    "seed,guide,limit",
    [(123, "once", 1), (240317, "fake", 10), (240317, "refresh", 513), (240317, "once", False)],
)
def test_invalid(seed, guide, limit):
    with pytest.raises(ValueError):
        m.run(seed, guide, limit=limit)
