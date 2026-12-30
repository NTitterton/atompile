"""Counterfactual scoring must keep the menu and the tie order unchanged."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import chain_diagnosis as d


def fixture():
    parent = "4" * 64
    entries = [
        [-1, [1, 2], 10, 275, 5, 15],
        [-1, [3, 4], 20, 275, 5, 2047],
        [1, [5, 6], 30, 275, 5, 8191],
        [1, [7, 8], 40, 275, 5, 63],
    ]
    order = sorted(entries, key=lambda ch: d.api.order(parent, ch[0], ch[1]))
    pairs = [
        [order.index(entry), order.index(other)] for entry in entries[:2] for other in entries[2:]
    ]
    row = dict(id="test", parent=parent, chains=order, pairs=pairs, screen="++++")
    panel = d.task.catalog([row])
    return row, panel


def test_cross():
    row, panel = fixture()
    # The physical rule favors the first cut and first fill. Reverse both independently.
    z = -panel.fixed()
    changes = d.mix(panel, z)
    for i, key in enumerate(("prior", "fill", "cut", "both")):
        assert d.q.a.choices([row], panel.project(changes[key])) == [i]
    values = np.repeat(np.array([2000, d.t.FAILED, 2999, -1])[:, None], 16, axis=1)
    values[3, 8:] = 2000
    note = d.check_scores([row], [values], panel, z, set(), {"prior": [0], "both": [3]})
    assert note["changes"] == dict(
        change=-1,
        cut=0,
        fill=-1,
        interaction=0,
        improved=0,
        lost=1,
        rescued_by_fixed_cut=0,
        rescued_by_fixed_fill=1,
        rescued_by_either=0,
    )
    assert note["rotated_changes"]["change"] == 0
    assert note["rankings"]["fill"]["unresolved"] == 1
    assert note["rankings"]["both"]["net_negative"] == 1
    assert note["rankings"]["prior"]["passed"] == 1
    assert d.q.a.choices([row], panel.project(np.zeros(4))) == [0]
    with pytest.raises(ValueError, match="frozen"):
        d.check_scores([row], [values], panel, z, set(), {"prior": [0], "both": [2]})
    with pytest.raises(ValueError, match="rating"):
        d.mix(panel, np.array([0, 0, 1, np.nan]))
    with pytest.raises(ValueError, match="nomination"):
        d.inspect_moves([row], [values], panel, [True], set())


def test_half_pass():
    both = {k: np.array([k == "both"]) for k in d.POLICIES}
    note = d.effects(both)
    assert note["change"] == 1 and note["cut"] == note["fill"] == 0.5
    assert note["interaction"] == 1
    with pytest.raises(ValueError, match="paired"):
        d.effects(dict(both, prior=np.array([0])))
    with pytest.raises(ValueError, match="paired"):
        d.effects(dict(both, cut=np.array([True, True])))
    del both["both"]
    with pytest.raises(ValueError, match="mixed"):
        d.effects(both)


def test_public():
    path = Path("reports/chain-diagnosis.json")
    if not path.exists():
        pytest.skip("Complete the paired accounting first")
    raw = json.loads(path.read_bytes())
    assert raw["weights"] == d.WEIGHTS and raw["data"] == d.DATA
    assert raw["votes"] == d.VOTES and raw["training"] == d.FIT
    assert set(map(int, raw["results"])) == set(d.SEEDS)
    for name in ["train", *d.q.WAYS]:
        for entry in raw["results"].values():
            results = entry[name]
            stats = results["rankings"]
            n = 996 if name == "train" else 440
            assert all(
                r["drawings"] == n and sum(r["length"].values()) == n for r in stats.values()
            )
            assert stats["prior"]["passed"] == (660 if name == "train" else 318)
            for k, count in (("changes", "passed"), ("rotated_changes", "rotated")):
                v = results[k]
                assert v["improved"] - v["lost"] == v["change"] == v["cut"] + v["fill"]
                assert v["change"] == stats["both"][count] - stats["prior"][count]
                assert (
                    v["interaction"]
                    == stats["both"][count]
                    + stats["prior"][count]
                    - stats["cut"][count]
                    - stats["fill"][count]
                )
