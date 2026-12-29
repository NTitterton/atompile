"""Check mass limits, exact search lineage and a pair of real H16 prefixes."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.workshop import path_search as m


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import path_search

    return path_search


def record(idx, amount, score, seed=m.SEEDS[0]):
    return dict(seed=seed, id=idx, mass_mDa=amount, k_A2=[400, 380, score, 390], status="measured")


def test_precision_and_ties():
    cap = m.MASS * 94 // 100
    assert m.band(cap + 1) == 5 and m.band(cap) == 6
    high = record(0, cap + 1, 302)
    low = record(1, cap, 296)
    rare = record(2, cap - 5, 294)
    assert m.winner([high, low, rare], 6) == low
    assert m.winner([high, low, rare], 8) is None
    a = record(4, cap - 5, 296)
    b = record(3, cap - 5, 296)
    different = record(1, cap - 5, 296, m.SEEDS[-1])
    assert m.winner([high, low, rare, a, b, different], 6) == b
    assert not m.eligible(high, 6)
    with pytest.raises(ValueError):
        m.winner([low], 5)


def test_parents():
    xs = m.defaultdict(list)
    for i in range(10):
        entry = record(i, m.MASS * 97 // 100, 250 + i)
        m.keep(xs, m.State(entry, None, None))
    assert list(xs) == [3]
    assert [p.row["id"] for p in xs[3]] == [9, 8, 7, 6]
    with pytest.raises(ValueError):
        m.band(m.MASS)


@pytest.mark.parametrize("arm", m.ARMS)
def test_prefix(lab, arm):
    lab.evidence()
    args = arm, m.SEEDS[0]
    doc = m.propose(*args, attempts=6)
    rows = m.validate(doc, attempts=6)
    assert doc == m.propose(*args, attempts=6)
    measured = [v for v in rows if v["status"] == "measured"]
    assert measured
    selected = measured[-1]
    geo, gear = lab.recover(selected)
    assert geo["mass_mDa"] == selected["mass_mDa"]
    if arm == "ring":
        n, shift, d, w = selected["circle"]
        slots = [m.c.Slot(round(360000 * i / n + shift) % 360000, d, w, w, 0) for i in range(n)]
        assert m.c.stock()[1].project(slots).tolist() == selected["removed"]
    assert min(lab.rotated(gear)) > 0
    assert geo["follower_atoms"] == len(gear.atoms)
    assert lab.op.fixtures({"fresh": gear}) == lab.op.locked(m.OLD)["fields"]
    changed = deepcopy(doc)
    changed["rows"][-1]["parent"] = 5
    with pytest.raises(ValueError):
        m.validate(changed, attempts=6)
    fake = dict(selected, caps=-1)
    with pytest.raises(ValueError):
        lab.recover(fake)
    selected["removed"].append(-1)
    with pytest.raises(ValueError):
        m.validate(doc, attempts=6)


def test_attempts():
    with pytest.raises(ValueError):
        m.propose("free", m.SEEDS[0], attempts=0)
    with pytest.raises(ValueError):
        m.propose("free", 1234)
    with pytest.raises(ValueError):
        m.nominees({})
    with pytest.raises(ValueError):
        m.validate(dict(arm="free", seed=m.SEEDS[0], rows=[]))


def test_no_silent_overwrite(lab, tmp_path, monkeypatch):
    target = tmp_path / "data.gz"
    monkeypatch.setattr(m, "HISTORY", target)
    doc = {"A": [1, 2, 3]}
    assert lab.archive(doc, True) == doc
    with pytest.raises(ValueError):
        lab.archive(doc, True)
    with pytest.raises(ValueError):
        lab.archive({"A": [3]}, False)
    assert lab.archive(None, False) == doc


@pytest.mark.skipif(not m.PLAN.exists(), reason="Waiting for both searches")
def test_selected(lab):
    plan = lab.locked(digest(m.PLAN))
    histories = lab.archive(None, False)
    selected, slots, stats = m.nominees(histories)
    assert len(histories) == 6 and len(slots) == 2
    assert sum(len(q["rows"]) for q in histories.values()) == 2304
    assert selected == plan["nominees"] and stats == plan["by_seed"] and slots == plan["slots"]
    for tag, entry in selected.items():
        geo, part = lab.recover(entry)
        assert geo == plan["roster"][tag]
        assert np.allclose(lab.rotated(part), plan["rotated_A2"][tag], rtol=1e-9, atol=1e-8)
    broken = deepcopy(histories)
    broken.pop(next(iter(broken)))
    with pytest.raises(ValueError):
        m.nominees(broken)
