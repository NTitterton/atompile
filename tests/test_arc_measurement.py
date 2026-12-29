"""Use the calibrated source and the three locked carbon sets."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def s(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import rim_arcs

    return rim_arcs


def test_inventory(s):
    expected, rotors = s.plan()
    assert s.encode(expected) == s.PLAN.read_bytes()
    assert [x["pair_mDa"] for x in expected["roster"].values()] == [113514414, 113836780, 115154128]
    assert [len(x.atoms) for x in rotors.values()] == [9134, 9170, 9298]
    assert len({x["support"] for x in expected["contacts"]}) == 1
    assert len({x["sites"] for x in expected["contacts"]}) == 8


def test_failed_step(s, tmp_path, monkeypatch):
    bad = s.sim.lab.FAILURES[0]

    def stop(*args):
        raise ValueError(bad)

    monkeypatch.setattr(s.p.original, "reading", stop)
    item, state = s.solve(None, None, None, None, None, None, 0, tmp_path, "zero", 0)
    assert state is None and item == s.stopped(bad)
    (tmp_path / "zero.bin").touch()
    with pytest.raises(ValueError):
        s.solve(None, None, None, None, None, None, 0, tmp_path, "zero", 0)


def test_partial(s):
    blank = s.stopped("no root")
    row = dict(
        zero=dict(record={"ok": True}),
        loads={
            "0.1000": dict(record={"ok": True}, release=blank),
            "0.-1000": dict(record=None, release=None),
        },
    )
    assert s.files(row) == {"zero.bin", "0.1000.bin"}


def test_grades(s):
    if not s.OUT.exists():
        pytest.skip("Two passes pending")
    report = json.loads(s.OUT.read_bytes())
    rows = s.archive(None, False)
    assert report["plan"] == s.digest(s.PLAN)
    assert report["raw"] == s.digest(s.RAW)
    assert report["measured"] == sum(len(s.files(x)) for x in rows.values())
    assert report["measured"] <= 195
    expected = s.test.report(rows, s.settings()[1])
    for k, v in expected.items():
        assert report[k] == v
