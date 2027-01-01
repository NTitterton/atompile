"""Charging modes and tolerances must stay paired by physical opening and motor sign."""

import json

import pytest

from atompile import split_tolerance as m
from atompile.fetch import digest


def fake():
    marks = {k: {} for k in m.mount.WHEELS}
    ids = {}
    for key in m.groups():
        name, arm, j, step = key
        for way in m.drive.DIRECTIONS:
            ids[*key, way] = len(ids)
            marks[name].setdefault((arm, j, way), {})[step] = dict(
                ok=True,
                first=True,
                work_eV=2.5 if step == "5fs" else 2.25,
                uniform_eV=1.75,
                torque_pN_nm=970,
                supply_eV=3 if step == "5fs" else 3.5,
            )
    return marks, ids


def test_group_identity():
    assert len(set(m.groups())) == 256
    data = list(m.groups())
    assert tuple(data[64:]) == m.mount.schedule()
    assert {r[1] for r in data[:64]} == {m.mount.OLD}
    assert sum(v[m.SPLIT] for v in m.COUNT.values() if m.SPLIT in v) == 3392


def test_matched_start_prices():
    marks, ids = fake()
    n = m.mount.CHILD
    j, way = m.mount.STARTS[0]
    marks[n]["step", j, way]["5fs"]["ok"] = False
    matched = list(m.matches(marks, ids))
    assert len(matched) == 256
    assert {x["coarse_id"] for x in matched}.isdisjoint(x["fine_id"] for x in matched)
    assert {r[k] for r in matched for k in ("coarse_id", "fine_id")} == set(range(512))
    (miss,) = [x for x in matched if not x["passed"]]
    assert miss["disagreed"] and miss["input_upper_eV"] is None and miss["work_eV"] == 0
    assert matched[0]["work_eV"] == 2.25 and matched[0]["input_upper_eV"] == 3.5
    rec = list(m.tolerance(matched))
    assert len(rec) == 64 and all(r["complete"] for r in rec)
    assert rec[0]["step"] is False and rec[0]["disagreed"] == 1


def test_opposite_misses():
    marks, ids = fake()
    for index, arm in enumerate(m.mount.FEEDBACK):
        j, way = m.mount.STARTS[index]
        for rec in marks[m.mount.CHILD][arm, j, way].values():
            rec["ok"] = False
    items = list(m.matches(marks, ids))
    result = list(m.tolerance(items))
    assert [x["complete"] for x in result] == [False] * 3 + [True] * 61
    assert all(x["min_work_eV"] == 0 for x in result[:3])
    assert sum(x["disagreed"] for x in result) == 0
    with pytest.raises(ValueError, match="repeated"):
        list(m.tolerance(items[:-1] + [items[0]]))


def test_isolated_coverage(monkeypatch):
    items = list(m.tolerance(list(m.matches(*fake()))))
    monkeypatch.setattr(m, "rows", lambda *args: iter(items))

    def check():
        with pytest.raises(ValueError):
            m.coverage(None)

    assert all(len(x) == 32 for x in m.coverage(None).values())
    items.append(items[0])
    check()
    items.pop()
    items[0]["complete"] = False
    check()
    items[0]["minus"] = False
    check()
    items[0]["min_work_eV"] = 0.0
    assert len(m.coverage(None)[m.mount.CHILD]) == 31
    items.reverse()
    check()


def test_provenance():
    cfg = m.mount.settings()
    src = {k: m.mount.OUT.with_name(v + ".json") for k, v in m.PLANS.items() if k != "rules"}
    src["rules"] = m.mount.CONFIG
    if not src["test"].exists():
        assert cfg["sources"]["reports/split-drive.json"] == digest(src["child"])
        return
    h = {k: digest(v) for k, v in src.items()}
    docs = {k: json.loads(v.read_bytes()) for k, v in src.items()}
    assert m.require(docs, h) == docs["test"]
    with pytest.raises(ValueError):
        m.require(docs, dict(h, parent="0" * 64))
    docs["test"]["reused"] = 0
    with pytest.raises(ValueError):
        m.require(docs, h)
