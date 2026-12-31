"""Recover the two nominal comparison machines from the immutable archives."""

from copy import deepcopy

import pytest

from nanollm.workshop import cut_loads as r

g = r.g


def test_calibration():
    rows = r.calibration()
    assert len(rows) == 64 and {q["key"][-1] for q in rows} == {2}
    assert {q["key"][2] for q in rows} == set(r.earlier())
    first = deepcopy(rows[0])
    key = first["key"]
    with pytest.raises(ValueError):
        r.group(key)
    key[-1] = 0
    with pytest.raises(ValueError):
        r.group(key, first["records"])
    with pytest.raises(ValueError):
        g.decode(first, r.m.p.assembly(key[2])[1]["moment_Da_A2"], r.cfg.settings())


def test_no_extra_nominal_duplicates():
    a, b = r.earlier()

    def previous(w):
        return [dict(key=[p, j, w], records=[]) for p, j, w in g.old.cases([w])]

    groups = [(previous(a), {a}), (previous(b), {b})]
    accepted = r.aligned(groups, [a, b])
    assert [row["key"] for row in accepted] == [[*k, 2] for k in g.old.cases([a, b])]
    with pytest.raises(ValueError):
        r.aligned(groups + groups, [a, b])
    groups[0][0].pop()
    with pytest.raises(ValueError):
        r.aligned(groups, [a, b])


def test_original_and_reversed_groups(tmp_path, monkeypatch):
    names = sorted([*r.earlier(), "3" * 16])
    keys = g.groups(names)
    monkeypatch.setattr(r, "prepare", lambda *args: (dict(names=names), None))
    monkeypatch.setattr(r.cfg, "budget", lambda *args: None)
    seen = []

    def visit(root, phase, key, study, reserve):
        r.path(root, phase, key).touch()
        seen.append(key)
        return 2

    monkeypatch.setattr(r, "visit", visit)
    with pytest.raises(ValueError):
        r.run("repeat", tmp_path, "a" * 64, 1, 10)
    for phase in r.m.PHASES:
        r.run(phase, tmp_path, "a" * 64, 1, 10)
    assert seen == keys + keys[::-1]
    (tmp_path / "measure" / "unknown.json.gz").touch()
    with pytest.raises(ValueError):
        r.inventory(tmp_path, "measure", dict(names=names))
    with pytest.raises(ValueError):
        r.run("measure", tmp_path, "a" * 64, 0, 10)


def test_nominal():
    if not r.finals.OUT.exists():
        pytest.skip("Need the direct nominations")
    stamp, rows = r.prepare(r.digest(r.finals.OUT), False)
    assert len(rows) == 32 * len(stamp["names"])
    assert {row["key"][2] for row in rows} == set(stamp["names"])


def test_complete():
    if not r.OUT.exists():
        pytest.skip("Need all service loads")
    report = r.archive("check", None, r.digest(r.finals.OUT), 10)
    n = len(report["names"])
    assert report["recorded"] == report["repeated"] == 1024 * n
    assert report["reused"] == 256 * n
    assert report["improved"] == (report["change"] > 0)
    for v in report["scores"].values():
        assert v["robust"] <= min(v["counts"])
        assert v["counts"][2] == v["robust"] + len(v["nominal_only"])
