"""Exercise the shared fixture and verify that all paired measurements agree."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import return_trials as r

    return r


def test_fixture(bench):
    t = bench
    old, _ = t.s.fixed()
    drawing = t.inventory.frozen(t.PLAN)
    for i in (0, 43, 87):
        gear = t.geometry(drawing, i, old["fields"])
        assert len(gear.atoms) == t.g.SIZE
    with pytest.raises(ValueError):
        t.geometry(drawing, 0, {})


def test_need_both_sides(tmp_path, bench):
    t = bench
    pin = "a" * 64
    key = "b" * 64
    (tmp_path / "plan.sha256").write_text(pin)
    stopped = dict(failure="stopped", record=None, audit=None)
    row = dict(
        plan=pin,
        name=key,
        level=t.g.LEVEL,
        magnitude=t.g.N,
        zero=stopped,
        loads={t.g.TAG: dict(**stopped, release=None)},
    )
    for mode in t.PASSES:
        folder = tmp_path / mode / key
        (folder / t.g.PAIR).mkdir(parents=True)
        path = folder / "record.json"
        path.write_bytes(t.encode(row))
        assert t.inspect(folder, key, pin) == row
        if mode == "first":
            with pytest.raises(ValueError):
                t.collect(tmp_path, pin, {key: None})
    assert t.collect(tmp_path, pin, {key: None}) == {key: row}
    path.write_bytes(t.encode(dict(row, zero=dict(stopped, failure="different"))))
    with pytest.raises(ValueError):
        t.collect(tmp_path, pin, {key: None})
    path.write_bytes(t.encode(row))
    orphan = folder / t.g.PAIR / "-1265.bin"
    orphan.write_bytes(b"x")
    with pytest.raises(ValueError):
        t.inspect(folder, key, pin)
    row["loads"][t.g.TAG]["record"] = dict(state_sha256=t.digest(orphan))
    path.write_bytes(t.encode(row))
    with pytest.raises(ValueError):
        t.inspect(folder, key, pin)


def test_shortlist(bench):
    t = bench
    if not t.FIRST.exists():
        pytest.skip("Need the single-cycle results")
    pin = t.digest(t.players.PICKS)
    data = t.inputs(pin)
    first, rows = t.selection(pin, t.digest(t.FIRST), data)
    assert len(rows) == sum(first["counts"].values()) == 88
    assert len(first["finalists"]) == len(data[1]["unique"]) + len(first["extra"])
    assert 1 <= len(first["finalists"]) <= 9
    assert len(first["passed"]) == 6
    assert all(first["readings"][i]["passed"] for i in first["extra"].values())


def test_comparison(bench):
    t = bench
    if not t.OUT.exists():
        pytest.skip("Need the three-level comparison")
    pin = t.digest(t.players.PICKS)
    data = t.inputs(pin)
    drawing, _, profiles, old = data
    shortlist = t.digest(t.FIRST)
    first, initial = t.selection(pin, shortlist, data)
    selected = {t.g.name(drawing, i) for i in first["finalists"]}
    frozen = {k: profiles[k] for k in selected}
    rows = t.op.archive(t.RAW, None, False)
    report = t.report(pin, shortlist, drawing, first, initial, frozen, old, rows)
    assert report == json.loads(t.OUT.read_bytes())
    assert report["tests"] == 24 * len(selected)
    assert set(report["methods"]) == set(t.task.contest.METHODS)
    del rows["middle"][sorted(selected)[0]]
    with pytest.raises(ValueError):
        t.report(pin, shortlist, drawing, first, initial, frozen, old, rows)
