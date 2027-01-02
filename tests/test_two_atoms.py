"""Two-carbon repair identities, physical checks and search decisions."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from atompile import two_atoms as s
from atompile.fetch import digest


@pytest.fixture(scope="module")
def system():
    stock, roots = s.inputs()
    return stock, roots[s.START]


def test_starting_loads(system):
    stock, root = system
    cal = root["calibration"]
    assert s.predictions(cal, cal["k_A2"]) == cal["angles_mdeg"]
    assert s.e.margin(cal, cal["k_A2"]) < 0
    assert sum(x > 40 for x in cal["angles_mdeg"].values()) == 2
    assert len(root["previous"]) == 3395 and len(root["known"]) == 13
    assert len(root["root"]["removed"]) == len(stock.original) + 35
    for group, expected in zip(s.GROUPS, (121888036, 121874009, 121886020, 121898031), strict=True):
        c, h, cc, m = s.formula(group)
        assert m == expected < 121900000 and 4 * c == 2 * cc + h
        assert c == 6578 + s.NET[group]
        assert h == (3504 if group == "restore" else 3502)
    for x in (0, 2, True, "add-0", "remove", []):
        with pytest.raises(ValueError):
            s.formula(x)


def test_restore_and_resume(system, tmp_path, monkeypatch):
    pytest.importorskip("ase")
    pytest.importorskip("scipy")
    from nanollm.workshop import two_atoms as g
    from scripts.workshop import two_atoms as run

    stock, root = system
    k = "restore"
    assert len(g.source()) > 10
    ids = root["root"]["removed"]
    moves = list(g.candidates(ids, k))
    assert len(moves) == 31 and all(not c and len(a) == 2 for c, a in moves)
    cut, gap = moves[0]
    a = g.inspect(stock, root, k, cut, gap)
    child = s.change(stock, root, k, a)
    assert set(child) == set(ids).difference(gap)
    driver, body = g.p.c.stock()
    assert g.p.composition(body.build(child).part) == s.formula(k)[:3]
    with pytest.raises(g.p.c.Rejected, match="measured"):
        g.inspect(stock, dict(root, known=[a["carbon_sha256"]]), k, cut, gap)
    for bad in (
        dict(a, fill=gap[::-1]),
        dict(a, remove=[1]),
        dict(a, seen_spring=not a["seen_spring"]),
        dict(a, carbon_sha256="0" * 64),
        dict(a, caps=True),
        dict(a, parent="f" * 64),
        dict(a, center_change_A=0.051),
        dict(a, fill=[gap[0], gap[0]]),
    ):
        with pytest.raises(ValueError):
            s.change(stock, root, k, bad)
    with pytest.raises(ValueError):
        s.change(stock, root, "add-2", a)
    monkeypatch.setattr(g.elastic, "stiffness", lambda part: None)
    panel = {"accepted": [a]}
    records = g.measure(stock, root, k, panel, False)
    assert g.measure(stock, root, k, panel, True) == records
    assert records[0]["k_A2"] is None
    with pytest.raises(ValueError, match="twelve"):
        s.evaluate_panel(stock, root, k, panel, records)
    args = SimpleNamespace(root=tmp_path, reserve_gb=1)
    info = run.tag("measure", "a" * 64, k)
    assert run.step(args, info, records) == records
    with pytest.raises(ValueError):
        run.step(args, info, records)
    with pytest.raises(ValueError):
        run.step(args, dict(info, menus="b" * 64))
    path = run.io_ops.location(tmp_path, info)
    saved = json.loads(path.read_bytes())
    saved["value"][0]["margin"] = 0
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        run.step(args, info)


def test_equal_estimates_keep_all_restorations(system):
    pytest.importorskip("ase")
    pytest.importorskip("scipy")
    from nanollm.workshop import two_atoms as g

    stock, root = system
    k = "restore"
    known = root["calibration"]
    moves = list(g.candidates(root["root"]["removed"], k))
    rows = [g.inspect(stock, root, k, c, a) for c, a in moves[:14]]
    estimates = [
        dict(
            carbon_sha256=q["carbon_sha256"],
            k_A2=known["k_A2"],
            margin=s.e.margin(known, known["k_A2"]),
        )
        for q in rows
    ]
    panel = {"accepted": rows}
    p, jobs = s.evaluate_panel(stock, root, k, panel, estimates)
    assert len(p["complete"]) == len(jobs) == 14
    assert p["finalists"] == sorted(jobs)[:12]
    with pytest.raises(ValueError):
        s.evaluate_panel(stock, root, k, panel, estimates[::-1])
    estimates[-1]["margin"] = 0
    with pytest.raises(ValueError):
        s.evaluate_panel(stock, root, k, panel, estimates)


def test_qualified_ledgers():
    if not s.MENU.is_file():
        pytest.skip("Awaiting geometry panels")
    book, stock, roots = s.prepared(digest(s.MENU))
    assert len(book["panels"]) == 4
    assert sum(len(p["accepted"]) for p in book["panels"].values()) == 243
    assert sum(p["rejections"].get("imbalance", 0) for p in book["panels"].values()) == 74
    assert s.START in roots and stock.original


def test_public_search():
    if not s.SEARCH.exists():
        pytest.skip("Awaiting reverse-order search")
    doc = s.locked(digest(s.SEARCH))
    assert doc["trials"] == doc["unique"] == 243 and len(doc["jobs"]) == 67
    assert len(doc["panels"]["restore"]["complete"]) == 31
    for group, p in doc["panels"].items():
        assert len(p["finalists"]) == 12
        assert bool(p["complete"]) == (group == "restore")
        assert all(doc["jobs"][j]["mass_mDa"] == p["mass_mDa"] for j in p["finalists"])
