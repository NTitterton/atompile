"""Second split identities, physical checks and search decisions."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from atompile import second_split as s
from atompile.fetch import digest


@pytest.fixture(scope="module")
def system():
    stock, roots = s.inputs()
    return stock, roots[s.START]


def test_counts_and_prior_calibration(system):
    stock, root = system
    angles = root["calibration"]
    assert s.predictions(angles, angles["k_A2"]) == angles["angles_mdeg"]
    assert s.e.margin(angles, angles["k_A2"]) == 25_207_154
    assert not s.promptable(angles, None)
    for loss, mass in zip((7, 10, 14), (121898031, 121861998, 121813954), strict=True):
        c, h, cc, measured = s.formula(loss)
        assert (c, h) == (6588 - loss, 3502)
        assert cc == 11424 - 2 * loss + 1
        assert 4 * c == 2 * cc + h
        assert mass == measured < 121_900_000
    assert len(root["root"]["removed"]) == len(stock.original) + 25
    for n in (True, 7.0, 0, 3, 15):
        with pytest.raises(ValueError):
            s.formula(n)
    recalculated = s.predictions(angles, [x * 2 for x in angles["k_A2"]])
    assert recalculated == {tag: a / 2 for tag, a in angles["angles_mdeg"].items()}


def test_distinct_ancestors_and_rank():
    def sample(a, n, margin):
        return dict(carbon_sha256=f"{n:064x}", ancestor=a, margin=margin)

    rows = [
        sample("a", 1, 10),
        sample("a", 2, 10),
        sample("c", 3, 2),
        sample("d", 4, 0),
        sample("e", 5, -5),
        sample("f", 6, None),
    ]
    assert s.parents(rows[::-1]) == [rows[i] for i in (0, 2, 3, 4)]
    assert s.parents(rows[:4]) == [rows[i] for i in (0, 2, 3, 1)]
    assert s.parents(rows[:2]) == rows[:2]
    assert s.parents([rows[-1]]) == []


def test_valid_split_and_resume(tmp_path, system, monkeypatch):
    pytest.importorskip("ase")
    pytest.importorskip("scipy")
    from nanollm.workshop import second_split as g
    from scripts.workshop import second_split as run

    stock, root = system
    origin = root["root"]
    assert len(g.source()) > 4
    before = frozenset(origin["removed"])
    driver, body = g.p.c.stock()
    built = body.build(sorted(before))
    assert g.p.composition(built.part) == (6588, 3504, 11424)
    assert g.elastic.stiffness(built.part) == root["calibration"]["k_A2"]
    for removal, fill in g.candidates(sorted(before), 7):
        try:
            v, ids = g.inspect(stock, before, 7, removal, fill, set())
        except g.p.c.Rejected as exc:
            assert str(exc) == "imbalance"
        else:
            break
    else:
        pytest.fail("No valid child")
    assert sorted(s.change(stock, before, v, 7, True)) == ids
    with pytest.raises(g.p.c.Rejected, match="repeated"):
        g.inspect(stock, before, 7, removal, fill, {v["carbon_sha256"]})
    for bad in (
        dict(v, remove=removal[::-1]),
        dict(v, parent="0" * 64),
        dict(v, fill=fill + [fill[0]]),
        dict(v, carbon_sha256="f" * 64),
    ):
        with pytest.raises(ValueError):
            s.change(stock, before, bad, 7, True)
    for n, first in ((10, True), (7, False)):
        with pytest.raises(ValueError):
            s.change(stock, before, v, n, first)
    # Failure in the solver still produces a complete attempted round.
    monkeypatch.setattr(g.elastic, "stiffness", lambda part: None)
    start = {origin["carbon_sha256"]: before}
    panel = {"accepted": [v]}
    measured = g.measure(stock, root, 7, start, [], panel, 0, False)
    assert g.measure(stock, root, 7, start, [], panel, 0, True) == measured
    s.check_stage(stock, root, 7, panel, start, [], measured, 0)
    assert s.parents(measured["rows"]) == []
    broken = dict(measured, rows=[dict(measured["rows"][0], margin=0)])
    with pytest.raises(ValueError):
        s.check_stage(stock, root, 7, panel, {origin["carbon_sha256"]: before}, [], broken, 0)
    args = SimpleNamespace(root=tmp_path, reserve_gb=1)
    info = run.tag("measure", "a" * 64, s.START, 7, 0)
    assert run.step(args, info, measured) == measured
    with pytest.raises(ValueError):
        run.step(args, info, measured)
    with pytest.raises(ValueError):
        run.step(args, dict(info, menus="b" * 64))
    path = run.io_ops.location(tmp_path, info)
    saved = json.loads(path.read_bytes())
    saved["value"]["round"] += 1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        run.step(args, info)


def test_qualified_ledgers():
    if not s.MENU.is_file():
        pytest.skip("Awaiting geometry panels")
    doc, stock, roots = s.prepared(digest(s.MENU))
    assert len(doc["panels"]) == 3
    assert sum(len(v["accepted"]) for v in doc["panels"].values()) == 2243
    assert sum(v["rejections"]["imbalance"] for v in doc["panels"].values()) == 1321
    assert s.START in roots and stock.original


def test_public_search():
    if not s.SEARCH.exists():
        pytest.skip("Awaiting reverse-order search")
    doc = s.locked(digest(s.SEARCH))
    assert 2243 <= doc["unique"] == doc["trials"] <= 3395
    assert doc["solved"] <= doc["trials"]
    for k, v in doc["panels"].items():
        assert k == s.key(s.START, v["loss"])
        assert 1 <= v["ancestors"] <= len(v["finalists"]) <= 16
        first = doc["jobs"][v["initial"]]
        best = doc["jobs"][v["finalists"][0]]
        assert first["margin"] <= best["margin"]
        assert v["trace"][0]["champion"] == first["carbon_sha256"]
        assert first["visit"][0] == 0
        assert all(doc["jobs"][q]["mass_mDa"] == v["mass_mDa"] for q in v["finalists"])
