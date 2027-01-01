"""Check the per-parent forecasts and the carbon and bond accounting."""

import json
from copy import deepcopy

import pytest

from atompile import split_paths as s
from atompile.fetch import digest


def test_calibration_uses_nominal_signs_and_real_returns():
    stock, roots = s.inputs()
    assert len(stock.original) == 1171 and tuple(roots) == s.STARTS
    for key, row in roots.items():
        cal = row["calibration"]
        prior = cal["parent"]
        margins = s.margins(cal, prior["k_A2"])
        assert margins["parent"] == round(1e8 * (40 - max(prior["angles_mdeg"].values())))
        assert margins["parent"] < 0
        assert (margins["reference"] >= 0) == (key == "grown-019")
        for anchor, f in cal.items():
            work = [1 / k for k in prior["k_A2"]]
            assert s.project(f, work) == margins[anchor]
        assert s.margins(cal, None) == dict(parent=None, reference=None)
    with pytest.raises(ValueError):
        s.project(prior, [1.0, 0.2, 0.3, float("nan")])


def test_account_for_hydrogen_and_bonds():
    assert len(set(s.key(*p) for p in s.groups())) == 12
    for n in s.OFFSETS:
        carbon, hydrogen, edges, mass = s.formula(n)
        assert 4 * carbon == 2 * edges + hydrogen
        assert (6589 - carbon, 3506 - hydrogen) == (n, 2)
        assert mass == 121998151 - 12011 * n - 2 * 1008
        assert mass < 122000000
    for invalid in (-1, 3, True, 0.0):
        with pytest.raises(ValueError):
            s.formula(invalid)


def test_reset_split_reversal_and_arity():
    stock = s.e.Stock(frozenset(), frozenset(range(90)), (), {}, {})
    before = frozenset(range(24))
    cuts = [[91, 92], [100, 101, 102]]
    after = before.difference(range(4)).union(*cuts)

    def build(ids, rr, gap, new):
        return dict(
            parent=s.e.cut.edge.stamp(sorted(ids)),
            carbon_sha256=s.e.cut.edge.stamp(sorted(new)),
            remove=rr,
            fill=gap,
        )

    row = build(before, cuts, list(range(4)), after)
    assert s.change(stock, before, row, 1, True) == after
    next_set = after.difference([4, 5]).union([200, 201])
    one = build(after, [[200, 201]], [4, 5], next_set)
    assert s.change(stock, after, one, 1, False) == next_set
    for error in [
        dict(remove=cuts[::-1]),
        dict(remove=[[92, 91], cuts[1]]),
        dict(remove=[[91, 92], [92, 100, 101]]),
        dict(remove=[[1, 92], cuts[1]]),
        dict(fill=[0, 1, 3, 25]),
        dict(parent=row["carbon_sha256"]),
        dict(carbon_sha256="f" * 64),
    ]:
        with pytest.raises(ValueError):
            s.change(stock, before, row | error, 1, True)
    with pytest.raises(ValueError):
        s.change(stock, before, row, 1, False)
    with pytest.raises(ValueError):
        s.change(stock, before, row, 2, True)


def test_alternate_priority_and_keep_ties_stable():
    entries = [
        dict(
            carbon_sha256=k,
            margin=dict(parent=i, reference=j),
            k_A2=None if i is None else [1.0] * 4,
        )
        for k, i, j in [("e", 10, 5), ("d", 10, 3), ("a", None, None), ("f", 0, 6)]
    ]
    assert [x["carbon_sha256"] for x in s.best(entries, "parent", 9)] == list("def")
    assert [x["carbon_sha256"] for x in s.best(entries, "reference", 9)] == list("fed")
    assert not s.best(entries[2:3], "parent", 1)
    assert [x["carbon_sha256"] for _, x in s.parents(entries, 1)] == list("dfee")
    assert [x["carbon_sha256"] for _, x in s.parents(entries, 2)] == list("fdee")
    streams = s.parents(entries, 2)
    logs = [
        dict(
            parent=r["carbon_sha256"],
            anchor=a,
            examined=3,
            available=3,
            sent=2,
            skipped={"imbalance": 1},
            order="d" * 64,
        )
        for a, r in streams
    ]
    rows = [dict(stream=i, rank=r) for r in (0, 2) for i in range(4)]
    s.inspect_streams(logs, streams, rows)
    with pytest.raises(ValueError):
        s.inspect_streams(logs, streams, rows[::-1])
    broken = deepcopy(logs)
    broken[0]["skipped"] = {}
    with pytest.raises(ValueError):
        s.inspect_streams(broken, streams, rows)
    broken[0] = logs[0] | {"available": 4}
    with pytest.raises(ValueError):
        s.inspect_streams(broken, streams, rows)


def test_rebuild_split_panel_and_resume(tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("scipy")
    from types import SimpleNamespace

    from nanollm.workshop import split_paths as g
    from scripts.workshop import split_paths as runner

    stock, roots = s.inputs()
    origin = roots[s.STARTS[0]]["root"]
    assert g.source()
    x = g.menu(stock, origin, 0, False)
    assert x == g.menu(stock, origin, 0, True)
    assert (x["count"], len(x["accepted"])) == (64, 55)
    assert x["rejections"] == {"imbalance": 9}
    value = x["accepted"][0]
    ids = sorted(s.change(stock, frozenset(origin["removed"]), value, 0, True))
    driver, body = g.p.c.stock()
    part = body.build(ids).part
    assert (*g.p.composition(part), g.p.c.mass(driver.atoms) + g.p.c.mass(part.atoms)) == s.formula(
        0
    )
    args = SimpleNamespace(root=tmp_path, reserve_gb=1)
    info = runner.tag("measure", "a" * 64, s.STARTS[0], 0, 0)
    assert runner.step(args, info, x) == x
    with pytest.raises(ValueError):
        runner.step(args, info, x)
    with pytest.raises(ValueError):
        runner.step(args, dict(info, menus="b" * 64))
    file = runner.io_ops.location(tmp_path, info)
    rec = json.loads(file.read_bytes())
    rec["value"]["count"] += 1
    file.write_text(json.dumps(rec))
    with pytest.raises(ValueError):
        runner.step(args, info)


def test_all_menus_when_published():
    if not s.MENU.exists():
        pytest.skip("Waiting for both geometry orders")
    book, stock, roots = s.prepared(digest(s.MENU))
    assert len(book["panels"]) == 12
    assert sum(v["count"] for v in book["panels"].values()) == 3220
    assert [
        sum(len(book["panels"][s.key(k, n)]["accepted"]) for k in roots) for n in s.OFFSETS
    ] == [396, 674, 810]
    assert stock.counts == (6589, 3506, 11425)


def test_public_comparison_when_ready():
    if not s.SEARCH.exists():
        pytest.skip("Waiting for the two search traversals")
    report = s.locked(digest(s.SEARCH))
    assert report["traversals"] == 2
    assert 1880 <= report["trials"] <= 1880 + 12 * s.COUNT * s.DEPTH
    assert 0 < len(report["jobs"]) <= 36
    assert report["unique"] <= report["trials"]
    assert {k for ticket in report["tickets"].values() for k in ticket.values()} == set(
        report["jobs"]
    )
    assert all(set(ticket) == set(s.NOMINEES) for ticket in report["tickets"].values())
