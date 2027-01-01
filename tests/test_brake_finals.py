"""Keep the two nomination routes and the two numerical limits separate."""

import pytest

from atompile import brake_finals as g

d, t, loads = g.d, g.t, g.loads


def fake_report():
    codes = [
        w
        for w in sorted(d.names([d.pattern(d.REFERENCE, k) for k in d.PAIRS], "repeat"))
        if w.count("0") == 14
    ]
    return dict(
        nominations={"learned": d.REFERENCE, "search": codes[0]},
        integrate=[codes[0]],
        order=codes[:24],
    )


def test_resolve_entries():
    f = fake_report()
    first = f["order"][0]
    assert g.roster(f) == [first]
    f["nominations"]["learned"] = first
    assert g.roster(f) == [first]
    f["nominations"]["learned"] = "1" + "0" * 15
    with pytest.raises(ValueError):
        g.roster(f)
    f["integrate"] = sorted(f["nominations"].values())
    assert g.roster(f) == f["integrate"]
    assert len(g.keys(g.roster(f))) == 320
    f["nominations"]["search"] = "0" * 15 + "1"
    with pytest.raises(ValueError):
        g.roster(f)


def test_design_limits():
    for names in ([], [d.REFERENCE], ["1" * 16], ["0" * 15 + "1"] * 2, ["z"]):
        with pytest.raises(ValueError):
            g.keys(names)


def test_both_counts_and_work_required():
    a, b = loads.PANELS

    def compare(overlap, left, right, gain, other):
        def change(x):
            return dict(change=None if x is None else dict(uniform_fraction=x))

        report = dict(change=overlap, matched_work={a: change(gain), b: change(other)})
        return g.success(report, {a: left, b: right})

    assert compare(1, 2, 3, 0.02, 0.0001)["both"]
    for args in (
        (0, 2, 3, 0.02, 0.01),
        (1, 2, 0, 0.02, 0.01),
        (1, -1, 3, 0.02, 0.01),
        (1, 1, 1, -0.00001, 0.01),
        (1, 1, 1, 0.01, 0.0),
        (1, 1, 1, None, None),
    ):
        assert not compare(*args)["both"]
    with pytest.raises(ValueError):
        g.success({}, {})


def test_one_launch_per_code(monkeypatch):
    w = "0" * 15 + "1"
    drawings = {w: {"name": w, "moment_Da_A2": 1.2, "mass_mDa": loads.MASS}}

    def decode(row, moment, spec):
        j = row["key"][1]
        assert moment == 1.2
        return {
            key: {"ok": key[0] != 4 and row["key"][3] != 4 or key[0] == 1}
            for key in loads.CODE
            if key[0] == j
        }

    monkeypatch.setattr(loads, "decode", decode)
    data = [dict(key=list(k), records=[]) for k in g.keys([w])]
    result = g.join(drawings, data, {})
    assert len(loads.robust(result[w])) == 8
    assert len(data) == 160
    for invalid in (data[:-1], data[::-1], data + [data[0]]):
        with pytest.raises(ValueError):
            g.join(drawings, invalid, {})
    drawings[w]["mass_mDa"] += 1
    with pytest.raises(ValueError):
        g.join(drawings, data, {})


def test_contacts_if_available():
    if not g.OUT.exists():
        pytest.skip("Waiting for paired direct integration")
    result = d.read(g.OUT, t.digest(g.OUT))
    assert result["archive"] == t.digest(g.TAPE)
    assert result["recorded"] == result["repeated"] == 1280 * len(result["names"])
    assert result["reused"] == 1280
    assert result["profiles"][d.REFERENCE]["robust"] == 81
    assert result["nominations"] == d.read(t.OUT, result["finalists"])["nominations"]
    for method, comparison in result["evaluation"].items():
        assert comparison["joint"]["both"] == result["joint"][method]
        assert comparison["word"] == result["nominations"][method]
        assert comparison["direct"] == result["profiles"][comparison["word"]]["robust"]
        if result["joint"][method]:
            assert comparison["direct"] > 81
            assert min(comparison["joint"]["uniform_change"].values()) > 0
            assert min(comparison["joint"]["step_changes"].values()) > 0


def test_single_resolution_energy_keeps_its_own_successes():
    fast, precise = loads.PANELS
    start = loads.CODE[7]
    ok = dict(
        ok=True,
        supply_eV=41.0,
        work_eV=36.0,
        uniform_eV=31.0,
        mean_torque_pN_nm=981.0,
        power_nW=7.0,
    )
    rejected = dict(ok=False)
    data = [{fast: {start: ok}, precise: {start: rejected}} for _ in loads.STEPS]
    result = g.single_step(data, data, {start}, fast)
    assert result["change"]["uniform_fraction"] == 0
    assert result["reference"]["samples"] == 5
    assert g.single_step(data, data, set(), precise)["change"] is None
    with pytest.raises(ValueError):
        g.single_step(data, data, {start}, precise)
