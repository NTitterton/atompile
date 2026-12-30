"""Matched decisions, pair identification and restricted force templates."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import force_choices as g
from nanollm.workshop import force_choices as w


def test_schedule():
    spec = w.settings()
    assert len(spec["gears"]) == 7
    template = w.lammps.initialization(7).replace("CH.airebo", '"/tmp/test/CH.airebo"')
    for k, (style, file) in w.SCHEDULE.items():
        cmd = w.rewrite(template, k)
        assert "pair_style " + style + "\n" in cmd
        assert f'pair_coeff * * "/tmp/test/{file}" C H\n' in cmd
        if k == "original":
            assert cmd == template
    with pytest.raises(ValueError, match="Unknown"):
        w.rewrite(template, "other")
    for bad in (template + template, template.replace("C H", "H C"), ""):
        with pytest.raises(ValueError, match="template"):
            w.rewrite(bad, "morse")


def test_parameter_hashes(tmp_path):
    with pytest.raises(ValueError):
        w.parameters(tmp_path, "unknown")
    for k, (_, file) in w.SCHEDULE.items():
        (tmp_path / file).write_bytes(b"wrong source")
        with pytest.raises(ValueError, match="Different potential"):
            w.parameters(tmp_path, k)


def test_extra_carbon_contact():
    x = np.array([[0.0, 0, 0], [3.0, 0, 0], [1.9, 0, 0], [0.5, 0, 0], [0, 2.0, 0]])
    graph = w.distance_map(np.array([[0, 1], [1, 2], [2, 3], [2, 4]]))
    part = SimpleNamespace(atoms=SimpleNamespace(numbers=np.array([6, 6, 6, 1, 6]), xyz=x))
    extra = w.carbon_pairs(part, x, graph)
    assert extra == [dict(pair=[0, 2], hops=2, distance_A=1.9, initial_A=1.9)]
    assert w.steps(graph, 0, 3) == 3
    with pytest.raises(ValueError, match="Disconnected"):
        w.steps({1: {0}, 0: {1}, 2: set()}, 1, 2)


def test_invalid_audits():
    row = dict(
        index=0,
        energy_error_eV=1e-9,
        force_error_eV_A=1e-9,
        sites=6,
        hub=1,
        free=4,
        rim=1,
        difference_pN_nm=[2.0, 1.25],
        holding_pN_nm=0.8,
        error_pN_nm=0.2,
        close=[dict(pair=[2, 4], distance_A=1.82, hops=3)],
    )
    report = w.summarize({"test": [row]})
    assert report["longest_route"] == 3 and report["shortest_distance_A"] == 1.82
    for key, value in (
        ("index", 1),
        ("energy_error_eV", 4e-5),
        ("error_pN_nm", 1),
        ("sites", 8),
        ("close", row["close"] * 2),
    ):
        with pytest.raises(ValueError):
            w.summarize({"test": [{**row, key: value}]})


def test_matched_outcomes():
    cfg = w.d.read(Path("configs/compliance.json"))
    known = w.d.read(w.d.EARLIER)["readings"]
    ok = dict(failure=None, readings=known["ring"])
    fail = dict(failure=None, readings=known["reference"])
    stop = dict(failure="interruption", readings=known["ring"][:1])
    plan = dict(
        drawings={
            k: dict(mass_mDa=m) for k, m in zip(["a", "b", "c"], [100, 100, 125], strict=True)
        }
    )
    trials = {m: dict(a=ok, b=ok, c=ok) for m in g.MODES}
    trials["morse"] = dict(a=fail, b=stop, c=ok)
    result = g.score(cfg, plan, trials)
    assert result["totals"]["morse"] == dict(failed=1, passed=1, unresolved=1)
    assert result["leaders"]["original"]["lightest"] == ["a", "b"]
    assert result["leaders"]["both"]["lightest"] == ["c"]
    assert result["comparisons"]["morse"]["a"]["change"]["peak_mdeg"] < 0
    assert result["comparisons"]["morse"]["b"]["change"]["zero_mdeg"] is None
    q = deepcopy(trials)
    q["morse"]["c"] = fail
    assert g.score(cfg, plan, q)["leaders"]["both"]["minimum_mDa"] is None
    q["original"].pop("b")
    with pytest.raises(ValueError, match="Incomplete comparison"):
        g.score(cfg, plan, q)


def test_measured_passes_and_stops():
    from nanollm.workshop.body_archive import compressed

    plan, result, audit = map(w.d.read, (w.PLAN, w.RESULT, w.AUDIT))
    raw = compressed(w.RAW, 12_000_000)
    assert result["plan"] == audit["plan"] == w.d.digest(w.PLAN)
    assert result["audit"] == w.d.digest(w.AUDIT)
    assert result["trials"] == w.d.digest(w.RAW)
    actual = g.score(w.d.read(Path("configs/compliance.json")), plan, raw)
    assert all(result[k] == v for k, v in actual.items())
    assert actual["leaders"]["both"]["qualifiers"] == ["ring"]
    assert audit["summary"] == w.summarize(audit["records"])
    assert actual["states"] == audit["summary"]["points"] == 315
    assert {
        c["hops"] for rows in audit["records"].values() for row in rows for c in row["close"]
    } == {2}
    for field, outcomes in actual["drawings"].items():
        for gear, row in outcomes.items():
            if row["grade"]["status"] == "unresolved":
                assert row["peak_mdeg"] is None
                assert [0, "angle bound"] in row["grade"]["invalid"]
                assert abs(raw[field][gear]["readings"][0]["angle_mdeg"]) >= 500
