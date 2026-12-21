import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import confirmation


def cfg():
    return json.loads(Path("configs/confirmation.json").read_bytes())


def test_holdout_plan_keeps_crossovers_and_matching_first_repeat():
    plan = cfg()
    design = confirmation.suite(plan)
    assert design == confirmation.suite(plan)
    cases = design["confirm"]
    assert len(cases) == 193 and cases[0]["stratum"] == -1
    assert design["refine"] == design["long"] and len(design["long"]) == 49
    for k, regime in enumerate(design["regimes"]):
        records = [r["trial"] for r in cases[1:] if r["stratum"] == k]
        assert len(records) == 16
        assert Counter(r["start"] for r in records) == dict.fromkeys(range(8), 2)
        assert {r["load_pn_nm"] for r in records} == {regime["load"]}
        assert all(np.sign(r["span_delta"]) == regime["span_sign"] for r in records)
        assert all(np.sign(r["axial_delta"]) == regime["axial_sign"] for r in records)
        assert all(0.99 <= r["scale"] <= 1.01 for r in records)
        for i in range(0, 16, 4):
            assert sum(r["cold"] for r in records[i : i + 4]) == 1
            assert [r["pitch_ps"] for r in records[i : i + 4]] == plan["pitch"]
    assert all(row == cases[row["index"]] for row in design["long"])
    earlier = json.loads(Path("configs/mount-game.json").read_bytes())
    for prev in earlier["protocol"].values():
        assert not set(prev["pitch"]).intersection(plan["pitch"])
        assert not set(prev["load"]).intersection(plan["load"])
    with pytest.raises(ValueError):
        confirmation.suite(dict(plan, repeats=3))


def test_factorial_teeth_and_mounting():
    orig = dict(
        mix1=[28, 59, 79.75, 6, 0],
        trim_league=[5, 59, 80.5, -6, 10],
        trim_random=[60, 11, 78.75, -4, 3],
        pure=[5, 59, 80.5, -6, 3],
    )
    table = confirmation.programs(orig)
    assert table["new_cuts_prior_mount"] == [28, 59, 80.5, -6, 10]
    assert table["prior_cuts_new_mount"] == [5, 59, 79.75, 6, 0]
    assert table["candidate_intact"] == [0, 0, 79.75, 6, 0]
    assert table["prior_intact"] == [0, 0, 80.5, -6, 10]
    assert all(a in table and b in table for a, b in cfg()["contrasts"])
    with pytest.raises(ValueError):
        confirmation.programs(dict(orig, mix1=[5, 59, 80.5, -6, 10]))


def test_differences_compare_paired_stresses_and_preserve_repeats():
    from atompile import confirmation as report

    plan = cfg()
    suites = confirmation.suite(plan)
    ok = dict(
        admissible=True,
        status="completed",
        accurate=True,
        delivery_fraction=0.8,
        positive_work_ev=1.0,
        load_work_ev=0.8,
        delta_energy_ev=0.0,
    )
    bad = dict(admissible=False, status="slipped", accurate=False)
    first = [bad] + [ok] * 192
    prior = [ok] + [bad] * 192
    records = dict(mix1=first, trim_league=prior)
    out = report.compare(records, suites["confirm"], plan)
    assert out["designs"]["mix1"]["cold_passes"] == 48
    assert out["designs"]["trim_league"]["stress"]["balanced"] == 0
    diff = out["contrasts"]["mix1_vs_trim_league"]
    assert diff["passed"]["low"] == diff["passed"]["high"] == 1.0
    assert diff["credit"]["difference"] == pytest.approx(0.8)
    assert diff["both_passed"] == 0
    full = dict(confirm=records, refine=dict(mix1=[bad] * 49), long=dict(trim_league=[ok] * 49))
    change = report.stability(full, dict(suites=suites))
    assert change["refine"]["mix1"]["lost"] == 48
    assert change["long"]["trim_league"]["gained"] == 48
    assert change["long"]["trim_league"]["changed"][-1] == 11 * 16 + 4
    with pytest.raises(ValueError, match="Unmatched"):
        report.matched([1, 2], [3], np.ones((2, 2)), [0.0, 1.0])


def test_trial_archive_is_replayable_and_compared_by_identity(tmp_path):
    from atompile import confirmation as report

    plan = cfg()
    grid = confirmation.suite(plan)
    name = "mix1"
    duty = dict(load=810, pitch=54, support=8, goal="delivery")
    config = dict(duty=duty, **plan["protocol"])
    desc = dict(cfg=config, plan=plan, suites=grid, choices={name: [28, 59, 79.75, 6, 0]})
    record = dict(
        status="unseated", steps=0, reason="contact", utility=-1.0, accurate=False, admissible=False
    )
    values = {name: [record] * 193}
    target = tmp_path / "stats.parquet"
    rows = report.emit(desc, values, "hash", "confirm")
    info = report.write(target, rows, report.SCHEMA)
    assert info["rows"] == 193
    replay = report.read_cases(target, info, "confirm", desc, "hash")
    assert all(not r["admissible"] for r in replay[name])
    with pytest.raises(ValueError, match="program"):
        report.read_cases(target, info, "confirm", desc, "wrong")


def test_portable_xyz_agrees_with_connection_table_and_has_two_bodies():
    root = Path("examples/assembly")
    xyz = (root / "candidate.xyz").read_text().splitlines()
    mol = (root / "candidate.mol").read_text().splitlines()
    sites, bonds = map(int, mol[5].split()[3:5])
    assert sites == int(xyz[0]) == len(xyz) - 2 == 15072 and bonds == 22512
    assert "driver sites 1-4374, follower sites 4375-15072" in xyz[1]
    symbols = {}
    for i, (raw, record) in enumerate(zip(xyz[2:], mol[7 : 7 + sites], strict=True), 1):
        fields = record.split()
        assert fields[:3] == ["M", "V30", str(i)] and fields[3:7] == raw.split()
        assert all(np.isfinite(float(v)) for v in fields[4:7])
        symbols[i] = fields[3]
    adj = {k: set() for k in symbols}
    assert mol[9 + sites + bonds :] == ["M  V30 END BOND", "M  V30 END CTAB", "M  END"]
    for i, record in enumerate(mol[9 + sites : 9 + sites + bonds], 1):
        row = record.split()
        assert row[:4] == ["M", "V30", str(i), "1"]
        a, b = map(int, row[4:])
        assert (a <= 4374) == (b <= 4374) and a != b and a not in adj[b]
        adj[a].add(b)
        adj[b].add(a)
    counts = Counter((symbols[k], len(edges)) for k, edges in adj.items())
    assert counts == {("C", 3): 1728, ("C", 4): 8832, ("H", 1): 4512}
    for front, end in ((1, 4374), (4375, 15072)):
        stack = [front]
        component = {front}
        while stack:
            neighbors = adj[stack.pop()] - component
            component.update(neighbors)
            stack.extend(neighbors)
        assert component == set(range(front, end + 1))
