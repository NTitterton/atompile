import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import carve, joint
from nanollm.rival import game, league
from nanollm.workshop import constant_motor
from nanollm.workshop import tooth_rows as rows
from nanollm.workshop import two_drives as d


def test_study():
    assert digest(d.CONFIG) == d.PIN
    assert tuple(d.installations()) == d.STAGES + d.PANELS
    generated = d.installations()
    draws = [s for name in (*d.STAGES, "test") for s in generated[name]]
    assert len(set(draws)) == len(draws) == 284
    for panel, count in (("refine", 24), ("endurance", 32)):
        assert generated[panel] == generated["test"][:count]
    with pytest.raises(ValueError):
        d.mode("fine")


@pytest.mark.parametrize("side", joint.KEYS)
def test_rows_and_bond_graphs(side):
    inv = rows.inventory(side)
    assert inv.summary() == dict(
        shapes=187,
        original=44,
        new=143,
        equivalent=150,
        rejected={"Undercoordinated core or flexible terminal carbon": 687},
    )
    assert set(inv.new).isdisjoint(inv.legacy.values())
    assert set(inv.masks) | inv.duplicates.keys() | inv.rejected.keys() == set(range(1024))
    assert inv.legacy[59] == 963
    assert inv.legacy[60] == 975
    assert rows.recipe(963) == carve.PLAN[59]
    assert all(m < n and m in inv.masks for n, m in inv.duplicates.items())
    item = rows.variant(side, inv.new[0])
    carbon, hydrogen = carve.neighbors(item.part)
    assert sum(len(c) for c in carbon) + sum(len(h) for h in hydrogen) == len(item.part.bonds) * 2
    assert not set(item.retained) & set(item.removed)
    assert item.checks["center_change_angstrom"] <= 0.05
    assert len(item.caps) == len(item.part.atoms) - len(item.retained)
    for x in (True, -1, 1024, next(iter(inv.rejected)), next(iter(inv.duplicates))):
        with pytest.raises(ValueError):
            rows.variant(side, x)


@pytest.mark.parametrize("bits", [-1, 1.0, True, 1024])
def test_mask_types(bits):
    with pytest.raises(ValueError):
        rows.recipe(bits)
    with pytest.raises(ValueError):
        rows.Design(bits, 963, 82, 0, 0)


def test_mounts_and_names():
    b = game.openings()[1]
    a = rows.Design.from_build(b)
    assert a.vector == [0, 963, 82.1, -2.0, 0]
    with pytest.raises(TypeError):
        rows.Design.from_build(a)
    for kwargs in ({"clock": 16}, {"clock": False}, {"span": 78}, {"axial": float("nan")}):
        with pytest.raises(ValueError):
            replace(a, **kwargs)
    for end in [0, 1]:
        bounds = game.settings()["design"]
        b = replace(a, span=bounds["span"][end], axial=bounds["axial"][end])
        for seed in range(20):
            out = d.perturb(np.random.default_rng(seed), b, 3, True)
            assert abs(out.span - b.span) <= 3 * 0.23
            assert abs(out.axial - b.axial) <= 3 * 0.92
            assert out.masks == b.masks


def test_score_uses_all_starts_and_geometric_pairing():
    ok = dict(admissible=True, credit=0.75)
    none = dict(admissible=False, credit=0.0)
    data = dict(speed=[ok] * 4, torque=[ok] * 4)
    assert rows.score(data) == (1.0, 0.5625)
    data["torque"][1] = none
    assert rows.score(data) == (7 / 16, 0.5625 * 3 / 4)
    data["speed"][1] = none
    assert rows.score(data) == (6 / 16, 0.5625 * 3 / 4)
    data["speed"].reverse()
    assert rows.score(data) == (6 / 16, 0.5625 / 2)
    data["torque"].pop()
    with pytest.raises(ValueError):
        rows.score(data)


def test_lineages():
    stages = {s: d.entrants(s) for s in d.SOURCES[:2]}
    opportunities = dict.fromkeys(d.ARMS, 0)
    for stage in d.STAGES:
        if stage == "screen":
            assert all(len(items) == 286 for items in stages.values())
            for i, side in enumerate(joint.KEYS):
                section = slice(143 * i, 143 * (i + 1))
                index = rows.inventory(side)
                assert sorted(e.design.masks[i] for e in stages["new"][section]) == list(index.new)
                assert {e.design.masks[i] for e in stages["catalog"][section]} == set(
                    index.legacy.values()
                )
            for new, old, base in zip(*(stages[k] for k in d.ARMS), strict=True):
                assert new.ancestor() == old.ancestor() == base.ancestor()
                assert new.design.vector[2:] == old.design.vector[2:] == base.design.vector[2:]
                assert base.design.masks == base.ancestor().design.masks
        if stage in d.ROUNDS:
            for group in stages.values():
                assert len(group) == 48
                for i in range(0, 48, 6):
                    family = group[i : i + 6]
                    assert (
                        len({e.ancestor() for e in family})
                        == len({e.design.masks for e in family})
                        == 1
                    )
        if stage not in ("parents", "validation"):
            for name in d.ARMS:
                opportunities[name] += len(stages[name]) * len(d.installations()[stage])
        scores = dict.fromkeys(d.unique(stages), (0.0, 0.0))
        first = stages
        stages = d.promote(stage, stages, scores)
        if stage in d.ROUNDS:
            for name in d.ARMS:
                assert stages[name][:: 6 if stage != d.ROUNDS[-1] else 1] == first[name][::6]
    assert set(opportunities.values()) == {2968}
    winner = stages["new"]
    a = winner.ancestor()
    assert stages["recut"].design == winner.design.with_mount(a.design)
    assert stages["remount"].design == a.design.with_mount(winner.design)
    assert stages["ancestor"] == a


def test_no_test_without_a_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "SEAL", tmp_path / "choices.json")
    with pytest.raises(ValueError, match="digest"):
        d.evaluate(tmp_path, "test", "00" * 32)
    d.SEAL.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        d.evaluate(tmp_path, "test", "00" * 32)
    assert not (tmp_path / "test").exists()


def test_replay_original_and_corruptions():
    build = game.Build(*constant_motor.settings()["choices"]["trained"])
    stress = constant_motor.plan("test")[2][0]
    spec = d.mode("parents")
    design = rows.Design.from_build(build)
    with ThreadPoolExecutor(2) as pool:
        result = rows.evaluate(pool, design, stress, spec, inspect=d.inspect)
        original = game.matches(pool, [build], [stress], spec)[0]
        motor = list(
            pool.map(lambda case: constant_motor.launch(build, case, spec), stress.trials())
        )
    assert result["speed"] == original
    assert result["torque"] == [r["result"] for r in motor]
    for side, key in (
        ("speed", "admissible"),
        ("torque", "admissible"),
        ("speed", "credit"),
        ("torque", "credit"),
        ("speed", "load_work_ev"),
        ("torque", "load_work_ev"),
        ("torque", "clock"),
        ("speed", "clock"),
    ):
        bad = deepcopy(result)
        row = bad[side][0]
        row[key] = not row[key] if key == "admissible" else row[key] + 1
        with pytest.raises(ValueError):
            rows.verify(design, stress, spec, bad)
    for drive in rows.DRIVES:
        bad = deepcopy(result)
        bad[drive].reverse()
        with pytest.raises(ValueError):
            rows.verify(design, stress, spec, bad)


def test_receipts(tmp_path, monkeypatch):
    # Short fixture drawn from an already released installation. Leave the new cases untouched.
    stage = "parents"
    entry = d.entrants("opening")[0]
    groups = {"a": [entry], "b": [entry]}
    monkeypatch.setattr(d, "installations", lambda: {stage: [game.panel("test")[0]]})
    with pytest.raises((ValueError, FileNotFoundError)):
        d.run_stage(tmp_path, stage, groups, "source")
    with ThreadPoolExecutor(2) as pool:
        stamp, scores = d.run_stage(tmp_path, stage, groups, "source", pool=pool, reserve=1)
    assert stamp["machines"] == 1 and stamp["launches"] == 8
    assert d.run_stage(tmp_path, stage, groups, "source") == (stamp, scores)
    with pytest.raises(ValueError, match="input"):
        d.run_stage(tmp_path, stage, groups, "another")
    [path] = (tmp_path / stage).glob("batch-*.json.gz")
    raw = league.restore(path)
    raw["data"][0]["torque"][0]["credit"] = 2.0
    path.unlink()
    league.store(path, raw)
    with pytest.raises(ValueError):
        d.run_stage(tmp_path, stage, groups, "source")


def test_only_the_exact_earlier_host_is_compatible(monkeypatch):
    lock = json.loads(d.SEAL.read_bytes())
    prior = lock["stages"]["validation"]["host"]
    current = d.identity()
    assert {k for k, v in current["code"].items() if prior["code"][k] != v} == {
        "workshop/tooth_rows.py",
        "workshop/two_drives.py",
    }
    d.compatible(prior)
    d.compatible(current)
    for key in prior["code"]:
        bad = deepcopy(prior)
        bad["code"][key] = "0" * 64
        with pytest.raises(ValueError, match="code"):
            d.compatible(bad)
    for key in ("workshop/tooth_rows.py", "workshop/two_drives.py"):
        bad = deepcopy(prior)
        bad["code"][key] = current["code"][key]
        with pytest.raises(ValueError, match="code"):
            d.compatible(bad)
    changed = deepcopy(current)
    changed["code"]["workshop/two_drives.py"] = "0" * 64
    monkeypatch.setattr(d, "identity", lambda: changed)
    with pytest.raises(ValueError, match="code"):
        d.compatible(prior)


def test_all_scheduled_grids_match_the_graders_step_count():
    from math import ceil

    from nanollm.workshop import shims

    for schedule, mode in [(d.installations(), d.mode), (shims.sites(), shims.mode)]:
        for panel, sites in schedule.items():
            spec = mode(panel)
            for site in sites:
                for case in site.trials():
                    steps, dt = rows.speed_grid(case, spec)
                    pitch = case["pitch_ps"]
                    n, cold = spec["pitches"], case["cold"]
                    assert steps == ceil(pitch * (n + 0.5 * cold) / spec["dt"])
                    assert dt == (pitch * n + (0.5 * pitch if cold else 0)) / steps
