"""Keep the engineering follow-up disjoint from the frozen four-to-one test."""

import importlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from atompile.fetch import digest
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import reducer


@pytest.fixture
def turns(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("reducer_turns")


def parent():
    return json.loads(Path("reports/snapshots.json").read_bytes())["snapshots"]["atompile"][
        "sha256"
    ]


def verify(r, design, pitches):
    if r["status"] == "unseated":
        assert r["failures"] == ["unseated"] and r["steps"] == r["credit"] == 0
        return
    completed = r["status"] == "completed"
    delivery = r["delivery_fraction"]
    err = r["energy_error_fraction"]
    if completed:
        spent = r["positive_work_ev"] + max(-r["delta_energy_ev"], 0)
        assert delivery == pytest.approx(r["load_work_ev"] / spent, abs=1e-10)
    else:
        assert delivery is None
    checks = dict(
        completed=completed,
        ratio=r["ratio_fraction"] is not None and abs(r["ratio_fraction"] - 1) <= 0.05,
        throughput=0.8 <= r["throughput"] <= 1.2,
        settled=0.9 <= r["late_throughput"] <= 1.1,
        support=r["peak_reaction_nn"] <= 8,
        clearance=r["min_r_over_sigma"] >= 0.68,
        phase=r["peak_phase_teeth"] <= 0.30,
        energy=err <= 0.005 and delivery is not None and 0 <= delivery <= 1 + 2 * err + 1e-8,
    )
    assert r["failures"] == [k for k, ok in checks.items() if not ok]
    ideal = 2 * math.pi * abs(design.load) / EV_TO_PN_NM * pitches / 32
    assert r["credit"] == pytest.approx(
        min(r["load_work_ev"] / ideal, 1) if all(checks.values()) else 0
    )
    if pitches == 32:
        assert r["admissible"] == all(checks.values())
        assert r["ideal_work_ev"] == pytest.approx(ideal)
        assert r["torque_pn_nm"] == pytest.approx(design.load * design.gain / 4)
        assert r["work_vs_ideal"] == pytest.approx(r["load_work_ev"] / ideal)
        turns = (
            -math.copysign(1.0, design.load)
            * r["elapsed_ps"]
            / (32 * design.pitch)
            * r["throughput"]
        )
        assert r["follower_turns"] == pytest.approx(turns, abs=1e-11)
        loss = r["load_work_ev"] + r["mount_heat_ev"]
        delta = r["delta_energy_ev"]
        residual = r["net_work_ev"] - loss - delta
        denom = max(r["positive_work_ev"], loss, abs(delta), 1e-8)
        assert err == pytest.approx(abs(residual) / denom, abs=1e-11)


def test_check_short_measurements_and_selection(turns):
    study = json.loads(Path("reports/reducer-probe.json").read_bytes())
    for screen, n in (("spacing", 75), ("second", 60), ("motor", 72)):
        data = study[screen]
        cases = turns.probe.screen(screen)
        assert data["pitches"] == 8 and data["snapshot"] == parent()
        assert data["probe"] == digest(Path(turns.probe.__file__))
        assert len(cases) == len(set(cases)) == len(data["rows"]) == n
        assert Counter(r["status"] for r in data["rows"]) == data["status"]
        for row, case in zip(data["rows"], cases, strict=True):
            assert row["case"] == asdict(case)
            verify(row, case, 8)
        assert (
            sum(not x["failures"] for x in data["rows"])
            == data["passes"]
            == (5 if screen == "motor" else 0)
        )
    rows = study["motor"]["rows"]
    winners = tuple(i for i, r in enumerate(rows) if not r["failures"])
    assert winners == turns.CANDIDATES
    assert (
        tuple(
            max(
                (i for i in winners if rows[i]["case"]["load"] == load),
                key=lambda i: rows[i]["credit"],
            )
            for load in (1080, 1620)
        )
        == turns.SELECTED
    )


def test_check_fresh_disturbances_and_controls(turns):
    trials = list(turns.plan())
    assert len(trials) == len(set(trials)) == 85
    assert Counter(t.dt for t in trials) == {0.02: 75, 0.01: 5, 0.005: 5}
    sets = defaultdict(dict)
    for t in trials:
        d = t.design
        q = turns.point(t)
        assert q.dt_ps == t.dt and q.support_nn == 8 and d.program == 9
        if t.dt == 0.005:
            with pytest.raises(ValueError, match="4:1"):
                reducer.OperatingPoint(**asdict(q))
        if t.setup:
            assert t.dt == 0.02 and t.candidate in turns.SELECTED and t.start % 2 == 1
            assert (t.condition == "reverse") == (q.loads[0] < 0)
            assert (t.condition == "overload") == (q.pitch_ps == 120)
            sets[t.candidate, t.setup][t.arm] = t
    assert len(sets) == 16
    for group in sets.values():
        assert set(group) == set(turns.ARMS)
        assert len({turns.point(t) for t in group.values()}) == 1
        original = group["staggered"].design
        assert original.stagger == 0.5 and original.gain == 1.1
        for key, expected in (
            ("single", replace(original, stagger=None)),
            ("aligned", replace(original, stagger=0.0)),
            ("original_torque", replace(original, gain=1.0)),
        ):
            assert group[key].design == expected
    for changed in (dict(dt=0.002), dict(dx=0.5), dict(dz=1.0), dict(scale=0.95), dict(start=6)):
        with pytest.raises(ValueError):
            turns.point(replace(trials[0], **changed))


def test_check_every_full_motion_and_recompute_work(turns):
    data = json.loads(Path("reports/reducer-turns.json").read_bytes())
    assert data["script"] == digest(Path(turns.__file__))
    assert data["probe"] == digest(Path(turns.probe.__file__))
    assert data["snapshot"] == parent() and data["pitches"] == 32
    for row, trial in zip(data["rows"], turns.plan(), strict=True):
        assert row["trial"] == asdict(trial)
        verify(row, trial.design, 32)
        if row["status"] == "unseated":
            assert row["steps"] == 0
            continue
        assert row["elapsed_ps"] == pytest.approx(row["steps"] * trial.dt)
        if row["status"] == "completed":
            assert row["elapsed_ps"] == pytest.approx(trial.design.pitch * 32)


def test_replays_keep_original_scores_and_show_numeric_variation():
    def report(stem, host):
        data = json.loads(Path(f"reports/{stem}-replay-{host}.json").read_bytes())
        assert data["snapshot"] == parent()
        return data

    for name, n in (("pair", 88), ("reducer", 10)):
        mac, spark = (report(name, host) for host in ("mac", "spark"))
        assert mac["tables"] == spark["tables"]
        assert len(mac["reruns"]) == len(spark["reruns"]) == n
        changes = set()
        for a, b in zip(mac["reruns"], spark["reruns"], strict=True):
            for key in ("table", "index", "pair", "recorded", "cold"):
                assert a[key] == b[key]
            if a["actual"] != b["actual"] or "admissible" in a["differences"]:
                assert a["table"] == "library_motion" and a["cold"]
                changes.add(a["index"])
        assert changes == ({2343, 5343, 6911} if name == "pair" else set())
    for host in ("mac", "spark"):
        steps = report("step", host)
        assert steps["script"] == digest(Path("scripts/step_replay.py"))
        assert [r["index"] for r in steps["rows"]] == [2343, 5343, 6911]
        for r in steps["rows"]:
            assert [v["dt_ps"] for v in r["samples"]] == [0.01, 0.005, 0.0025, 0.00125]
            assert not any(v["admissible"] for v in r["samples"][1:])
            assert r["samples"][0]["admissible"] == (r["index"] == 2343 and host == "mac")
