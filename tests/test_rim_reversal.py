"""Reversal must reach the original zero from the changed one, not just remove a load."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from atompile import rim_reversal as q


def path(which):
    z = np.array([6, 6, 1, 1])
    a = np.zeros((4, 3))
    b = a.copy()
    b[2, 1] = 0.25
    b[1, 1] = 0.1
    y = b.copy() if which == "B" else a.copy()
    if which == "other":
        y[0, 2] = 0.12
    ea = -50
    eb = ea - 0.01
    return q.measure(z, a, b, y, ea, eb, eb if which == "B" else ea)


def test_distinguish_distance_energy_and_axis():
    for name, expected in [("A", 0), ("B", 1), ("other", 0)]:
        delta = path(name)
        assert q.label(delta) == name
        assert delta["along"] == expected
        assert (delta["off_axis"] > 0) == (name == "other")
    row = path("A")
    row["from_A_eV"] = 2e-5
    assert q.label(row) == "other"
    row["from_A_eV"] = 0
    row["A"]["H"]["maximum_A"] = 0.01
    assert q.label(row) == "A"
    row["A"]["C"]["maximum_A"] = 0.01001
    assert q.label(row) == "other"
    row["A"]["C"]["maximum_A"] = np.nan
    with pytest.raises(ValueError):
        q.label(row)
    z = np.array([6, 1])
    x = np.zeros((2, 3))
    with pytest.raises(ValueError):
        q.measure(z, x, x, x, 0, 0, 0)


def cycles():
    arms = {}
    for key, (sector, loads) in q.schedule("7.500").items():
        steps = []
        for i, t in enumerate(loads):
            goal = "B" if key in ("hold", "write") or (key == "cycle" and i % 4 > 1) else "A"
            point = dict(
                nominal_pN_nm=t,
                shift=0,
                axial_pN_nm=t,
                energy_eV=-50,
                solver={"refine": {"finish": "tolerance"}},
                contacts=dict(inner=0, lost_bonds=0),
            )
            steps.append(
                dict(
                    sector=sector,
                    load=t,
                    record=point,
                    audit=dict(delta_eV=0, delta_eV_A=0),
                    failure=None,
                    relative=path(goal),
                )
            )
        arms[key] = steps
    return arms


def test_cycle_needs_two_complete_reversals_and_controls():
    arms = cycles()
    assert q.grade("7.500", arms, {})["success"]
    assert arms["other"][0]["sector"] == 3
    assert "strong" not in q.schedule("4.1000")
    for name in ("7.-500", "8.500", "05.500", 1):
        with pytest.raises(ValueError):
            q.schedule(name)
    arms["write"][-1]["relative"] = path("A")
    verdict = q.grade("7.500", arms, {})
    assert verdict["first"] == "A" and verdict["alternating"] and not verdict["success"]
    arms["cycle"][-1]["relative"] = path("other")
    assert not q.grade("7.500", arms, {})["alternating"]
    arms["cycle"][1]["load"] = 100
    with pytest.raises(ValueError):
        q.grade("7.500", arms, {})


def test_early_stop_preserves_completed_results():
    arms = cycles()
    arms["cycle"][2]["record"]["contacts"]["lost_bonds"] = 1
    with pytest.raises(ValueError):
        q.grade("7.500", arms, {})
    del arms["cycle"][3:]
    verdict = q.grade("7.500", arms, {})
    assert verdict["first"] == "A" and not verdict["success"] and verdict["controls"]
    assert verdict["arms"]["cycle"]["stop"] == dict(index=2, reason="damaged")
    del arms["cycle"][2:]
    with pytest.raises(ValueError):
        q.grade("7.500", arms, {})
    arms = cycles()
    arms["cycle"] = [
        dict(load=-500, sector=7, failure="no solve", audit=None, relative=None, record=None)
    ]
    failed = q.grade("7.500", arms, {})
    assert failed["first"] == "unavailable"
    result = q.totals({"direct.example": failed, "restarted.example": verdict})
    assert result["direct"]["stops"] == {"stopped": 1}
    assert result["restarted"]["by_arm"]["other"] == {"A": 1}
    arms["cycle"][0]["failure"] = ""
    with pytest.raises(ValueError):
        q.grade("7.500", arms, {})


def test_inputs_and_selection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import reverse_rim as sim

    tasks, limits = sim.resolve()
    assert len(tasks) == 17 and limits
    assert sum(k.startswith("direct.") for k in tasks) == 12
    assert len({k[0] for k in q.select(json.loads(sim.s.RESULT.read_bytes()))}) == 8
    assert (
        sum(sum(len(v) for j, v in q.schedule(step).values()) for job, step, rec in tasks.values())
        == 231
    )
    schedule = copy.deepcopy(json.loads(sim.s.RESULT.read_bytes()))
    row = next(steps for steps in schedule["outcomes"]["direct"]["results"].values() if steps)
    row[next(iter(row))].update(passes=[False] * 3, max_A=0.001)
    with pytest.raises(ValueError):
        q.select(schedule)


def test_reports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import reverse_rim as sim

    if not sim.RESULT.exists() and not sim.RAW.exists():
        pytest.skip("Awaiting two independent pulse sequences")
    from types import SimpleNamespace

    sim.archive(SimpleNamespace(phase="check"), *sim.resolve())
