"""Separate changed integration outcomes from repeated action names."""

from pathlib import Path

import pytest

from atompile import shim_game


@pytest.fixture
def paired(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import shim_sensitivity as s

    monkeypatch.setitem(s.PANELS, "example", ("train", "resolution", range(4, 5), 24, 0.02, 0.005))

    def rows(panel, dt):
        return [
            dict(
                **dict.fromkeys(s.FIELDS + s.MOTORS, 1.0),
                drive=drive,
                case=case,
                candidate=j,
                id=f"{panel}.0004",
                load_pn_nm=-1 if case.endswith("reverse") else 1,
                cold=case.startswith("cold"),
                dt_ps=dt,
                requested_steps=round(
                    (660 if drive == "speed" and case.startswith("cold") else 640) / dt
                ),
                pitches=16,
                driver_start=0,
                clock=j,
                span_angstrom=82.0,
                axial_angstrom=-3.0,
                scale=1.0,
                pitch_ps=40.0,
                initial_phase_teeth=0.1,
                status="completed",
                admissible=True,
                failures=[],
            )
            for j in range(3)
            for drive in shim_game.STARTS
            for case in shim_game.CASES
        ]

    a, b = rows("train", 0.02), rows("resolution", 0.005)
    return s, a, b


def test_changes(paired):
    mod, a, b = paired
    a[-1].update(admissible=False, failures=["support", "energy"], peak_reaction_nn=9)
    b[-2].update(admissible=False, failures=["support"], peak_reaction_nn=11)
    a[-3].update(admissible=False, failures=["completed", "throughput"], status="slipped")
    b[-4].update(admissible=False, failures=["support"])
    a[-4].update(admissible=False, failures=["clearance"])
    out = mod.compare(a, reversed(b), "example")
    assert out["speed"]["changed"] == 0
    r = out["torque"]
    assert (r["starts"], r["both"], r["neither"], r["lost"], r["gained"]) == (12, 8, 1, 1, 2)
    assert r["changed"] == 3 and r["any_failure"]["support"] == 2
    assert r["failed_status"] == dict(completed=2, slipped=1)
    assert r["only_failure"] == {"support": 1}
    assert r["completed_abs_change"]["peak_reaction_nn"]["median"] == 9


@pytest.mark.parametrize(
    "field",
    [
        "clock",
        "dt_ps",
        "initial_phase_teeth",
        "failures",
        "admissible",
        "candidate",
        "id",
        "missing",
        "extra",
    ],
)
def test_inconsistent_physics(paired, field):
    mod, a, b = paired
    if field == "missing":
        b.pop()
    elif field == "extra":
        b.append(b[0])
    else:
        b[0][field] = {
            "clock": 5,
            "dt_ps": 0.019999999999999997,
            "initial_phase_teeth": 0.2,
            "failures": ["support"],
            "admissible": False,
            "candidate": 3,
            "id": "resolution.0005",
        }[field]
    with pytest.raises(ValueError):
        mod.compare(a, b, "example")
