"""A marginal count can conceal different signed starts across grids or spacings."""

from __future__ import annotations

import pytest

from atompile import finer_mount as m


def record(flag=True):
    return dict(
        ok=flag, work_eV=12.0 if flag else 0.0, failed=[[]] if flag else [["settled"]], late=[1.0]
    )


def full():
    return (
        {(*k, t): record() for k in m.TRIES for t in m.STEPS[:-1]},
        {k: record() for k in m.TRIES},
    )


def test_registered_schedule():
    cfg = m.settings()
    assert len(set(m.TRIES)) == 192
    assert cfg["limit_steps"] == 619315200 and cfg["controller_steps"] == 25804800
    assert len({k[2:] for k in m.TRIES}) == 32
    assert all(k[1] != "step" for k in m.TRIES)
    assert m.CONTROLS[0] in m.TRIES and m.CONTROLS[1] in m.TRIES


def test_tie_and_better_mass_alone_are_insufficient():
    old, fresh = full()
    d = m.compare(old, fresh)
    assert d["all_three"]["lead"] == 0 and not d["primary"] and not d["strict"]
    a, b = (d["all_three"]["scores"][w] for w in m.WHEELS)
    assert a["work_eV_kDa"] > b["work_eV_kDa"]
    assert len(b["both"]) == 16 and a["complete"] == b["complete"]
    assert d["changes"] == [] and d["changed_first"] == d["changed_last"] == 0


def test_same_opening_and_direction_all_grids():
    old, fresh = full()
    c, p = m.WHEELS
    f, r = m.DIRECTIONS
    old[p, "chosen", 2, f, "1.25fs"] = record(False)
    fresh[c, "minus", 5, r] = record(False)
    fresh[c, "plus", 7, f] = record(False)
    d = m.compare(old, fresh)
    assert d["original"]["lead"] == 1 and d["all_three"]["lead"] == -1
    assert d["last_two"]["lead"] == -1 and not d["primary"]
    assert d["changed_first"] == 1 and d["changed_last"] == 3
    assert d["patterns"] == {c: {"111": 94, "110": 2}, p: {"111": 95, "101": 1}}
    assert len(d["all_three"]["scores"][c]["both"]) == 14
    assert d["all_three"]["lost"] == [[5, r], [7, f]]
    assert d["all_three"]["gained"] == [[2, f]]
    assert d["all_three"]["scores"][c]["work_eV_kDa"] == pytest.approx(
        94 * 12 / 96 * 1e6 / m.design.MASS[c]
    )


def test_failed_starts_are_zero_and_lowest_work_counts():
    old, fresh = full()
    c, p = m.WHEELS
    f = m.DIRECTIONS[0]
    old[c, "minus", 11, f, "5fs"]["work_eV"] = 1.5
    fresh[p, "minus", 11, f] = record(False)
    d = m.compare(old, fresh)
    assert d["primary"] and d["strict"]
    assert d["all_three"]["scores"][c]["work_eV_kDa"] == pytest.approx(
        (95 * 12 + 1.5) / 96 * 1e6 / m.design.MASS[c]
    )
    fresh[p, "minus", 11, f]["work_eV"] = 1.0
    with pytest.raises(ValueError):
        m.compare(old, fresh)


def test_incomplete_panels():
    old, fresh = full()
    with pytest.raises(ValueError):
        m.panel(old, ("5fs", "5fs"))
    with pytest.raises(ValueError):
        m.panel(old, ("0.625fs",))
    with pytest.raises(ValueError):
        m.compare(old, dict(fresh, extra=record()))
    fresh.pop(m.TRIES[-1])
    with pytest.raises(ValueError):
        m.compare(old, fresh)


@pytest.mark.parametrize("dt", [0.005, 0.00125, 0.000625])
def test_duty_cycle_and_final_short_block(dt):
    # A partial first command uses the rest state, and the second begins at 2 ps.
    hold = round(0.5 / dt)
    readings = [[0.0, 0.0, 1.5, 0.2, 0.0] for _ in range(4)] + [[1.0, 0.0, 0.0, 0.0, 0.01]]
    measured = m.decisions(dt, 4 * hold + 1, readings)
    assert measured["impulse"] == pytest.approx(2 * 535)
    assert measured["advance"] == pytest.approx(0.79)
    assert measured["net"] == pytest.approx(0.8 * 535 / m.fb.EV)
    with pytest.raises(ValueError):
        m.decisions(dt, 4 * hold, readings)
    readings[2][2] = 0.0
    with pytest.raises(ValueError):
        m.decisions(dt, 4 * hold + 1, readings)


def test_exact_mechanical_limits_and_supply():
    x = dict(
        status="completed",
        ratio_fraction=1.0,
        throughput=0.8,
        late_throughput=0.9,
        peak_reaction_nn=8.0,
        min_r_over_sigma=0.68,
        peak_phase_teeth=0.3,
        positive_work_ev=80.0,
        net_work_ev=40.0,
        load_work_ev=40.0,
        delta_energy_ev=0.0,
        energy_error_fraction=0.0,
        energy_error_ev=0.0,
        delivery_fraction=0.5,
        failures=[],
        admissible=True,
    )
    assert m.limits(x) == []
    assert m.limits(dict(x, positive_work_ev=81.0, delivery_fraction=40 / 81)) == ["supply"]
    with pytest.raises(ValueError):
        m.limits(dict(x, late_throughput=0.8999999))
    assert m.limits(dict(x, late_throughput=0.8999999, admissible=False, failures=["settled"])) == [
        "settled"
    ]
