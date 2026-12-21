from itertools import product

import pytest

from atompile import radial
from nanollm.transmission import radial_panel as panel


def outcome():
    return dict(
        status="completed",
        steps=16000,
        reason=None,
        elapsed_ps=160.0,
        dt_ps=0.01,
        pitch_ps=40.0,
        initial_phase_teeth=0.01,
        pitches=4,
        min_travel_angstrom=-0.1,
        max_travel_angstrom=0.15,
        rms_travel_angstrom=0.025,
        stroke_angstrom=1.5,
        mount_heat_ev=1.0,
        load_work_ev=20.0,
        positive_work_ev=23.0,
        delta_rotation_ev=0.03,
        delta_translation_ev=0.01,
        delta_contact_ev=-0.09,
        delta_spring_ev=0.05,
        spring_ev_a2=6.0,
        support="100",
        delta_energy_ev=0.0,
        net_work_ev=21.0,
        energy_error_ev=0.0,
        energy_error_fraction=0.0,
        delivery_fraction=20.0 / 23,
        credit=20.0 / 23,
        peak_driver_nn=3.0,
        peak_follower_nn=4.0,
        peak_reaction_nn=4.0,
        ratio_fraction=1.0,
        min_r_over_sigma=0.72,
        peak_phase_teeth=0.15,
        support_nn=8.0,
        accurate=True,
        failures=[],
        admissible=True,
    )


def test_rebuild_heat_and_travel():
    r = outcome()
    radial.check(r)
    for x in (
        dict(mount_heat_ev=0.95),
        dict(rms_travel_angstrom=0.4),
        dict(steps=1),
        dict(peak_follower_nn=6.0),
        dict(credit=1.0),
        dict(delta_energy_ev=0.01),
        dict(delta_spring_ev=0.16),
        dict(support="check"),
    ):
        with pytest.raises(ValueError):
            radial.check({**r, **x})


def test_control_rescores_motion_no_throughput_filter():
    r = outcome()
    r.update(throughput=0.9, late_throughput=0.85, admissible=False, credit=0, failures=["settled"])
    fixed = panel.fixed(r, 8.0)
    assert fixed["admissible"] and fixed["credit"] == 20.0 / 23
    assert fixed["mount_heat_ev"] == 0
    assert panel.check_control(fixed, fixed) == 0
    with pytest.raises(ValueError):
        panel.check_control(fixed, dict(fixed, peak_reaction_nn=3.0))
    u = dict(status="unseated", reason="unresolved")
    assert panel.check_control(panel.fixed(u, 8.0), panel.fixed(u, 8.0)) == 0


def test_case_counts_and_constraints():
    cfg = panel.read(panel.PLAN)
    old = panel.read(panel.motor.PLAN)
    plan = dict(cases=list(panel.motor.cases(old)), designs=old["programs"])
    jobs = list(panel.scheduled(dict(settings=cfg), plan))
    assert len(jobs) == 960
    assert sum(len(j[3]) for j in jobs) == 2976
    assert all(
        ("check" in arms) == (c["start"] == 0 and res == "regular") for _, c, res, arms in jobs
    )
    cells = {(a, c["load_pn_nm"], c["pitch_ps"]) for a, c, _, _ in jobs}
    assert cells == set(product(old["programs"], old["load_pn_nm"], old["pitch_ps"]))
