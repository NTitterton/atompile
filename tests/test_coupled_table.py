"""Independent accounting of useful output and dissipated guide work."""

import math

import numpy as np
import pyarrow as pa
import pytest
from test_motor_table import ideal

from atompile import coupled
from nanollm.mechanics import EV_TO_PN_NM


def fixture(load):
    row = ideal(load)
    speed = math.copysign(math.pi / (4 * row["pitch_ps"]), load)
    ideal_speed = -speed / 2
    work = row["ideal_work_ev"]
    row.update(
        final_driver_rad_ps=speed,
        final_follower_rad_ps=ideal_speed,
        target_driver_rad_ps=speed,
        driver_inertia_ev_ps2=10,
        follower_inertia_ev_ps2=16,
        drag_ev_ps=abs(load / ideal_speed) / EV_TO_PN_NM,
        min_travel_angstrom=0,
        max_travel_angstrom=0.4,
        final_travel_angstrom=0.2,
        rms_travel_angstrom=0.1,
        stroke_angstrom=1.5,
        spring_ev_a2=2.0,
        final_velocity_angstrom_ps=-0.5,
        mass_ev_ps2_a2=4.0,
        delta_driver_ev=0,
        delta_follower_ev=0,
        delta_contact_ev=-0.54,
        delta_translation_ev=0.5,
        delta_spring_ev=0.04,
        load_work_ev=work * 0.9,
        mount_heat_ev=work * 0.1,
        delivery_fraction=0.9,
        credit=0.9,
        work_vs_ideal=0.9,
        clamped=False,
        halfway_follower_turns=row["follower_turns"] / 2,
        peak_follower_nn=3.2,
        peak_driver_nn=2.7,
    )
    return pa.Table.from_pylist([row], schema=coupled.TABLE).to_pylist()[0]


@pytest.mark.parametrize("load", [640, -640])
def test_recover_guide_energy_and_second_half_speed(load):
    r = fixture(load)
    coupled.verify(r)
    for change in (
        dict(mount_heat_ev=0),
        dict(credit=1),
        dict(halfway_follower_turns=0),
        dict(final_driver_rad_ps=0),
        dict(final_velocity_angstrom_ps=0),
        dict(delta_spring_ev=0),
        dict(clamped=True),
        dict(peak_follower_nn=2.7),
        dict(delivery_fraction=1),
        dict(max_travel_angstrom=1.7),
        dict(energy_error_fraction=float("nan")),
    ):
        with pytest.raises(ValueError):
            coupled.verify(r | change)


def test_hidden_failure_rate_pairs_all_machines():
    selected = np.array([[True, True], [True, False]])
    joint = np.array([[True, False], [True, False]])
    idx = np.array([[0, 0], [1, 1]])
    r = coupled.missed(selected, joint, idx, [0, 1])
    assert r == dict(eligible=3, missed=1, fraction=1 / 3, interval=[0.0, 0.5], undefined_draws=0)
    r = coupled.missed(np.zeros_like(selected), joint, idx, [0, 1])
    assert r["fraction"] is None and r["interval"] is None and r["undefined_draws"] == 2
    with pytest.raises(ValueError):
        coupled.missed(selected[0], joint, idx, [0, 1])
