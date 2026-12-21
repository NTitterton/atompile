"""Recompute the actuator records without calling the integrator."""

import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import torque as archive
from nanollm.mechanics import EV_TO_PN_NM


def ideal(load=640):
    pitch, n = 41, 16
    t = pitch * n
    sign = math.copysign(1, load)
    work = abs(load) * 2 * math.pi / EV_TO_PN_NM
    return dict.fromkeys(archive.TABLE.names, None) | dict(
        applied_torque_pn_nm=load / 2,
        load_pn_nm=load,
        dt_ps=0.01,
        pitch_ps=pitch,
        pitches=n,
        condition="warm",
        support_nn=8.0,
        status="completed",
        admissible=True,
        credit=1.0,
        elapsed_ps=t,
        steps=100 * t,
        driver_turns=sign * 2.0,
        follower_turns=-sign,
        ratio_fraction=1.0,
        throughput=1.0,
        late_throughput=1.0,
        delivery_fraction=1.0,
        peak_phase_teeth=0.1,
        min_r_over_sigma=0.75,
        peak_reaction_nn=3.2,
        load_work_ev=work,
        positive_work_ev=work,
        net_work_ev=work,
        ideal_work_ev=work,
        work_vs_ideal=1.0,
        delta_driver_ev=1.0,
        delta_follower_ev=-0.5,
        delta_contact_ev=-0.5,
        delta_energy_ev=0.0,
        energy_error_fraction=0.0,
        energy_error_ev=0.0,
        failures=[],
    )


@pytest.mark.parametrize("load", (640, -640))
def test_audit_of_two_free_shafts(tmp_path, load):
    data = ideal(load)
    archive.verify(data)
    file = tmp_path / "table.parquet"
    pq.write_table(pa.Table.from_pylist([data], schema=archive.TABLE), file)
    [row] = pq.read_table(file).to_pylist()
    assert row == data
    for changes in [
        dict(applied_torque_pn_nm=load),
        dict(delta_driver_ev=0.9999),
        dict(credit=0.5),
        dict(peak_phase_teeth=0.31),
        dict(driver_turns=1.999),
        dict(min_r_over_sigma=0.52),
        dict(late_throughput=0.899),
        dict(work_vs_ideal=0.99),
        dict(energy_error_fraction=0.01),
        dict(net_work_ev=-1.0),
        dict(peak_reaction_nn=8.25),
    ]:
        with pytest.raises(ValueError):
            archive.verify(data | changes)


def test_control_and_missing_engagement():
    ctrl = ideal() | dict(
        condition="prescribed", applied_torque_pn_nm=None, peak_motor_torque_pn_nm=7000.0
    )
    archive.verify(ctrl)
    with pytest.raises(ValueError):
        archive.verify(ctrl | dict(applied_torque_pn_nm=320))
    missing = (
        ideal()
        | dict.fromkeys(archive.RESULTS, None)
        | dict(
            status="unseated",
            steps=0,
            credit=0.0,
            admissible=False,
            reason="No initial collision-free mesh",
            failures=["unseated"],
        )
    )
    archive.verify(missing)
    with pytest.raises(ValueError):
        archive.verify(missing | dict(load_work_ev=1.0))


def test_preserve_perturbations_and_correlated_starts():
    cfg = archive.study.read(archive.study.PLAN)
    plan = dict(plan=cfg, cases=list(archive.study.cases(cfg)))
    plan["plan"]["bootstrap"]["draws"] = 128
    idx = archive.draws(plan)
    assert idx.shape == (128, 96)
    np.testing.assert_array_equal(idx // 8, np.broadcast_to(np.arange(96) // 8, idx.shape))
    rows = []
    for name in cfg["programs"]:
        for c in plan["cases"]:
            for resolution in ["regular", "refine"] if c["refine"] else ["regular"]:
                for mode in cfg["conditions"]:
                    win = name == "adjusted" and mode == "warm"
                    rows.append(
                        ideal()
                        | dict(
                            design=name,
                            resolution=resolution,
                            case=c["case"],
                            pitch_ps=c["pitch_ps"],
                            condition=mode,
                            credit=float(win),
                            admissible=win,
                        )
                    )
    report = archive.summarize(plan, rows)
    assert report["total"] == 2880 and report["regular"] == 2304
    cmp = report["contrasts"]["adjusted_vs_original"]["admissible"]
    assert cmp["left"] == 0.5 and cmp["interval"] == [0.5, 0.5] and cmp["wins"] == 96
    with pytest.raises(ValueError):
        archive.summarize(plan, rows[:-1] + [rows[0]])
