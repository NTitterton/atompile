from copy import deepcopy

import pytest

from nanollm.library import motor_analysis as study
from nanollm.library import physical, powered


def grids():
    cfg = physical.read(physical.PLAN)
    plan = physical.read(powered.PLAN)
    reqs = physical.operating_tests(cfg, physical.read(physical.PREVIOUS))
    menus = [[i, 0, 4, 3, 0] for i in range(16)]
    decisions = []
    rows = []
    for i, q in enumerate(reqs):
        key = dict(index=i, request=q.record(), programs=menus)
        decisions.append(
            dict(
                **key,
                actions={a: int(a in ("powered", "self_play")) for a in study.ACTIONS},
            )
        )
        perfect = dict(
            status="completed",
            admissible=True,
            delivery_fraction=0.8,
            peak_reaction_nn=2.0,
            peak_phase_teeth=0.1,
            credit=0.75,
            work_vs_ideal=0.75,
            load_work_ev=4.0,
            failures=[],
            mount_heat_ev=0.05,
        )
        miss = dict(status="unseated", failures=["unseated"], admissible=False)
        groups = [[perfect if j == 1 or k == 1 else miss for k in range(4)] for j in range(16)]
        rows.append(dict(**key, **powered.assignments("test", plan, cfg, q, i), trials=groups))
    fine = [dict(deepcopy(v), dt=0.005) for v in rows[::4]]
    return plan, cfg, rows, fine, decisions


def test_familiar_versus_reversed_paired_credit_and_exact_expectation():
    plan, cfg, rows, fine, decisions = grids()
    fine[-1]["trials"][1][0] = fine[-1]["trials"][0][0]
    results = study.summarize(plan, cfg, rows, fine, decisions)
    assert results["primary"]["interval"] == [0.5625, 0.5625]
    assert results["primary"]["wins"] == 96
    assert results["by_mesh"]["S16-S8"]["paired"][study.PRIMARY]["credit"]["wins"] == 32
    assert results["familiar"]["overall"]["powered"]["passes"] == 384
    assert results["familiar"]["overall"]["uniform"]["passes"] == 96 * (19 / 16)
    assert results["familiar"]["paired"][study.PRIMARY]["common"]["shared"] == 96
    assert results["familiar"]["paired"][study.PRIMARY]["common"]["only"] == [288, 0]
    assert results["resolution"]["lost_gained"]["powered"] == [1, 0]
    assert results["resolution"]["lost_gained"]["prescribed"] == [0, 0]


def test_rejects_changed_program_or_disturbance_and_repeated_window():
    plan, cfg, rows, fine, decisions = grids()
    fine[0]["conditions"][2]["scale"] += 0.0001
    with pytest.raises(ValueError, match="operating conditions"):
        study.refinement(plan, cfg, rows, fine, decisions)
    with pytest.raises(ValueError, match="repeated"):
        study.evaluate(plan, cfg, [rows[0], rows[0]], decisions)
    rows[0]["programs"] = list(reversed(rows[0]["programs"]))
    with pytest.raises(ValueError, match="menu"):
        study.measure(rows[0], decisions[0])


def test_checks_work_on_the_same_kinematic_grids():
    from nanollm.gears.tournament import fingerprint
    from nanollm.synthesis import space

    plan, cfg, rows, _, decisions = grids()
    table = []
    for b in rows:
        req = space.Request.read(b["request"])
        key = fingerprint(b["request"])
        for j, program in enumerate(b["programs"]):
            for i, case in enumerate(b["conditions"]):
                m = powered.motor(req, case, 0.01)
                load = m.loads[0]
                raw = dict(
                    request=dict(start=m.start, loads=[load], pitch_ps=m.pitch_ps, scale=m.scale),
                    span_angstrom=req.window.span + m.span_delta,
                    axial_angstrom=req.window.axial + m.axial_delta,
                    clock=0,
                    cold=case.get("cold", False),
                    pitches=b["pitches"],
                )
                b["trials"][j][i] = raw
                table.append(
                    dict(
                        method="library",
                        request_id=key,
                        candidate=j,
                        challenge=i,
                        codes=space.program_codes(program),
                        driver_start=m.start,
                        follower_start=0,
                        load_pn_nm=load,
                        pitch_ps=m.pitch_ps,
                        support_nn=req.support,
                        cold_start=raw["cold"],
                        sigma_multiplier=m.scale,
                        span_angstrom=raw["span_angstrom"],
                        axial_angstrom=raw["axial_angstrom"],
                        requested_pitches=b["pitches"],
                        admissible=j != 1,
                        delivery_fraction=0.5,
                        episode_utility=0.5,
                    )
                )
    result = study.speed_control(cfg, plan, rows, decisions, table)
    assert result["passes"]["interval"] == [-1.0, -1.0]
    assert result["delivery"]["difference"] == -0.5
    table[-1]["driver_start"] += 1
    with pytest.raises(ValueError, match="conditions differ"):
        study.speed_control(cfg, plan, rows, decisions, table)
