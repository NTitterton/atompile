import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.gears import carve, retrofit
from nanollm.transmission import reducer as r


def test_fixed_design_space():
    plan = r.config()
    windows = r.installations(plan)
    programs = r.programs(plan)
    assert len(windows) == len(set(windows)) == 64
    assert len(programs) == 16
    assert all(p[2:] == [4, 3, 0] for p in programs)
    assert programs[0] == [0, 0, 4, 3, 0] and programs[-1][:2] == plan["fixed"]
    assert all(p[1] in retrofit.LARGE_MENU for p in programs)
    assert [len(carve.PLAN[code]) for code in plan["driver_edits"]] == [0, 4, 6, 10]
    for w in windows:
        req = r.request(plan, w)
        assert req.window.pair == "S8-S32"
        text = r.prompt(plan, w, dict(status="unseated"))
        assert "unseated" in text and "S32" in text
        assert "204, 303, 400" in text


def test_all_conditions_are_paired():
    plan = r.config()
    repeat = 0
    for i, w in enumerate(r.installations(plan)):
        conditions = r.conditions(plan, i)
        assert list(conditions) == plan["cases"]
        assert conditions == r.conditions(plan, i)
        a, b, c, d = conditions.values()
        assert a.start == 0 and a.scale == 1
        assert b.start == c.start == d.start and b.start % 2
        assert all(
            len({getattr(q, k) for q in (b, c, d)}) == 1
            for k in ("span_delta", "axial_delta", "scale")
        )
        assert a.loads == b.loads == (w.load,) and d.loads == (-w.load,)
        assert c.pitch_ps == round(0.8 * w.pitch) and c.loads == (round(1.2 * w.load),)
        assert r.settings(c) == json.loads(json.dumps(asdict(c)))
        if i % 8 in {1, 6}:
            repeat += 1
            for base, half in zip(
                conditions.values(), r.conditions(plan, i, refine=True).values(), strict=True
            ):
                assert dict(r.settings(base), dt_ps=0.01) == r.settings(half)
        else:
            with pytest.raises(ValueError, match="installation"):
                r.conditions(plan, i, refine=True)
    assert repeat == 16
    with pytest.raises(ValueError, match="installation"):
        r.conditions(plan, -1)
    with pytest.raises(ValueError, match="operating"):
        r.OperatingPoint(**dict(asdict(a), start=20))


def test_no_implicit_replacement(tmp_path):
    file = tmp_path / "observations.json"
    r.save_once(file, dict(a=1))
    r.save_once(file, dict(a=1))
    with pytest.raises(ValueError, match="replace"):
        r.save_once(file, dict(a=2))


def test_selected_columns_have_physical_positions(monkeypatch):
    plan = r.config()
    w = r.installations(plan)[0]
    with pytest.raises(ValueError, match="installation"):
        r.machine(w, [0, 0, 5, 3, 0])
    dummy = SimpleNamespace(part=SimpleNamespace(teeth=8))
    monkeypatch.setattr(r, "shapes", lambda: {("S8", 0): dummy, ("S32", 0): dummy})
    monkeypatch.setattr(r.parts, "Mesh", lambda *args: args)
    _, mount = r.machine(w, [0, 0, 4, 3, 0])
    np.testing.assert_allclose([mount.span, mount.axial, mount.clock], [119.75, -3.5, 0])


def test_full_schedule():
    from nanollm.transmission import reducer_policy as study

    plan = r.config()
    tasks = list(study.schedule(plan))
    assert len(tasks) == 1280
    assert len({item[0] for item in tasks}) == 1280
    assert sum(len(x[3]) for x in tasks) == 5120
    assert sum(key[0] for key, *_ in tasks) == 256


def test_independent_fixture():
    import math

    from atompile import coupled as audit
    from nanollm.mechanics import EV_TO_PN_NM
    from nanollm.transmission import radial
    from nanollm.transmission import reducer_policy as study

    plan = r.config()
    w = r.installations(plan)[0]
    point = r.conditions(plan, 0)["nominal"]
    move = r.programs(plan)[0]
    bodies = {"S8/0": dict(moment=5), "S32/0": dict(mass=2.0, offset=0.1, moment=12)}
    k = 100 / radial.TO_NEWTON_PER_METER
    drive = -math.tau / 800
    work = 1620 * math.tau / EV_TO_PN_NM
    params = dict(
        version="torque-and-support-v1",
        request=r.settings(point),
        ratio=0.25,
        gain=1,
        clock=0,
        cold=False,
        pitches=32,
        requested_steps=160000,
        stiffness_n_m=100.0,
        damping_ratio=0.3,
        stroke_angstrom=radial.STROKE,
        dt_ps=0.02,
        span_angstrom=w.span,
        axial_angstrom=w.axial,
        torque_pn_nm=-405.0,
        ideal_work_ev=work,
        target_driver_rad_ps=drive,
        drag_ev_ps=1620 * 3200 / math.tau / EV_TO_PN_NM,
        spring_ev_a2=k,
        mass_ev_ps2_a2=2.0,
        centroid_offset_angstrom=0.1,
        driver_inertia_ev_ps2=5.0,
        follower_inertia_ev_ps2=12.0,
        damping_ev_ps_a2=0.6 * math.sqrt(2 * k),
    )

    def verify(row):
        return study.verify_trial(row, w, move, point, "nominal", plan, bodies)

    unavailable = dict(
        params,
        status="unseated",
        reason=r.duty.UNSEATED[0],
        steps=0,
        admissible=False,
        credit=0.0,
        failures=["unseated"],
    )
    assert verify(unavailable)["credit"] == 0
    # Uniform ideal motion with zero mount travel and balanced work.
    raw = dict.fromkeys(audit.RESULTS, 0.0)
    raw.update(params)
    raw.update(
        status="completed",
        steps=160000,
        elapsed_ps=3200.0,
        admissible=True,
        credit=1.0,
        failures=[],
        delivery_fraction=1.0,
        work_vs_ideal=1.0,
        driver_turns=-4.0,
        follower_turns=1.0,
        halfway_follower_turns=0.5,
        min_r_over_sigma=1.0,
        throughput=1.0,
        late_throughput=1.0,
        final_driver_rad_ps=drive,
        final_follower_rad_ps=-drive / 4,
        net_work_ev=work,
        positive_work_ev=work,
        load_work_ev=work,
        ratio_fraction=1.0,
        peak_speed_ratio=1.0,
    )
    assert verify(raw)["admissible"]
    for k in [
        "applied",
        "clock",
        "load_work_ev",
        "mass_ev_ps2_a2",
        "dt_ps",
        "credit",
        "late_throughput",
    ]:
        with pytest.raises(ValueError):
            verify(dict(raw, **{("torque_pn_nm" if k == "applied" else k): 99}))


def test_no_unsealed_test(tmp_path):
    from nanollm.transmission import reducer_policy as study

    with pytest.raises(FileNotFoundError):
        study.evaluate(tmp_path, 1, limit=1)
    assert not (tmp_path / "trials").exists()
