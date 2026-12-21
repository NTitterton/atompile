"""Commissioning evidence, load-stratified statistics and stochastic controls."""

import math
from dataclasses import asdict

import numpy as np
import pyarrow as pa
import pytest

from atompile import commission as archive
from atompile import commission_report as stats
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import commission as study


def settings():
    p = study.plan()
    return dict(plan=p, windows={r: study.windows(p, r) for r in study.ROLES})


def empty(spec, key, dims):
    move, start, pt, n = study.request(spec, key)
    driver = dims["S16", move[0]]
    follower = dims["S32", move[1]]
    k = 100 / archive.radial.TO_NEWTON_PER_METER
    return dict(
        version="torque-and-support-v1",
        request=dict(asdict(pt), loads=list(pt.loads)),
        span_angstrom=move[2],
        axial_angstrom=move[3],
        clock=(move[4] - start) % 32,
        requested_steps=round(n * pt.pitch_ps / pt.dt_ps),
        dt_ps=pt.dt_ps,
        cold=key[2] == "cold",
        pitches=n,
        ratio=0.5,
        torque_pn_nm=pt.loads[0] * 0.5,
        gain=1.0,
        target_driver_rad_ps=math.copysign(math.tau / (16 * pt.pitch_ps), pt.loads[0]),
        ideal_work_ev=math.tau * n / 32 * abs(pt.loads[0]) / EV_TO_PN_NM,
        driver_inertia_ev_ps2=driver["inertia"],
        follower_inertia_ev_ps2=follower["inertia"],
        drag_ev_ps=abs(pt.loads[0]) * (32 * pt.pitch_ps) / math.tau / EV_TO_PN_NM,
        stiffness_n_m=100.0,
        damping_ratio=0.3,
        stroke_angstrom=1.5,
        spring_ev_a2=k,
        damping_ev_ps_a2=0.6 * math.sqrt(follower["mass"] * k),
        mass_ev_ps2_a2=follower["mass"],
        centroid_offset_angstrom=follower["offset"],
        status="unseated",
        steps=0,
        admissible=False,
        reason="No initial collision-free mesh",
        failures=["unseated"],
        credit=0.0,
    )


def test_unseated_row_keeps_null_results_and_physics():
    spec = settings()
    assert sum(n for table, _, n, _ in archive.paths() if table == "commission_motion") == 6656
    key = ("test", 5, "cold", "221")
    dims = {
        ("S16", 60): dict(inertia=10.0),
        ("S32", 57): dict(inertia=20.0, offset=0.013, mass=0.5),
    }
    d = empty(spec, key, dims)
    block = pa.Table.from_pylist([archive.record(spec, key, d)], schema=archive.MOTION)
    r = block.to_pylist()[0]
    assert archive.recover(spec, key, r, dims) == d
    for bad in (
        dict(r, credit=1.0),
        dict(r, reason=None),
        dict(r, elapsed_ps=0.0),
        dict(r, start=85),
    ):
        with pytest.raises(ValueError):
            archive.recover(spec, key, bad, dims)
    dims["S32", 57]["mass"] += 0.001
    with pytest.raises(ValueError):
        archive.recover(spec, key, r, dims)


def test_exact_shuffle_and_uniform():
    g = {
        (i, c): dict(credit=float(i == int(c)), admissible=i == int(c))
        for i in range(3)
        for c in ("0", "1")
    }
    g[2, "0"] = dict(credit=0.5, admissible=True)
    u = stats.expectation(range(3), g, ["0", "1"])
    s = stats.expectation(range(3), g, ["0", "0", "1"])
    assert u["mean_credit"] == pytest.approx(2.5 / 6)
    assert s["mean_credit"] == pytest.approx(4 / 9)
    assert s["expected_passes"] == pytest.approx(5 / 3)


def test_all_self_play_payoffs_recoverable():
    x = np.zeros((96, 18))
    x[:, 0] = 0.3
    expected = 0.5 * (1 + math.tanh(0.9))
    games = [
        dict(
            epoch=k,
            window=i,
            left=[0] * 16,
            right=[1] * 16,
            opponent=[k - 1] * 16,
            reward=[expected] * 16,
        )
        for k in range(1, 9)
        for i in range(96)
    ]
    rows = list(archive.matches(games, x))
    assert len(rows) == 12288 and rows[0]["reward"] == expected
    games[0]["opponent"][0] = 1
    with pytest.raises(ValueError):
        next(archive.matches(games, x))
    games[0]["opponent"][0] = -1
    games[0]["right"][0] = 0
    with pytest.raises(ValueError):
        next(archive.matches(games, x))


def test_three_turn_matched_statistics_and_unchanged_repeats():
    spec = settings()
    measurements = []
    for _, i, mode, code in study.schedule(spec, True):
        success = code == "010" and mode != "cold"
        measurements.append(
            dict(
                split="test",
                mode=mode,
                setup=i,
                load_pn_nm=spec["windows"]["test"][i]["load"],
                code=code,
                admissible=success,
                failures=[] if success else ["phase"],
                credit=0.6 if success else 0.0,
                utility=0.65 if success else 0.0,
                delivery_fraction=0.95,
                follower_turns=2.9,
                load_work_ev=5.0,
                peak_reaction_nn=0.1,
                late_throughput=0.93,
                mount_heat_ev=0.5,
                steps=1,
            )
        )
    seal = dict(
        predictions={k: ["010"] * 64 for k in archive.policy.COHORTS},
        inputs=dict(fixed="111"),
        designer="x",
        fit="y",
        choice=dict(recommended="sft-4"),
    )
    fit = dict(history=[dict(name="parent", utility=0.5)], cache=dict(parameters=23))
    report = stats.summarize(spec, measurements, fit, seal)
    assert report["primary"]["interval"] == pytest.approx([0.6, 0.6])
    assert report["primary"]["wins"] == 64
    assert report["credit_over_random"]["shuffled"] == pytest.approx(0.0)
    assert report["agreement"]["recommended"]["cold"]["same_verdict"] == 0
    assert report["agreement"]["recommended"]["half"]["same_verdict"] == 16
    with pytest.raises(ValueError):
        stats.summarize(spec, measurements[:-1], fit, seal)
