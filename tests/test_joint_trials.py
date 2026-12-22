"""New installation perturbations and the zero-credit convention."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import joint
from nanollm.gears import joint_trials as t


@pytest.fixture(scope="module")
def sample():
    records, _ = t.jm.questions()
    return records, *t.protocol()


def test_eight_operating_groups_and_no_reused_installations(sample):
    rows, s, p = sample
    train, val, test, refine = [set(t.indices(rows, k, s)) for k in t.STAGES]
    assert not train & val and not val & test and not train & test and refine < test
    assert len(train | test | val) == len(rows)
    assert len({tuple(t.errors(r["id"], s).values()) for r in rows}) == len(rows)
    assert tuple(t.errors(rows[0]["id"], s).values()) == (39389, -146833, 1552, -889)
    for idx in (train, val, test, refine):
        assert len({(t.brief(rows[i]).load, t.brief(rows[i]).pitch) for i in idx}) == 8
    for row in rows:
        b = t.brief(row)
        q = t.cases(row, s, p)
        nominal = q["nominal"]
        assert q["reverse"]["cold"] and q["reverse"]["load_pn_nm"] == -nominal["load_pn_nm"]
        assert abs(q["near"]["span_delta"] - nominal["span_delta"] + 0.19) < 1e-12
        assert q["far"]["scale"] == pytest.approx(0.995 * nominal["scale"])
        assert q["far"]["load_pn_nm"] == pytest.approx(nominal["load_pn_nm"] * 1.35)
        assert -0.02 <= round(nominal["load_pn_nm"] / b.load - 1, 12) <= 0.02
        assert all(
            abs(v["axial_delta"]) <= 0.89 and abs(v["span_delta"]) <= 0.230001 for v in q.values()
        )
        assert max(abs(v["scale"] - 1) for v in q.values()) <= 0.0060051
    with pytest.raises(ValueError, match="stage"):
        t.indices(rows, "other", s)


def test_pose_matches_every_printed_placement(sample):
    rows = sample[0]
    for row in rows[::13]:
        b = t.brief(row)
        x = t.jm.coordinate_inputs.parse(row["prompt"])
        expected = np.asarray(x.poses)
        coords = [t.location(b, code) for code in t.jm.ta.CODES]
        actual = np.asarray([(p.span, p.axial, p.clock) for p in coords])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    for n in (-1, 15, True):
        with pytest.raises(ValueError, match="program"):
            t.geometry(n)


def test_every_control_has_a_unique_receipt_and_swaps_hold_one_part():
    proposals = dict(codes=["000", "301"] + ["231"] * 13, best=[[0, "000"], [4, "110"], [9, "111"]])
    assert len(t.choices(proposals)) == 15
    assert len(t.choices(proposals, 0)) == 17
    assert t.choices(proposals, 1)[-2:] == [(0, "301"), (1, "000")]
    assert len(t.choices(proposals, 1)) == 19
    with pytest.raises(ValueError, match="frozen"):
        t.extra(proposals, 9)


def test_zero_sum_failure_finder():
    d = np.array([[0.8, 0.9, 0.9, 0.0], [0.5] * 4])
    np.testing.assert_array_equal(t.game(d).min(-1), t.utility(d))
    assert t.utility(d).argmax() == 1
    assert d.mean(-1).argmax() == 0
    for bad in [d[:, :2], d * 2, d * np.nan]:
        with pytest.raises(ValueError, match="four"):
            t.utility(bad)


def test_read_and_regrade_reject_changes_to_placement_work_and_forces(sample, monkeypatch):
    rows, study, recipe = sample
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import joint_launch as lab

    i = 0
    b = t.brief(rows[i])
    dt = t.timestep("train", study)
    cases = t.cases(rows[i], study, recipe)
    mount = t.location(b, "220")
    trial = lab.Panel("train", rows, [], [i], dt, {i: cases}, [(i, 1, "220")], {})

    def simulate(b, code, program, c, dt):
        cold = c.get("cold", False)
        period = c.get("pitch_ps", b.pitch)
        duration = (16 + cold * 0.5) * period
        return dict(
            mesh=t.geometry(program).key,
            status="completed",
            clock=mount.clock,
            cold_start=cold,
            pitch_ps=period,
            span_angstrom=mount.span + c["span_delta"],
            axial_angstrom=mount.axial + c["axial_delta"],
            load_pn_nm=c["load_pn_nm"],
            sigma_multiplier=c["scale"],
            requested_pitches=16,
            dt_ps=dt,
            steps=round(duration / dt),
            elapsed_ps=duration,
            positive_work_ev=1.0,
            net_work_ev=0.6,
            delta_energy_ev=0.0,
            load_work_ev=0.6,
            energy_error_ev=0.0,
            energy_error_fraction=0.0,
            delivery_fraction=0.6,
            ratio_fraction=1.0,
            phase_std_teeth=0.0,
            peak_phase_teeth=0.0,
            peak_reaction_nn=0.0,
            min_r_over_sigma=1.0,
            admissible=True,
            accurate=True,
            credit=0.6,
            failed=[],
            utility=float(
                t.tandem.assess(
                    dict(
                        state=t.tandem.STATES.index("completed"),
                        delivery_fraction=0.6,
                        peak_reaction_nn=0.0,
                        energy_error_fraction=0.0,
                        ratio_fraction=1.0,
                        peak_phase_teeth=0.0,
                        phase_std_teeth=0.0,
                        min_r_over_sigma=1.0,
                        completion=1.0,
                    ),
                    b.support,
                    b.goal,
                )[0]
            ),
        )

    monkeypatch.setattr(t, "simulate", simulate)
    job = trial.jobs[0]
    record = trial.measure(job)
    trial.check(job, record)
    for key, value in (
        ("credit", 1.0),
        ("span_angstrom", 0.0),
        ("net_work_ev", 0.9),
        ("peak_reaction_nn", 1e3),
        ("mesh", "changed"),
        ("steps", 10),
        ("failed", ["crash"]),
    ):
        altered = deepcopy(record)
        altered["results"]["nominal"][key] = value
        with pytest.raises(ValueError):
            trial.check(job, altered)
    with pytest.raises(ValueError, match="missing"):
        trial.check((0, 1, "000"), record)


def test_archive_rejects_reassigned_or_early_decisions(sample, monkeypatch):
    rows, s, _ = sample
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import joint_launch as lab

    by_name = {
        x: {name: (0 if name == "intact" else group[1]) for name in s["controls"]}
        for x, group in joint.LIBRARIES.items()
    }
    decisions = [dict(id=rows[i]["id"], **deepcopy(by_name)) for i in t.indices(rows, "test", s)]
    obj = dict(source={}, rows=decisions, decisions=lab.fingerprint(decisions))
    monkeypatch.setattr(lab, "prerequisites", lambda: {})
    monkeypatch.setattr(lab.rec, "load", lambda _: obj)
    assert len(lab.selections(rows, s)) == 112
    decisions[2]["suggested"]["league"] = 12
    with pytest.raises(ValueError, match="unsealed"):
        lab.selections(rows, s)
    obj["decisions"] = lab.fingerprint(decisions)
    with pytest.raises(ValueError, match="program"):
        lab.selections(rows, s)
