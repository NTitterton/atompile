from pathlib import Path

import numpy as np
import pytest

from atompile import mounts
from nanollm.gears import kinetic, mount_report
from nanollm.gears import mount_game as game

CONFIG = Path(__file__).resolve().parents[1] / "configs/mount-game.json"


def test_deploy_before_worst_group():
    plan = game.read(CONFIG)
    rows = np.array([1.0, 1.0, 1.0, 0, 0])
    opposite = np.r_[1.0, 1 - rows[1:]]
    groups = np.array([0, 0, 1, 1])
    draws = mount_report.indices(groups, plan["paired"])
    assert draws.shape == (4096, 2, 2)
    assert np.all(draws[:, 0] < 2) and np.all(draws[:, 1] >= 2)
    for v in (rows, opposite, (rows + opposite) / 2):
        result, reps = mount_report.statistics(v, v, v, groups, draws, plan["weights"])
        assert result["stress_credit"] == pytest.approx(0.5)
        expected = 0.4 if np.any(v == 0) else 0.575
        assert result["score"] == pytest.approx(expected)
        np.testing.assert_allclose(reps["score"], expected)
    with pytest.raises(ValueError, match="Noncontiguous"):
        mount_report.indices(groups + 1, plan["paired"])


def test_paired_same_choice_and_control():
    plan = game.read(CONFIG)
    suite = game.conditions(plan, "evaluation")
    proposals = [[2, 3, 78, 1, 5], [0, 0, 78, 1, 5]]
    names = {n for pair in mount_report.COMPARISONS for n in pair} - {"portfolio"}
    choices = {k: proposals[int(k.endswith("_uncut"))] for k in names}
    lock = dict(
        programs=proposals,
        choices=choices,
        portfolio=dict(arms=["pure", "pure_uncut"], weights=[0.8, 0.2]),
    )
    good = dict(
        status="completed",
        accurate=True,
        admissible=True,
        positive_work_ev=1,
        delta_energy_ev=0,
        load_work_ev=0.75,
        delivery_fraction=0.75,
    )
    bad = dict(status="slipped", accurate=False, admissible=False)
    rows = [[item] * len(suite["cases"]) for item in (good, bad)]
    result = mount_report.assessment(suite, rows, lock, plan)
    assert result["policies"]["portfolio"]["score"] == pytest.approx(0.6)
    assert result["policies"]["portfolio"]["stress_pass"] == pytest.approx(0.8)
    assert result["contrasts"]["pure_vs_mean"]["score"]["p95"] == 0
    assert result["contrasts"]["pure_vs_pure_uncut"]["stress_credit"]["p05"] == 0.75
    assert result["energy"][1]["stress"]["aggregate_delivery"] is None


def test_replay_inputs_and_work():
    duty = dict(support=8, goal="delivery", pitch=54, load=810)
    mode = game.read(CONFIG)["protocol"]["evaluation"]
    move = [2, 3, 78, 1, 4]
    case = dict(start=5, span_delta=0.1, axial_delta=-0.2, pitch_ps=18, cold=True, scale=0.99)
    m = dict(
        status="completed",
        clock=15,
        span_angstrom=78.1,
        axial_angstrom=0.8,
        pitch_ps=18,
        load_pn_nm=810,
        requested_pitches=16,
        dt_ps=0.005,
        steps=59400,
        elapsed_ps=297,
        cold_start=True,
        sigma_multiplier=0.99,
        net_work_ev=3.5,
        load_work_ev=4,
        positive_work_ev=4.5,
        delta_energy_ev=-0.5,
        delivery_fraction=0.8,
        energy_error_ev=0,
        energy_error_fraction=0,
        peak_phase_teeth=0.1,
        phase_std_teeth=0.08,
        peak_reaction_nn=2,
        min_r_over_sigma=0.75,
        ratio_fraction=1.02,
        admissible=True,
        accurate=True,
    )
    score, valid, _ = kinetic.assess(dict(m, state=0, completion=1), 8, "delivery")
    assert valid
    m["utility"] = float(score)
    mount_report.verify_trial(m, move, case, mode, duty)
    for key, value in [
        ("net_work_ev", 3.6),
        ("delivery_fraction", 0.78),
        ("clock", 14),
        ("steps", 59399),
        ("admissible", False),
        ("ratio_fraction", 0.8),
    ]:
        with pytest.raises(ValueError):
            mount_report.verify_trial({**m, key: value}, move, case, mode, duty)
    with pytest.raises(ValueError, match="Changed strategy"):
        mount_report.compare_lock(dict(weights=[0.499, 0.501]), dict(weights=[0.5, 0.5]))


def test_reference_table_joins(tmp_path):
    plan = game.read(CONFIG)
    cfg = dict(**plan["protocol"], duty=dict(support=8, goal="delivery", pitch=54, load=810))
    suite = game.conditions(plan, "transfer")
    move = [2, 3, 78, 1, 5]
    ids = [[0, 0, 78, 1, 5], move]
    lock = dict(programs=[move])
    bad = dict(
        status="unseated", admissible=False, accurate=False, steps=0, reason="test", utility=-1
    )
    rows = mounts.table_rows(
        "transfer", cfg, "hash", {}, lock, ids, suite, [[bad] * len(suite["cases"])]
    )
    dest = tmp_path / "test.parquet"
    proof = mounts.write(dest, rows, mounts.SCHEMA)
    info = dict(
        recipe_sha256="hash",
        plan=plan,
        duty=cfg["duty"],
        programs=ids,
        decision=lock,
        suites=dict(transfer=suite),
    )
    assert mounts.validate_table(dest, proof, info, "transfer") == 49
    with pytest.raises(ValueError, match="Wrong machine"):
        mounts.validate_table(dest, proof, dict(info, programs=ids[::-1]), "transfer")
    with pytest.raises(ValueError, match="Changed game table"):
        mounts.validate_table(dest, dict(proof, rows=12), info, "transfer")
