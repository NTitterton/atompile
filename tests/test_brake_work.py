"""Check exact drift-split work identities and installation-level resampling."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_permanent import selected as selected

from nanollm.gears.dynamics import INERTIA_CONVERSION
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.rival import speed


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import speed_panels

    return speed_panels


def trial(v):
    rotor = SimpleNamespace(inertia=3.0 / INERTIA_CONVERSION, period=0.4)
    drag = 1.5
    decay = np.exp(-drag / 3.0)
    dt = 1.0
    # Prescribe the pre-damping velocities and use the actual two half drifts.
    v = np.asarray(v, dtype=float)
    angle = np.r_[0, np.cumsum(0.5 * (1.0 + decay) * dt * v)]
    used = float(0.5 * 3.0 * (1.0 - decay**2) * (v**2).sum())
    row = dict(
        positive_work_ev=used * 2,
        delta_energy_ev=0.0,
        net_work_ev=used,
        energy_error_ev=0.0,
        load_work_ev=used,
        delivery_fraction=0.5,
        ratio_fraction=abs(angle[-1]) / 0.4,
        admissible=True,
        status="completed",
        pitch_ps=4.0,
        requested_pitches=1,
        cold_start=False,
        steps=4,
        dt_ps=1.0,
        elapsed_ps=4.0,
        load_pn_nm=-np.sign(angle[-1]) * drag * 0.4 / 4 * EV_TO_PN_NM,
    )
    return row, rotor, angle


@pytest.mark.parametrize("sign", [1, -1])
def test_speed_variation_from_steps(sign):
    row, rotor, beta = trial(sign * np.array([0.1, 0.15, -0.025, 0.175]))
    work = speed.breakdown(row, rotor)
    assert np.sign(work.mean_rad_ps) == sign
    assert work.relative_rms == pytest.approx(np.diff(beta).std() / abs(np.diff(beta).mean()))
    assert work.variation_ev + work.steady_ev == pytest.approx(work.load_ev)
    assert work.returned_ev + work.stored_ev + work.load_ev + work.residual_ev == pytest.approx(
        work.supply_ev
    )
    assert max(speed.crosscheck(row, rotor, beta).values()) < 1e-12
    with pytest.raises(ValueError, match="integrated"):
        speed.crosscheck(row, rotor, beta[::-1])
    with pytest.raises(ValueError, match="every"):
        speed.crosscheck(row, rotor, beta[:-1])


def test_exact_velocity_has_no_excess():
    row, rotor, _ = trial([0.1] * 4)
    w = speed.breakdown(row, rotor)
    assert w.steady_ev == pytest.approx(w.load_ev)
    assert w.relative_rms < 1e-7
    assert speed.coefficient(1e15, 1.0, 1.0) == pytest.approx(1.0)
    for scale in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            speed.coefficient(scale, 1.0, 1.0)


def test_no_incomplete_or_unphysical_rotation():
    row, rotor, _ = trial([0.1] * 4)
    with pytest.raises(ValueError, match="uniform"):
        speed.breakdown(dict(row, ratio_fraction=row["ratio_fraction"] * 1.01), rotor)
    for change in (
        dict(status="slipped"),
        dict(steps=3),
        dict(elapsed_ps=np.nan),
        dict(delivery_fraction=0.2),
        dict(admissible=False),
        dict(energy_error_ev=0.1),
    ):
        with pytest.raises(ValueError):
            speed.breakdown(dict(row, **change), rotor)
    with pytest.raises(ValueError):
        speed.breakdown({"status": "unseated"}, rotor)


def test_paired_ratios_use_same_passes_not_means(reader):
    a = speed.breakdown(*trial([0.1] * 4)[:2])
    b = replace(a, supply_ev=3 * a.supply_ev)
    left = [[a, a, None, b], [a, b, None, None]]
    right = [[a, None, b, b], [a, a, None, b]]
    boots = reader.weights(2, {"seed": 20, "resamples": 128})
    assert (boots.sum(1) == 2).all()
    report = reader.compare(left, right, boots, [5, 95], "both")
    assert report["passed"] == [5, 6] and report["shared"] == 4
    ratio = report["estimates"]["brake_fraction"]
    assert ratio["left"] == pytest.approx(0.25) and ratio["right"] == pytest.approx(1 / 3)
    assert ratio["delta"] == pytest.approx(-1 / 12)
    cold = reader.compare(left, right, boots, [5, 95], "cold")
    assert cold["shared"] == 1 and cold["contributing"] == 1 and 0 < cold["replicates"] < 128
    assert reader.compare(left, [[None] * 4] * 2, boots, [5, 95], "both")["estimates"] is None


def test_saved_nominal_balance(reader):
    import json

    from workshop import steady_drive

    from nanollm.gears.mount_report import compare_lock

    info, samples = steady_drive.inspect()
    compare_lock(json.loads(steady_drive.REPORT.read_bytes()), info)
    assert len(samples) == 12
    for d in info["designs"].values():
        for case, r in d["cases"].items():
            assert (r["travel_rad"] < 0) == case.endswith("forward")
            assert r["steady_ev"] < r["load_ev"]


def test_shared_builds_and_no_joint_passes(reader, selected, monkeypatch, tmp_path):
    from atompile.fetch import digest
    from atompile.snapshot import Snapshot
    from nanollm.gears.tournament import save
    from nanollm.rival import evaluation
    from nanollm.workshop import fixed_gears as files
    from nanollm.workshop import permanent_results as stats

    study = reader.permanent
    monkeypatch.setattr(study, "SEAL", tmp_path / "book.json")
    monkeypatch.setattr(stats, "REPORT", tmp_path / "summary.json")
    monkeypatch.setattr(reader, "BASIS", stats.REPORT)
    save(study.SEAL, selected)
    sha = digest(study.SEAL)
    for stage in study.PANELS:
        evaluation.assess(study.directory(tmp_path, stage), stage, study.panel(stage, selected), 1)
    save(stats.REPORT, stats.measure(tmp_path, study.SEAL, sha))
    folder = tmp_path / "output" / files.NAME
    pack = files.prepare(folder, tmp_path, sha)
    db = Snapshot(folder, sha256=pack["sha256"])
    result = reader.summarize(db)
    for stage in study.PANELS:
        row = result["panels"][stage]["trained-original"]
        assert row["both"]["launches"] == 8 and row["both"]["shared"] == 0
        assert row["cold"]["estimates"] is None
    cases = reader.table(db, "panels", ["id", "candidate"])
    tests = reader.table(db, "measurements", ["id", "candidate", "case"])
    cases["test.0000", 0]["build"]["span"] += 1.0
    with pytest.raises(ValueError, match="Unmatched"):
        reader.recover("test", selected, cases, tests)
