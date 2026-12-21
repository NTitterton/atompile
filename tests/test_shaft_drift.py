from pathlib import Path

import numpy as np
import pytest

from nanollm import shaft_drift as drift
from nanollm import spin_transfer as spin


def test_four_fixed_sleeves_and_distinct_new_seeds(tmp_path):
    plan = drift.prepare()
    assert len(spin.cases(plan)) == 32
    assert all(len(names) == 1 for names in spin.cases(plan).values())
    labels = plan["requests"][0]["selected"]
    assert [x["design"] for x in labels.values()] == [
        "A8x17_Z22x5_0",
        "A8x17_Z22x5_0.35",
        "A8x17_Z22x8_0",
        "A8x17_Z22x8_0.35",
    ]
    fake = tmp_path / "changed.json"
    fake.write_bytes(Path(drift.CONFIG).read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed drift"):
        drift.prepare(config=fake)
    with pytest.raises(ValueError, match="selection"):
        drift.prepare(parent=fake)


def test_paired_factorial_effects_share_the_seed():
    base = np.array([0, 1, 2, 4, 5, 8], float)
    m = drift.contrasts([base, base + 1, base + 3, base + 6], drift.resample([0] * len(base)))
    for data, value in zip(m.values(), (6, 4, 2, 2), strict=True):
        assert data["difference"] == data["p05"] == data["p95"] == value


def test_shift_is_relative_to_release_and_time_is_physical():
    trace = dict(
        time_ps=[0, 16, 16.01, 64], shaft_center_angstrom=[[0, 0, z] for z in (2, 1, -3, 0.5)]
    )
    result = drift.displacement(trace, spin.geometry.Bearing.parse("A8x17_Z22x8_0.35"))
    assert result == dict(
        release_z_angstrom=2.0,
        shift_before_release_angstrom=1.65,
        first_16ps_peak_angstrom=1.0,
        peak_absolute_z_angstrom=3.0,
        final_z_angstrom=0.5,
    )


def test_report_cannot_blend_builds_or_drop_repeats():
    plan = drift.prepare()
    arms = spin.cases(plan)
    data = {
        key: dict(
            plan="a",
            binary="b",
            input_sha256="c",
            sha256="d",
            trace=dict(time_ps=[0, 64], shaft_center_angstrom=[[0, 0, 0], [0, 0, 1]]),
            metrics=dict.fromkeys(spin.MEASURES, int(names == ["supervised"])),
        )
        for key, names in arms.items()
    }
    summary = drift.summarize(plan, data)
    assert summary["primary"]["difference"] == -1
    assert summary["trials"] == 32 and summary["primary"]["n"] == 8
    k = next(iter(data))
    data[k]["binary"] = "x"
    with pytest.raises(ValueError, match="panel"):
        drift.summarize(plan, data)
    del data[k]
    with pytest.raises(ValueError, match="panel"):
        drift.summarize(plan, data)


def test_portable_bearing_crossover_rechecks_the_integrals(tmp_path, monkeypatch):
    from atompile import spindown
    from atompile.fetch import atomic_json, digest

    plan = drift.prepare()
    monkeypatch.setattr(drift, "prepare", lambda: plan)
    cfg = plan["settings"]
    cfg.update(steps=160, seeds=cfg["seeds"][:2])
    plan_path = tmp_path / "plan.json"
    atomic_json(plan_path, plan)
    cases = {}
    for label, seed in spin.cases(plan):
        b = spin.geometry.Bearing.parse(label)
        a, s = b.parts()
        longest = max(
            np.linalg.norm(p.xyz[i] - p.xyz[j]) for p in (a, s) for i, j in spin.geometry.bonds(p)
        )
        trace = dict(
            id=label,
            seed=seed,
            temperature_k=300,
            load_nn=4.0,
            minimization_steps=1,
            end_force_norm_ev_a=0.0,
            warm_end_temperature_k=300.0,
            time_ps=np.arange(5) * 40 * cfg["dt_ps"],
            total_energy_ev=[1.0] * 5,
            shaft_center_angstrom=np.zeros((5, 3)).tolist(),
            lz_amu_a2_per_ps=[1.0] * 5,
            izz_amu_a2=[2.0] * 5,
            final_xyz_angstrom=np.vstack([a.xyz, s.xyz]).tolist(),
            tail_momentum_ratio=1.0,
            max_final_bond_angstrom=longest,
            max_offset_angstrom=0.0,
            max_axial_drift_angstrom=0.0,
            energy_range_mev_per_atom=0.0,
        )
        cases[label, seed] = dict(
            trace=trace,
            metrics=spin.metrics(trace, b, cfg, seed),
            binary="b",
            plan=digest(plan_path),
            input_sha256=spin.script_id(b, cfg, seed),
            sha256="t",
        )
    report = drift.summarize(plan, cases)
    dest = tmp_path / "table"
    spindown.build(dest, plan, cases, report, followup=True)
    assert spindown.validate(dest, followup=True)[1] == 8
    report["trials"] += 1
    with pytest.raises(ValueError, match="report mismatch"):
        spindown.build(tmp_path / "bad", plan, cases, report, followup=True)
