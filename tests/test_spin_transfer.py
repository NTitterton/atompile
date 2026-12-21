import math
from pathlib import Path

import numpy as np
import pytest

from nanollm import spin_transfer as spin

CFG = spin.read(Path("configs/spin-transfer.json"))


def test_spin_schedules_are_frozen():
    spin.validate_settings(CFG)
    for changed in [dict(seeds=[1, 1, 2]), dict(dt_ps=0.001), dict(steps=4000), dict(load_nn=4.2)]:
        with pytest.raises(ValueError, match="protocol"):
            spin.validate_settings({**CFG, **changed})


def test_rigid_spin_integral_and_independent_checks():
    b = spin.geometry.Bearing.parse("A11x17_A16x14_0")
    seed = CFG["seeds"][0]
    t = np.arange(1601) * 40 * 0.00025
    a, s = b.parts()
    xyz = np.vstack([a.xyz, s.xyz])
    longest = max(
        np.linalg.norm(p.xyz[i] - p.xyz[j]) for p in (a, s) for i, j in spin.geometry.bonds(p)
    )
    f = dict(
        time_ps=t,
        id=b.key,
        seed=seed,
        load_nn=4.0,
        temperature_k=300,
        total_energy_ev=t * 0,
        shaft_center_angstrom=np.zeros((len(t), 3)),
        lz_amu_a2_per_ps=t * 0 + 10,
        izz_amu_a2=t * 0 + 20,
        final_xyz_angstrom=xyz,
        max_final_bond_angstrom=longest,
        tail_momentum_ratio=1,
        max_offset_angstrom=0,
        energy_range_mev_per_atom=0,
        max_axial_drift_angstrom=0,
    )
    summary = spin.metrics(f, b, CFG, seed)
    assert summary["effective_turns"] == pytest.approx(8 / (2 * math.pi))
    with pytest.raises(ValueError, match="diagnostic"):
        spin.metrics(dict(f, tail_momentum_ratio=0.9), b, CFG, seed)
    with pytest.raises(ValueError, match="trace"):
        spin.metrics(dict(f, time_ps=t[:-1]), b, CFG, seed)
    with pytest.raises(ValueError, match="trace"):
        spin.metrics(dict(f, izz_amu_a2=t * 0), b, CFG, seed)


def test_identical_sleeves_reuse_measurements_and_weight_shafts():
    cfg = {**CFG, "policies": ["a", "b"], "contrasts": [["a", "b"]]}
    items = [
        dict(request=dict(shaft=name), selected=dict(a=dict(design=name), b=dict(design=target)))
        for name, target in (("A", "A"), ("B", "C"))
    ]
    plan = dict(settings=cfg, requests=items)
    owners = spin.cases(plan)
    assert len(owners) == 9
    assert owners["A", CFG["seeds"][0]] == ["a", "b"]
    results = {
        (name, seed): dict(
            metrics=dict.fromkeys(spin.MEASURES, int(name == "B")),
            binary="q",
            plan="e",
            sha256="m",
            input_sha256="i",
        )
        for name, seed in owners
    }
    stats = spin.summarize(plan, results)["contrasts"]["a_vs_b"]["tail_momentum_ratio"]
    assert stats["difference"] == 0.5 and stats["n"] == 2
    assert stats["wins"] == stats["ties"] == 1
    results.popitem()
    with pytest.raises(ValueError, match="panel"):
        spin.summarize(plan, results)
