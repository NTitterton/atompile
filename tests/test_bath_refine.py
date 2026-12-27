"""The same original Gaussian kick appears at each refinement."""

import math
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def refine(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bath_refine

    return bath_refine


@pytest.mark.parametrize("seed", [27223013, 71735543])
def test_coupled_normal_increments(refine, seed):
    step = 2e-4
    gamma = 10.0
    rng = np.random.default_rng([seed, 3])
    streams = [refine.CoupledNoise(seed, 3, j, step, gamma, 347051) for j in range(3)]
    shape = (31, 3)
    for _ in range(8):
        values = [
            np.stack([r.standard_normal(shape) for _ in range(2**j)]) for j, r in enumerate(streams)
        ]
        np.testing.assert_array_equal(rng.standard_normal(shape), values[0][0])
        for j in (1, 2):
            c = math.exp(-step * gamma / 2**j)
            recombined = (c * values[j][::2] + values[j][1::2]) / math.sqrt(1 + c * c)
            np.testing.assert_allclose(recombined, values[j - 1], atol=3e-15, rtol=0)
            assert not np.array_equal(values[j][::2], values[j][1::2])
    assert all(r.count == 8 and not r.pending and r.error < 3e-15 for r in streams)
    with pytest.raises(ValueError, match="coupling"):
        refine.CoupledNoise(seed, 3, 3, step, gamma, 347051)


def test_free_particle_velocity(refine):
    """The damping-only substep has the same net effect over each parent step."""
    endpoints = []
    for j in (0, 1, 2):
        source = refine.CoupledNoise(99, 1, j, 0.0002, 10, 721)
        rate = math.exp(-0.0002 * 10 / 2**j)
        v = np.full((80, 3), 2.0)
        for _ in range(16 * 2**j):
            v = rate * v + math.sqrt(1 - rate**2) * source.standard_normal(v.shape)
        endpoints.append(v)
    np.testing.assert_allclose(endpoints[0], endpoints[1], atol=2e-13, rtol=0)
    np.testing.assert_allclose(endpoints[1], endpoints[2], atol=2e-13, rtol=0)


def test_thermal_schedule(refine):
    cfg, spec, _ = refine.settings()
    jobs = refine.launch.schedule(cfg)
    total = 0
    original = 0
    for j in jobs:
        if not (
            j.heat or (j.seed and j.program == spec["program"] and j.load == spec["load_pn_nm"])
        ):
            continue
        for level in spec["halvings"]:
            new, q = refine.modified(cfg, j, level)
            h = next(z["step_fs"] for z in new["setups"] if z["name"] == j.preparation)
            assert h * q.count == 250
            assert j.count == 1250
            if level:
                total += q.count * (4 if j.heat else 2)
            else:
                original += q.count * (4 if j.heat else 2)
    assert original == 35000 and total == 210000
    assert cfg == refine.launch.settings()


def test_check_energy(refine):
    from types import SimpleNamespace

    b = refine.motion
    q = SimpleNamespace(fixed=np.array([False, True]), mass=np.array([1.0, 1.0]), dt=0.0002)
    s = SimpleNamespace(v=np.zeros((2, 3)), bath=1.0)
    t = np.zeros((3, len(b.COLUMNS)))

    def set_column(key, z):
        t[:, b.COLUMNS.index(key)] = z

    set_column("time_ps", [0, 0.0002, 0.0004])
    set_column("potential_ev", [-10, -9.5, -9.01])
    set_column("bath_ev", [0, 0.5, 1])
    set_column("residual_ev", [0, 0, 0.01])
    result = refine.properties(q, t, True, s)
    assert result["peak_residual_ev"] == 0.01 and result["temperature_k"] == 0.0
    set_column("bath_ev", [0, 0.5, 0])
    with pytest.raises(ValueError, match="ledger"):
        refine.properties(q, t, True, s)
