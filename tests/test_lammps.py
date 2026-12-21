import numpy as np
import pytest

from nanollm.dynamics import spin
from nanollm.geometry import Bearing
from nanollm.lammps import Simulator, scan
from nanollm.mechanics import metrics


@pytest.fixture(scope="module")
def simulation():
    try:
        return Simulator.local()
    except FileNotFoundError:
        pytest.skip("Build LAMMPS to enable integration tests")


def test_actual_scan_and_periodic_torque(simulation):
    b = Bearing.parse("A5x17_A10x8_0")
    data = scan(simulation, b)
    m = metrics(data)
    assert 2.8 < m.support_nn < 4.0
    assert 3 < m.barrier_mev < 5
    assert m.retained
    energy = data[0, :, 0]
    numeric = (np.roll(energy, 1) - np.roll(energy, -1)) / (
        2 * (2 * np.pi / (b.shaft.n * len(energy)))
    )
    assert np.corrcoef(numeric, data[0, :, 4])[0, 1] > 0.995


def test_real_loaded_dynamics(simulation):
    b = Bearing.parse("Z10x11_Z19x5_0")
    result = spin(simulation, b, 90, 1472, warmup=80, steps=80)
    assert result["energy_range_mev_per_atom"] < 0.01
    assert result["shaft_center_angstrom"][0][0] > 0.15
    assert len(result["time_ps"]) == 3
    assert result["max_final_bond_angstrom"] < 1.7
