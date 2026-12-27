import numpy as np
import pytest

from nanollm.gears.bank import LOADS, METRICS, SIGNED
from nanollm.gears.dynamics import drive, replay
from nanollm.gears.load import follow, refined
from nanollm.gears.moving import play_location, sample_trace
from nanollm.gears.parts import LIBRARY, REFERENCE, Mesh, Rotor
from nanollm.gears.surface import Grid
from nanollm.geometry import Atoms
from nanollm.lammps import Simulator
from nanollm.posttrain.arena import GEAR_ACTIONS, GearBrief, evaluate_mesh


def simple_part():
    numbers = np.array([1, 6, 1, 6], dtype=np.int8)
    xyz = np.array([[0.1, 0.4, 0.2], [-0.2, 0.2, -0.3], [0.3, -0.1, 0.1], [0.2, 0.1, -0.6]])
    return Rotor("test", 4, Atoms(numbers, xyz), np.zeros((0, 2), dtype=int), "fixture")


@pytest.mark.skipif(not LIBRARY.exists(), reason="Compile the contact library first")
def test_contact_gradients_and_switch():
    mesh = Mesh(simple_part(), simple_part())
    for span in [3.6, 7.7, 9.7]:
        pose = np.array([0.14, 1.22, span, 0.45])
        eps = 1e-5
        up, down = mesh.contacts(pose + eps * np.eye(4)), mesh.contacts(pose - eps * np.eye(4))
        numerical = (down[:, 0] - up[:, 0]) / (2 * eps)
        observed = mesh.contacts(pose)
        np.testing.assert_allclose(observed[[4, 5, 1, 3]], numerical, rtol=1e-7, atol=1e-8)
    with pytest.raises(ValueError, match="Invalid pose"):
        mesh.contacts([1, 2, 0, 0])
    with pytest.raises(ValueError, match="Invalid pose"):
        mesh.contacts([1, 2, 4, 0], scale=1.2)


def test_brief_domain_and_invalid_utility():
    brief = GearBrief("P6-P6", 1, 4, 1, 2, LOADS[2], 6, "precision")
    assert len(GEAR_ACTIONS) == 75 and brief.point("442") == (17, 9, 2)
    with pytest.raises(ValueError, match="program"):
        brief.point("443")
    with pytest.raises(ValueError, match="outside"):
        GearBrief("B8-B8", 0, 4, 1, 2, LOADS[2], 5, "precision")
    metrics = np.array([1, 0.85, 3, 1, 0.04, 0.01, 0.01, 0.4, 720, 1])
    score, good = evaluate_mesh(metrics, 540, 1, "precision", 5)
    failed, bad = evaluate_mesh(metrics, -540, 1, "precision", 1)
    assert good and not bad and -1 <= failed < 0 < score <= 1


@pytest.fixture(scope="module")
def pinion():
    if not (REFERENCE.exists() and LIBRARY.exists()):
        pytest.skip("Build the Moore reference and compile the contact library")
    return Mesh.parse("P6-P6")


def test_physical_response(pinion):
    brief = GearBrief("P6-P6", 1, 3, 2, 2, -LOADS[1], 6, "support")
    table = np.zeros((3, 25, 13, len(SIGNED), len(METRICS)))
    table[...] = [1, 0.84, 1, 10, 0.03, 0.01, 0.04, 0.5, 400, 1]
    table[0, 7, 6, SIGNED.index(-LOADS[0]), 2] = 12
    score = brief.payoffs(table)
    center = score.baseline
    assert score.scenario.shape == (75, 27)
    assert score.feasible[center, score.center] and not score.feasible[center].all()
    assert score.nominal[center] > score.robust[center]
    assert brief.physical("220")["span_angstrom"] == pytest.approx(31.65)
    grid = Grid(pinion, 0)
    measurements = grid.poses(31.65, 0.0)
    path = follow(grid, measurements, 600)
    direct, dense = refined(grid, 31.65, 0.0, 600)
    assert np.max(np.abs(dense[:, 5] + direct.resisting_ev)) < 0.002
    assert np.max(np.abs(direct.phase - path.phase)) < 0.002
    assert path.metrics()["equilibrium_fraction"] == 1


def test_dynamic_balance_and_lammps(pinion):
    result = drive(pinion, 31.65, 0, 0, 600, pitch_ps=18, dt=0.02, pitches=0.5)
    assert result.metrics["status"] == "completed"
    assert result.metrics["energy_error_fraction"] < 0.001
    assert result.metrics["peak_reaction_nn"] > 0
    with pytest.raises(ValueError):
        drive(pinion, 31.65, 0, 0, 0)
    try:
        sim = Simulator.local()
    except FileNotFoundError:
        pytest.skip("Install LAMMPS for the cross-engine comparison")
    poses = np.column_stack(
        (result.trace[::100, 1:3], np.tile([31.65, 0], (len(result.trace[::100]), 1)))
    )
    original = replay(sim, pinion, poses)
    np.testing.assert_allclose(original, pinion.contacts(poses)[:, :6], rtol=1e-8, atol=1e-8)


@pytest.mark.skipif(not LIBRARY.with_name("_trajectory.so").exists(), reason="Compile trajectory.c")
@pytest.mark.parametrize("load,cold", [(600, False), (-810, True)])
def test_neighbor_list_motion(pinion, load, cold):
    kwargs = dict(pitch_ps=18, dt=0.02, pitches=0.7, cold=cold)
    reference = drive(pinion, 31.65, 0, 0, load, **kwargs)
    accelerated = drive(pinion, 31.65, 0, 0, load, fast=True, **kwargs)
    assert reference.metrics["status"] == accelerated.metrics["status"]
    np.testing.assert_allclose(reference.trace, accelerated.trace, rtol=2e-8, atol=1e-8)
    assert reference.metrics["load_work_ev"] == pytest.approx(accelerated.metrics["load_work_ev"])
    sampled = sample_trace(accelerated.trace)
    assert len(sampled["trace_time_ps"]) <= 105
    assert np.all(np.diff(sampled["trace_time_ps"]) > 0)
    assert max(sampled["trace_reaction_nn"]) == pytest.approx(reference.metrics["peak_reaction_nn"])
    if not cold:
        (one,) = play_location(Grid(pinion, 0), 7, 6, loads=(load,), speeds=(18,))
        assert one["pitch_ps"] == 18 and one["steps"] == 1800
        assert one["status"] == "completed" and one["delivery_fraction"] > 0


def test_contact_domain_before_kernel(monkeypatch):
    from nanollm.gears import parts

    def unexpected():
        pytest.fail("Invalid arguments reached the contact library")

    monkeypatch.setattr(parts, "kernel", unexpected)
    a, b = simple_part(), simple_part()
    mesh = Mesh(a, b)
    pose = [0, 0, 4, 0]
    for width in (0, np.inf, np.nan):
        with pytest.raises(ValueError, match="contact width"):
            mesh.contacts(pose, scale=width)
    for bad in ([np.nan, 0, 4, 0], [0, np.inf, 4, 0], np.empty((0, 4))):
        with pytest.raises(ValueError, match="pose"):
            mesh.contacts(bad)
    a.atoms.xyz[0, 1] = np.nan
    with pytest.raises(ValueError, match="C/H"):
        mesh.contacts(pose)
    a.atoms.xyz[0, 1] = 0
    b.atoms.numbers[-1] = 7
    with pytest.raises(ValueError, match="C/H"):
        mesh.contacts(pose)
