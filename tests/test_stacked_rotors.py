"""Track offsets must conserve mass, match the old pair and sum all independent contacts."""

import importlib
import math
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import stack, tandem
from nanollm.gears.parts import LIBRARY, Mesh, Rotor
from nanollm.geometry import Atoms


def assembly():
    atoms = Atoms(np.array([6, 1], dtype=np.int8), np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]))
    edges = np.array([[0, 1]])
    return Mesh(Rotor("a", 8, atoms, edges, "a"), Rotor("b", 32, atoms, edges, "b"))


def test_even_tracks_and_offsets_preserve_bonds():
    d = stack.Tracks.even(3, 3.5)
    ref = assembly()
    result = d.assemble(ref)
    assert d.gap(ref) == pytest.approx(94.5)
    assert d.stagger == (0, 1 / 3, 2 / 3) and d.axial == (3.5, 0, -3.5)
    assert result.driver.inertia == pytest.approx(3 * ref.driver.inertia)
    assert result.follower.inertia == pytest.approx(3 * ref.follower.inertia)
    assert np.array_equal(result.driver.bonds, result.follower.bonds)
    assert np.array_equal(result.driver.bonds, np.array([[0, 1], [2, 3], [4, 5]]))
    assert np.allclose(result.driver.atoms.xyz[::2, 2], [0, 100, 200])
    assert np.allclose(result.follower.atoms.xyz[::2, 2] + 3.5, [3.5, 100, 196.5])
    x, y, _ = result.follower.atoms.xyz[4]
    assert math.atan2(y, x) == pytest.approx(-2 * ref.follower.period / 3)
    for n in (1, 2, 3, 4):
        assert not any(stack.Tracks.even(n, aligned=True).stagger)


def test_single_and_tandem_agreement():
    ref = assembly()
    assert stack.Tracks.even(1).assemble(ref) == ref
    a = stack.Tracks.even(2, 3.5).assemble(ref)
    b = tandem.assemble(ref, tandem.Mount(120, 3.5, 0, -3.5, 0.5, separation=100.0))
    assert np.array_equal(a.driver.atoms.xyz, b.driver.atoms.xyz)
    assert np.array_equal(a.follower.atoms.xyz, b.follower.atoms.xyz)
    assert np.array_equal(a.driver.bonds, b.driver.bonds)


def test_malformed_or_overlapping_planes_fail():
    for n in (True, 1.0, 0, 9):
        with pytest.raises(ValueError):
            stack.Tracks.even(n)
    for phase, z in [((0.5,), (0,)), ((0,), ()), ((0, 0.5), (0, 9)), ((0, float("nan")), (0, 0))]:
        with pytest.raises(ValueError):
            stack.Tracks(phase, z)
    m = assembly()
    m.driver.atoms.xyz[1, 2] = 90
    with pytest.raises(ValueError, match="clearance"):
        stack.Tracks.even(3).assemble(m)


@pytest.mark.skipif(not LIBRARY.exists(), reason="Build contact kernel first")
def test_cross_track_contacts_have_correct_sign_and_axial_offset():
    m = assembly()
    d = stack.Tracks.even(4, 0.5)
    pose = (0.03, math.pi - 0.025, 9.1, 0.28)
    full = d.assemble(m).contacts(pose, scale=0.99)
    np.testing.assert_allclose(full, d.independent(m, pose, scale=0.99), rtol=1e-10, atol=1e-10)
    assert abs(full[0]) > 1e-5 and abs(full[5]) > 1e-5


def test_screen_uses_known_calibration_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    script = importlib.import_module("stack_screen")
    schedule = list(script.familiar())
    assert len(schedule) == len(set(schedule)) == 51
    assert {t.setup for t, _ in schedule} == {0, 5, 7}
    assert all(
        t.dt == 0.01 and t.pitches == 32 and t.wheel == "S32" and t.design.program == 15
        for t, _ in schedule
    )
    assert {len(s.stagger) for _, s in schedule} == {2, 3, 4}
