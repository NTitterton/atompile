import numpy as np
import pytest

from nanollm.gears.parts import LIBRARY, REFERENCE, Mesh
from nanollm.gears.tandem import Mount, assemble, composition


def test_whole_gear_pair_moves_together():
    m = Mount(80, 4, 1, -4, 0.5)
    shifted = m.shift(-0.15, 0.75)
    assert shifted.axial == 4.75 and shifted.second == -3.25
    assert shifted.span == pytest.approx(79.85)
    with pytest.raises(ValueError):
        Mount(80, 4, 1, stagger=0.5)
    with pytest.raises(ValueError):
        m.shift(dz=10)


@pytest.mark.skipif(
    not LIBRARY.exists() or not REFERENCE.exists(), reason="Compile contacts and load CAD"
)
def test_two_track_force_and_torque_are_sums_of_phased_single_pairs():
    original = Mesh.parse("S8-S16")
    single = Mount(80, 4, 1)
    candidate = Mount(80, 4, 1, -4, 0.5, 0.01)
    assert assemble(original, single) is original
    double = assemble(original, candidate)
    assert double.driver.inertia == pytest.approx(2 * original.driver.inertia)
    assert double.follower.inertia == pytest.approx(2 * original.follower.inertia)
    assert composition(original, candidate)["atoms"] == 2 * composition(original, single)["atoms"]
    turn = np.array([0.0, 0.32, 1.4, 7.9, 9.06, -2.7])
    error = 1 + np.array([0.0, 0.01, -0.05, 0.1, -0.03, 0.07])
    a = original.contacts(original.poses(turn, error, candidate.span, candidate.axial))
    b = original.contacts(
        original.poses(
            turn + candidate.stagger, error + candidate.trim, candidate.span, candidate.second
        )
    )
    result = double.contacts(double.poses(turn, error, candidate.span, candidate.axial))
    np.testing.assert_allclose(result[:, :6], a[:, :6] + b[:, :6], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result[:, 6:], np.minimum(a[:, 6:], b[:, 6:]), atol=1e-9)
    with pytest.raises(ValueError, match="clear"):
        assemble(original, Mount(80, 8, 1, -8, 0.5, separation=60))
