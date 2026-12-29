"""Check local loading, units and the force solver against exact responses."""

from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import body_cuts
from nanollm.workshop import sector_forces as f


def wheel():
    a = (np.arange(8) + 0.5) * np.pi / 4
    x = np.zeros((11, 3))
    x[:8, :2] = np.stack([np.cos(a), np.sin(a)], axis=-1) * 45
    x[8] = x[3] * 1.02
    x[9] = [0.0, 1.0, 2.0]
    x[10] = [5.0, -2.0, 0.0]
    z = np.array([6] * 8 + [1, 1, 6])
    return SimpleNamespace(
        atoms=SimpleNamespace(numbers=z, xyz=x),
        bonds=np.array([(10, i) for i in range(8)] + [(3, 8), (10, 9)]),
    )


@pytest.mark.parametrize("index", range(8))
def test_arc(index):
    rotor = wheel()
    rig = f.Fixture.build(rotor, index)
    assert np.array_equal(rig.order[rig.bonds], rotor.bonds)
    assert np.array_equal(rig.z, rotor.atoms.numbers[rig.order])
    assert np.array_equal(rig.x, rotor.atoms.xyz[rig.order])
    assert rig.order[rig.hub].tolist() == [10]
    assert rig.order[rig.load.any(1)].tolist() == [index]
    external = rig.external(-1000)
    np.testing.assert_allclose(np.cross(rig.x, external).sum(0) * f.EV_TO_PN_NM, [0, 0, -1000])
    np.testing.assert_allclose(np.sum(external * rig.x), 0, atol=1e-14)
    assert not external[rig.z == 1].any()
    assert f.norm(external) == pytest.approx(1000 / f.EV_TO_PN_NM / 45)
    assert np.array_equal(-external, rig.external(1000))
    assert not rig.external(0).any()


def test_h16():
    rotor = body_cuts.stock()[1].base
    rig = f.Fixture.build(rotor, 2)
    active = rig.load.any(1)
    assert active.sum() > 100 and not any(active & rig.hub)
    np.testing.assert_array_equal(
        rig.order[active],
        np.flatnonzero(
            (rotor.atoms.numbers == 6)
            & (body_cuts.radii(rotor.atoms.xyz) >= 40)
            & (f.sectors.sectors(rotor.atoms.xyz) == 2)
        ),
    )
    assert (
        rig.hub.sum()
        == ((rotor.atoms.numbers == 6) & (body_cuts.radii(rotor.atoms.xyz) <= 10)).sum()
    )
    assert np.cross(rig.x, rig.load).sum(0)[2] == pytest.approx(1.0)
    assert f.norm(rig.load.sum(0)) > 0


def test_quadratic():
    rig = f.Fixture.build(wheel(), 4)
    metric = rig.metric()
    q = rig.x
    n = len(q)
    # Anisotropic potential including coupling to the mobile hydrogens.
    rng = np.random.default_rng(38)
    a = rng.normal(size=(3 * n, 3 * n))
    b = a.T @ a + np.eye(3 * n) * 7.0
    bias = rng.normal(size=q.shape) * 0.002

    def at(x):
        d = x - q
        h = (b @ d.ravel()).reshape(n, 3)
        return float(np.sum(d * (h / 2 - bias))), bias - h

    def exact(load):
        ids = np.repeat(~rig.hub, 3)
        d = np.zeros(q.shape)
        d[~rig.hub] = np.linalg.solve(
            b[np.ix_(ids, ids)], (bias + rig.external(load))[~rig.hub].ravel()
        ).reshape(-1, 3)
        return q + d

    base = exact(0)
    delta = []
    for load in [0, 1000, -1000]:
        y, e, force, s = f.relax(at, rig, metric, base, load, target=1e-8)
        assert s["refine"]["finish"] == "tolerance"
        np.testing.assert_allclose(y, exact(load), rtol=0, atol=2e-9)
        d = f.diagnostics(rig, base, y, e, force, load)
        assert d["free_norm_eV_A"] <= 1e-8
        assert d["axial_pN_nm"] == pytest.approx(
            np.cross(y, rig.external(load)).sum(0)[2] * f.EV_TO_PN_NM
        )
        assert f.norm(np.array(d["external_force_pN"])) == pytest.approx(abs(load) * 10 / 45)
        delta.append(d["shift"])
        transformed = f.applied(at, base, rig.external(load))
        v = rng.normal(size=q.shape)
        z = q + v * 0.003
        numeric = (transformed(z + v * 1e-6)[0] - transformed(z - v * 1e-6)[0]) / 2e-6
        assert numeric == pytest.approx(-np.sum(v * transformed(z)[1]), rel=1e-6)
    assert delta[0] == pytest.approx(0, abs=2e-10)
    assert delta[1] > 0 and delta[1] == pytest.approx(-delta[2], abs=2e-10)


def test_attempts():
    rig = f.Fixture.build(wheel(), 0)
    for bad in (8, -1, True, 1.0):
        with pytest.raises(ValueError):
            f.Fixture.build(wheel(), bad)
    for bad in (float("inf"), float("nan"), 1000.01, True):
        with pytest.raises(ValueError):
            rig.external(bad)
    metric = rig.metric()

    def at(y):
        return 0.0, np.ones_like(y)

    _, _, note = f.refine(at, rig, metric, rig.x, target=1e-6)
    assert note["finish"] == "bad local curvature"
    with pytest.raises(ValueError, match="goal"):
        f.refine(at, rig, metric, rig.x, target=0)
    with pytest.raises(ValueError, match="hub"):
        f.relax(at, rig, metric, rig.x + 1, 1)
    with pytest.raises(ValueError, match="force"):
        f.applied(lambda x: (0.0, x[:-1]), rig.x, rig.external(0))(rig.x)
