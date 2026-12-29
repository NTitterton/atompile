"""Build mixed, uniform and reduced gears from public stock and original IDs."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import gear_rims as g
from nanollm.workshop import rim_drawings as pack


@pytest.fixture(scope="module")
def tables():
    a, b = pack.stock()
    return a.to_pylist(), b.to_pylist(), [q for x in pack.layouts().values() for q in x.to_pylist()]


@pytest.fixture(scope="module")
def library(tables):
    return g.Rims(*tables)


@pytest.mark.parametrize("name", ["1" * 15, "1" * 17, "4" * 16, 1, False, None, "a" * 16])
def test_not_program(name):
    with pytest.raises(ValueError):
        g.instructions(name)


def test_local_costs_and_programs(library):
    x = pack.contact_table().to_pylist()
    costs = g.local_costs(x)
    assert g.rms(costs, "0" * 16) == pytest.approx(177.6851100096148)
    assert g.rms(costs, "3010100233132320") == pytest.approx(172.199089607649)
    assert g.instructions("0213" * 4) == (451, 835, 707, 899) * 4
    for program in ("0213" * 4, "0" * 16, "3010100233132320"):
        d = library.pattern(program)
        original = pack.m.design(pack.m.decode(int(program, 4)))
        assert d.pair_mDa == 115570736 and d.total_shift_A < 0.05
        assert pack.d.f.signature(d.mesh.follower) == pack.d.f.signature(original.machine.follower)
        pack.verify_sources(library.original, d)
    with pytest.raises(ValueError, match="lateral"):
        library.pattern(pack.p.label(3713335466))
    x[0]["plus"][0] = False
    with pytest.raises(ValueError):
        g.local_costs(x)
    with pytest.raises(ValueError):
        g.local_costs(x[1:])


def test_control_overlap(library):
    left = library.drawing(g.REFERENCE)
    right = library.drawing("963." + g.BODY)
    assert left.starts == 2 * right.starts == 16
    assert left.pair_mDa == right.pair_mDa == 115154128
    np.testing.assert_array_equal(left.source, right.source)
    np.testing.assert_array_equal(left.mesh.follower.atoms.xyz, right.mesh.follower.atoms.xyz)


def test_mutations(tables):
    stock, edits, layouts = tables
    with pytest.raises(ValueError, match="site map"):
        g.Rims(stock, edits[1:], layouts)
    body = deepcopy(layouts)
    body[-1]["mounts"][0]["span_A"] -= 0.01
    with pytest.raises(ValueError, match="shaft spacing"):
        g.Rims(stock, edits, body)
    with pytest.raises(ValueError, match="interior"):
        g.Rims(stock, edits, layouts + layouts[:1])
    with pytest.raises(ValueError):
        g.Rims(stock, edits, layouts[:-1])


def test_launch_index(library):
    d = library.drawing("3010100233132320")
    q = dict(
        opening=9,
        body=d.name,
        driver_start=1,
        clock=12,
        pitch_ps=42,
        pitches=16,
        scale=1,
        cold=True,
        start="cold_reverse",
        drive="torque",
        status="completed",
        initial_phase_teeth=0.07,
        load_pn_nm=-925,
        axial_angstrom=-5.75,
        span_angstrom=81.5,
        mount="fixed",
    )
    start = d.launch(q)
    x, y = d.positions(9, 0.07)
    np.testing.assert_allclose(
        np.vstack((x.xyz, y.xyz)), start["positions_angstrom"], rtol=0, atol=4e-13
    )
    assert not start["velocities_angstrom_ps"].any()
    warm = d.launch(dict(q, start="moving_reverse", cold=False))
    assert warm["velocities_angstrom_ps"].any()
    for altered in (
        dict(opening=1),
        dict(clock=4),
        dict(span_angstrom=81.25),
        dict(driver_start=9),
        dict(status="unseated"),
        dict(mount="closer"),
    ):
        with pytest.raises(ValueError):
            d.launch({**q, **altered})


def test_geometry_and_provenance(library):
    d = library.drawing("204.ring")
    item = next(pack.parts(library))
    first = library.drawing(item["id"])
    first.check(item)
    item["origin_sites"][-1][2] += 1
    with pytest.raises(ValueError):
        first.check(item)
    d.source[-1, 2] = d.source[-1, 1]
    with pytest.raises(ValueError):
        pack.verify_sources(library.original, d)
