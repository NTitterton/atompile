import numpy as np
import pytest
from scipy.spatial import cKDTree

from nanollm.catalog import SPLITS, catalog, choices, shafts, split_for
from nanollm.geometry import Bearing, Tube, bonds, build


def test_catalog_and_holdouts():
    groups = [set(catalog(s)) for s in SPLITS]
    assert list(map(len, groups)) == [2200, 700, 800]
    assert len(set.union(*groups)) == len(list(catalog())) == 3700
    assert sum(len({x.shaft for x in group}) for group in groups) == len(list(shafts())) == 38
    for s, g in zip(SPLITS, groups, strict=True):
        assert all(split_for(b.shaft) == s and Bearing.parse(b.key) == b for b in g)
    for shaft in shafts():
        assert not set(choices(shaft, fresh=True)) & set(choices(shaft))


def test_all_geometries_have_expected_degree_and_rotation_period():
    tubes = {t for b in catalog() for t in (b.shaft, b.sleeve)}
    for t in tubes:
        a = build(t)
        assert len(a) == t.size
        assert np.ptp(a.xyz[a.numbers == 6, 2]) == pytest.approx(t.span)
        pairs = bonds(a)
        assert len(pairs) == (3 * sum(a.numbers == 6) + sum(a.numbers == 1)) // 2
        assert np.allclose(np.hypot(*a.xyz[a.numbers == 6, :2].T), t.radius)
        angle = 2 * np.pi / t.n
        c, s = np.cos(angle), np.sin(angle)
        moved = a.xyz @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        d, ix = cKDTree(a.xyz).query(moved)
        assert d.max() < 1e-9
        assert np.array_equal(a.numbers, a.numbers[ix])


def test_roundtrip_xyz(tmp_path):
    b = Bearing.parse("A8x17_Z23x6_0.35")
    path = tmp_path / "test.xyz"
    b.write_xyz(path)
    atoms = np.loadtxt(path, skiprows=2, dtype=str)
    assert len(atoms) == int(path.read_text().splitlines()[0]) == b.shaft.size + b.sleeve.size
    assert set(atoms[:, 0]) == {"C", "H"}
    assert np.allclose(atoms[:, 1:].astype(float), np.vstack([a.xyz for a in b.parts()]), atol=1e-9)


@pytest.mark.parametrize(
    "key",
    [
        "",
        "Z10x11_Z10x11_0",
        "A4x0_A18x11_0",
        "A8x17_Z23x6_nan",
        "A08x17_Z23x6_0",
        "A8x17_Z23x6_-0",
        "A8x17_Z23x6_0\nrun 20",
    ],
)
def test_reject_bad_recipe(key):
    with pytest.raises(ValueError):
        Bearing.parse(key)


def test_cached_arrays_are_read_only():
    t = Tube("A", 7, 10)
    with pytest.raises(ValueError):
        build(t).xyz[0, 1] = 1
