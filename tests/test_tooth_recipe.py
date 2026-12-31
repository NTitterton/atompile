"""The checkout reference and the downloaded original atom order must agree."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import tooth_recipe as m


def test_public_table():
    doc = m.load()
    assert len(doc["references"]) == 133
    assert doc["pair_mDa"] == 115570736
    assert np.asarray(doc["ring"]).shape == (16, 4, 24)
    assert len(set(doc["core"])) == 1744
    assert not {v for row in doc["ring"] for band in row for v in band}.intersection(doc["core"])
    assert (
        doc["references"]["0123" * 4]
        == "34bc4b73db5b7c30aeb99a32bf768e1502b90f7b743533a12fe4a0d34fa212ee"
    )
    altered = dict(doc, pair_mDa=17)
    with pytest.raises(ValueError):
        m.parse(json.dumps(altered).encode())


def test_reject_incomplete_inputs(tmp_path):
    p = tmp_path / "rules"
    p.symlink_to(Path("reports/tooth-recipe.json").resolve())
    with pytest.raises(ValueError):
        m.load(p)
    for bad in (1, None, "", "0" * 17, "0" * 15 + "4", "000" + "01" * 6, "１２３０" * 4):
        with pytest.raises(ValueError):
            m.digits(bad)
    assert m.digits("0031" * 4).tolist() == [0, 0, 3, 1] * 4


def test_no_special_case_for_broken_bonds():
    for links in ([], [[0, 1]], [[1, 1]], [[1, 5]], [[0, 1], [0, 2], [0, 3]]):
        with pytest.raises(ValueError):
            m.Structure(np.array([6, 1, 1, 1]), np.zeros((4, 3)), np.array(links))


def test_two_stage_cut_and_reindexing():
    # Two carbon sites and six terminal neighbors with a single shared edge.
    val = m.Structure(
        np.array([1, 6, 1, 6, 1, 1, 1, 1]),
        np.array(
            [
                [-1, 0, 0],
                [0, 0, 0],
                [0, 1, 0],
                [1.5, 0, 0],
                [2.5, 0, 0],
                [1.5, 1, 0],
                [1.5, 0, 1],
                [0, 0, 1],
            ],
            dtype=float,
        ),
        np.array([[1, 0], [2, 1], [3, 1], [4, 3], [3, 5], [6, 3], [7, 1]]),
    )
    item, index = m.remove(val, np.array([3]))
    assert index.tolist() == [0, 1, 2, -1, -1, -1, -1, 3]
    assert item.numbers.tolist() == [1, 6, 1, 1, 1]
    assert item.bonds.tolist() == [[1, 0], [2, 1], [3, 1], [1, 4]]
    assert np.allclose(item.xyz[-1], [m.LENGTH, 0.0, 0.0], atol=1e-15, rtol=0)
    assert not item.numbers.flags.writeable
    with pytest.raises(ValueError):
        item.xyz[-1, 0] = 3.0
    for bad in ([-1], [], [8], [5], [1.0, 3.0], [1, 1], [1, 3]):
        with pytest.raises(ValueError):
            m.remove(val, np.array(bad))


def test_cross_check_stock():
    from nanollm.gears import parts
    from nanollm.workshop import tooth_patterns

    if not parts.REFERENCE.exists():
        pytest.skip("Build the reference drawings")

    def row(name):
        r = tooth_patterns.m.rows.material(name)[0]
        return dict(
            atomic_numbers=r.atoms.numbers.tolist(),
            positions_angstrom=r.atoms.xyz.tolist(),
            bond_index=r.bonds.tolist(),
        )

    a, b = row("S8"), row("H16")
    lab = m.library(a, b, m.load())
    assert lab.verify() == 133
    assert sum((lab.driver.numbers == 6) & (np.bincount(lab.driver.bonds.ravel()) == 3)) == 864
    word = "2223302001332302"
    rotor = lab.follower(word)
    assert rotor.signature() == tooth_patterns.assembly(word)[1]["follower"]
    assert rotor.mass_mDa + lab.driver.mass_mDa == m.MASS
    assert len(rotor.numbers) == 9362
    assert len(rotor.bonds) == 13789
    with pytest.raises(ValueError):
        m.library(b, a, m.load())
    b["positions_angstrom"][0][0] += 1e-12
    with pytest.raises(ValueError):
        m.library(a, b, m.load())
