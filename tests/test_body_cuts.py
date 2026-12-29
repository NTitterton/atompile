"""A graph search on the public output gear, separate from prediction and grading."""

import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import carve
from nanollm.workshop import body_cuts as b


@pytest.fixture
def doc():
    p = Path("reports/body-search.json")
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "050e72ed3d8c20e2fa64ad77db7eec32d9c5752c01a9659b5300807b2693f1bc"
    )
    return json.loads(p.read_bytes())


def test_search(doc):
    assert (
        sum(doc["grid"].values())
        == 512
        == sum(doc["updates"].values())
        == sum(doc["restricted"].values())
    )
    assert len(set(b.circles())) == 512
    for a in ("selected", "ring"):
        assert doc[a]["conductance"] >= doc["circular"]["conductance"]
        assert b.eligible(doc[a]["pair_mDa"], doc["reference"]["pair_mDa"])
    assert b.eligible(90, 100) and not b.eligible(91, 100)
    for key in ("improvements", "ring_improvements"):
        best = doc["circular"]["conductance"]
        for row in doc[key]:
            assert row["parent"] < row["id"] and row["conductance"] >= best
            best = row["conductance"]
    assert {x[3] for x in doc["ring"]["slots"]} == {x[2] for x in doc["ring"]["slots"]}
    assert len({x[3] for x in doc["selected"]["slots"]}) > 1


@pytest.mark.parametrize("name", ["circular", "selected", "ring"])
def test_recovered(doc, name):
    a, rotor = b.recover(doc, name)
    orig, body = b.stock()
    assert orig is a
    z = rotor.atoms.numbers
    c, h = carve.neighbors(rotor)
    for i in range(len(z)):
        if z[i] == 6:
            assert len(c[i]) + len(h[i]) == 4 and len(c[i]) >= 2
        else:
            assert len(c[i]) == 1 and not h[i]
    before = body.base.atoms
    x = rotor.atoms.xyz
    for getter in ((lambda a: a <= 10), (lambda a: a >= 32)):
        frozen = getter(b.radii(before.xyz))
        after = getter(b.radii(x))
        np.testing.assert_array_equal(before.xyz[frozen], x[after])
        np.testing.assert_array_equal(before.numbers[frozen], z[after])
    assert doc[name]["checks"]["center_change_angstrom"] <= b.MAX_DRIFT
    assert 100 * (b.mass(a.atoms) + b.mass(rotor.atoms)) <= 90 * (b.mass(a.atoms) + b.mass(before))
    assert doc[name]["edge_disjoint_paths"] == 48
    values = doc[name]
    assert values["removed_sites"] - values["new_caps"] == len(before) - len(z)
    assert values["checks"]["min_new_hh"] > 1.57
    assert values["checks"]["min_new_nonbond_hc"] > 1.8
    assert values["carbon_sha256"] == b.stamp(body.project([b.Slot(*v) for v in values["slots"]]))


def test_reject_changes(doc):
    for field, val in (
        ("pair_mDa", 30),
        ("carbon_sha256", "0" * 64),
        ("new_caps", 1),
        ("checks", {}),
        ("edge_disjoint_paths", 9),
    ):
        damaged = copy.deepcopy(doc)
        damaged["selected"][field] = val
        with pytest.raises(ValueError, match="rotor"):
            b.recover(damaged, "selected")
    doc["reference"]["moment_Da_A2"] = 0
    with pytest.raises(ValueError, match="stock"):
        b.recover(doc, "reference")


def test_carbon_paths():
    # Two parallel branches of lengths 2 and 3. A terminal hydrogen
    # appears to shortcut the longer path if its type is ignored.
    xyz = np.array(
        [[0.0, 0.0, 0], [20.0, 0.0, 0], [40.0, 0.0, 0], [22.0, 1.0, 0], [25.0, 0.0, 0], [45, 0, 0]]
    )
    z = np.array([6, 6, 6, 6, 6, 1])
    edges = np.array([[0, 1], [1, 2], [0, 3], [3, 4], [4, 2], [3, 5]])
    s = b.graph_score(xyz, z, edges, flow=True)
    assert s["conductance"] == pytest.approx(0.5 + 1 / 3, abs=1e-9)
    assert s["edge_disjoint_paths"] == 2
    cut = b.graph_score(xyz, z, edges[[0, 1, 3, 4, 5]], flow=True)
    assert cut == dict(conductance=0.5, edge_disjoint_paths=1)
    with pytest.raises(ValueError, match="connected"):
        b.graph_score(xyz, z, edges[:2])


def test_grammar_and_identity():
    _, body = b.stock()
    for values in (
        [False, 2100, 600, 600, 0],
        [360000, 2100, 600, 600, 0],
        [1, 1900, 99999, 600, 0],
    ):
        with pytest.raises(ValueError, match="Invalid"):
            b.Slot(*values)
    for ids in ([], [2, 2], [-1], [len(body.z)], [int(np.flatnonzero(~body.allowed)[0])]):
        with pytest.raises(ValueError, match="interior"):
            body.build(ids)
    with pytest.raises(ValueError, match="twelve"):
        body.project([])
    first = next(b.circles())
    assert b.mutate(first, random.Random(8)) == b.mutate(first, random.Random(8))
    for gene in b.mutate_ring(first, random.Random(8)):
        assert gene.across == gene.along and not gene.tilt
