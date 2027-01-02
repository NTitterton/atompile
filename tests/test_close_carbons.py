"""The sensitivity screen counts intra-rotor carbon pairs only."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from atompile import close_carbons as c


def sample():
    # Four carbons, a nearby hydrogen and a distant carbon. The first
    # diagonal is strictly inside the band, the second is at its edge.
    x = np.array([[0.0, 0, 0], [0.95, 1, 0], [1.9, 0, 0], [0.95, -1, 0], [1, 0, 0], [8, 0, 0]])
    body = c.h.mesh.Body(
        np.array([6, 6, 6, 6, 1, 6]),
        x,
        np.array([[0, 1], [1, 2], [3, 2], [0, 3], [1, 4], [3, 5]]),
        np.array([1, 0, 0, 0, 0, 0], dtype=bool),
    )
    return body


def test_strict_boundary_carbon_only():
    b = sample()
    assert c.find(b, b.x) == [[0, 2, 1.9]]
    assert c.ms.graph(b.z, b.x, b.bonds)["extra_cc"] == 1
    moved = b.x.copy()
    moved[3, 1] += 1e-7
    hits = c.find(b, moved)
    assert [r[:2] for r in hits] == [[0, 2], [1, 3]]
    a, other = c.annotation(b, moved, c.mapping(hits))
    assert a["common_carbons"] == [1, 3] and a["anchors"] == 1
    assert other["common_carbons"] == [0, 2] and other["isolated_A"] < other["original_A"]


@pytest.mark.parametrize("edge", [(0, 0), (3, 0), (1, 7), (-1, 2)])
def test_bad_edges(edge):
    b = sample()
    b.bonds[0] = edge
    with pytest.raises(ValueError):
        c.find(b, b.x)


@pytest.mark.parametrize("a,b", [(0, 1), (2, 4), (1, 9), (1, 1), (3, 1)])
def test_non_edge_required(a, b):
    s = sample()
    with pytest.raises(ValueError):
        c.annotation(s, s.x, [(a, b)])


def test_overlap():
    rows = [[[0, 2, 1.9]], [[0, 2, 1.89], [1, 3, 1.97]], [[1, 3, 1.99]], []]
    p = c.panel(rows, {(0, 2)}, [1.7, 1.9, 1.99, 2])
    assert p["frequency"] == [[0, 2, 2], [1, 3, 2]] and p["in_every_state"] == 0
    assert p["states_below_A"] == {"1.7": 0, "1.9": 1, "1.99": 2, "2": 3}
    assert p["overlap"] == dict(
        any_shared=2, only_shared=1, any_additional=2, any_absent=2, same_set=1, shared_instances=2
    )
    assert c.panel([[], []], set(), [2])["overlap"]["same_set"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        [[0, 2, 2.0]],
        [[0, 2, float("nan")]],
        [[0, 2, 1.93]] * 2,
        [[2, 0, 1.94]],
        [[1, 3, 1.93], [0, 2, 1.94]],
        [[False, 2, 1.91]],
    ],
)
def test_bad_hits(bad):
    with pytest.raises(ValueError):
        c.mapping(bad)


def test_missing():
    row = dict(
        key="000-p",
        measurement_json="{}",
        state_sha256=None,
        source_key=None,
        extra_cc=None,
        drawing="X",
        status="unresolved",
    )
    assert c.compare_pose({}, row, None)["pairs"] is None
    for actual, atoms in (
        (row, {}),
        (dict(row, status="usable"), None),
        (dict(row, extra_cc=True), None),
    ):
        with pytest.raises(ValueError):
            c.compare_pose({}, actual, atoms)


def test_offsets():
    rec = dict(key="x", offset=0, state_sha256="A", panel="practice")
    db = SimpleNamespace(
        batches=lambda *a, **kw: [SimpleNamespace(num_rows=1, to_pylist=lambda: [rec])]
    )
    assert list(c.stream(db, "practice", [(1, rec)])) == [(1, rec)]
    for args in (
        [(1, rec), (2, rec)],
        [(1, dict(rec, offset=1))],
        [(1, dict(rec, key="y"))],
        [(1, dict(rec, state_sha256="B"))],
    ):
        with pytest.raises(ValueError):
            list(c.stream(db, "practice", args))
    with pytest.raises(ValueError):
        list(c.stream(db, "signed", [(1, rec)]))


def test_matching_graph_with_nonbonded_edge():
    rng = np.random.default_rng(12345)
    b = sample()
    for _ in range(18):
        x = rng.standard_normal(size=b.x.shape)
        assert len(c.find(b, x)) == c.ms.graph(b.z, x, b.bonds)["extra_cc"]


def test_pins():
    cfg = c.protocol()
    assert cfg["states"] == 382 and cfg["rotors"] == 7 and cfg["poses"] == 384
    assert c.digest(c.h.q.REPORT) == cfg["report"]
