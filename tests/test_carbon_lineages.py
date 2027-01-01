"""Exercise geometry-only reads and assignment of hashes shared across searches."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import carbon_lineages as m

e = m.e
ROOTS = "9a150307c5d9850c7283d58e3854fb49a8280c5acc3f1456a060a298eb592af0"


def test_dimensions():
    counts = m.sizes(3072, 360, 56, 24)
    assert counts["edits"]["geometry"] == 3072 and counts["menus"]["search"] == 360
    assert counts["pool"]["search"] == 56
    assert counts["loads"]["test"] == 192
    assert counts["tickets"]["test"] == 28
    assert counts["questions"] == dict(forecaster=224, inspector=224)
    assert counts["readouts"]["finalists"] * 16 == 77824
    for bad in (
        (3073, 8, 56, 24),
        (3072, 361, 14, 4),
        (3072, False, 56, 12),
        (255, 8, 14, 9),
        (256, 8, 57, 4),
        (256, 8, 7, 8),
    ):
        with pytest.raises(ValueError):
            m.sizes(*bad)


@pytest.fixture(scope="module")
def geometry():
    b = e.registered(ROOTS)
    data = {
        k: {a: [dict(round=1, children=b["roots"][k]["arms"][a]["proposals"])] for a in e.ARMS}
        for k in e.STARTS
    }
    rows = list(m.edits(data))
    old = e.stock()
    paths = list(m.repairs.paths(old.features))
    stock = type(
        "Stub",
        (),
        dict(
            base=sorted(old.original),
            chains=tuple(tuple(v["sites"]) for v in paths[:20]),
            removed=lambda _, k: old.roots[k]["removed"],
        ),
    )()
    return stock, paths, rows


def test_shared(geometry):
    lab = m.factory(*geometry)
    assert len(set().union(*lab.histories.values())) == 199
    shared = 0
    for root in m.STARTS:
        a, b = e.ARMS
        same = lab.histories[root, a].keys() & lab.histories[root, b].keys()
        shared += len(same)
        assert lab.trace(root, a, lab.start[root]) == ()
        for key in same:
            assert lab.removed(root, a, key) == lab.removed(root, b, key)
            assert lab.trace(root, a, key) != lab.trace(root, b, key)
    assert shared == 56
    with pytest.raises(ValueError):
        lab.trace(m.STARTS[0], a, "0" * 64)


@pytest.mark.parametrize(
    "key,value",
    [
        ("parent", "0" * 64),
        ("turn", True),
        ("remove", []),
        ("caps", 0),
        ("center_change_A", 0.051),
        ("generation", 2),
        ("novel", []),
        ("carbon_sha256", "x"),
        ("arm", "shuffle"),
    ],
)
def test_corruption(geometry, key, value):
    stock, paths, rows = geometry
    with pytest.raises(ValueError):
        m.factory(stock, paths, [dict(rows[0], **{key: value}), *rows[1:]])


def test_second_visit(geometry):
    stock, paths, rows = deepcopy(geometry)
    with pytest.raises(ValueError):
        m.factory(
            stock,
            paths,
            [*rows[:32], dict(rows[0], generation=2, parent=rows[1]["carbon_sha256"]), *rows[32:]],
        )


def test_raw_signed_zero(monkeypatch):
    table = {k: np.zeros((m.q.N, 16), np.float32) for k in m.c.order(False)}
    table["base"][0, 3] = -0.0
    tape = m.t.pack(table)
    rows = list(m.readouts(tape))
    monkeypatch.setattr(m.joined, "rows", lambda *args: iter(rows))
    assert m.recover(None) == tape
    rows[1]["shift"] = 3
    with pytest.raises(ValueError):
        m.recover(None)


@pytest.mark.skipif(not e.CHOICES.is_file(), reason="Awaiting finalist predictions")
def test_panel():
    import json

    panel = json.loads(e.QUESTIONS.read_bytes())["panel"]
    assert len(list(m.pool(panel))) == 56
    assert len(list(m.inputs(panel))) == len(panel["cases"])
    for role in m.old.ROLES:
        items = list(m.questions(role, panel))
        assert len(items) == len({x["id"] for x in items}) == 4 * len(panel["cases"])
        assert all(set(x) == {"id", "prompt"} for x in items)
