"""Use already released six-path springs and synthetic panel identities only."""

from copy import deepcopy

import pytest

from atompile import miss_inputs as q


def test_old_springs_only():
    _, panels, pins = q.restored()
    assert [len(panels[k]) for k in q.STUDIES[:2]] == [12, 16]
    assert len(pins) == 2
    all_rows = [v for group in panels.values() for v in group.values()]
    assert len({v["carbon_sha256"] for v in all_rows}) == 28
    assert not any(r["fallback"] for r in all_rows)
    old = q.m.p.locked(q.m.settings()["sources"][str(q.p.PLAN)])["evaluation"]
    assert not set(r["carbon_sha256"] for r in old) & set(v["carbon_sha256"] for v in all_rows)
    batch, ids, controls = q.deck(all_rows, old)
    assert len(batch) == 64 and len(set(ids)) == 28 and controls == list(range(36))
    with pytest.raises(ValueError):
        q.panel(None)


def fake(i, n=6):
    return dict(
        carbon_sha256=f"{i:064x}",
        paths=list(range(n)),
        inputs=dict(
            mass_mDa=121000000,
            nominal_pN_nm=1070,
            estimate_udeg=[30000 + i * 100 + j for j in range(8)],
        ),
        fallback=False,
    )


def test_shared_membership():
    a, b, c = q.STUDIES
    docs = {
        a: {str(i): fake(i) for i in range(12)},
        b: {str(i): fake(i) for i in range(8, 24)},
        c: {str(i): fake(i, 8) for i in range(25, 28)},
    }
    rows = q.union(docs)
    assert len(rows) == 27
    assert set(rows[10]["membership"]) == {a, b}
    assert rows[10]["membership"][a] == dict(name="10", paths=list(range(6)))
    trial = deepcopy(docs)
    trial[b]["8"]["inputs"]["estimate_udeg"][0] -= 12
    with pytest.raises(ValueError):
        q.union(trial)
    trial = deepcopy(docs)
    trial[c]["25"] = trial[c]["26"]
    with pytest.raises(ValueError):
        q.union(trial)
    trial = deepcopy(docs)
    trial[b]["15"]["targets"] = []
    with pytest.raises(ValueError):
        q.union(trial)
    del docs[a]["0"]
    with pytest.raises(ValueError):
        q.union(docs)


def test_different_geometries_same_prompt():
    rows = [fake(1), fake(2), fake(3)]
    rows[2]["inputs"] = deepcopy(rows[0]["inputs"])
    controls = [fake(i) for i in range(196)]
    batch, ids, known = q.deck(rows, controls)
    assert ids == [0, 1, 0] and known == [0, *range(3, 64)]
    assert len(batch) == 64 and all(list(x) == ["inputs"] for x in batch)
    rows[0]["targets"] = []
    with pytest.raises(ValueError):
        q.deck(rows, controls)
    with pytest.raises(ValueError):
        q.deck(rows[1:], [fake(2)] * 196)


@pytest.mark.skipif(not q.BOARD.is_file(), reason="The full repair spring ballot is still open")
def test_frozen_questions():
    board = q.m.checked(q.BOARD, q.digest(q.BOARD))
    features, batch = q.inputs(board["panel"]["screen"])
    assert features == board["panel"]
    assert len(batch) == 64 and 6 <= len(features["control"]) < 64
