"""Rebuild one chain inventory and try changed parents, exclusions and caches."""

from copy import deepcopy

import numpy as np
import pytest

from nanollm.workshop import chain_pairs as g


@pytest.fixture(scope="module")
def source():
    old = g.originals()
    parent = old["train"][664]
    rule = g.starting(old)
    item = g.screen(parent, rule)
    return parent, item, rule


def test_screen(source):
    parent, row, rule = source
    assert row == g.screen(parent, rule, reverse=True)
    summary, potential, legal, children = g.inspect(parent, row, rule)
    assert parent["id"] == "opening.1629"
    assert summary == {"legal": 134, "imbalance": 164}
    assert len(potential) == 298 and len(legal) == len(children) == 134
    assert len(row["chains"]) == 42
    previous = {g.q.edit(x): x for x in parent["options"]}
    assert set(previous) <= set(legal)
    for move, original in previous.items():
        j = legal.index(move)
        assert children[j] == original["carbon_sha256"]
        i, k = row["pairs"][j]
        assert row["chains"][i][-1] == original["features"][-3]
        assert row["chains"][k][-1] == original["features"][-2]
        new = g.api.edit(row, j, parent["body_carbons"])
        assert new == move.indices(np.asarray(parent["body_carbons"])).tolist()


def test_exclusions(source):
    parent, row, rule = source
    summary, potential, legal, children = g.inspect(parent, row, rule)
    first = g.q.pair_key(legal[0].reversed())
    second = g.q.pair_key(legal[1])
    rules = g.Screen({children[2]}, {first}, {first, second})
    changed = g.screen(parent, rules)
    stats, shapes, all_moves = g.stats([parent], [changed], rules)
    assert stats["results"] == {
        "legal": 131,
        "training exchange": 1,
        "earlier evaluation exchange": 1,
        "reserved drawing": 1,
        "imbalance": 164,
    }
    assert all_moves == set(map(g.q.pair_key, potential))
    assert not set(children[:3]) & shapes
    with pytest.raises(ValueError, match="historical"):
        g.inspect(parent, row, rules)
    empty = g.screen(parent, g.Screen(set(), all_moves, set()))
    assert not empty["chains"] and g.api.check(empty) == {"training exchange": 298}


def test_cache(source, tmp_path):
    parent, row, rule = source
    path = g.cache_path(tmp_path, "record", "train", row["parent"])
    path.parent.mkdir(parents=True)
    orig = g.c.encode(dict(signature="one", key=g.q.fingerprint(row), row=row))
    g.atomic(path, orig)
    assert g.read_item(path, "one") == row
    with pytest.raises(FileExistsError):
        g.atomic(path, b"X")
    assert path.read_bytes() == orig
    with pytest.raises(ValueError):
        g.read_item(path, "two")
    path.write_bytes(orig + b" ")
    with pytest.raises(ValueError):
        g.read_item(path, "one")
    with pytest.raises(ValueError):
        g.cache_path(tmp_path, "record", "train", "../x")


def test_changes(source):
    parent, row, rule = source
    for field in ("parent", "id", "location", "screen"):
        changed = deepcopy(row)
        if field == "location":
            changed["chains"][0][3] += 1
        elif field == "screen":
            i, j = [changed["screen"].index(z) for z in "+B"]
            status = list(changed["screen"])
            status[i], status[j] = status[j], status[i]
            changed["screen"] = "".join(status)
        else:
            changed[field] = "1" * 64
        with pytest.raises(ValueError):
            g.inspect(parent, changed, rule)


def test_saved_inventory():
    if not g.PLAN.exists():
        pytest.skip("awaiting full inventory")
    data = g.read(g.digest(g.PLAN))
    for part in g.q.PARTS:
        assert data[part]
        for parent, row in data[part]:
            assert parent["id"] == row["id"]
            assert g.api.check(row)["legal"] == len(row["pairs"])
