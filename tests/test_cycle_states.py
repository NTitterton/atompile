"""Recover the trial order, scores and physical identity for each of four repairs."""

import json

import pytest

pytest.importorskip("pyarrow")


class Memory:
    def __init__(self, tables):
        self.data = {(k, b): table for k, b, table in tables}
        self.counts = {}
        for k, part, table in tables:
            self.counts.setdefault(k, {})[part] = len(table)
            if k == "trials":
                self.counts.setdefault("states", {})[part] = sum(table["saved"].to_pylist())

    def batches(self, k, b):
        yield from self.data[k, b].to_batches(max_chunksize=35)


@pytest.fixture(scope="module")
def tool():
    from nanollm.workshop import cycle_states

    return cycle_states


@pytest.fixture(scope="module")
def content(tool):
    d, stock, tables = tool.content()
    return d, stock, tables


def test_inputs(tool, content):
    d, stock, tables = content
    assert len(stock) == 5 and set(stock) == {"S8", *d["rules"]["gears"].values()}
    assert len(tool.MODS) == len(set(tool.MODS)) == 41
    assert set(tool.m.PLANS.values()) == {*("rules-" + x for x in tool.RULES), *tool.DOCS}
    assert len({q["drawing"] for q in stock.values()}) == 5
    assert len(tables) == 7
    docs, pins = tool.m.joined.documents(Memory(tables), tool.m.PLANS)
    assert docs == d
    for tag in ("prior", "rules"):
        with pytest.raises(ValueError, match="protocol"):
            tool.m.validate(d, {**pins, tag: "0" * 64})


def test_complete_replay(tool, content):
    d, stock, tables = content
    db = Memory(tables)
    assert tool.m.inventory(db) == stock
    report = tool.m.replay(db)
    assert report["requests"] == 192 and all(d["score"][k] == v for k, v in report.items())
    for mode in tool.m.MODES:
        table = db.data["cycles", mode]
        assert table.num_rows == 96 and table.schema == tool.CYCLE
        assert all(q["independent"] for q in table.to_pylist())
        assert all(q["local"] and q["within"] for q in table.to_pylist() if q["passed"])
        trials = list(tool.m.trials(db, mode))
        assert len(trials) == 4 and trials[0]["first_state"] == 0
        assert sum(q["saved"] for q in trials) == db.counts["states"][mode]
        item = trials[0]
        with pytest.raises(ValueError, match="path state"):
            list(tool.m.original.path_points(item, stock[item["gear"]], [], d))
    db.data["cycles", "ascending"] = db.data["cycles", "ascending"].slice(1)
    with pytest.raises(ValueError, match="grades"):
        tool.m.replay(db)


def test_trial_reordering(tool, content):
    _, _, tables = content
    for mode in tool.m.MODES:
        db = Memory(tables)
        db.data["trials", mode] = db.data["trials", mode].take([1, 0, 2, 3])
        with pytest.raises(ValueError, match="Misfiled"):
            list(tool.m.trials(db, mode))
        db = Memory(tables)
        db.counts["states"][mode] += 1
        with pytest.raises(ValueError, match="Unassigned"):
            list(tool.m.trials(db, mode))


def test_receipt(tool):
    if not tool.PROOF.exists():
        pytest.skip("Awaiting the Repair Cycles package")
    record = json.loads(tool.PROOF.read_bytes())
    index = json.loads(tool.RECEIPT.read_bytes())
    assert all(index[key] == record[key] == value for key, value in tool.details().items())
    assert index["sha256"] == record["dataset"] and index["counts"] == record["counts"]
    assert 0 < record["unique"] <= record["states"] == sum(record["counts"]["states"].values())
    assert 0 < record["atom_records"] <= record["states"] * 15000
    assert record["tested"] == 192
