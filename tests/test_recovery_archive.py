"""Build the subsets and replay archived controls without a simulator."""

from pathlib import Path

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
    from nanollm.workshop import recovery_archive

    return recovery_archive


@pytest.fixture(scope="module")
def content(tool):
    if not Path("reports/return-exchange-choices.json").exists():
        pytest.skip("Need the public proposals")
    return tool.content(partial=not Path("reports/return-exchange-screen.json").exists())


def test_bodies(tool, content):
    docs, pins, stock, tables = content
    db = Memory(tables)
    assert len(stock) == 93 and tool.st.inventory(db) == stock
    a = [stock[row["gear"]] for row in tool.m.proposals(docs)]
    assert len(a) == 88 and {r["pair_mDa"] for r in a} == {130736706}
    assert {len(x["bond_index"]) for x in a} == {12828 + 3584}
    for part in a:
        z = part["atomic_numbers"]
        assert sum(z[i] == z[j] == 6 for i, j in part["bond_index"]) == 12828
    assert db.counts["trades"]["screen"] == 88
    assert len(pins) == len(docs) == db.counts["plans"]["settings"]


def test_starting_states(tool, content):
    docs, pins, stock, _ = content
    raw = tool.baseline(docs)
    states = tool.m.original(docs, pins, raw)
    assert {v["state_sha256"] for v in states.values()} == set(
        docs["preparation"]["initial_sha256"].values()
    )
    trials = list(tool.trials("untreated", raw, stock))
    assert len(trials) == 12 and sum(r["saved"] for r in trials) == 204
    assert len(list(tool.m.loads("untreated", docs, raw, docs["before"]))) == 96
    raw["low"].pop("reference")
    with pytest.raises(ValueError):
        tool.m.original(docs, pins, raw)


def test_full_release(tool, content):
    if (
        not Path("reports/return-exchange.json").exists()
        or not Path("reports/prepared-gears.json").exists()
    ):
        pytest.skip("Awaiting both sweeps")
    docs, pins, stock, tables = content
    db = Memory(tables + tool.measurements(docs, pins, stock))
    assert len(list(tool.m.trades(db))) == 88
    grades = tool.m.grade(db)
    assert grades["repaired"]["full"] == tool.p.report("return-exchange")["full"]
    assert grades["prepared"]["passed"] == tool.p.report("prepared-gears")["passed"]
    assert grades["screen"]["finalists"] == docs["screen"]["finalists"]
    src = db.data["trades", "screen"]
    db.data["trades", "screen"] = src.slice(1)
    with pytest.raises(ValueError):
        list(tool.m.trades(db))
    db.data["trades", "screen"] = src
    src = db.data["trials", "prepared"]
    db.data["trials", "prepared"] = src.slice(1)
    with pytest.raises(ValueError):
        list(tool.m.trials(db, "prepared"))
