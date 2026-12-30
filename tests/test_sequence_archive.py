"""Rebuild the starting shapes, including both references on the same carbon set."""

import json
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
    from nanollm.workshop import sequence_archive

    return sequence_archive


@pytest.fixture(scope="module")
def prepared(tool):
    d, h, table = tool.plans(partial=True)
    return d, h, table, tool.rotors(d)


def test_provenance(tool, prepared):
    d, h, table, stock = prepared
    modules = {m.__name__ for m in tool.MODS}
    assert len(modules) == len(tool.MODS) == 38
    assert {"atompile.load_tables", "atompile.load_sequences", "atompile.steady_patch"}.issubset(
        modules
    )
    assert set(tool.m.PLANS.values()) == {*(f"rules-{q}" for q in tool.RULES), *tool.DOCS}
    assert len(stock) == 10 and sum(len(x["atomic_numbers"]) for x in stock.values()) == 102437
    assert len(d) == len(h) == len(table) == 15
    assert sorted(tool.m.moves(d).values()) == [16, 19, 20, 87]
    for name in (
        "exceptions",
        "markers",
        "prior",
        "screen",
        "drawing",
        "players",
        "history",
        "preparation",
    ):
        with pytest.raises(ValueError):
            tool.m.check(d, {**h, name: "a" * 64}, partial=True)


def test_trial_offsets(tool, prepared):
    d, _, _, stock = prepared
    baseline = tool.original.baseline(d)
    prepared_data = tool.original.raw_data("prepared-gears", d["prepared"])
    mode = "descending"
    paths = {}
    for role, gear in d["history"]["gears"].items():
        original = prepared_data if role == "prepared" else baseline
        if gear not in original["high"]:
            continue
        item = original["high"][gear]
        pulse = item["loads"]["04-"]
        action = dict(level="high", axis="04-", pulse=pulse)
        paths[role] = {
            mode: dict(role=role, gear=gear, zero=item["zero"], steps=[action], mode=mode)
        }
    assert paths["prepared"][mode]["gear"] == paths["untreated"][mode]["gear"]
    trials = iter(tool.runs(paths, mode, stock))
    first = next(trials)
    second = next(trials)
    assert first["drawing"] == second["drawing"] and first["saved"] == second["saved"] == 3
    assert (first["first_state"], second["first_state"]) == (0, 3)
    signatures = [
        json.loads(r["record_json"])["zero"]["record"]["state_sha256"] for r in (first, second)
    ]
    assert signatures[0] != signatures[1] == d["history"]["initial_sha256"]
    for item in (first, second):
        rotor = stock[item["gear"]]
        with pytest.raises(ValueError, match="state"):
            list(tool.m.path_points(item, rotor, [], d))
        with pytest.raises(ValueError, match="gear"):
            list(tool.m.path_points({**item, "drawing": "b" * 64}, rotor, [], d))
        table = tool.g.table([{**item, "study": "unknown"}], tool.g.TRIALS)
        with pytest.raises(ValueError, match="Unexpected measurement"):
            list(tool.arrays(Path("."), table, stock))


def test_complete_replay(tool):
    if not all(Path("reports", k + ".json").exists() for k in tool.DOCS):
        pytest.skip("Awaiting both comparisons")
    d, stock, _, tables = tool.content()
    db = Memory(tables)
    assert tool.m.inventory(db) == stock
    visits, tests = tool.m.replay(db)
    assert visits["requests"] == 288 and tests["tests"] == 96
    assert tests["fresh"] == 92
    for mode in tool.m.MODES:
        table = db.data["cycles", mode]
        assert table.num_rows == 144 and table.schema == tool.CYCLE
        assert all(r["local"] and r["within"] for r in table.to_pylist() if r["passed"])
        assert len(list(tool.m.trials(db, mode))) == 6
    assert len(list(tool.m.trials(db, "steady"))) == 12
    assert db.data["loads", "steady"].schema == tool.LOADS
    changed = db.data["cycles", "descending"]
    db.data["cycles", "descending"] = changed.slice(1)
    with pytest.raises(ValueError):
        tool.m.replay(db)


def test_receipt(tool):
    if not tool.PROOF.exists():
        pytest.skip("Awaiting the Repeated Loads package")
    record = json.loads(tool.PROOF.read_bytes())
    index = json.loads(tool.RECEIPT.read_bytes())
    assert all(index[key] == record[key] == value for key, value in tool.details().items())
    assert index["sha256"] == record["dataset"] and index["counts"] == record["counts"]
    assert 0 < record["unique"] <= record["states"] == sum(record["counts"]["states"].values())
    assert 0 < record["atom_records"] <= record["states"] * 15000
    assert record["tested"] == 288
