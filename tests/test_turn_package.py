"""Check Full Turns metadata and the independent archive reader on real example motions."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("check_turns")


def test_coordinates_and_ids_are_public(check):
    states = json.loads(Path("reports/full-states.json").read_bytes())
    actions = check.pack.actions(states)
    assert len(set(actions["tokens"])) == len(actions["codes"]) == 75
    assert actions["codes"][36] == "220"
    trials = actions["short"]
    assert len({tuple(k) for k in trials["offsets"]}) == 36
    assert trials["offsets"][trials["center"]] == [0, 0, 0, 0]
    assert actions["cycles"]["names"] == ["nominal", "near", "far", "reverse"]
    assert actions["cycles"]["motion_table"]["play"] == "train"
    states["roles"]["play"]["tokens"].reverse()
    with pytest.raises(ValueError):
        check.pack.actions(states)


def test_reconstruct_from_public_example(check):
    example = json.loads(Path("examples/drive/cycle-play.json").read_bytes())
    row = example["episode"]
    facts = {r["token"]: r for r in example["motions"]}
    menu = check.menu
    b = menu.rt.MovingBrief(**json.loads(row["details"]))
    jobs, *_ = menu.assignment([b], menu.settings()[1])
    missing = dict(status="unseated", steps=0, reason="synthetic omission")
    # Only the twenty real rows are graded below. Pad the other addresses with early stops.
    data = [facts.get(k.token, menu.tables.package.motion(k, missing)) for k in jobs]
    receipt = dict(
        plan=dict(summary=dict(settings=check.fingerprint([k.token for k in jobs]))),
        motions=dict(rows=len(jobs)),
        steps=sum(r["steps"] for r in data),
        statuses=dict(check.Counter(r["status"] for r in data)),
    )

    def simulate_read():
        table = pa.Table.from_pylist(data, schema=check.labels.MOTIONS)
        source = SimpleNamespace(batches=lambda name, split: table.to_batches(max_chunksize=23))
        return check.reconstruct(source, [row], "train", receipt)

    index, table, stats = simulate_read()
    assert stats["motions"] == 300
    passed, delivery = check.labels.grade(index, table)
    for p in row["proposals"]:
        i = check.ta.CODES.index(p["code"])
        assert np.array_equal(passed[0, i], [t["admissible"] for t in p["trials"]])
        assert np.array_equal(delivery[0, i], [t["delivery"] for t in p["trials"]])
    before = next(r for r in data if r["status"] == "completed")
    before["positive_work_ev"] += 1.0
    with pytest.raises(ValueError):
        simulate_read()
    data.reverse()
    with pytest.raises(ValueError):
        simulate_read()
