"""Make the input-only tables and grade the original eleven drawings."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.workshop import cut_archive as a

m, r = a.m, a.repeat


def prior():
    docs, pins = {}, {}
    for k, name in m.PLANS.items():
        if k == "fit":
            break
        path = a.sources()[name + ".json"]
        docs[k] = json.loads(path.read_bytes())
        pins[k] = digest(path)
    return docs, pins


def parquet(table):
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    got = pq.read_table(pa.BufferReader(sink.getvalue()), use_threads=False)
    assert table.equals(got)
    return got


def test_sources():
    assert set(m.PLANS.values()) == set(a.DOCS) | {"rules-" + k for k in a.RULES}
    assert a.RAW == ("four-cuts", "all-cuts", "sign-readouts")
    assert set(a.sources()) == {k + ".json" for k in m.PLANS.values()} | {
        "catalog.json",
        "objects.csv",
        "Diamond_Machine_Parts.LICENSE",
    }
    assert len(a.MODS) == len(set(a.MODS))


def test_drawings():
    d, _ = prior()
    board = r.board(d)
    assert board == m.p.build()
    lab, parts, recipe = a.stock(d)
    assert len(parquet(parts)) == 2 and len(parquet(recipe)) == 1
    tables = {}
    for name, part, t in a.questions(d, board, lab):
        assert len(t) == m.SIZES[name][part]
        tables[name, part] = parquet(t).to_pylist()
    rows = tables["drawings", "geometry"]
    assert sum(q["nominated"] for q in rows) == 11
    assert sum(q["status"] == "imbalance" for q in rows) == 246
    assert {q["gear"] for q in rows if q["status"] == "eligible"} == set(lab.references)
    tests = {x["gear"] for x in tables["inputs", "test"]}
    known = {x["gear"] for x in tables["training", "train"]}
    assert not tests & known and tests | {q["gear"] for q in rows if q["nominated"]} == set(
        lab.references
    )
    assert all(
        q["follower_sha256"] is None and q["k_A2"] is None
        for q in rows
        if q["status"] != "eligible"
    )
    d["panel"]["features"]["chains"][0][1].reverse()
    with pytest.raises(ValueError, match="paths"):
        list(m.drawings(d["panel"], d["rankings"]["jobs"], lab))


def test_changes():
    d, _ = prior()
    changed = deepcopy(d)
    changed["examples"]["training"][11]["targets"][0] ^= 1
    with pytest.raises(ValueError, match="training"):
        r.board(changed)
    d["rankings"]["ranks"]["four"]["league"]["order"].reverse()
    with pytest.raises(ValueError, match="ranking"):
        r.board(d)


def test_nominations():
    docs, pins = prior()
    scores, items = a.tests(docs, pins, "nominated")
    assert len(scores) == 11
    for name, part, t in items:
        assert len(parquet(t)) == m.SIZES[name][part]
    assert sum(items[0][2]["saved"].to_pylist()) == 185
    raw = a.base.compressed(Path("reports/four-cuts.json.gz"), 8_000_000)
    assert sum(r["saved"] for r in a.repeat.trial_rows(raw)) == 185
    with pytest.raises(ValueError, match="reassigned"):
        r.trials(docs, pins, "fresh", raw)
    with pytest.raises(ValueError, match="Different measurement"):
        r.trials(docs, {**pins, "choices": "1" * 64}, "nominated", raw)
    docs["four-cuts"]["results"][min(scores)]["successes"] += 1
    with pytest.raises(ValueError, match="signed"):
        r.trials(docs, pins, "nominated", raw)


def test_prediction_schemas():
    x = m.p.build()
    raw = {
        str(i): m.c.pack({k: np.zeros((n, 16), np.float32) for k in m.c.order(False)}, i)
        for i, n in enumerate(m.c.CONTEXTS)
    }
    for name, part, t in a.predictions(x, raw):
        assert len(parquet(t)) == m.SIZES[name][part]
        if name == "decisions" and part == "inspector":
            assert np.allclose(t["values"].to_pylist(), 1 / 8)
    with pytest.raises(ValueError, match="columns"):
        a.table([dict(gear="x")], a.LOAD)
