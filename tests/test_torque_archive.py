"""Round-trip the two starting states and a full table set using deliberate stops."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.workshop import torque_archive as a

m = a.m


def parquet(table):
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    got = pq.read_table(pa.BufferReader(sink.getvalue()), use_threads=False)
    assert table.equals(got)
    return got


def sample():
    d = {}
    h = {}
    content = {}
    for k, v in m.PLANS.items():
        if k not in ("forces", "result"):
            path = a.sources()[v + ".json"]
            content[k] = path.read_bytes().decode()
            d[k] = json.loads(content[k])
            h[k] = digest(path)
    lab, *_ = a.reference.stock(d)
    zeros, frames, history = a.originals(d)
    refs, info, known, checks = a.repeat.setup(d, lab, zeros, frames, history)
    assert {k: v["passes"] for k, v in checks.items()} == {"shared": 6, "original": 4, "shifted": 6}
    delta = np.linalg.norm(frames["A"][:, :3] - frames["B"][:, :3], axis=1)
    assert (delta > 0.01).sum() == 1228 and (delta > 0.1).sum() == 16
    raw = history.copy()
    for k, (arm, peak) in m.t.jobs().items():
        if k in raw:
            continue
        values = {}
        for tag in m.LABELS:
            # Keep every published 535 point. Stop each artificial continuation
            # at the next step. No simulated outputs are read by this test.
            first = known[arm][tag]["points"][:1] if arm in known else []
            load = (peak if first else 535) * (1 if tag.endswith("+") else -1)
            last = dict(
                load=load, change=None, entry=dict(record=None, audit=None, failure="test stop")
            )
            values[tag] = dict(points=first + [last], release=None)
        raw[k] = dict(
            arm=arm,
            peak=peak,
            wheel=d["test"]["arms"][arm],
            start=refs[arm]["state_sha256"],
            protocol=m.t.PIN,
            directions=values,
        )
    scores = m.t.grade(raw, d["test"], refs, info, known)
    sources = d["rules"]["sources"]
    key = "src/atompile/tested_torque.py"
    doc = dict(
        version="tested-torque-1",
        protocol=m.t.PIN,
        engine=d["test"]["engine"],
        runner=sources["scripts/workshop/tested_torque.py"],
        code={key: sources[key]},
        drawings=info["drawings"],
        origins={k: r["state_sha256"] for k, r in refs.items()},
        history=checks,
        **scores,
    )
    d["forces"] = doc
    h["forces"] = m.b.stamp(doc)
    result = m.b.grade(np.zeros((28, 8)), {k: [] for k in m.ARMS}, d["choices"]["decisions"])
    d["result"] = dict(
        version="torque-bids-1",
        protocol=m.b.PIN,
        board=h["questions"],
        choices=h["choices"],
        measurements=h["forces"],
        signs=224,
        **result,
    )
    h["result"] = m.b.stamp(d["result"])
    for key in ("forces", "result"):
        content[key] = m.p.encode(d[key]).decode()
    rows = [dict(name=k, content=v, sha256=h[k]) for k, v in content.items()]
    return d, h, raw, a.g.table(rows, a.g.PLANS)


def test_tables(monkeypatch):
    d, h, raw, plans = sample()
    tables = {("plans", "settings"): parquet(plans)}
    for name, part, data in a.tables(d, h, raw):
        tables[name, part] = parquet(data)
    assert {k: {s: len(tables[k, s]) for s in parts} for k, parts in m.SIZES.items()} == m.SIZES
    db = SimpleNamespace(
        counts=m.SIZES, batches=lambda k, s: tables[k, s].to_batches(max_chunksize=113)
    )
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("Unexpected checkout read"))
    got = m.replay(db)
    assert got["drawings"] == 4 and got["origins"] == 5 and got["checked"] == 24
    assert got["credit_pN_nm"] == 0 and got["scores"] == 34048 and got["offers"] == 104
    rows = tables["loads", "test"].to_pylist()
    assert sum(x["bid_case"] for x in rows) == 224 and sum(x["known"] for x in rows) == 24
    assert all(not x["passed"] and x["along_mdeg"] is None for x in rows if not x["known"])
    assert sum(x["returns"] for x in rows) > 0
    trial = tables["paths", "test"]
    tables["paths", "test"] = trial.slice(1)
    with pytest.raises(ValueError):
        m.recover_paths(db, d["test"])
    tables["paths", "test"] = trial
    rows[0]["passed"] = True
    tables["loads", "test"] = a.table(rows, a.LOAD)
    with pytest.raises(ValueError):
        m.replay(db)


@pytest.mark.skipif(not a.RECEIPT.exists(), reason="Await published Torque Levels")
def test_record():
    doc = json.loads(a.RECEIPT.read_bytes())
    proof = json.loads(a.PROOF.read_bytes())
    assert doc["sha256"] == proof["dataset"] and doc["counts"] == proof["counts"]
    assert doc["card"] == digest(a.CARD) and doc["package"] == digest(Path(a.__file__))
    assert proof["checked"] == 24 and proof["signed"] == 320 and proof["scores"] == 34048
    assert proof["credit_pN_nm"] >= 0 and proof["advantage_pN_nm"] == 0
    if a.FOLDER.is_dir():
        assert a.check(a.FOLDER, doc["sha256"]) == proof
