"""Compare all archived proposals with the original search receipts."""

import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")


class Tables:
    def __init__(self, entries):
        self.data = {(a, b): c for a, b, c in entries}

    def batches(self, a, b):
        yield from self.data[a, b].to_batches(max_chunksize=71)


@pytest.fixture(scope="module")
def tool():
    from nanollm.workshop import trim_archive

    return trim_archive


@pytest.fixture(scope="module")
def content(tool):
    if not Path("reports/edge-trimming-plan.json").exists():
        pytest.skip("Run the search first")
    return tool.content()


def test_inventory(tool, content):
    docs, stock, tables = content
    db = Tables(tables)
    assert all(tool.m.COUNTS[k][part] == len(x) for k, part, x in tables)
    assert stock == tool.st.inventory(db)
    assert len(stock) == 19 and stock[tool.m.e.BASE]["pair_mDa"] == 125077509
    found = tool.m.selection(db)
    assert all(docs["trim"][k] == v for k, v in found.items())
    assert found["matched"]["90"]["free"] is None
    for name, count in [("weakest", 68), ("mean", 71)]:
        chain = list(tool.m.bodies(db, name))
        assert len(chain) == count + 1 and chain[-1]["mass_mDa"] * 100 <= 88 * tool.m.e.STOCK
        assert all(
            a["mass_mDa"] - b["mass_mDa"] == tool.m.e.saved(b["chain"])
            for a, b in zip(chain, chain[1:], strict=False)
        )


def test_bad_prior(tool, content):
    docs, _, tables = content
    db = Tables(tables)
    h = db.data["heritage", "free"]
    db.data["heritage", "free"] = h.slice(1)
    with pytest.raises(ValueError, match="parent path"):
        tool.m.history(db, docs["paths"])
    db.data["heritage", "free"] = h.slice(0, len(h) - 1)
    with pytest.raises(ValueError, match="Incomplete"):
        tool.m.history(db, docs["paths"])


def test_measurements(tool, content):
    if not Path("reports/edge-trimming.json").exists():
        pytest.skip("Awaiting the fresh force tests")
    docs, stock, tables = content
    trial, readings = tool.measurements(docs, stock)
    db = Tables([*tables, ("trials", "followup", trial), ("loads", "followup", readings)])
    db.counts = dict(states=dict(followup=sum(trial["saved"].to_pylist())))
    assert len(readings) == 120
    grade = tool.m.grade(db)
    assert all(tool.p.report("edge-trimming")[k] == v for k, v in grade.items())
    db.data["loads", "followup"] = readings.slice(1)
    with pytest.raises(ValueError, match="torque"):
        tool.m.grade(db)


def test_audit(tool):
    if not tool.RECEIPT.exists():
        pytest.skip("Awaiting the release")
    doc = json.loads(tool.RECEIPT.read_bytes())
    proof = json.loads(tool.PROOF.read_bytes())
    assert doc["sha256"] == proof["dataset"]
    assert all(doc[k] == v == proof[k] for k, v in tool.details().items())
    assert proof["states"] == doc["counts"]["states"]["followup"]
    assert proof["trimmed"] == tool.p.report("edge-trimming")["trimmed"]
    assert proof["paths"] == tool.p.report("edge-trimming-plan")["paths"]
