"""Table widths, joins and optional full-archive replay for Carbon Lineages."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.workshop import lineage_archive as a

m = a.m


def parquet(table):
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    got = pq.read_table(pa.BufferReader(sink.getvalue()), use_threads=False)
    assert table.equals(got)
    return got


def documents():
    return {
        k: json.loads(a.sources()[name + ".json"].read_bytes())
        for k, name in m.PLANS.items()
        if k not in ("search", "questions", "choices", "forces")
    }


def test_sources():
    assert set(a.sources()) == {k + ".json" for k in m.PLANS.values()} | {
        "catalog.json",
        "objects.csv",
        "Diamond_Machine_Parts.LICENSE",
    }
    assert len(set(a.MODS)) == len(a.MODS)
    assert a.RAW == ("evolving-search", "sign-readouts", "evolving-paths")
    assert {v.__name__ for v in a.MODS} >= {
        "atompile.evolved_players",
        "atompile.evolving_paths",
        "atompile.evolved_loads",
    }


def practice(d):
    # No response is computed here. All drawings except one per group get
    # the same invented stiffness. The second menus are deliberately empty.
    e = m.e
    precision = e.cut.edge.PRECISION
    k = [round(x * 0.72 * precision) / precision for x in d["library"]["features"]["k_A2"]]
    data = {k: {} for k in m.STARTS}
    for root, arm in m.BRANCHES:
        book = d["roots"]["roots"][root]["arms"][arm]
        items = []
        for j, x in enumerate(book["proposals"]):
            values = k if j else None
            items.append(dict(**x, k_A2=values, margin=e.margin(d["library"]["features"], values)))
        empty = [
            dict(
                parent=x["carbon_sha256"],
                ranking=e.stamp([]),
                available=0,
                novel=0,
                tried=0,
                examined=0,
                skipped={},
            )
            for x in e.best(items)
        ]
        data[root][arm] = [
            dict(round=1, menus=book["menus"], children=items),
            dict(round=2, menus=empty, children=[]),
        ]
    return data


def test_synthetic(monkeypatch):
    d = documents()
    data = practice(d)
    e = m.e
    book = d["roots"]
    root = digest(e.ROOTS)
    report, keys = e.review(root, book, data)
    d["search"] = dict(**report, archive="0" * 64)
    h = dict(roots=root, search=e.stamp(d["search"]))
    stock, _, _ = a.reference.stock(d)
    paths = list(m.repairs.paths(d["library"]["features"]))
    values = {
        name: parquet(a.table(rows, schema)).to_pylist()
        for name, rows, schema in [
            ("edits", m.edits(data), a.EDIT),
            ("springs", m.springs(data), a.SPRING),
            ("menus", m.menus(data), a.MENU),
        ]
    }
    lab = m.factory(stock, paths, values["edits"])
    initial = a.repeat.stock(d, lab)
    doc = d["search"]
    rows, groups = m.v.finalists(doc, keys, initial)
    _, indices, controls = m.q.deck(rows, d["examples"]["evaluation"])
    panel = dict(
        search=h["search"],
        groups=groups,
        cases=rows,
        index=indices,
        control=controls,
        sources=dict(roots=root, search=h["search"], training=m.q.FIT, schedules=m.q.SCHEDULE),
    )
    d["questions"] = dict(panel=panel)
    monkeypatch.setattr(m.joined, "rows", lambda db, name, part: iter(values[name]))
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("Local receipt read"))
    actual = a.repeat.reconstruct(None)
    assert actual == data
    assert len(values["edits"]) == 256 and len(values["menus"]) == 40
    assert sum(x["margin"] is None for x in values["springs"]) == 8
    assert sum(x["expected"] is None for x in values["springs"]) == 128
    assert a.repeat.search(d, h, lab, actual) == panel
    assert len(parquet(a.table(m.inputs(panel), a.INPUT))) == len(keys)
    assert len(parquet(a.table(m.pool(panel), a.POOL))) == 56
    assert len(set(indices)) == 1 and len(controls) == 63
    for role in m.old.ROLES:
        assert len(parquet(a.table(m.questions(role, panel), a.reference.QUESTION))) == 4 * len(
            keys
        )
    values["springs"][0]["margin"] = 0
    with pytest.raises(ValueError):
        a.repeat.reconstruct(None)
    values["springs"][0]["margin"] = None
    values["menus"][0]["order"] = 1
    with pytest.raises(ValueError):
        a.repeat.reconstruct(None)


def test_past_trials(monkeypatch):
    # Use the original four wheels as artificial nominees to exercise the
    # table reader only. They are excluded from the actual competition.
    d = documents()
    ref = d["four"]
    e = m.e
    stock = e.stock()
    gear, *_ = a.reference.stock(d)
    data = practice(d)
    lab = m.factory(gear, m.repairs.paths(d["library"]["features"]), m.edits(data))
    jobs = {}
    drawings = {}
    groups = {}
    for root in m.STARTS:
        x = stock.roots[root]
        key = lab.start[root]
        fields = {k: x[k] for k in ("carbon_sha256", "caps", "margin", "k_A2", "center_change_A")}
        inputs = m.p.features(e.MASS, e.cut.TORQUE, e.estimates(stock.features, x["k_A2"]))
        novel = sorted(stock.original.symmetric_difference(x["removed"]))
        jobs[root] = dict(**fields, name=root, inputs=inputs, novel=novel)
        drawings[root] = dict(ref["drawings"][root], novel=novel)
        groups[root] = {arm: [key] for arm in m.ARMS}
    d["questions"] = dict(panel=dict(groups=groups))
    tickets = {k: dict.fromkeys(e.METHODS, k) for k in m.STARTS}
    d["choices"] = dict(jobs=jobs, tickets=tickets)
    results = {k: ref["results"][k] for k in m.STARTS}
    from dataclasses import replace

    monkeypatch.setattr(e, "stock", lambda: replace(stock, covered=frozenset()))
    expected = m.trial.grade(d["choices"], drawings, results)
    d["forces"] = dict(
        drawings=drawings, results=results, decision=expected, jobs=jobs, states=66, repeated=66
    )
    rows = a.base.compressed(Path("reports/four-cuts.json.gz"), 8_000_000)
    selected = {k: rows[k] for k in m.STARTS}
    h = dict(choices=ref["picks"])
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("Local receipt read"))
    assert a.repeat.trials(d, h, lab, selected) == results
    assert len(parquet(a.table(m.old.loads(results), a.reference.LOAD))) == 32
    assert len(parquet(a.table(m.tickets(d["choices"]), a.TICKET))) == 28
    d["forces"]["decision"]["contrast"] = 1
    with pytest.raises(ValueError):
        a.repeat.trials(d, h, lab, selected)


@pytest.mark.skipif(not a.RECEIPT.exists(), reason="Await published Carbon Lineages")
def test_record():
    doc = json.loads(a.RECEIPT.read_bytes())
    proof = json.loads(a.PROOF.read_bytes())
    assert doc["sha256"] == proof["dataset"] and doc["counts"] == proof["counts"]
    assert doc["card"] == digest(a.CARD) and doc["package"] == digest(Path(a.__file__))
    assert proof["tickets"] == 28 and proof["scores"] == 77824
    assert 199 <= proof["unique"] <= proof["visits"] <= 3072
    if a.FOLDER.is_dir():
        assert a.check(a.FOLDER, doc["sha256"]) == proof
