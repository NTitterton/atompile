"""Replay the service candidates and the signed boundary measurements."""

import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")


@pytest.fixture(scope="module")
def builder():
    from nanollm.workshop import limit_archive

    return limit_archive


@pytest.fixture(scope="module")
def plans(builder):
    g = builder.g
    keys = [k for k in g.a.PLANS if (g.p.R / (g.PLAN_NAMES[k] + ".json")).is_file()]
    return {v["name"]: json.loads(v["content"]) for v in g.documents(keys)}


class Tables:
    def __init__(self, data):
        self.contents = data

    def batches(self, key, part):
        yield from self.contents[key, part].to_batches()


def test_selected(builder, plans, monkeypatch):
    g = builder.g
    out = g.table(g.proposals(), g.PROPOSALS)
    db = Tables({("proposals", "search"): out})
    monkeypatch.setattr(g.a, "plans", lambda db: plans)
    assert g.a.selection(db)["measured"] == 1118
    entries = out.to_pylist()
    entries[1]["parent"] = 8134
    changed = Tables({("proposals", "search"): g.table(entries, g.PROPOSALS)})
    with pytest.raises(ValueError, match="Changed proposal"):
        g.a.selection(changed)


def test_rotors(builder, plans):
    g = builder.g
    bodies = g.bodies(plans)
    db = Tables({("rotors", "geometry"): g.table(bodies.values(), g.earlier.ROTORS)})
    assert bodies == g.st.inventory(db)
    assert len(bodies) == 18
    assert bodies["reference"]["pair_mDa"] == 136335168
    assert bodies["reinforced"]["pair_mDa"] > bodies["parent"]["pair_mDa"]


def test_boundary(builder, plans):
    g = builder.g
    submitted = g.measurements("threshold")
    results = g.a.observations("threshold", plans, submitted)
    summary = list(g.a.load_rows("threshold", plans, submitted, results))
    pair = [s for s in summary if abs(s["torque_pN_nm"]) == 409]
    assert len(pair) == 2 and [r["passed"] for r in pair] == [False, True]
    assert pair[0]["margin_mdeg"] < 0 < pair[1]["margin_mdeg"]
    refined = g.measurements("precision")
    evidence = g.a.observations("precision", plans, refined, submitted)
    data = list(g.a.load_rows("precision", plans, refined, evidence))
    assert g.table(data, g.LOADS).to_pylist() == data
    assert all(t["passed"] is None and t["returned"] is None for t in data)
    assert evidence["preserved"] == len(data) == 14
    with pytest.raises(ValueError):
        g.a.observations("precision", plans, refined)


def test_paths(builder):
    g = builder.g
    x = dict(study="threshold", level=None, gear="reinforced")
    assert g.reference(x, {}, "zero") == Path("rim-arcs/first/reinforced/zero.bin")
    assert g.reference(x, {}, "409.off") == Path("rim-thresholds/first/reinforced/409.off.bin")
    x.update(study="service", level="high", gear="reference")
    raw = {"loads": {"15-": {"record": {"nominal_pN_nm": -400}}}}
    assert g.reference(x, raw, "15-.off") == Path(
        "service-loads/high/first/reference/15/-400.off.bin"
    )


def test_conditioning(builder, plans):
    g = builder.g
    study = "conditioned"
    assert g.a.TRIALS[study] == 2
    assert g.a.TESTS[study] == 20
    assert g.a.MAXIMUM[study] == 42
    with pytest.raises(ValueError, match="prior"):
        g.a.observations(study, plans, {})
    before = g.measurements("opposed")
    zeros = g.a.conditioned.prepare(before, plans["opposed"]["limits"])
    for name in zeros:
        first = dict(study=study, gear=name)
        assert g.reference(first, {}, "zero") == Path("conditioned-rim/first") / name / "zero.bin"
        # Identical order and number of labels after changing the starting zero.
        assert len(list(g.st.sequence(study, before[name]))) == 21
    if not (g.p.R / "conditioned-rim.json").exists():
        pytest.skip("Await the matched preparation trial")
    trial, load = g.series(study, plans, g.bodies(plans))
    assert len(trial) == 2 and len(load) == 20
    for item in trial.to_pylist():
        record = json.loads(item["record_json"])
        assert record["zero"]["record"] == zeros[item["gear"]]


def test_release(builder):
    if not builder.RECEIPT.is_file():
        pytest.skip("Awaiting all six measured grids")
    doc = json.loads(builder.RECEIPT.read_bytes())
    assert doc["counts"]["trials"] == builder.api.TRIALS
    assert doc["counts"]["loads"] == builder.api.TESTS
    assert all(doc[k] == v for k, v in builder.details().items())
