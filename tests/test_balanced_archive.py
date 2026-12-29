"""Test all geometry, real previous controls and archived score calculations."""

import json

import pyarrow.parquet as pq
import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import balanced_archive as data

g, api = data.g, data.api


@pytest.fixture(scope="module")
def drawings():
    records = data.selections()
    assert len(records) == 133 and len({q["follower"] for q in records}) == 103
    return records


def test_small_snapshot(tmp_path, drawings):
    pkg = data.Package(tmp_path / "edition")
    for name, split, table in g.tables():
        data.package.store(pkg, name, split, split, table)
    card = tmp_path / "record"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "Test", "attempts", {})
    db = Snapshot(pkg.path)
    cfg, plans = api.inputs(db)
    assert plans == g.plans() and cfg == g.settings()
    selected = api.inventory(api.rows(db, "attempts", "compact"), plans)
    stock = api.Stock.read(db)
    for r in drawings:
        if r["study"] == "compact":
            assert selected[r["id"]] == r["body_carbons"]
        d = stock.drawing(r)
        assert d.pair_mDa == r["pair_mDa"]
    with pytest.raises(ValueError):
        api.evidence(pkg.path, sha256=db.sha256)
    with pytest.raises(ValueError):
        stock.drawing(dict(drawings[0], follower="0" * 64))


def test_force_controls_from_original_measurements(drawings):
    original = g.p.report("compliance")["readings"]
    previous = g.p.report("lighter-response")["readings"]
    reinforced = g.p.report("reinforce-loads")["trials"]
    reduced = g.compressed(g.p.R / "small-rim-elastic.json.gz", 12_000_000)
    choices = g.plans()["forces"]["drawings"]
    rule = g.settings()["compliance"]
    entries = []
    for d in drawings:
        if d["study"] != "forces" or d["field"] != "original":
            continue
        tag = json.loads(d["metadata_json"])["gear"]
        if tag in api.SHAPES[:4]:
            key = api.rims.BODIES[api.SHAPES.index(tag)]
            raw = dict(
                failure=None, readings=(original if tag in api.SHAPES[:2] else previous)[key]
            )
        elif tag == "small":
            raw = reduced["975." + api.rims.BODY]
        else:
            raw = reinforced[d["carbon_sha256"]]
        checks = [dict(index=i) for i in range(9)]
        prior = choices[tag]
        e = g.example(d, raw, checks, prior["previous"]["grade"], len(entries) * 9, rule)
        entries.append(e)
        assert api.five.r.fingerprint(api.raw(e.trial, e.scalar)) == prior["control"]
        with pytest.raises(ValueError):
            api.raw(e.trial, e.scalar[::-1])
    trials, readings = g.measurements(entries)
    assert len(trials) == 7 and len(readings) == 63


@pytest.mark.parametrize("study", api.STUDIES)
def test_measurements(study, tmp_path, drawings):
    if not (g.p.R / (g.GROUPS[study] + ".json")).exists():
        pytest.skip("Waiting for verified cycle reports")
    series = list(g.runs(drawings, study))
    trials, readings = g.measurements(series)
    assert len(trials) == api.COUNTS[study]
    assert len(readings) == sum(r.trial["saved"] for r in series)
    for name, table in (("trials", trials), ("readings", readings)):
        path = tmp_path / (name + ".parquet")
        pq.write_table(table, path)
        assert pq.read_table(path, use_threads=False).equals(table)
    for t in trials.to_pylist():
        r = readings.slice(t["offset"], t["saved"]).to_pylist()
        trial = api.raw(t, r)
        assert api.regrow_results.assess(g.settings()["compliance"], trial) == json.loads(
            t["result_json"]
        )
