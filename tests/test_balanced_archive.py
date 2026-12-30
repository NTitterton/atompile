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
    assert len(records) == 209 and len({q["follower"] for q in records}) == 123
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


def test_six_equal_mass_controls(drawings):
    plan = g.plans()["pairs"]["drawings"]
    rule = g.settings()["compliance"]
    original = g.p.report("five-chains-loads")["trials"]
    proof = g.p.report("five-chains-audit")["comparison"]["drawings"]
    grouped = {k: [] for k in api.FIELDS}
    for d in drawings:
        if d["study"] != "pairs":
            continue
        label = json.loads(d["metadata_json"])["gear"]
        p = plan[label]
        assert d["mask"] == 963 and d["carbon_sha256"] == p["carbon_sha256"]
        assert d["pair_mDa"] == 113662578 and d["sites"] == p["sites"]
        grouped[d["field"]].append(label)
        if d["field"] == "original":
            uid = d["carbon_sha256"]
            entry = g.example(d, original[uid], proof[uid], p["previous"]["grade"], 0, rule)
            assert api.five.r.fingerprint(api.raw(entry.trial, entry.scalar)) == p["control"]
            assert all(
                str(path) == f"paired-chains/original.{label}/{i}.bin"
                for i, path in enumerate(entry.files)
            )
    assert all(tuple(v) == api.PAIRS for v in grouped.values())


def test_compare_rankings():
    panel = {
        mode: {
            key: dict(grade=dict(status="failed"), peak_mdeg=i + 34.0)
            for i, key in enumerate(api.PAIRS)
        }
        for mode in api.FIELDS
    }
    panel["morse"]["AC"]["peak_mdeg"] = 33.0
    panel["morse"]["BC"]["peak_mdeg"] = 36.0
    panel["original"]["CD"] = dict(grade=dict(status="unresolved"), peak_mdeg=None)
    result = api.rankings(panel)
    assert result["pairs"] == 10 and result["reversals"] == [["AB", "AC"]]
    assert result["ties"] == [["AD", "BC"]]
    assert result["ranked"]["morse"] == ["AC", "AB", "AD", "BC", "BD", "CD"]
    del panel["original"]["CD"]
    with pytest.raises(ValueError, match="equal-mass"):
        api.rankings(panel)


def test_blind_transfer(drawings):
    from nanollm.workshop import two_rims as model

    cfg = g.settings()
    baseline = g.p.report("force-choices")
    plans = g.plans()
    plan = plans["transfer"]
    records = [d for d in drawings if d["study"] == "transfer"]
    assert len(records) == 46
    known, _prior, _ = model.controls(cfg["compliance"], model.choices())
    # A fixture for the 29 unseen cycles. Their values cannot affect forecasts.
    example = known["original", "963.ring"]
    groups = {field: {} for field in api.two_rims.FIELDS}
    missing = 0
    for r in records:
        field, name = r["id"].split(".", 1)
        prev = known.get((field, name))
        if prev is None:
            missing += 1
            assert r["id"] not in plan["controls"]
            prev = example
        else:
            assert api.five.r.fingerprint(prev) == plan["controls"][r["id"]]
        groups[field][name] = prev
    assert missing == 29
    reconstructed = api.transfer_scores(cfg, plan, groups, baseline)
    assert len(reconstructed["by_size"]) == 11
    assert reconstructed["leaders"]["balanced"]["975"]["candidates"] == 2
    plan["forecast"]["ratio"] += 0.00001
    with pytest.raises(ValueError, match="forecast"):
        api.transfer_scores(cfg, plan, groups, baseline)
