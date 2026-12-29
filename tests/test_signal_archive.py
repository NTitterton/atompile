"""Cross-study drawing identities, protocol tables and releases."""

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import signal_archive as data

api, g = data.api, data.g


def test_portable_controls(tmp_path):
    body = list(g.bodies())
    assert len({r["drawing"] for r in body}) == 4
    expected = {"transient": [11274, 9298, 9170], "shared": [9134, 9170, 9298]}
    pkg = data.Package(tmp_path / "rotor")
    for name, split, table in data.fixed(body):
        data.package.store(pkg, name, split, split, table)
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "test", "rotors", {})
    db = Snapshot(pkg.path)
    assert list(api.rows(db, "rotors", "geometry")) == body
    for study in api.STUDIES:
        _, _, f = api.protocol(db, study)
        name = "warm-rim" if study == "transient" else "shared-load"
        assert data.digest(Path("reports") / (name + "-plan.json")) == f["plan_sha256"]
        assert data.digest(Path("configs") / (name + ".json")) == f["settings_sha256"]
        for k, n in zip(api.NAMES[study], expected[study], strict=True):
            shape = g.link(body, study, k)
            assert shape["drawing"] == api.identity(shape)
            assert len(shape["atomic_numbers"]) == n
    pairs = [
        (u, v)
        for u in api.NAMES["transient"]
        for v in api.NAMES["shared"]
        if g.link(body, "transient", u) == g.link(body, "shared", v)
    ]
    assert pairs == list(api.MATCH)
    with pytest.raises(ValueError):
        api.evidence(pkg.path, sha256=db.sha256)


def test_shards(tmp_path):
    pkg = data.Package(tmp_path / "edition")
    v = [dict(gear="stock", layout="uniform", record_json=str(i)) for i in range(21)]
    data.partition(pkg, "cycles", "shared", iter(v), g.CYCLES)
    files = sorted((pkg.path / "data/cycles/shared").glob("*.parquet"))
    assert len(files) == 3
    assert [r for p in files for r in pq.read_table(p).to_pylist()] == v


def test_failure_row():
    obs = dict(
        load=-1000,
        along_mdeg=None,
        actual_pN_nm=None,
        status="stopped",
        valid=False,
        in_band=False,
        returns=False,
        passed=False,
    )
    prediction = dict(deflection_mdeg=27.0, shares=[125000000] * 8)
    row = api.load_row("parent", "uniform", prediction, obs, dict(audit=None, release=None))
    assert g.table([row], g.LOADS).to_pylist() == [row]
    assert row["along_mdeg"] is None and row["after_mdeg"] is None
    assert row["status"] == "stopped" and not row["passed"] and row["load_pN_nm"] == -1000


def test_temperature_when_complete():
    if not Path("reports/warm-rim.json").exists():
        pytest.skip("Need the complete thermal repeat")
    records = g.series_inputs()
    cfg, plan, cases = records
    raw = g.series(cfg, cases)
    assert api.rim_traces.collect(cfg, plan, *(t.to_pylist() for t in raw)) == cases
    grade = api.rim_traces.assess(records)
    prior = g.p.report("warm-rim")
    assert len(grade) == 3
    for name, row in grade.items():
        assert row["directions"] == 16 and row["preparations"] == 8
        assert row["correct"] == prior["primary"][name]["correct"]
        assert row["both"] == prior["primary"][name]["both"]


def test_sharing_when_complete(tmp_path):
    if not g.s.OUT.exists():
        pytest.skip("Need the simultaneous pushes")
    c, d, ref = g.loads()
    assert len(c) == 15 and len(d) == 30
    plan = g.p.report("shared-load-plan")
    for row in d.to_pylist():
        pred = plan["drawings"][row["gear"]]["layouts"][row["layout"]]
        assert row["shares"] == pred["shares"]
        assert row["predicted_mdeg"] == pred["deflection_mdeg"]
        key = row["gear"] + "." + row["layout"]
        raw = ref[key]["loads"][str(row["load_pN_nm"])]
        assert row["readings_mdeg"] == (raw["audit"] or {}).get("readings_mdeg")
    pkg = data.Package(tmp_path / "snapshot")
    for name, split, table in (
        ("cycles", "shared", c),
        ("loads", "shared", d),
        ("plans", "settings", g.protocol()),
    ):
        data.package.store(pkg, name, split, split, table)
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "test", "loads", {})
    _, records, metrics = api.shared(Snapshot(pkg.path))
    assert ref == records and metrics["loads"] == 30


def test_release_when_complete():
    if not data.PROOF.exists():
        pytest.skip("Await release proof")
    proof = json.loads(data.PROOF.read_bytes())
    book = json.loads(data.RECEIPT.read_bytes())
    assert proof["dataset"] == book["sha256"]
    for k, v in data.details().items():
        assert proof[k] == book[k] == v
    assert proof["matches"] == dict(api.MATCH)
    assert proof["counts"] == book["counts"]
    assert proof["shared"]["loads"] == 30 and proof["shared"]["assignments"] == 12
    assert proof["transient"]["endpoints"] == g.p.report("warm-rim")["endpoints"]
    assert proof["states"] == proof["transient"]["endpoints"] + proof["shared"]["states"]
