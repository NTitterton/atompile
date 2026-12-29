"""Recover every finished drawing and the retained search history."""

import json

import pyarrow.parquet as pq
import pytest

from nanollm.workshop import body_archive as a


def test_recover_proposal_lineage(tmp_path):
    p = tmp_path / "proposals.parquet"
    t = a.proposals()
    assert len(t) == 5632
    pq.write_table(t, p, compression="zstd")
    assert pq.read_table(p, use_threads=False).equals(t)
    shapes = a.api.Drawings.read(a.rotors().to_pylist())
    summary = a.proposal_check(t, shapes, full=False)
    assert summary["constructed"] == 2929 and summary["distinct"] == 2814
    assert summary["outcomes"]["eligible"] == 1465
    assert sum(summary["outcomes"].values()) == 5632
    first = t.slice(0, 1).to_pylist()[0]
    assert first["branch"] == "grid" and first["result"] == "over mass"
    item = shapes.proposal(first)
    assert len(item.caps) > 0
    for change in [
        dict(pair_mDa=12),
        dict(result="duplicate"),
        dict(body_carbons=[-1]),
        dict(carbon_sha256="a"),
    ]:
        with pytest.raises(ValueError):
            shapes.proposal({**first, **change})
    critical = [
        r
        for r in t.select(["id", "selected_body", "carbon_sha256"]).to_pylist()
        if r["selected_body"]
    ]
    assert len(critical) == 10
    assert {r["selected_body"]: (r["id"], r["carbon_sha256"]) for r in critical} == a.selected()


def test_original_measurements(tmp_path):
    plan = a.read(a.runs.DRAWINGS)
    assert a.digest(a.runs.REUSED) == a.EARLIER
    prior = a.read(a.runs.REUSED)
    raw = [
        dict(key=[panel, r["body"], 2, r["tooth"], r["drive"], r["start"]], result=r["result"])
        for panel, records in prior["measurements"].items()
        for r in records
    ]
    t = a.load_table(plan, raw)
    assert len(t) == 384
    p = tmp_path / "old.parquet"
    pq.write_table(t, p, compression="zstd")
    restored = pq.read_table(p, use_threads=False)
    assert restored.equals(t)
    for row, r in zip(restored.to_pylist(), raw, strict=True):
        assert row["reused"] and row["status"] == "completed"
        assert json.loads(row["result_json"]) == r["result"]
        assert row["within_budget_pass"] == (row["admissible"] and row["supply_eV"] <= 80)
        assert row["mean_torque_pN_nm"] is not None
        assert row["uniform_eV"] + row["variable_eV"] == pytest.approx(row["load_work_ev"])
    with pytest.raises(ValueError, match="Duplicate"):
        a.load_table(plan, raw[:1] * 2)


def test_inventory():
    assert a.COUNTS["rotors"] == dict(geometry=13)
    assert a.COUNTS["states"] == a.COUNTS["cycles"] == dict(practice=99)
    assert tuple(a.runs.settings()["bodies"]) == a.api.BODIES
    assert tuple(a.runs.settings()["conditions"]) == a.api.STARTS
    assert a.digest(a.LIGHT) == a.RULES
    assert a.digest(a.runs.DRAWINGS) == a.PLAN
