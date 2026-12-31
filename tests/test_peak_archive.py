"""Reproduce the paired statistics from the compressed fixed-hub report."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pyarrow as pa
import pytest

from nanollm.workshop import peak_archive as ar
from scripts.workshop import peak_contacts as runner


def test_pins():
    assert ar.digest(runner.PLAN) == ar.api.PLAN
    assert ar.digest(runner.RULE) == ar.api.score.PIN
    assert ar.sources()["peak-contact-plan.json"] == runner.PLAN
    assert ar.sources()["rules-peak-contacts.json"] == runner.RULE
    assert ar.sources()["angle-tolerance.json"] == runner.study.OUT


def test_reading_without_coordinates():
    if not runner.REPORT.exists():
        pytest.skip("Waiting for both pose traversals")
    _, plan, raw = ar.original(runner)
    seen = []
    k = 0
    for i, event, _ in runner.jobs(plan):
        q = raw[i]
        item = ar.api.entry(i, event, q, k)
        item.update(
            peak_json=ar.encoded(event),
            measurement_json=ar.encoded(q),
            initial_sha256="a" * 64,
            initial_energy_eV=q["solver"]["initial_eV"] if q["stop"] is None else -1.0,
        )
        seen.append(item)
        k += int(q["state"] is not None)
    assert len(seen) == 256

    def batches(name, split):
        assert split == "practice" and name in ("contacts", "study")
        return (
            ar.study() if name == "study" else pa.Table.from_pylist(seen, schema=ar.CONTACTS)
        ).to_batches()

    db = SimpleNamespace(counts={"states": {"relaxed": k}}, batches=batches)
    report = json.loads(runner.REPORT.read_bytes())
    assert ar.api.grade(db)["valid"] == sum(x["valid"] for x in seen) == report["valid"]
    assert len([q for q in seen if q["held_nN"] is not None]) == report["valid"]
    assert all(q["relaxed_row"] is not None for q in seen if q["stop"] is None)
    assert all(q["held_nN"] is None for q in seen if q["flags"])
    a, b = seen[:2]
    assert a["peak_json"] == b["peak_json"] and a["drawing"] != b["drawing"]
    original = a.copy()
    for field, v in (
        ("held_nN", -1.0),
        ("id", 1),
        ("initial_energy_eV", float("nan")),
        ("initial_sha256", "a"),
        ("position", 4),
    ):
        a[field] = v
        with pytest.raises(ValueError):
            ar.api.grade(db)
        a.update(original)


def test_audit():
    if not ar.PROOF.exists():
        pytest.skip("Waiting for the public archive")
    verified = json.loads(ar.PROOF.read_bytes())
    receipt = json.loads(ar.RECEIPT.read_bytes())
    summary = json.loads(runner.REPORT.read_bytes())
    for doc in (verified, receipt):
        assert all(doc[k] == value for k, value in ar.details().items())
    assert verified["dataset"] == receipt["sha256"]
    assert receipt["counts"] == verified["counts"]
    assert verified["reasons"] == summary["reasons"]
    assert verified["states"] == 256 + summary["completed"]
    assert verified["verified"]["initial"]["atoms"] == 128 * (14645 + 15114)
    for z in ("initial", "relaxed"):
        assert verified["verified"][z]["valid"] == summary["valid"]


def test_rebuild_keeps_original_receipt(tmp_path, monkeypatch):
    import sys

    from scripts.workshop import pack_peaks as cmd

    receipt = tmp_path / "saved.json"
    folder = tmp_path / "reconstructed" / ar.NAME
    monkeypatch.setattr(ar, "RECEIPT", receipt)
    original = b'{"sha256": "original"}'
    receipt.write_bytes(original)
    answer = {"sha256": "different"}

    def build(path, *args):
        path.mkdir()
        return answer

    monkeypatch.setattr(ar, "prepare", build)
    monkeypatch.setattr(ar.mesh.base.runs, "budget", lambda *args: None)
    args = ["pack_peaks.py", "build", "--root", str(tmp_path), "--folder", str(folder)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        cmd.main()
    args.append("--verify")
    with pytest.raises(ValueError, match="Rebuilt"):
        cmd.main()
    assert not folder.exists()
    answer.update(sha256="original")
    cmd.main()
    assert folder.is_dir() and receipt.read_bytes() == original
    with pytest.raises(SystemExit):
        cmd.main()
