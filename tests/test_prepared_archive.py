"""Regrade the full panel and reconstruct controls without a LAMMPS dependency."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pyarrow as pa
import pytest

from nanollm.workshop import prepared_archive as ar
from scripts.workshop import contact_preparation as runner

m = ar.api


def records():
    prev = runner.peaks
    _, plan, raw = ar.original.original(prev)
    first = runner.store.read(runner.raw_path(runner.FROZEN), runner.LIMIT)
    paths = {}
    if runner.PREPARED.exists():
        last = runner.store.read(runner.raw_path(runner.PREPARED), runner.LIMIT)
        paths = dict(zip(m.test.selection(), last, strict=True))
    k = 0
    for i, event, _ in prev.jobs(plan):
        q = raw[i]
        row = m.held.entry(i, event, q, k)
        row.update(peak_json=ar.encoded(event), measurement_json=ar.encoded(q))
        k += int(q["state"] is not None)
        yield row, first[i], paths.get(i)


def test_pins():
    assert ar.digest(runner.CONFIG) == m.test.PIN
    assert ar.digest(runner.FROZEN) == m.FROZEN
    assert ar.digest(runner.earlier.BASE) == m.SEPARATE
    assert ar.sources()["prepared-holds.json"] == runner.PREPARED
    assert json.loads(runner.CONFIG.read_bytes())["dataset"] == m.PEAKS


def test_unscheduled():
    counts = dict.fromkeys(m.STAGES, 0)
    seen = []
    for row, b, _ in records():
        if row["id"] in m.test.selection():
            continue
        entry = m.entry(row, b, None, counts)
        assert entry["D_nN"] is None and not entry["D_scheduled"]
        assert entry["D_flags"] is None and entry["matched_CD"] is False
        assert (entry["B_nN"] is None) == bool(entry["B_flags"])
        assert (entry["frozen_row"] is None) == (b["reading"] is None)
        with pytest.raises(ValueError, match="path"):
            m.entry(row, b, {}, counts)
        with pytest.raises(ValueError):
            m.entry(row, dict(b, id=10000), None, counts)
        seen.append(entry)
    assert counts["frozen"] == sum(v["frozen_row"] is not None for v in seen)
    assert len(seen) == 192 and 0 < counts["frozen"] < len(seen)


def test_replay():
    if not runner.PREPARED.exists():
        pytest.skip("Waiting for repeated holds")
    counts = dict.fromkeys(m.STAGES, 0)
    table = [ar.comparison(row, b, d, counts) for row, b, d in records()]
    study = ar.study()

    def batches(name, split):
        assert split == "practice"
        a = study if name == "study" else pa.Table.from_pylist(table, schema=ar.COMPARISONS)
        return a.to_batches()

    db = SimpleNamespace(counts={"states": counts}, batches=batches)
    summary = m.grade(db)
    assert summary["frozen"]["triples"] == 211
    assert counts["frozen"] == 238
    assert summary["relaxed"]["finished"] == counts["relaxed"]
    assert sum(r["D_scheduled"] for r in table) == 64
    assert sum(r["D_attempted"] for r in table) == summary["relaxed"]["attempted"]
    saved = table[0]
    for field in (
        "id",
        "position",
        "A_nN",
        "B_nN",
        "D_nN",
        "same",
        "matched_CD",
        "relaxed_row",
        "D_scheduled",
        "path_json",
    ):
        table[0] = dict(saved, **{field: None if saved[field] is not None else 0})
        with pytest.raises((ValueError, TypeError)):
            list(m.trials(db))
    table[0] = saved


def test_confirmed():
    if not ar.PROOF.exists():
        pytest.skip("Waiting for the public package")
    audit = json.loads(ar.PROOF.read_bytes())
    receipt = json.loads(ar.RECEIPT.read_bytes())
    for doc in (audit, receipt):
        assert all(doc[k] == v for k, v in ar.details().items())
    assert audit["dataset"] == receipt["sha256"]
    assert receipt["counts"] == audit["counts"]
    assert audit["previous"] == m.PEAKS
    assert audit["verified"]["frozen"]["count"] == 238
    assert audit["states"] == 242 + audit["verified"]["relaxed"]["count"]
    assert 0 <= audit["same"] <= audit["matched"] <= audit["verified"]["relaxed"]["valid"]
    assert audit["controls"]["atoms"] == 2 * (14645 + 15114)


def test_rebuild_keeps_original_receipt(tmp_path, monkeypatch):
    import sys

    from scripts.workshop import pack_prepared as cmd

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
    args = ["pack_prepared.py", "build", "--root", str(tmp_path), "--folder", str(folder)]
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
