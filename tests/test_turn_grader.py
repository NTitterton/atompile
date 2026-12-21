"""Do not open real Full Turns grades when testing the blind comparison command."""

import csv
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.gears import disjoint as dj
from nanollm.gears import turn_grader as ref

exam = ref.exam
ta = ref.ta


def synthetic(tmp_path, repeated=False):
    rows = exam.questions()
    pick = dj.decisions(dj.questions())
    dims = (len(rows), 75, 4)
    x = np.zeros(dims)
    for i, r in enumerate(rows):
        if r["id"] in pick:
            x[i, ta.CODES.index(pick[r["id"]])] = 0.6
        else:
            x[i, ta.CODES.index("220")] = 0.3
    motions = np.arange(x.size, dtype=np.int32).reshape(dims)
    if repeated:
        motions[:] = 0
    table = ta.pack("cycles", [q["id"] for q in rows], delivery=x, passed=x > 0, motion=motions)
    file = tmp_path / "synthetic.parquet"
    pq.write_table(table, file)
    return file, digest(file)


def test_full_panel_and_detail_table(tmp_path):
    table, pin = synthetic(tmp_path)
    rows = exam.questions()
    first = dj.decisions(dj.questions())
    path = tmp_path / "left.json"
    out = tmp_path / "attempts.csv"
    exam.save(path, {r["id"]: first.get(r["id"], "000") for r in rows})
    result = ref.score(path, table=table, sha256=pin, trials=out)
    assert result["all"]["candidate"]["perfect"] == 336
    assert result["reserved"]["candidate"]["perfect"] == 336
    assert result["all"]["opponent"]["perfect"] >= 624
    assert "All requests" in ref.describe(result)
    with out.open() as f:
        ledger = list(csv.DictReader(f))
    assert len(ledger) == 3840
    assert {r["condition"] for r in ledger} == set(ta.CASES)
    assert all(r["opponent_code"] == "220" for r in ledger)
    assert all(int(r["candidate_passed"]) == (r["cohort"] == "reserved") for r in ledger)
    with pytest.raises(FileExistsError):
        ref.score(path, path, table=table, sha256=pin, trials=out)


def test_only_seven_allowed(tmp_path):
    table, pin = synthetic(tmp_path)
    rows = dj.questions()
    path = tmp_path / "left.json"
    path.write_text(json.dumps({r["id"]: r["codes"][1] for r in rows}))
    result = ref.score(path, table=table, sha256=pin, disjoint=True)
    assert result["distinct_motions"] == 9408
    assert result["menu"] == dj.PIN
    assert "all" not in result and "All requests" not in ref.describe(result)
    assert result["reserved"]["difference"]["delivery"]["requests"] == pytest.approx(-0.6)
    assert result["reserved"]["attainable"]["uniform"]["delivery"] == pytest.approx(0.6 / 7)
    assert "-60.00 percentage points" in ref.describe(result)
    with pytest.raises(ValueError, match="table"):
        ref.score(path, table=table, sha256="f" * 64, disjoint=True)
    table, pin = synthetic(tmp_path, True)
    with pytest.raises(ValueError, match="Reused"):
        ref.score(path, table=table, sha256=pin, disjoint=True)
    path.write_text("{}")
    with pytest.raises(ValueError, match="one unique"):
        ref.score(path, table=tmp_path / "absent", sha256=pin)


def test_command_grades_only_after_commit(tmp_path, monkeypatch, capsys):
    from nanollm.cli import parser

    path = tmp_path / "policy.json"
    other = tmp_path / "other.json"
    table, pin = synthetic(tmp_path)
    monkeypatch.setattr(ref, "GRADES", table)
    monkeypatch.setattr(ref, "SHA256", pin)
    rows = dj.questions()
    path.write_text(json.dumps({q["id"]: q["codes"][1] for q in rows}))
    other.write_text(json.dumps(dj.decisions(rows)))
    out = tmp_path / "choices.csv"
    command = parser().parse_args(
        [
            "turns",
            "score",
            str(path),
            "--against",
            str(other),
            "--disjoint",
            "--trials",
            str(out),
            "--json",
        ]
    )
    exam.run(command)
    summary = json.loads(capsys.readouterr().out)
    assert summary["reserved"]["opponent"]["perfect"] == 336
    assert summary["reserved"]["candidate"]["passed"] == 0
    assert summary["distinct_motions"] == 9408
    assert len(out.read_text().splitlines()) == 1345
    command.disjoint = False
    monkeypatch.setattr(ref, "GRADES", tmp_path / "absent")
    with pytest.raises(ValueError, match="one unique"):
        exam.run(command)
