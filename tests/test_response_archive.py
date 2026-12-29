"""Rebuild search and grades from compressed tables without raw solver output."""

import json

import pyarrow.parquet as pq
import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import response_archive as data


def test_small_snapshot(tmp_path):
    pkg = data.Package(tmp_path / "edition")
    for name, split, table in data.tables():
        data.package.store(pkg, name, split, split, table)
    trials, values = data.points.measurements(list(data.points.runs("reinforce")))
    assert len(trials) == 18 and len(values) == 150
    data.package.store(pkg, "trials", "reinforce", "sample", trials)
    data.package.store(pkg, "readings", "reinforce", "sample", values)
    path = tmp_path / "description"
    path.write_text("{{COUNTS}}")
    pkg.finish(path, "Test", "trials", {})
    db = Snapshot(pkg.path)
    assert data.api.conditions(db) == data.points.settings()
    report = data.edits.scores(db)
    known = data.p.report("reinforce-results")
    assert all(known[k] == v for k, v in report.items())
    solved = [t for t in data.api.trials(db, "reinforce") if t["id"] == report["lightest"]]
    assert len(solved) == 1 and solved[0]["pair_mDa"] == 113836780
    with pytest.raises(ValueError):
        data.api.evidence(pkg.path, sha256=db.sha256)
    with pytest.raises(ValueError):
        list(data.api.trials(db, "unexpected"))


@pytest.mark.parametrize("study", data.api.STUDIES)
def test_journal(study, tmp_path):
    needs = dict(
        direct="rim-recovery", restarted="rim-recovery", arcs="rim-arcs", travel="reinforce-guard"
    )
    if study in needs and not (data.p.R / (needs[study] + ".json")).exists():
        pytest.skip("Scheduled study in progress")
    series = list(data.points.runs(study))
    trials, values = data.points.measurements(series)
    assert len(trials) == data.api.COUNTS[study]
    assert int(sum(t.trial["saved"] for t in series)) == len(values)
    for key, table in (("trials", trials), ("readings", values)):
        file = tmp_path / (key + ".parquet")
        pq.write_table(table, file)
        assert pq.read_table(file, use_threads=False).equals(table)
    for t in trials.to_pylist():
        part = values.slice(t["offset"], t["saved"]).to_pylist()
        assert data.api.grade(t, part, data.points.settings()) == json.loads(t["result_json"])
    if study in data.api.PREVIOUS:
        assert sum(t.trial["failure"] is not None for t in series) == (
            2 if study == "direct" else 0
        )
    if study == data.api.ARC:
        assert len(values) == data.p.report("rim-arcs")["measured"]


def test_inputs():
    sample = next(data.points.cycles(False))
    with pytest.raises(ValueError):
        data.api.readings(sample.trial, sample.scalar[::-1])
    with pytest.raises(ValueError):
        data.api.readings(sample.trial, sample.scalar[:-1])
    with pytest.raises(ValueError):
        list(data.points.runs("other"))
    with pytest.raises(ValueError):
        list(
            data.points.branches(
                dict(zero=dict(failure="stopped"), loads={"0.-500": dict(record={}, release=None)})
            )
        )
