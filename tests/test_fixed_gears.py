"""Reproduce every placement, the simulator API requests and comparisons from the package."""

import json
from pathlib import Path

import pytest
from test_permanent import selected as selected

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import save
from nanollm.rival import evaluation as ev
from nanollm.rival import game
from nanollm.workshop import fixed_gears as files
from nanollm.workshop import permanent as study
from nanollm.workshop import permanent_results as stats


def test_fixed_gears_sources_match_published_receipt():
    """Catch edits to the measured simulator even in a checkout without the Parquet files."""
    record = json.loads(Path("reports/fixed-gears-dataset.json").read_bytes())
    assert files.scripts() == record["scripts"]
    assert files.sources() == record["sources"]


def test_all_selections_reconstruct_without_simulation(tmp_path, selected, monkeypatch):
    monkeypatch.setattr(study, "SEAL", tmp_path / "selection.json")
    monkeypatch.setattr(stats, "REPORT", tmp_path / "results.json")
    save(study.SEAL, selected)
    sha = digest(study.SEAL)
    for stage in study.PANELS:
        ev.assess(study.directory(tmp_path, stage), stage, study.panel(stage, selected), 1)
    save(stats.REPORT, stats.measure(tmp_path, study.SEAL, sha))
    path = tmp_path / "publish" / files.NAME
    record = files.prepare(path, tmp_path, sha)
    pin = record["sha256"]
    db = Snapshot(path, sha256=pin)
    assert db.counts["evaluations"] == dict(validation=4, test=8)
    assert db.counts["measurements"]["test"] == db.counts["panels"]["test"] * 4
    assert len(list((path / "requests").glob("*.json"))) == 9
    assert len(next(db.batches("panels", "test")).to_pylist()[0]["labels"]) >= 2

    def fail(*args):
        pytest.fail("No model or simulator during the audit")

    monkeypatch.setattr(game, "launch", fail)
    proof = files.audit(path, pin, tmp_path / "replay")
    assert proof["counts"] == db.counts and proof["programs"] == 9
    with pytest.raises(ValueError, match="fresh"):
        files.audit(path, pin, tmp_path / "replay")
    with pytest.raises(ValueError, match="training"):
        files.cases("train")


def test_public_examples_use_the_locked_winners():
    import json
    from pathlib import Path

    book = study.locked(
        study.SEAL, "d14e6a7475d2713b9f011a8c5c582bcc91fa834840d9673b11da84610ed261ae"
    )
    choices = dict(files.requests(book))
    for key in ("original", "trained", "trained_adjusted"):
        example = json.loads((Path("examples/assembly") / f"{key}.json").read_bytes())
        assert example == choices[f"requests/{key}.json"]
