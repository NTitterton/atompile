"""Exercise the finite-motor comparison with pilot values and deliberately synthetic outcomes."""

import csv
import importlib
import io
from dataclasses import asdict
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("bounded_results")


def test_verified_examples(report):
    cfg, _ = report.experiment.settings()
    _, examples = report.examples.archive()
    data = report.organize(cfg, "examples", examples)
    assert report.profile(data["feedback"])["both"] == 1
    assert report.profile(data["nominal"])["passes"] == 0
    assert report.profile(data["limited"])["passes"] == 1
    assert report.profile(data["nominal"])["passing"]["output_fraction"] is None
    assert len(list(report.as_rows("examples", data))) == 10
    with pytest.raises(ValueError, match="every test"):
        report.primary(data["feedback"], data["nominal"], cfg)


def test_paired_analysis_with_synthetic_changes(report):
    cfg, base = report.experiment.settings()
    _, examples = report.examples.archive()
    # Use nominal data solely to supply the column types. Never load real test outcomes.
    rows = []
    for j in report.experiment.agenda(cfg, base):
        passing = j.controller == "feedback" or j.trial.load > 0 or j.case % 2 == 1
        r = dict(
            examples[0],
            stage=j.stage,
            case=j.case,
            controller=j.controller,
            trial=asdict(j.trial),
            design=asdict(j.design),
            motor=asdict(j.setting),
            dt_ps=j.trial.dt,
            credit=0.9 if passing else 0.0,
            delivery=0.9,
            violations=[] if passing else ["ratio"],
        )
        rows.append(r)
    info, csv_data = report.evaluate(cfg, rows)
    p = info["primary"]
    assert p["change"] == 0.5 and p["both"] == p["gained"] == 16
    assert p["lost"] == p["neither"] == 0
    assert p["bootstrap"]["unit"] == "installation"
    assert p["bootstrap"]["bounds"] == pytest.approx([0.34375, 0.65625])
    assert info["continuation"]["rows"] == 48
    assert all(j["changed_pass"] == 0 for j in info["resolution"].values())
    data = list(csv.DictReader(io.StringIO(csv_data.decode())))
    assert len(data) == 506
    assert (
        sum(trial["stage"] == "test" and trial["controller"] == "limited" for trial in data) == 64
    )
    j = next(k for k, r in enumerate(rows) if r["stage"] == "duration")
    rows[j]["first_turn"] = {"steps": 1, "sha256": "f" * 64}
    with pytest.raises(ValueError, match="continuation"):
        report.evaluate(cfg, rows)
    with pytest.raises(ValueError):
        report.evaluate(cfg, rows[:-1])
