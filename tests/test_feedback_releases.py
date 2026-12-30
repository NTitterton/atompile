"""Match lightweight release checks to the original training and export code."""

import importlib
from pathlib import Path

import pytest

from atompile import feedback_releases as r
from atompile import feedback_tables as t


def test_inventory():
    assert r.inventory() == t.COUNTS
    assert sum(sum(t.m.columns(k).values()) for k in t.m.VIEWS) * t.m.N == r.LOGITS
    assert len(t.score.METHODS) == 42 and len(t.m.METHODS) == 41
    assert set(r.model_files(Path("reports"))) <= r.integrity.head_files(
        r.integrity.FEEDBACK_DESIGNERS
    )


def test_sources(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    m = importlib.import_module("nanollm.workshop.feedback_package")

    def resolved(paths):
        return {key: path.resolve() for key, path in paths.items()}

    assert resolved(m.sources()) == resolved(r.model_files(Path("reports")))
    assert resolved(m.archive.sources()) == resolved(r.files(Path("reports")))
    assert m.study() == r.implementation()
    b = m.archive
    monkeypatch.setattr(b, "digest", lambda _: "sample")
    assert r.scripts(r.CODES) == b.details()["scripts"]
    assert {k.name for k in (b.inputs.OBS, b.grade.DETAIL, b.b.TRAINING)} == set(r.RAW)
    r.earlier.parent.source_check(
        m.driver.source(), ["nanollm.workshop.feedback_fit", "nanollm.workshop.feedback_queries"]
    )
    r.prediction_source(m.p.source())
    with pytest.raises(ValueError, match="single-edit"):
        r.prediction_source(dict(m.p.source(), modules={}))


def test_all_releases_if_present(release_pair):
    data, models = release_pair(r.DATA, r.PLAYERS)
    reports = Path("reports")
    rec = r.read(reports / "load-feedback-dataset.json")
    note = r.integrity.verify(data, sha256=rec["sha256"])
    r.dataset(data, reports, rec, note)
    with pytest.raises(ValueError):
        r.dataset(data, reports, dict(rec, choices="1" * 64), note)
    assert r.adapter(models, reports)["experiment"] == r.integrity.FEEDBACK_DESIGNERS
