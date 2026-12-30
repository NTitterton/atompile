"""Match lightweight release checks to the original training and export code."""

import importlib
from pathlib import Path

import pytest

from atompile import pair_releases as r
from atompile import pair_tables as t


def test_inventory():
    assert r.inventory() == t.COUNTS
    assert sum(t.m.width(name) for name in t.m.PLAYERS) * t.m.N == r.LOGITS
    assert len(t.score.METHODS) == 15 and len(t.m.METHODS) == 14
    assert set(r.model_files(Path("reports"))) <= r.integrity.head_files(r.integrity.PAIR_DESIGNERS)


def test_sources():
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    m = importlib.import_module("nanollm.workshop.pair_package")

    def resolved(paths):
        return {key: path.resolve() for key, path in paths.items()}

    assert resolved(m.sources()) == resolved(r.model_files(Path("reports")))
    assert resolved(m.archive.sources()) == resolved(r.files(Path("reports")))
    assert m.study() == r.implementation()
    b = m.archive
    assert r.scripts(r.CODES) == b.a.modules(
        t,
        t.score,
        t.m,
        t.g,
        t.q,
        t.g.c,
        t.m.a,
        t.source,
        t.source.w,
        b.grade,
        b.p,
        b.p.f,
        b.p.f.query,
        b.d,
        b.parent,
        b.w,
        b.b,
        b.package,
        b.turn_live,
    )
    r.parent.source_check(m.f.source(), ["atompile.pair_trial", "nanollm.workshop.pair_trial_fit"])
    r.parent.source_check(m.p.source(), ["nanollm.workshop.pair_trial_players"])


def test_all_releases_if_present():
    root = Path("artifacts/experiments")
    data, models = root / r.DATA, root / r.PLAYERS
    if not data.exists() or not models.exists():
        pytest.skip("Requires final dataset and models")
    reports = Path("reports")
    rec = r.read(reports / "pair-trial-dataset.json")
    note = r.integrity.verify(data, sha256=rec["sha256"])
    r.dataset(data, reports, rec, note)
    with pytest.raises(ValueError):
        r.dataset(data, reports, dict(rec, choices="1" * 64), note)
    assert r.adapter(models, reports)["experiment"] == r.integrity.PAIR_DESIGNERS
