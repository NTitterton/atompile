"""Separate geometry and spring measurements, then regrade historical controls."""

import json

import pytest

from atompile import split_replay as r
from atompile.fetch import digest
from nanollm.workshop import split_archive as a

m, s = r.m, r.s


def historical():
    files = a.sources()
    past = {
        k: files[name + ".json"]
        for k, name in m.PLANS.items()
        if k not in ("forces", "drive", "window")
    }
    d = {k: json.loads(f.read_bytes()) for k, f in past.items()}
    h = {k: digest(f) for k, f in past.items()}
    return d, h


def test_precise_records():
    d, h = historical()
    for source, names in (("parents", s.STARTS), ("cuts", [r.w.CONTROL])):
        saved = a.records(d, source)
        for name in names:
            job, _, pin, nominal = r.static_inputs(d, h, name)
            row = saved[name]
            assert pin == row["plan"]
            f = d["fixture"]
            profile = dict(estimates=r.e.loads.estimates(d["library"]["features"], job))
            obs = r.e.cut.service.evaluate(row, 1070, profile, f["fields"], f["limits"])
            assert dict(**obs, mass_mDa=nominal["mass_mDa"], fallback=False) == nominal
            passed = r.w.outcomes(nominal, 1070, nominal["mass_mDa"])
            assert len(passed) == (8 if name == r.w.CONTROL else 6)
            assert len(list(m.loads({name: nominal}))) == 8


def test_interleaved(monkeypatch):
    d, _ = historical()
    raw = s.read(s.RAW, d["search"]["archive"], s.LIMIT, True)
    parts = {k: list(getattr(m, k)(raw)) for k in ("stages", "edits", "springs")}
    monkeypatch.setattr(m.joined, "rows", lambda db, name, part: iter(parts[name]))
    assert r.reconstruct(None) == raw
    saved = parts["springs"][0]
    parts["springs"][0] = dict(saved, turn=1)
    with pytest.raises(ValueError, match="Reassigned"):
        r.reconstruct(None)
    parts["springs"][0] = dict(saved, stream=1)
    with pytest.raises(ValueError, match="field"):
        r.reconstruct(None)
    parts["springs"][0] = saved
    parts["stages"][0]["count"] = -1
    with pytest.raises(ValueError, match="stage"):
        r.reconstruct(None)


@pytest.mark.skipif(
    not all(q.is_file() for q in [s.RESULT, r.w.OUT, r.motion.OUT]),
    reason="Awaiting split load and motion reports",
)
def test_reports():
    d, h, _ = a.plans()
    r.require(d, h)
    assert d["forces"]["search"] == digest(s.SEARCH)
    assert r.dimensions(d)["starts"][m.RUN] == d["drive"]["recorded"] + 64
    h["search"] = "e" * 64
    with pytest.raises(ValueError):
        r.require(d, h)
