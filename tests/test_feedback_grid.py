"""Keep preflight tests on the published training inputs and fabricated contacts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import feedback_grid as m


def test_original_drafts_only():
    record = m.plan()
    assert len(record["drawings"]) == 8
    assert record["drawings"][0] == "0000033113333331"
    assert len(record["scheduled"]) == 128
    previous = {
        m.api.g.placement(p, j)[:3] for p in ("train", "test") for j in range(m.api.g.SIZE[p])
    }
    assert all(tuple(loc) not in previous for loc in record["mountings"])
    for site, phase in m.JOBS:
        controls = m.controls(site, phase, record["drawings"][site % 8])
        assert len(controls) == len(set(controls.values())) == 4
        assert all(0 <= j < 256 for j in controls)
        assert all(m.api.g.read(w) not in m.prior.b.t.excluded() for w in controls.values())
    if m.PLAN.exists():
        assert json.loads(m.PLAN.read_bytes()) == record


def pretend(monkeypatch):
    rotor = SimpleNamespace(period=1)
    mesh = SimpleNamespace(follower=rotor, contacts=lambda poses: poses)
    monkeypatch.setattr(m.f, "meshes", lambda: (mesh, None))
    monkeypatch.setattr(m.f.p, "assembly", lambda word: (mesh, None))
    monkeypatch.setattr(m.t, "lag_grid", lambda: None)
    monkeypatch.setattr(m.f, "coords", lambda mesh, loc, angle, lag: np.asarray(angle))
    monkeypatch.setattr(m.f, "field", lambda loc, angle, lag: ((), np.asarray([angle])))

    def interpolate(lag, data, loads, period):
        return (data[:, None] * 64 + np.asarray(loads)[None, :]).astype("<i4")

    monkeypatch.setattr(m.f, "interpolate", interpolate)


def test_measure_repeat(monkeypatch, tmp_path):
    pretend(monkeypatch)
    key = (0, 1)
    job = (tmp_path, key, "0" * 16, "a" * 64)
    with pytest.raises(ValueError, match="reserve"):
        m.work((*job, False, 0))
    assert m.work((*job, False, 1)) == key
    path, note, proof = m.files(tmp_path, key)
    assert not proof.exists()
    assert m.work((*job, True, 1)) == key
    assert proof.read_text() == m.digest(note)
    data = m.read(tmp_path, key)
    assert data.ticks[0, :2].tolist() == [717, -715]
    assert data.ticks[-1, -1] == 4 * 255 + 1 - 1141
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        m.work((*job, True, 1))


def test_derived_cues():
    originals = m.prior.feedback("train")
    blocked = m.prior.b.t.excluded()
    for i in (0, 12, 31, 480, 777, 1023):
        r = m.prior.b.TRAIN[i]
        p = originals[i]
        before = m.api.render(r, p, blocked, informed=False)
        after = m.api.render(r, p, blocked, informed=True)
        x = after.splitlines()
        assert "worst load" in x.pop(2)
        assert "\n".join(x) == before


def test_repeat_coverage():
    if not m.TABLES.exists():
        pytest.skip("Awaiting repeated angular measurements")
    note = json.loads(m.TABLES.read_bytes())
    assert note["plan"] == m.digest(m.PLAN)
    assert note["direct"] == 18432
    assert note["maximum_ticks"] <= 1
    assert len(note["rows"]) == 128
    assert [(r["site"], r["phase"]) for r in note["rows"]] == list(m.JOBS)
    assert sum(r["readings"] for r in note["rows"]) == note["readings"]
