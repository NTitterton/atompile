"""The phase sweep varies a single angle and must reproduce the eight controls."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def phase(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import turn_phase

    return turn_phase


def test_nominal_half_width(phase, monkeypatch):
    root = -0.029
    center = root + phase.HALF / 3
    monkeypatch.setattr(phase, "torque", lambda _, setup, t: (root - t) * 300_000)
    v = phase.initial(None, None, center)
    assert tuple(v) == phase.LABELS
    assert v["original"]["phase"] == center
    assert abs(v["bisect"]["phase"] - root) <= phase.HALF / 2**24
    assert v["low"]["residual_pn_nm"] > 0 > v["high"]["residual_pn_nm"]
    with pytest.raises(ValueError, match="bracket"):
        phase.initial(None, None, root + 2 * phase.HALF)


def test_schedule(phase, monkeypatch):
    motions = {"101": 3964, "121": 3988}
    monkeypatch.setattr(phase.nominal, "motions", lambda _: motions)
    jobs = list(phase.jobs(None))
    assert len(jobs) == 48 == len(set(jobs))
    assert sum(j[-1] == "original" for j in jobs) == 8
    p = SimpleNamespace(jobs={})
    with pytest.raises(ValueError, match="Missing placement"):
        phase.check(p, {}, {}, False)


def test_receipt(phase):
    if not phase.OUT.exists() or not (phase.study.DATA / "manifest.json").is_file():
        pytest.skip("Requires completed phase check and Full Turns")
    p = phase.study.Plan.load()
    build, prior = phase.study.read(p)
    d = phase.rec.load(phase.OUT)
    points, rows = d["points"], d["rows"]
    ctx = phase.context(p, build)
    assert phase.report(p, prior, ctx, points, rows, False) == d
    assert len(d["summary"]) == 8
    first = rows[0]
    first["pitches"][0]["at_step"] = -1
    with pytest.raises(ValueError, match="peak samples"):
        phase.profile(p, prior, points, rows)
    first["metrics"]["initial_phase_teeth"] += 1.0e-15
    with pytest.raises(ValueError, match="initial condition"):
        phase.profile(p, prior, points, rows)
    points["121"]["bisect"]["residual_pn_nm"] = 1.0
    with pytest.raises(ValueError, match="Unresolved"):
        phase.check(p, prior, points, False)
    del points["101"]["left"]
    with pytest.raises(ValueError, match="Missing phase"):
        phase.check(p, prior, points, False)
