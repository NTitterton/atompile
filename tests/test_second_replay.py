"""Read search and ballot slices without simulator state."""

import json
from pathlib import Path

import pytest

from atompile import second_replay as r
from atompile.fetch import digest
from nanollm.workshop import second_archive as a

m, s = r.m, r.s


def test_precise_records():
    files = a.sources()
    d = {
        k: json.loads(files[m.PLANS[k] + ".json"].read_bytes())
        for k in ("parents", "earlier", "fixture")
    }
    anchor = d["parents"]["results"][s.START]
    control = a.records(d, "parents")[s.START]
    calibration = r.calibration(d)
    assert set(calibration["angles_mdeg"]) == set(s.e.TAGS)
    assert list(m.loads({s.START: anchor}))[0]["mass_mDa"] == 121984124
    assert len(control["loads"]) == 8 and all(
        x["record"] is not None for x in control["loads"].values()
    )
    assert len(list(r.base.trial_rows({s.START: control}))) == 1
    d["earlier"]["success"] = False
    with pytest.raises(ValueError):
        r.calibration(d)


def test_interleaved(monkeypatch):
    table = json.loads(s.MENU.read_bytes())
    raw = {}
    for g, panel in table["panels"].items():
        row = panel["accepted"][0]
        raw[g] = [
            dict(
                round=0,
                menus=[],
                rows=[dict(row, ancestor=row["carbon_sha256"], margin=5, k_A2=[16.0] * 4)],
            )
        ]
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


def test_nomination_check():
    if not s.CHOICES.exists():
        pytest.skip("Awaiting a complete model vote")
    d = {
        k: json.loads(a.sources()[m.PLANS[k] + ".json"].read_bytes())
        for k in ("questions", "votes", "search")
    }
    d["forces"] = dict(jobs=r.nominees(d)["jobs"])
    r.election(d)
    assert len(list(m.tickets(d["votes"]))) == 18
    assert len(list(m.cases(d["questions"]))) == d["votes"]["cases"]
    assert len(list(m.forecasts(d["votes"]))) == 32 * d["votes"]["cases"]
    d["questions"]["panel"]["index"][0] += 1
    with pytest.raises(ValueError):
        r.election(d)


def test_reports():
    if not r.motion.OUT.exists():
        pytest.skip("Awaiting Second Drive")
    d, h, _ = a.plans()
    assert h["search"] == digest(s.SEARCH)
    assert r.dimensions(d)["trials"][m.RUN] == 128
    d["drive"]["picks"] = "0" * 64
    with pytest.raises(ValueError):
        r.require(d, h)


def test_recover_prior_predictions():
    # Rehearse the old Evolving Paths held group in full before Second Split is available.
    def report(path):
        return json.loads(Path("reports/" + path + ".json").read_bytes())

    plan = report("evolving-questions")
    vote = report("evolving-choices")
    proof = report("sign-controls-evolved")
    pin = digest(Path("reports/evolving-questions.json"))
    r.ballots(plan, pin, vote, proof)
    vote["forecasts"]["probabilities"]["league"][0][0] += 0.00000000001
    with pytest.raises(ValueError, match="forecast"):
        r.ballots(plan, pin, vote, proof)
