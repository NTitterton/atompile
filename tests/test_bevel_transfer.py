"""Paired rotation and mounting effects on one set of motor settings."""

import importlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    return importlib.import_module("bevel_transfer_results")


def test_matched_transfer(analysis):
    trial = analysis.transfer
    settings = trial.settings()
    jobs = list(trial.schedule(*settings))
    assert (
        trial.plan(jobs)["order"]
        == "1598e3399a5535136997054f13e64bc110186b4bfe1edc53aef717cdc4f9fbec"
    )
    earlier = list(trial.schedule(*settings, reference=True))
    assert len(jobs) == 512 and len(earlier) == 192
    assert sum(j.trial.steps for _, j in jobs) == 38530000
    assert Counter(t.stage for _, t in jobs) == dict(test=384, repeat=96, cold=16, duration=16)
    by_build = {}
    for k, t in earlier + jobs:
        key = t.stage, t.controller, t.case, t.trial.load > 0
        assert k not in by_build.setdefault(key, {})
        by_build[key][k] = t
    roles = settings[0]["roles"]
    for (stage, _, _, _), subset in by_build.items():
        assert len(subset) == (4 if stage in ("test", "repeat") else 2)
        a, b = subset[roles["reference"]], subset[roles["selected"]]
        assert all(x.trial == a.trial and x.setting == a.setting for x in subset.values())
        assert b.design.mount.drive - a.design.mount.drive == pytest.approx(0.25)
        assert b.design.mount.output - a.design.mount.output == pytest.approx(-0.25)
        if len(subset) == 4:
            c = subset[roles["zero_input"]]
            assert b.design.input_tube == 0.0625 and c.design.input_tube == 0
            assert b.design.mount == c.design.mount
            assert b.design.output_tube == c.design.output_tube


def test_reject_a_misassigned_motor(analysis):
    t = analysis.transfer
    _, m, base = t.settings()
    r = json.loads(Path("reports/bounded-bevel-examples.json").read_bytes())["rows"][0]
    job = next(iter(t.motor.agenda(m, base)))
    entry = (1280, job)
    ok = dict(index=1280, **r)
    assert t.checked(ok, entry, m, base) == t.fingerprint(ok)
    for patch in [
        dict(index=1858),
        dict(credit=r["credit"] + 0.1),
        dict(motor=dict(r["motor"], limit=2)),
    ]:
        with pytest.raises(ValueError):
            t.checked({**ok, **patch}, entry, m, base)


def test_factorial_on_known_differences(analysis):
    t = analysis.transfer
    settings = t.settings()
    template = json.loads(Path("reports/bounded-bevel-examples.json").read_bytes())["rows"][0]
    rows = []
    for initial in (True, False):
        for k, u in t.schedule(*settings, reference=initial):
            # Synthetic outcomes give only the feedback-driven finalist a 16-case gain.
            ok = (k == 1858 and u.controller == "feedback" and u.case < 16) or u.trial.load > 0
            rows.append(
                dict(
                    template,
                    index=k,
                    stage=u.stage,
                    case=u.case,
                    controller=u.controller,
                    trial=asdict(u.trial),
                    motor=asdict(u.setting),
                    design=asdict(u.design),
                    violations=[] if ok else ["phase"],
                    credit=0.6 if ok else 0.0,
                )
            )
    stats, table = analysis.analyze(settings, rows)
    assert len(table.splitlines()) == 705
    assert stats["primary"]["change"] == 0.5
    assert stats["primary"]["gained"] == 16 and stats["primary"]["lost"] == 0
    assert stats["interaction"]["change"] == 0.5
    assert stats["primary"]["bootstrap"]["bounds"] == stats["interaction"]["bootstrap"]["bounds"]
    assert len(stats["resolution"]) == 8
    assert not any(x["changed_pass"] for x in stats["resolution"].values())
    with pytest.raises(ValueError):
        analysis.analyze(settings, rows[1:])
    with pytest.raises(ValueError):
        analysis.analyze(settings, rows + [rows[1]])
