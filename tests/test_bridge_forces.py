"""Force simulation costs and the primary claim are independent of successful secondary runs."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import bridge_forces as f
from atompile.fetch import digest

b = f.b


def ballot():
    tickets, jobs, drawings, measurements = {}, {}, {}, {}
    prior = json.loads(Path("reports/four-cuts.json").read_bytes())["results"]["four-09-10-15-19"]
    for level in b.LEVELS:
        shortlists = {k: dict(first=17, best=22) for k in f.s.METHODS}
        group = f.screen.nominate(level, shortlists)
        tickets[str(level)] = dict(
            force=group, carbon=level, mass_mDa=b.MASSES[level], shortlists=shortlists
        )
        for i in (17, 22):
            key = f.screen.identifier(level, i)
            paths = [0, 1, 3, 5, 9, 13, 14, i]
            carbon = b.stamp([level, i])
            jobs[key] = dict(
                name=key,
                index=i,
                level=level,
                status="eligible",
                paths=paths,
                carbon_sha256=carbon,
                margin=22 if i == 22 else None,
            )
            drawings[key] = dict(paths=paths, carbon_sha256=carbon, mass_mDa=b.MASSES[level])
            sample = deepcopy(prior)
            sample["mass_mDa"] = b.MASSES[level]
            if i == 22 or level == 16:
                sample.update(successes=8, valid=8, returned=8, passed=True)
                for d in sample["directions"].values():
                    d.update(passed=True, returns=True, valid=True)
            measurements[key] = sample
    return dict(by_carbon=tickets, force_jobs=jobs, primary="b24-0000017"), drawings, measurements


def test_lightest_vs_primary():
    doc, drawings, measurements = ballot()
    score = f.grade(doc, drawings, measurements)
    assert score["tickets"] == 30
    assert score["distinct"] == 6 and score["directions"] == 48
    assert score["returned"] == 48 and score["successes"] == 44
    assert not score["primary"]
    assert score["primary_wheel"] == "b24-0000017"
    assert score["minimum_mDa"] == 121998151 and score["lightest"] == ["b24-0000022"]
    assert score["by_carbon"]["16"]["league"]["passed"]
    assert score["by_carbon"]["24"]["league-eight"]["passed"]
    assert score["forecast"]["b24-0000017"]["forecast_in_band"] is None
    assert score["forecast"]["b24-0000022"]["forecast_in_band"]


@pytest.mark.parametrize(
    "bad", ["substitute", "duplicate", "size", "unresolved", "id", "missing", "primary", "mass"]
)
def test_corrupt(bad):
    doc, d, r = ballot()
    key = doc["primary"]
    if bad == "substitute":
        doc["by_carbon"]["24"]["force"]["league"] = "b24-0000022"
    if bad == "duplicate":
        doc["force_jobs"][key]["carbon_sha256"] = doc["force_jobs"]["b24-0000022"]["carbon_sha256"]
    if bad == "size":
        d[key]["mass_mDa"] += 1
    if bad == "unresolved":
        k = "b24-0000022"
        next(iter(r[k]["directions"].values()))["valid"] = False
        r[k]["valid"] -= 1
    if bad == "id":
        doc["force_jobs"][key]["index"] = 22
    if bad == "missing":
        del r[key]
    if bad == "primary":
        doc["primary"] = "b24-0000022"
    if bad == "mass":
        doc["by_carbon"]["20"]["mass_mDa"] = 1
    with pytest.raises(ValueError):
        f.grade(doc, d, r)


def test_archive_replay(monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("ase")
    from scripts.workshop import bridge_forces as runner

    doc, drawings, measurements = ballot()
    results = {}
    profiles = {}
    raw = {}
    for name, values in measurements.items():
        results[name] = dict(values)
        profiles[name] = dict(mass_mDa=results[name].pop("mass_mDa"), fallback=False)
        results[name].pop("fallback", None)
        raw[name] = dict(name=name, plan="demo", level=runner.trial.old.LEVEL)
    info = dict(drawings=drawings, jobs=doc["force_jobs"], profiles=profiles, limits={}, fields={})
    monkeypatch.setattr(runner.trial.a, "evaluate", lambda row, *args: results[row["name"]])
    monkeypatch.setattr(
        runner.trial.static, "states", lambda row: {i: dict(record="ok") for i in range(17)}
    )
    summary = runner.evaluate(doc, info, raw, "demo")
    assert not summary["decision"]["primary"]
    assert summary["states"] == summary["repeated"] == 102
    with pytest.raises(ValueError):
        runner.evaluate(doc, info, raw, "wrong")


@pytest.mark.skipif(not Path("reports/two-bridges.json").exists(), reason="Await signed force runs")
def test_real():
    d = json.loads(Path("reports/two-bridges.json").read_bytes())
    assert d["screen"] == digest(f.screen.REPORT)
    assert d["raw"] == digest(Path("reports/two-bridges.json.gz"))
    assert d["nominal_pN_nm"] == 1070
    assert d["states"] == d["repeated"]
    control, _ = f.screen.locked(d["screen"])
    assert f.grade(control, d["drawings"], d["results"]) == d["decision"]
