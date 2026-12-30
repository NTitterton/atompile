"""Grade a synthetic follow-up while isolating the earlier mass-matched controls."""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import edge_results as r
from atompile.fetch import digest

e = r.e


def fixture():
    directory = Path("reports")
    parent = directory / "load-paths-plan.json"
    plan = json.loads(parent.read_bytes())
    controls = json.loads((directory / "load-paths.json").read_bytes())
    with gzip.open(directory / "load-paths-search.json.gz", "rb") as f:
        matched, options = e.matched(plan, json.load(f))
    initial = e.first(plan)
    # Invent site numbers only to exercise the scalar cap and chain-count checks.
    ids = sorted(initial["removed"] + list(range(35000, 35100)))
    tag = e.stamp(ids)
    options[tag] = dict(
        initial, removed=ids, carbon_sha256=tag, mass_mDa=e.START - 12011 * 100 - 2016 * 10
    )
    paths = {mode: dict(slots={str(cap): None for cap in e.PERCENT}) for mode in e.PLANS}
    paths["mean"]["slots"]["91"] = dict(tag=tag, cuts=10)
    measurements = {
        k: dict(controls["gears"][e.BASE], mass_mDa=v["mass_mDa"]) for k, v in options.items()
    }
    q = dict(
        nominees=options,
        matched=matched,
        paths=paths,
        roster={k: {"mass_mDa": v["mass_mDa"]} for k, v in options.items()},
        rotated_A2={k: v["k_A2"] for k, v in options.items()},
        parent=digest(parent),
        rules=e.RULES,
    )
    return q, plan, controls, measurements, tag


def test_trimmed_and_matched_do_not_compete():
    q, p, c, m, tag = fixture()
    x = r.summarize(q, p, c, m)
    assert x["trimmed"]["lightest"] == [tag]
    assert x["trimmed"]["saved_from_start_mDa"] == 1_221_260
    assert x["paths"]["weakest"]["mass_mDa"] is None
    assert x["matched"]["90"]["free"] is None
    assert x["matched"]["92"]["difference"]["mass_mDa"] == -230735
    # A successful matched-mass control cannot stand in for a missing trimmed winner.
    m[tag]["main"] = dict(m[tag]["main"], passed=False)
    y = r.summarize(q, p, c, m)
    assert y["trimmed"]["lightest"] == [] and y["trimmed"]["saved_from_start_mDa"] is None


def test_wrong_count_status_and_census():
    q, p, c, m, tag = fixture()
    for key in ("mass_mDa", "carbon_sha256", "removed"):
        altered = deepcopy(q)
        altered["nominees"][tag][key] = 1 if key == "mass_mDa" else "bad"
        with pytest.raises((TypeError, ValueError)):
            r.validate(altered, p)
    altered = deepcopy(q)
    altered["paths"]["mean"]["slots"]["91"]["cuts"] = 9
    with pytest.raises(ValueError):
        r.validate(altered, p)
    altered = deepcopy(q)
    altered["matched"]["92"]["limit_mDa"] += 1
    with pytest.raises(ValueError):
        r.validate(altered, p)
    m.pop(tag)
    with pytest.raises(ValueError):
        r.summarize(q, p, c, m)


def test_published_scores():
    d = Path("reports")
    report = d / "edge-trimming.json"
    if not report.exists():
        pytest.skip("Awaiting the flexible measurements")
    study = json.loads(report.read_bytes())
    plan = json.loads((d / "edge-trimming-plan.json").read_bytes())
    prior = json.loads((d / "load-paths-plan.json").read_bytes())
    ref = json.loads((d / "load-paths.json").read_bytes())
    parent = json.loads((d / "opposed-loads-plan.json").read_bytes())
    path = d / "edge-trimming.json.gz"
    assert study["raw"] == digest(path) and study["plan"] == digest(d / "edge-trimming-plan.json")
    with gzip.open(path, "rb") as f:
        scores = r.grade(plan, prior, ref, json.load(f), parent["fields"], parent["limits"])
    assert all(study[k] == v for k, v in scores.items())
