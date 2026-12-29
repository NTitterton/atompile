"""Independent requirements at each size, weight cap, drive and shaft spacing."""

from copy import deepcopy
from pathlib import Path

import pytest

from atompile import small_rim as s
from nanollm.workshop import small_rim_drive as motion

d = motion.s


@pytest.fixture(scope="module")
def panel():
    cfg = d.settings()
    plan = d.read(d.PLAN)
    spec = d.f.settings()
    return cfg, plan, spec


def test_coverage(panel):
    cfg, plan, spec = panel
    docs = s.validate(cfg, plan)
    assert sum(x["mask"] != 963 for x in docs.values()) == 36
    assert sum(90 in x["mass_limits"] and x["mask"] != 963 for x in docs.values()) == 21
    for invalid in ("incomplete", "mass", "span", "size", "sites"):
        alter = deepcopy(plan)
        sample = alter["drawings"]["975.reference"]
        if invalid == "incomplete":
            alter["drawings"].pop("963.ring")
        elif invalid == "mass":
            sample["mass_mDa"] = 1
        elif invalid == "span":
            sample["mounts"]["closer"]["span_A"] = 81.5
        elif invalid == "size":
            sample["diameters_A"][1] += 0.01
        elif invalid == "sites":
            sample["deleted_intact_ids"] = [9]
        with pytest.raises(ValueError):
            s.validate(cfg, alter)


def test_elastic(panel, monkeypatch):
    cfg, plan, _ = panel
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import small_rim_report as script

    old = script.controls()
    docs = plan["drawings"]
    mock = {
        k: dict(readings=old["963." + q["name"]], failure=None)
        for k, q in docs.items()
        if q["mask"] != 963
    }
    fixture = script.flow.rig.inputs()[0]
    judgments = s.cycles(docs, fixture, old, mock)
    assert len(old) == 4 and len(mock) == 36
    assert judgments["963.reference"]["status"] == "failed"
    assert judgments["963.ring"]["status"] == "passed"
    assert judgments["963.240317-refresh-296"]["status"] == "passed"
    assert judgments["963.240317-refresh-434"]["status"] == "failed"
    with pytest.raises(ValueError, match="duplicated"):
        s.cycles(docs, fixture, old, {**mock, **old})


def test_reference(panel):
    _, plan, spec = panel
    doc = {k: v for k, v in plan["drawings"].items() if k in ("963.ring", "963.reference")}
    previous = motion.previous()
    records = [dict(key=list(k), records=r) for k, r in previous.items()]
    points = s.observations(doc, spec, 925, records)
    results = s.drives(doc, spec, points)
    for key in doc:
        x = results[key]["fixed"]
        assert x["both"]["passing_both"] == sum(x[v]["passing_both"] for v in ("speed", "torque"))
        assert x["both"]["vs_previous"]["gained"] == x["both"]["vs_previous"]["lost"] == 0
        assert x["torque"]["minimum_shared_work_eV"] > 0
        assert x["speed"]["first_ok"] == x["speed"]["passing_both"] + x["speed"]["first_only"]
        assert x["speed"]["second_ok"] == x["speed"]["passing_both"] + x["speed"]["second_only"]
    with pytest.raises(ValueError, match="Missing"):
        s.observations(doc, spec, 925, records[1:])
    with pytest.raises(ValueError, match="repeated"):
        s.observations(doc, spec, 925, records + records[:1])
    records[0]["records"][0]["start"] = "cold_reverse"
    with pytest.raises(ValueError, match="Mismatched"):
        s.observations(doc, spec, 925, records)


def test_no_cross_credit(panel):
    cfg, plan, _ = panel
    docs = plan["drawings"]
    verdicts = {uid: dict(status="failed") for uid in docs}
    fake = {
        uid: {
            mount: {name: dict(qualified=False, passing_both=0) for name in s.loads.SERVICES}
            for mount in q["mounts"]
        }
        for uid, q in docs.items()
    }
    best = "975.240317-refresh-296"
    light = "975.240317-refresh-434"
    heavy = "204.ring"
    other = "973.240317-refresh-296"
    for uid in [best, other, heavy]:
        verdicts[uid]["status"] = "passed"
    for uid in [light, best, other]:
        fake[uid]["closer"]["speed"] = dict(qualified=True, passing_both=32)
    fake[best]["closer"]["both"]["passing_both"] = 63
    fake[heavy]["fixed"]["speed"] = dict(qualified=True, passing_both=32)
    verdicts[light]["status"] = "unresolved"
    graded = s.leaders(cfg, docs, verdicts, fake)
    assert [graded[k]["total"] for k in ("90", "100", "all")] == [21, 30, 36]
    assert graded["90"]["lightest"] == best
    record = graded["90"]["mounts"]["closer"]
    assert record["speed"]["drive_only_leader"] == light
    assert record["speed"]["drive_passes"] == 3 and record["speed"]["joint"] == 2
    assert record["speed"]["leader"] == best
    assert record["both"]["leader"] is None and record["both"]["most_common_passes"] == 63
    assert graded["90"]["mounts"]["fixed"]["speed"]["leader"] is None
    assert graded["100"]["mounts"]["fixed"]["speed"]["leader"] == heavy
    assert record["torque"]["most_common_passes"] == 0
    assert len(record["torque"]["most_common_drawings"]) == 21


def test_matching():
    x = s.compare({"a": True, "b": False, "c": True}, {"c": False, "b": True, "a": True})
    assert x == dict(gained=1, lost=1, shared=1, neither=0)
    with pytest.raises(ValueError):
        s.compare({"a": True}, {"b": True})
