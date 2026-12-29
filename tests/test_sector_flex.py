"""The free-rim protocol is testable on the reference before Sectors grading."""

import json
from argparse import Namespace
from pathlib import Path

import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import sector_flex

    return sector_flex


KEY = "3c77e2d4a4d52d2739e4e57e8c788fcc61c5498872781c82e3a79c5e402c4036"


def test_free_rim_protocol(lab):
    cfg = lab.settings(KEY)
    ref = json.loads(lab.probe.REFERENCE.read_bytes())
    with pytest.raises(ValueError, match="specification"):
        lab.settings("0" * 64)
    readings = [ref["reference"]["zero"], *ref["reference"]["arcs"]["0"]["rows"]]
    for row in readings:
        assert row["solver"]["refine"]["finish"] == "tolerance"
        assert row["free_norm_eV_A"] <= 1e-6
        assert lab.score.faults(row, cfg["limits"]) == ([], [])
    slopes = ref["check"]["pairs"]
    assert 0.96 < slopes["500"]["moment_fraction"] < 0.99
    assert abs(ref["check"]["amplitude_shift"]) < 5e-5
    assert max(abs(v["energy_error"]) for v in slopes.values()) < 3e-5
    with pytest.raises(ValueError, match="proposals"):
        lab.conditions(KEY, "0" * 64, "0" * 64)


def test_enumerate_every_arm(lab):
    fixed = json.loads(lab.panel.PLAN.read_bytes())
    jobs = list(lab.jobs(fixed))
    assert len(jobs) == len(set(t[0] for t in jobs)) == 42
    assert len({q["shapes"][arm] for _, _, q, arm in jobs}) == 42
    assert sum(len(q["arcs"]) * 4 + 1 for _, _, q, _ in jobs) == 378
    assert len({m["id"] for _, m, _, _ in jobs}) == 6
    for uid, m, q, arm in jobs:
        assert uid == m["id"] + "." + arm
        assert q["id"] == m["id"]
        assert q["arcs"][1] - q["arcs"][0] == 4


def test_existing_panel(tmp_path, lab, monkeypatch):
    args = Namespace(root=tmp_path / "states", workers=1, reserve_gb=1, verify=True)
    monkeypatch.setattr(lab.shutil, "disk_usage", lambda _: Namespace(free=2_000_000_000))
    with pytest.raises(ValueError, match="directory"):
        lab.new_or_repeat(args)
    args.verify = False
    marker = lab.new_or_repeat(args)
    marker.write_text("{}")
    with pytest.raises(ValueError, match="repeated"):
        lab.new_or_repeat(args)
    args.verify = True
    assert lab.new_or_repeat(args) == marker
    args.reserve_gb = 1.99
    with pytest.raises(ValueError, match="space"):
        lab.new_or_repeat(args)
    args.workers = 0
    with pytest.raises(ValueError, match="worker"):
        lab.new_or_repeat(args)


def test_failure_record(lab, tmp_path, monkeypatch):
    q = dict(id="fixed.240317.0420", arcs=[0, 4], shapes={"A": "1" * 64})
    key = q["id"] + ".A"
    task = (key, {"pair_mDa": 122103554}, q, "A")
    monkeypatch.setattr(lab.panel, "rotor", lambda menu, arm: None)

    def failed(*args, **kwargs):
        raise ValueError("Non-finite energy")

    monkeypatch.setattr(lab.probe, "measure", failed)
    sha = lab.experiment(tmp_path, None, False, task)
    assert sha == lab.experiment(tmp_path, None, True, task)
    record = json.loads((tmp_path / (key + ".json")).read_bytes())
    assert record["measurement"] is None and record["failure"] == "Non-finite energy"
    (tmp_path / key / "zero.bin").write_bytes(b"a")
    with pytest.raises(ValueError, match="Different stored"):
        lab.experiment(tmp_path, None, True, task)

    def changed(*args, **kwargs):
        raise ValueError("Wrong force library")

    monkeypatch.setattr(lab.probe, "measure", changed)
    with pytest.raises(ValueError, match="force library"):
        lab.experiment(tmp_path, None, True, task)
