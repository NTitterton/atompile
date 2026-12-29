"""Reconstruct a restarted reference from the actual control measurements."""

import json
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import sector_restarts_report as lab

    return lab


@pytest.fixture
def repeated(lab):
    # Duplicate the calibration on a second label to exercise the two arc schema.
    # No second physical sector is inferred from the reference.
    a = json.loads(lab.lab.CALIBRATION.read_bytes())
    cfg = lab.original.settings(a["specification"])
    item = a["restart"]
    fixture = dict.fromkeys(["0", "4"], item["arcs"]["0"]["load"])
    states = dict(
        graph=json.loads(lab.flex_minima.base.REFERENCE.read_bytes())["reference"]["zero"],
        zero=item["zero"],
    )
    checks = dict(graph=a["audit"]["zero"], zero=a["audit"]["zero"])
    for j in (0, 4):
        for row, proof in zip(item["arcs"]["0"]["rows"], a["audit"]["0"], strict=True):
            name = f"{j}.{row['nominal_pN_nm']}"
            states[name] = row
            checks[name] = proof
    rec = dict(
        rows=states,
        id="control",
        arm="A",
        carbon_sha256="abc",
        pair_mDa=100,
        count=item["count"],
        failure=None,
        finish=a["unloaded_finish"],
    )
    q = dict(id="control", arcs=[0, 4], shapes={"A": "abc"}, pair_mDa=100, counts=[7784, 3490, 0])
    args = ("control.A", q, "A", dict(fixture=fixture), cfg)
    return dict(record=rec, checks=checks), args, a["comparison"]["restarted"]


def test_intermediate_excluded(lab, repeated):
    record, args, expected = repeated
    assert record["record"]["rows"]["graph"]["solver"]["refine"]["finish"] != "tolerance"
    assert lab.responses(record, *args) == {"0": expected, "4": expected}


def test_reject_lost_forces(lab, repeated):
    record, args, _ = repeated
    for kind in ("energy", "position", "order"):
        altered = deepcopy(record)
        key = "4.-1000"
        if kind == "energy":
            altered["checks"][key]["delta_eV"] = 1
        elif kind == "position":
            altered["record"]["rows"][key]["shift"] += 0.0001
        else:
            altered["checks"].pop("graph")
        with pytest.raises(ValueError):
            lab.responses(altered, *args)


def test_partial_cycle(lab, repeated):
    record, args, _ = repeated
    record["record"]["failure"] = lab.original.FAILURES[0]
    record["checks"].pop("4.-1000")
    record["record"]["rows"].pop("4.-1000")
    assert lab.responses(record, *args) == {k: dict(status="incomplete") for k in ("0", "4")}
