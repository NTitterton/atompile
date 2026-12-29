"""Reconstruct free-rim scores and prove the ordered pairs match the audit."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import flex_report

    return flex_report


def test_graded_reference(report):
    p = report.lab.probe
    cfg = json.loads(p.panel.SPEC.read_bytes())
    doc = json.loads(p.REFERENCE.read_bytes())
    m = doc["reference"]
    goods = dict(measurement=m, failure=None)
    fixture = {"0": m["arcs"]["0"]["load"]}

    def check():
        return report.draw(goods, doc["audit"], [0], fixture, cfg["limits"])

    assert check() == {"0": doc["check"]}
    row = doc["audit"]["0"][0]
    row["work_eV"] += 1
    with pytest.raises(ValueError, match="measurement"):
        check()
    row["work_eV"] -= 1
    row["delta_eV"] = 3e-6
    with pytest.raises(ValueError, match="engine"):
        check()


def test_failed_trial(report):
    stop = dict(failure="Non-finite state", measurement=None, partial={})
    q = report.draw(stop, dict(failure=stop["failure"], partial=0), [0, 4], None, None)
    assert q == {k: dict(status="incomplete") for k in ("0", "4")}
    with pytest.raises(ValueError, match="failed"):
        report.draw(stop, dict(failure=stop["failure"], partial=1), [0, 4], None, None)


def test_choice_counts(report):
    groups = [dict(id="x", arcs=[2, 6]), dict(id="y", arcs=[3, 7])]
    predictions = {k: np.full((6, 8), 2000.0) for k in ("x", "y")}

    def stiffness(large):
        return dict(
            status="resolved",
            pairs={"500": dict(secant_pN_nm=1000), "1000": dict(secant_pN_nm=large)},
        )

    values = {}
    for q in groups:
        for key in report.lab.panel.ARMS:
            values[q["id"] + "." + key] = {str(j): stiffness(1000) for j in q["arcs"]}
    for v in values["x.A"].values():
        v["pairs"]["500"]["secant_pN_nm"] = 1010
        v["pairs"]["1000"]["secant_pN_nm"] = 1003
    values["y.B"]["3"] = stiffness(1010)
    values["y.parent"]["7"] = dict(status="incomplete")
    predictions["x"][0, 6] = 1000
    cases = report.comparisons(groups, values, predictions)
    scored = report.evaluate(["AB", "BC"], cases)
    assert scored["arcs"] == 8 and scored["attempts"] == 4
    assert scored["passed_both"] == 1 and scored["spring_both"] == 3
    assert scored["grades"] == {"passed": 2, "mixed": 1, "unavailable": 2, "missed": 3}
    assert scored["fraction_both"] == scored["pass_fraction"] == 0.25
    for selection in (["AA", "AQ"], ["A"], [""], []):
        with pytest.raises(ValueError):
            report.evaluate(selection, cases)
    broken = deepcopy(cases)
    broken["x"]["A"].pop("6")
    with pytest.raises(ValueError, match="two opposite"):
        report.evaluate(["AA"], broken)


def test_audit_both_passes(report, tmp_path):
    lab = report.lab
    root = tmp_path
    folder = root / "a"
    folder.mkdir()
    (root / "a.json").write_bytes(b"abc")
    label = {"a": lab.digest(root / "a.json")}
    header = {"panel": 1}
    for key, record in (("INPUTS", header), ("PASS", label), ("REPEATED", lab.label(label))):
        (root / (key + ".json")).write_bytes(report.audit.encode(record))
    assert report.audit.repeated(root, header, ["a"]) == label
    with pytest.raises(ValueError, match="first pass"):
        report.audit.repeated(root, header, ["a", "b"])
    with pytest.raises(ValueError, match="run"):
        report.audit.repeated(root, {"panel": 0}, ["a"])
    (root / "PASS.json").write_bytes(report.audit.encode({"a": "x"}))
    with pytest.raises(ValueError, match="repeated"):
        report.audit.repeated(root, header, ["a"])
    (folder / "zero.bin").write_bytes(b"sample")
    partial = {"zero.bin": lab.digest(folder / "zero.bin")}
    stop = dict(failure="Non-finite state", measurement=None, partial=partial)
    assert report.audit.partial(stop, folder, [3, 7])["partial"] == 1
    (folder / "zero.bin").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="partial"):
        report.audit.partial(stop, folder, [3, 7])
    (folder / "0.500.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="partial"):
        report.audit.partial(stop, folder, [3, 7])
