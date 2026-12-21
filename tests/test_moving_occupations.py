"""All eight moving fragments, including unconverged trials, stay in the diagnostic report."""

import importlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from atompile.fetch import digest


def test_eight_midpoints(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    audit = importlib.import_module("occupation_results")
    doc = json.loads(Path("reports/moving-occupations.json").read_bytes())
    protocol = Path("configs/moving-occupations.json")
    reference = Path("reports/moving-contacts.json")
    assert doc["protocol"] == digest(protocol)
    assert doc["script"] == digest(Path(audit.__file__))
    assert doc["reference"] == digest(reference)
    cfg = json.loads(protocol.read_bytes())
    assert cfg["split"] == "diagnostic"
    cases = doc["cases"]
    assert len(cases) == len({r["geometry"] for r in cases}) == 8
    assert set(cfg["order"]) == {r["geometry"] for r in cases}
    primary = json.loads(reference.read_bytes())["pbe"]["cases"]
    assert [{k: v for k, v in r.items() if k not in ("integer", "fermi")} for r in cases] == primary
    for mode, x in doc["modes"].items():
        assert x["attempts"] == sum(len(r[mode]["points"]) for r in cases)
        assert x["accepted"] == sum(r[mode]["accepted"] for r in cases)
        assert x["failed"] == sum(len(r[mode]["failed"]) for r in cases)
    assert doc["modes"]["integer"]["attempts"] == 24
    assert doc["modes"]["fermi"]["attempts"] == 40
    assert doc["modes"]["integer"]["failed"] == 6
    assert doc["modes"]["fermi"]["failed"] == 0
    for r in cases:
        for mode in ("integer", "fermi"):
            result = r[mode]
            assert audit.assess(cfg, mode, result["points"]) == result
        assert r["integer"]["accepted"] == (r["geometry"] not in (4706, 4846))
        if not r["integer"]["accepted"]:
            assert "choice" not in r["integer"]
            assert set(r["integer"]["failed"]) == {"away", "toward", "stay"}
        t = r["fermi"]["points"]
        free = [
            t[k]["energy_ev"] - 300 * audit.run.thermal.KB * t[k]["entropy_kb"]
            for k in ("stay", "away", "toward", "check_away", "check_toward")
        ]
        assert r["fermi"]["deltas"] == pytest.approx([e - free[0] for e in free[:3]], abs=1e-9)
        force = (free[4] - free[3]) / (2 * cfg["probe_angstrom"])
        assert force == pytest.approx(t["stay"]["projected_ev_a"], abs=2.4e-5)
        assert r["fermi"]["choice"] == ("away" if r["gap"] < 1.5 else "toward")
    for key, x in doc["comparisons"].items():
        assert x == audit.compare(cases, *key.split("_vs_"))
    assert doc["comparisons"]["fermi_vs_integer"]["agree"] == 6
    assert doc["comparisons"]["fermi_vs_airebo"]["agree"] == 1
    changed = deepcopy(t)
    changed["stay"]["projected_ev_a"] += 0.02
    assert not audit.assess(cfg, "fermi", changed)["accepted"]
    del changed["check_away"]
    with pytest.raises(ValueError):
        audit.assess(cfg, "fermi", changed)
