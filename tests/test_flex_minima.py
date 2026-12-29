"""Distinguish the residual numerical error from changes between local minima."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def ref(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import flex_minima

    return flex_minima


def test_same_order(ref):
    z = np.array([6, 1, 6, 1])
    a = np.zeros((4, 3))
    b = np.array([[0, 0, 0.1], [0, -1, 0], [0.1, 0.1, 0], [0, 0, 1.01]])
    d = ref.distances(z, a, b)
    assert d["C"]["over_01"] == 1
    assert d["C"]["largest"] == 2
    assert d["C"]["rms_A"] == pytest.approx(np.sqrt(0.015))
    assert d["H"]["largest"] == 3 and d["H"]["maximum_A"] == 1.01
    assert d["H"]["over_05"] == 2 and d["H"]["over_1"] == 1
    with pytest.raises(ValueError):
        ref.distances(z[:2], a, b)
    with pytest.raises(ValueError):
        ref.distances(z * 0 + 6, a, b)
    b[2, 1] = np.inf
    with pytest.raises(ValueError):
        ref.distances(z, a, b)


def test_first_not_a_measurement(ref):
    cfg = ref.lab.settings(ref.SPEC)
    a = json.loads(ref.base.REFERENCE.read_bytes())["reference"]
    b = json.loads(ref.p.REFERENCE.read_bytes())["reference"]
    assert ref.contrast(a, b, cfg["limits"])["change_ppm"] is None
    assert ref.contrast(b, b, cfg["limits"])["change_ppm"] == {"500": 0.0, "1000": 0.0}
    broken = deepcopy(b)
    broken["arcs"]["0"]["rows"][0]["contacts"]["lost_bonds"] = 1
    assert ref.contrast(b, broken, cfg["limits"])["change_ppm"] is None


def test_published_minima(ref):
    item = json.loads(ref.REPORT.read_bytes())
    assert item["script"] == ref.digest(Path(ref.__file__))
    first = json.loads(ref.base.REFERENCE.read_bytes())["reference"]
    direct = json.loads(ref.p.REFERENCE.read_bytes())["reference"]
    second = item["restart"]
    limits = ref.lab.settings(ref.SPEC)["limits"]
    assert ref.contrast(direct, second, limits) == item["comparison"]
    assert ref.slopes(first, limits)["status"] == "unresolved"
    assert (
        item["unloaded_finish"]["drop_eV"]
        == first["zero"]["energy_eV"] - second["zero"]["energy_eV"]
    )
    assert 0 < item["unloaded_finish"]["maximum_A"] < 0.00001
    assert second["zero"]["state_sha256"] != direct["zero"]["state_sha256"]
    assert second["zero"]["shift"] == 0
    assert item["comparison"]["energy_change_eV"] == pytest.approx(0.24208, abs=1e-5)
    for k, expected in [(500, 24813), (1000, 24208)]:

        def delta(state, k):
            rows = {x["nominal_pN_nm"]: x["shift"] for x in state["arcs"]["0"]["rows"]}
            return rows[k] - rows[-k]

        ppm = (delta(direct, k) / delta(second, k) - 1) * 1e6
        assert item["comparison"]["change_ppm"][str(k)] == pytest.approx(ppm)
        assert round(ppm) == expected
    assert sum(r["over_05"] for r in item["displacement"].values()) == 121
    assert (
        sum(r["sites"] for r in item["displacement"].values()) == direct["count"] == second["count"]
    )


def test_retain_incomplete_probes(ref):
    item = json.loads(ref.REPORT.read_bytes())
    a = json.loads(ref.p.REFERENCE.read_bytes())["reference"]
    limits = ref.lab.settings(ref.SPEC)["limits"]
    b = item["restart"]
    b["arcs"]["0"]["rows"][-1]["solver"]["refine"]["finish"] = "limit"
    got = ref.contrast(a, b, limits)
    assert got["change_ppm"] is None
    assert got["restarted"]["invalid"] == [[-1000, "solver"]]
    assert got["restarted"]["status"] == "unresolved"
