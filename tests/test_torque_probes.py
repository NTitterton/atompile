"""Recompute the torque diagnostics from the exported pairs of potential energies."""

import json
import math
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import torque_probes

    return torque_probes


def test_derivative(probe):
    slope = 1.23
    y = np.array([[0.0, 0.0, 0.0], [41.0, 0.0, 1.0]])

    def energy(q):
        a = math.atan2(q[1, 1], q[1, 0])
        assert np.array_equal(q[0], y[0])
        return slope * a + 1e6 * a * a + 5e8 * a**3, None

    truth = slope * probe.audit.EV_TO_PN_NM
    result = probe.estimates(energy, y, np.array([False, True]), truth)
    assert max(result["error_pN_nm"]) < 1e-10
    assert abs(result["raw_pN_nm"][0] - truth) > 1.0
    assert y[1, 1] == 0.0
    with pytest.raises(ValueError, match="energy"):
        probe.estimates(lambda _: (np.nan, None), y, np.array([False, True]), truth)


def verify(probe, path, prior):
    doc = json.loads(path.read_bytes())
    old = json.loads(prior.read_bytes())
    assert doc["audit"] == probe.c.digest(prior)
    assert doc["script"] == probe.c.digest(Path(probe.__file__))
    assert doc["angles_microrad"] == [80, 40, 20, 10, 5]
    assert doc["summary"] == probe.summary(doc["points"])
    for ref, r in zip(old["points"], doc["points"], strict=True):
        assert (r["body"], r["index"]) == (ref["body"], ref["index"])
        assert ref["holding_pN_nm"] == pytest.approx(r["holding_pN_nm"], abs=1e-7)
        assert r["old_pN_nm"] == ref["extrapolated_pN_nm"]
        assert r["old_error_pN_nm"] == ref["absolute_error_pN_nm"]
        raw = []
        for size, (a, b) in zip(probe.GRID, r["energy_eV"], strict=True):
            raw.append((a - b) / (size * 2) * 1e6 * probe.audit.EV_TO_PN_NM)
        corrected = [(4 * b - a) / 3 for a, b in zip(raw[:-1], raw[1:], strict=True)]
        assert r["raw_pN_nm"] == pytest.approx(raw, abs=1e-8)
        assert r["corrected_pN_nm"] == pytest.approx(corrected, abs=1e-8)
        assert r["error_pN_nm"] == pytest.approx(
            [abs(t - r["holding_pN_nm"]) for t in corrected], abs=1e-8
        )
    return doc["summary"]


def test_differencing(probe):
    q = verify(probe, Path("reports/torque-probes.json"), Path("reports/compliance-audit.json"))
    assert q["count"] == 99
    assert q["above_tenth"] == [0, 0, 0, 1]
    assert q["max_old_change_pN_nm"] == 0
    assert q["max_error_pN_nm"][1] < 0.020
    assert q["median_error_pN_nm"][1] < 0.007


def test_lighter(probe):
    from atompile import gear_states

    a = Path("reports/lighter-response-audit.json")
    path = Path("reports/lighter-probes.json")
    recorded = Path("reports/lighter-response.json")
    q = verify(probe, path, a)
    doc = json.loads(a.read_bytes())
    data = json.loads(recorded.read_bytes())
    assert doc["atom_records"] == 1046205 == sum(9 * v["atoms"] for v in data["drawings"].values())
    assert doc["observations"] == probe.c.digest(recorded)
    assert doc["script"] == probe.c.digest(Path(probe.audit.__file__))
    assert doc["state_reader"] == probe.c.digest(Path(gear_states.__file__))
    assert q["count"] == len(doc["points"]) == 108
    assert q["above_tenth"] == [0] * 4
    assert q["max_old_change_pN_nm"] == 0
    assert q["max_error_pN_nm"][1] < 0.029
    assert q["median_error_pN_nm"][1] < 0.0064
    assert q["max_error_pN_nm"][-1] == doc["max_fd_error_pN_nm"]
    assert doc["max_energy_error_eV"] < 6e-10
    assert doc["max_force_error_eV_A"] < 5e-14
    for pnt in doc["points"]:
        name, i = pnt["body"], pnt["index"]
        assert pnt["sites"] == data["drawings"][name]["atoms"]
        assert pnt["holding_pN_nm"] == pytest.approx(
            data["readings"][name][i]["holding_pN_nm"], abs=1e-7
        )
        assert pnt["potential_drop_eV"] is None if not i else pnt["potential_drop_eV"] >= -1e-6
