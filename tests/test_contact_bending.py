"""Check the displacement frame and the sign and closure of separated energies."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import contact_bending as b

m = b.held
cfg = json.loads(Path("configs/contact-bending.json").read_bytes())


def test_hydrogen_is_not_carbon():
    z = np.array([6, 6, 1, 6])
    body = SimpleNamespace(z=z, hub=np.array([True, False, False, False]))
    x = np.zeros((4, 3))
    y = np.array([[0, 0, 0], [0.3, 0.4, 0], [0, 0, 0.6], [0, 0.5, 0]])
    d = b.movement(body, x, y, 1e-10)
    assert d["largest"] == dict(site=2, number=1, shift_A=0.6)
    assert d["max_carbon_A"] == 0.5 and d["carbon_site"] == 1
    assert d["rms_carbon_A"] == pytest.approx(math.sqrt(0.5 / 3))
    y[0, 0] = 1e-6
    with pytest.raises(ValueError, match="hub"):
        b.movement(body, x, y, 1e-10)
    y[0, 0] = np.nan
    with pytest.raises(ValueError):
        b.movement(body, x, y, 1e-10)


def test_reference_already_has_a_shape():
    a = np.array([[2.0, 3.0, -8.0]])
    p = {("ring-94", 150): (a, -a)}
    record = dict(driver_rad=math.pi / 2, follower_rad=-math.pi / 2, drawing="ring-94")
    x = b.pose(p, record)
    np.testing.assert_allclose(x, [[-3.0, 2.0, -8.0], [78.5, 2.0, 2.25]], atol=1e-14, rtol=0)
    assert b.clearance(x, 1) == 81.5
    x[1, 0] = -3 + 10.0
    with pytest.raises(ValueError, match="interaction"):
        b.clearance(x, 1)


def row(i, k):
    source, j, d, meth, name = k
    return dict(
        id=i,
        source=source,
        position=j,
        direction=d,
        alignment=meth,
        drawing=name,
        stop=None,
        flags=[],
        relaxed_sha256="e" * 64,
        valid=True,
    )


def test_energy_sign_and_closure():
    r = row(0, m.score.poses()[0])
    state = SimpleNamespace(
        row=r,
        energy_eV=-11.0,
        analysis=dict(
            contact=dict(energy_eV=1.0, force_eV_A=[0.5, 0, 0]),
            follower=dict(force_eV_A=[0.5, 0, 0]),
        ),
    )
    runs = [
        dict(span_A=k, separation_A=k - 90.0, energy_eV=-12.0, follower_eV_A=[0, 0, 0])
        for k in b.SPANS
    ]
    near = dict(
        isolated=dict(
            driver=dict(max_carbon_A=0.1), follower=dict(max_carbon_A=0.3, rms_carbon_A=0.1)
        )
    )
    data = dict(measured={r["drawing"]: {str(k): dict(internal_eV=-11.5) for k in b.SPANS}})
    results = b.calculation(state, runs, data, near, cfg)
    assert not results["checks"] and results["metrics"]["excess_eV"] == -0.5
    runs[0]["energy_eV"] += 0.001
    runs[1]["follower_eV_A"][2] = 1e-3
    value = b.calculation(state, runs, data, near, cfg)
    assert value["metrics"] is None and set(value["checks"]) == {
        "energy_150",
        "spacings",
        "force_200",
    }
    with pytest.raises(ValueError):
        b.calculation(state, runs[::-1], data, near, cfg)


def test_omission_stays_with_its_pair():
    contacts = [row(i, k) for i, k in enumerate(m.score.poses())]
    runs = []
    for i, r in enumerate(contacts):
        distances = {"largest": {"shift_A": 0.2}}
        points = dict.fromkeys(("driver", "follower"), distances)
        runs.append(
            dict(
                **b.base_row(r),
                checks=[],
                metrics=dict.fromkeys(b.METRICS, 0.5 if i % 2 else 0.75),
                motion=dict(cad=points, isolated=points),
            )
        )
    record = b.paired(contacts, runs)
    assert record["valid"] == 256
    assert record["paired"]["excess_eV"]["ring-94"]["unloaded"]["full_difference"]["mean"] == 0.25
    contacts[1].update(valid=False, flags=["residual"])
    runs[1] = b.excluded(contacts[1])
    record = b.paired(contacts, runs)
    subset = record["paired"]["follower_max_carbon_A"]["both-34-042"]["unloaded"]
    assert subset["matched"] == 31 and subset["full_difference"] is None
    assert subset["missing"] == [[0, "cold_forward"]]
    assert record["paired"]["follower_max_carbon_A"]["ring-94"]["unloaded"]["matched"] == 32
    runs[0], runs[1] = runs[1], runs[0]
    with pytest.raises(ValueError, match="Unmatched"):
        b.paired(contacts, runs)
