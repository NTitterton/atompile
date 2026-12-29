"""Preserve sign, check nominal and actual torque and retain uncertain boundaries."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import rim_thresholds as r


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import rim_thresholds

    return rim_thresholds


def test_allocations(lab):
    plan, bounds, _ = lab.fixed()
    f = r.allocations(plan, bounds)
    assert tuple(f) == tuple(r.CENTERS)
    assert r.schedule("reinforced") == (408, -408, 409, -409, 410, -410, 411, -411)
    plan["drawings"]["parent"]["layouts"]["eight"]["deflection_mdeg"] += 0.4
    with pytest.raises(ValueError):
        r.allocations(plan, bounds)


def test_independent_state(lab):
    plan, fit, _ = lab.fixed()
    shares = r.allocations(plan, fit)["reinforced"]["shares"]
    part = lab.op.early.plan()[1]["reinforced"]
    frame = lab.cycles.frame(part, shares)
    z, x = part.atoms.numbers, part.atoms.xyz
    mask, unit = r.state.applied(z, x, shares)
    zero = np.column_stack((x, np.zeros_like(x)))
    for n in (409, -410):
        data = np.column_stack((x + unit * n * 0.4, -unit * n / r.EV))
        idx = frame.order
        row = lab.p.model.diagnostics(frame, x[idx], data[idx, :3], 1.0, data[idx, 3:], n)
        proof = r.check(z, x, shares, zero, data, row)
        assert np.sign(proof["shift"]) == np.sign(n)
        assert proof["work_eV"] > 0
        with pytest.raises(ValueError):
            r.check(z, x, shares, zero, data, dict(row, axial_pN_nm=n + 2))
        data[mask, 0] += 0.001
        with pytest.raises(ValueError):
            r.check(z, x, shares, zero, data, row)


def step(n, angle):
    motion = angle / r.design.CONVERT
    return dict(
        record=dict(
            nominal_pN_nm=n,
            shift=motion,
            axial_pN_nm=n,
            energy_eV=0.0,
            solver=dict(refine=dict(finish="tolerance")),
            contacts=dict(inner=0, lost_bonds=0),
        ),
        failure=None,
        audit=dict(shift=motion, axial_pN_nm=n, delta_eV=0.0, delta_eV_A=0.0),
    )


def make(n, layout):
    x = layout["deflection_mdeg"] * n / 1000
    v = step(n, x)
    v["audit"].update(
        net_pN=[q * n / 1000 for q in layout["net_pN"]],
        readings_mdeg=[x] * 8,
        work_eV=v["record"]["shift"] * n / r.EV,
    )
    out = step(0, 0.0)
    out["audit"].update(
        unloaded={k: dict(maximum_A=0.001) for k in ("C", "H")},
        loaded_shift=v["record"]["shift"],
        release_drop_eV=0.0,
        change_eV=0.0,
    )
    return dict(**v, release=out)


@pytest.fixture
def inputs(lab):
    plan, fit, _ = lab.fixed()
    layout = r.allocations(plan, fit)["reinforced"]
    record = dict(
        name="reinforced",
        shares=layout["shares"],
        zero=step(0, 0.0),
        loads={str(n): make(n, layout) for n in r.schedule("reinforced")},
    )
    return record, layout


def test_signs(inputs):
    entry, layout = inputs
    g = r.session("reinforced", entry, layout, {})
    assert g["confirmed"] and g["measured_max_pN_nm"] == 409 and g["passing"] == [408, 409]
    entry["loads"]["-409"]["release"]["audit"]["unloaded"]["H"]["maximum_A"] = 0.011
    g = r.session("reinforced", entry, layout, {})
    assert not g["confirmed"] and g["passing"] == [408]
    entry["loads"].pop("411")
    with pytest.raises(ValueError):
        r.session("reinforced", entry, layout, {})


def test_stop(inputs):
    entry, layout = inputs
    entry["loads"]["-410"] = dict(failure="stopped", record=None, audit=None, release=None)
    g = r.session("reinforced", entry, layout, {})
    assert not g["confirmed"] and g["valid"] == 7
    assert g["settings"]["410"]["maximum_mdeg"] is None
    entry["loads"]["408"]["audit"]["work_eV"] = 1.0
    with pytest.raises(ValueError):
        r.session("reinforced", entry, layout, {})


@pytest.mark.skipif(
    not Path("reports/rim-thresholds.json").exists(), reason="Waiting for both passes"
)
def test_measured(lab):
    plan, fit, limits = lab.fixed()
    entries = lab.op.archive(lab.RAW, None, False)
    report = lab.report(plan, fit, limits, entries)
    assert report == json.loads(lab.OUT.read_bytes())
    assert report["tested"] == 24
    for key, row in report["bodies"].items():
        assert row["predicted"] == r.CENTERS[key] and len(row["settings"]) == 4
