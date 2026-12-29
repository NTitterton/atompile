"""Keep drawing identity and signed endpoint coverage when testing return to rest."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import rim_recovery as r


def test_label_order():
    initial = {"nominal_pN_nm": 0}
    arcs = {str(j): {"rows": [{"nominal_pN_nm": k} for k in r.flex.LOADS[1:]]} for j in (3, 7)}
    item = dict(failure=None, measurement=dict(zero=initial, arcs=arcs))
    zero, rows = r.access(item, "direct")
    assert len(rows) == 8 and zero is initial
    ref = {**rows, "graph": zero, "zero": zero}
    assert r.access(dict(failure=None, rows=ref), "restarted") == (initial, rows)
    assert r.access(dict(failure="stop"), "direct") is None
    arcs["3"]["rows"][1] = {"nominal_pN_nm": 500}
    with pytest.raises(ValueError):
        r.access(item, "direct")


def test_displacements():
    z = np.array([6, 1, 6, 1])
    x = np.zeros((4, 3))
    y = x.copy()
    y[1, 0] = 0.02
    y[2, 1] = 0.001
    y[3, 1] = 0.005
    v = r.displacements(z, x, y)
    assert v["H"]["peak"] == 1 and v["H"]["shifted"] == [2, 1, 0]
    assert v["C"]["peak"] == 2 and v["C"]["shifted"] == [0] * 3
    with pytest.raises(ValueError):
        r.displacements(z, x, y[:3])


def example(distance=0.002, energy=0):
    point = dict(
        nominal_pN_nm=0,
        shift=1e-6,
        energy_eV=0.0,
        axial_pN_nm=0.0,
        solver=dict(refine=dict(finish="tolerance")),
        contacts=dict(inner=0, lost_bonds=0),
    )
    checks = dict(
        delta_eV=1e-9,
        delta_eV_A=1e-9,
        change_eV=energy,
        unloaded={k: dict(maximum_A=distance) for k in ("C", "H")},
    )
    return dict(record=point, audit=checks, failure=None)


def test_decide():
    assert r.decision(example(), {})["passes"] == [False, True, True]
    assert r.decision(example(0.01, 1e-5), {})["passes"] == [False, True, True]
    assert r.decision(example(0.0, -2e-5), {})["passes"] == [False] * 3
    assert r.decision(example(0.1), {})["passes"] == [False, False, True]
    x = example()
    x["record"]["contacts"]["inner"] = 1
    assert r.decision(x, {})["status"] == "damaged"
    x["record"]["solver"]["refine"]["finish"] = "iteration limit"
    assert r.decision(x, {})["status"] == "unresolved"
    assert r.decision(dict(record=None, failure="err", audit=None), {})["status"] == "stopped"
    x["record"]["nominal_pN_nm"] = 500
    with pytest.raises(ValueError):
        r.decision(x, {})


def test_pair_grouping():
    step = {f"{j}.{k}": r.decision(example(0.0002), {}) for j in (3, 7) for k in r.flex.LOADS[1:]}
    rec = {"fixture": step, "reference": deepcopy(step), "missing": None}
    step["3.-500"] = r.decision(example(0.09), {})
    step["3.1000"] = r.decision(example(2.0), {})
    v = r.aggregate(rec)
    assert v["arcs"] == [3, 3, 3] and v["pairs"] == [6, 6, 7] and v["all_eight"] == [1, 1, 1]
    assert r.totals(list(step.values()))["far"] == 1
    del step["7.500"]
    with pytest.raises(ValueError):
        r.aggregate(rec)
