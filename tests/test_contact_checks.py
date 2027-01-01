"""Independent contact geometry and row grouping on small, auditable examples."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import contact_checks as m

WORD = "1200" * 4


def series(sequence):
    return [
        dict(
            drawing=WORD,
            role="cold",
            start=3,
            opening=0,
            drive="speed",
            condition="cold_reverse",
            brake_pN_nm=925.0,
            step_fs=float(t),
            passed=passed,
        )
        for t, passed in sequence
    ]


def test_steps_and_selection():
    row = series([(5, False), (2.5, True), (1.25, True), (1, False)])
    dispute = m.matched("disputed", row)
    assert (
        dispute["changes"] == 2
        and dispute["pattern"] == "0110"
        and dispute["passes"] == [False, True, True, False]
    )
    assert dispute["any_pass"] and not dispute["all_pass"]
    other = [dict(row[0], passed=True), *row[2:]]
    assert m.matched("complete", other)["pattern"] == "110"
    assert m.matched("shared", other[:2])["all_pass"]
    assert not m.matched("opposite", row[::2])["all_pass"]
    for wrong in (
        row[1:],
        row[::-1],
        row[:1] + row[2:],
        [dict(row[0], start=67), *row[1:]],
        [dict(row[0], passed=True), *row[1:]],
        [dict(row[0], passed=0), *row[1:]],
        [dict(row[0], brake_pN_nm=925.925), *row[1:]],
    ):
        with pytest.raises(ValueError):
            m.matched("disputed", wrong)
    with pytest.raises(ValueError):
        m.matched("complete", [row[0], *row[2:]])


def test_group_and_query(monkeypatch):
    cases = series([(5, False), (1.25, True)])
    monkeypatch.setattr(
        m.joined,
        "rows",
        lambda _, k, f: iter(cases) if k == "launches" and f == "opposite" else iter([]),
    )
    assert (
        list(m.flights(None, "opposite", drawing=WORD, start=3, step=1.25, brake=925)) == cases[1:]
    )
    for args in (dict(start=67), dict(step=2.5), dict(brake=920.375), dict(drawing=WORD[::-1])):
        assert not list(m.flights(None, "opposite", **args))
    for args in (
        dict(start=128),
        dict(start=False),
        dict(step=True),
        dict(drawing="X"),
        dict(brake=927),
    ):
        with pytest.raises(ValueError):
            list(m.flights(None, "opposite", **args))
    with pytest.raises(ValueError):
        list(m.flights(None, "complete"))
    with pytest.raises(ValueError):
        list(m.matches(None, "steps"))


def toy(select=1):
    # The hydrogen is nearer in angstrom. Carbon has the smaller scaled separation.
    driver = SimpleNamespace(
        numbers=np.array([1, 6]), xyz=np.array([[0.0, 0.0, 0.0], [-0.1, 0.0, 0.0]])
    )
    wheel = SimpleNamespace(numbers=np.array([1]), xyz=np.array([[0.0, 0.0, 0.0]]))
    z = int(driver.numbers[select])
    gap = 2.0 + 0.1 * select
    sigma = 2.65 if z == 1 else 3.025
    ratio = gap / sigma
    trace = dict(
        variable_tooth=9,
        minimum=dict(step=2, frame=[0.01, *([0.0] * 7), ratio, 0.0]),
        closest=dict(
            driver_index=select,
            driver_z=z,
            follower_index=2,
            follower_z=1,
            distance_angstrom=gap,
            delta_angstrom=[gap, 0.0, 0.0],
            r_over_sigma=ratio,
            sigma_angstrom=sigma,
            delta_from_floor_A=gap - 0.68 * sigma,
        ),
    )
    raw = dict(
        status="completed",
        span_angstrom=2.0,
        axial_angstrom=0.0,
        sigma_multiplier=1.0,
        dt_ps=0.005,
        min_r_over_sigma=ratio,
    )
    row = dict(
        closest_record=json.dumps(trace),
        record=json.dumps(raw),
        closest_tooth=9,
        steps=4,
        clearance=ratio,
    )
    return driver, wheel, {(1, 0.0, 0.0, 0.0): 9}, row


def test_pair_and_global_witness():
    d, w, v, row = toy()
    a, b = m.contact(d, w, v, row)
    assert np.allclose(b - a, [2.1, 0.0, 0.0])
    with pytest.raises(ValueError, match="closer"):
        m.contact(*toy(0))
    for wrong in (
        dict(row, closest_tooth=7),
        dict(row, steps=1),
        dict(row, clearance=0.7),
        dict(row, closest_record=None),
    ):
        with pytest.raises(ValueError):
            m.contact(d, w, v, wrong)
    trace = json.loads(row["closest_record"])
    for bad in (
        dict(driver_index=-1),
        dict(follower_index=1),
        dict(follower_z=6),
        dict(delta_angstrom=[-2.1, 0.0, 0.0]),
        dict(sigma_angstrom=2.65),
        dict(distance_angstrom=2.09),
    ):
        item = json.dumps(dict(trace, closest=trace["closest"] | bad))
        with pytest.raises(ValueError):
            m.contact(d, w, v, dict(row, closest_record=item))


def test_unseated():
    d, w, v, row = toy()
    row.update(record=json.dumps({"status": "unseated"}))
    with pytest.raises(ValueError):
        m.contact(d, w, v, row)
    row.update(
        closest_tooth=None,
        closest_record=json.dumps(dict(variable_tooth=None, minimum=None, closest=None)),
    )
    assert m.contact(d, w, v, row) is None


def test_inventory_and_disjoint_recipes():
    p, g = (json.loads(q.PLAN.read_bytes()) for q in (m.teeth, m.gains))
    group = m.families(p, g)
    assert list(map(len, group.values())) == [260, 11, 8]
    assert sum(m.COUNT["launches"].values()) == 11181
    assert sum(m.COUNT["matched"].values()) == 4998
    assert sum(m.COUNT["launches"][k] for k in m.FRESH) == 9201
    with pytest.raises(ValueError):
        m.families(p, dict(g, drawings=[*group["shared"][:-1], group["opposite"][0]]))
