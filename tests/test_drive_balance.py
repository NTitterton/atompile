"""Regression cases from the third interval of the intact 5 fs drive."""

from copy import deepcopy
from math import inf, nextafter

import pytest

from atompile import drive_balance as balance
from scripts.workshop import drive_confirmation as run


def inputs(
    kin=-5.078287161370687e-16,
    first=-0.8449326164062272,
    last=-0.8449326221173622,
    power=1.37687482853236e-7,
    work=-5.711130536381234e-9,
):
    start = [0.0] * 6 + [first]
    end = [0.0] * 6 + [last]
    delta = kin + last - first
    m = dict(
        status="completed",
        delta_driver_ev=kin,
        delta_follower_ev=0.0,
        delta_contact_ev=last - first,
        delta_energy_ev=delta,
        energy_error_ev=work - delta,
        energy_error_fraction=abs(work - delta) / power,
        load_work_ev=0.0,
        delivery_fraction=0.0,
        net_work_ev=work,
        positive_work_ev=power,
    )
    return dict(startup={}, boundary=start, later=[dict(end=end, result=m)])


@pytest.mark.parametrize(
    "row,x,y",
    [
        (inputs(), 3.651811012168977e-08, 3.617470348009604e-08),
        (
            inputs(
                -3.8806627197083594e-16,
                -0.8449326188508747,
                -0.8449326221189514,
                8.315790637801636e-08,
                -3.268080046956941e-09,
            ),
            3.626524063892097e-08,
            3.560385596660743e-08,
        ),
    ],
)
def test_identity(row, x, y):
    copy = deepcopy(row)
    out = balance.view(row)
    assert row == copy
    a = dict(row["later"][0]["result"])
    b = dict(out["later"][0]["result"])
    assert a.pop("energy_error_fraction") == x
    assert b.pop("energy_error_fraction") == y
    assert a == b and abs(x - y) > 1e-10
    assert balance.passes(x, 0.0) and balance.passes(y, 0.0)
    assert (
        run.view(dict(rows={"cold_forward": row, "cold_reverse": None}))["rows"]["cold_reverse"]
        is None
    )


@pytest.mark.parametrize(
    "key",
    [
        "energy_error_fraction",
        "delivery_fraction",
        "delta_energy_ev",
        "energy_error_ev",
        "delta_contact_ev",
    ],
)
def test_tampering(key):
    row = inputs()
    m = row["later"][0]["result"]
    m[key] = nextafter(m[key], inf)
    with pytest.raises(ValueError, match="saved"):
        balance.view(row)


def test_boundary():
    row = inputs(kin=2**-54, first=1.0, last=1.0, power=1e-6, work=-5e-9)
    with pytest.raises(ValueError, match="decision depends"):
        balance.view(row)
    assert balance.passes(0.005, 1.0)
    assert not balance.passes(nextafter(0.005, inf), 1.0)
    assert not balance.passes(0.0, None)


def test_original():
    stopped = dict(intervals=[])
    assert balance.view(stopped) is stopped
    assert balance.view(None) is None
    assert run.FOLDER != "confirm"
    with pytest.raises(ValueError):
        run.header(None, "calibrate", None)
    with pytest.raises(ValueError):
        run.evaluate(None, "confirm", None, None, None)
