"""Keep the two preparation histories paired and retain every reason for refusal."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import reloaded_rims as a


def tiny():
    z = np.array([6, 6, 6])
    x = np.array([[1.0, 2, 3], [2, 2, 1], [15.0, 1, -2]])
    return a.h.mesh.Body(z, x, np.array([[0, 1], [1, 2]]), np.array([True, True, False]))


def test_dimensions_and_fixed_sites():
    part = tiny()
    shifted = part.x.copy()
    shifted[2, 0] += 0.2
    assert a.signature(part.x) != a.signature(shifted)
    view = a.change(part, shifted)
    assert view.hub is part.hub and view.z is part.z and view.bonds is part.bonds
    assert np.array_equal(view.x, shifted)
    for x in (shifted + 1e-9, shifted[:2], shifted * np.nan):
        with pytest.raises(ValueError):
            a.change(part, x)


def test_reject_unsafe_start(monkeypatch):
    part = tiny()
    view = a.h.mesh.Assembly(part, part, np.array([50.0, 0, 0]))
    info = dict(
        reactive=0,
        gap=0.62,
        support_nN=5,
        input_pN_nm=-100.0,
        output_pN_nm=-880.0,
        pair=[0, 1],
        nearest_A=1.6,
    )
    monkeypatch.setattr(a.ms, "interface", lambda *_: info)
    args = (view, 0.012, -925, dict(gap=0.62))
    assert a.contact(*args)["imbalance_pN_nm"] == -45
    info["gap"] = math.nextafter(0.62, 0.0)
    with pytest.raises(ValueError):
        a.contact(*args)
    info.update(reactive=1, gap=0.68)
    with pytest.raises(ValueError):
        a.contact(*args)


def trial(x, status="usable", extra=False):
    return dict(
        status=status,
        input_pN_nm=x,
        error_pN_nm=x + 462.5 if x is not None else None,
        extra_cc=extra,
    )


def test_report_shortfall_and_boundary():
    first = trial(0)
    for sign in (-1, 1):
        for val in (0.3, math.nextafter(0.3, 1), 0.29999):
            out = a.match("k", "returned", first, trial(sign * val), 0.3)
            assert out["changed"] == (val > 0.3)
            assert out["delta_pN_nm"] == sign * val
    with pytest.raises(ValueError):
        a.match("k", "returned", first, trial(np.nan), 0.3)


def test_matched_only_and_outcomes():
    miss = trial(None, "unresolved")
    left, right = trial(-459.5), trial(-464.5, extra=True)
    bad = trial(-400, "failed")
    tests = [(left, right), (right, bad), (bad, left), (miss, bad), (left, left)]
    measured = [a.match(str(i), "different", x, y, 0.3) for i, (x, y) in enumerate(tests)]
    assert [r["changed"] for r in measured] == [True, None, None, None, False]
    assert [r["strict"] for r in measured] == [False, False, False, False, True]
    result = a.stats(measured)
    assert result["coverage"] == dict(both=2, released_only=1, isolated_only=1, neither=1)
    assert result["outcomes"]["isolated"] == {"usable": 3, "failed": 1, "unresolved": 1}
    assert result["rms_pN_nm"] == dict(isolated=3, released=math.sqrt(6.5))
    assert result["changed"] == 1 and result["largest_key"] == "0" and result["largest_pN_nm"] == 5
    no_pairs = a.stats(measured[1:4])
    assert no_pairs["largest_key"] is None and no_pairs["rms_pN_nm"]["isolated"] is None


def test_plan():
    cfg, rules = a.protocol()
    assert rules["limits"]["difference_pN_nm"] * 2 == cfg["reaction_threshold_pN_nm"]
    if not a.STARTS.exists():
        pytest.skip("Waiting for coordinates")
    data = a.d.read(a.STARTS, a.digest(a.STARTS))
    plan = {k: SimpleNamespace(details=v) for k, v in data["starts"].items()}
    assert a.starts(plan) == data
    for v in data["starts"].values():
        assert a.shapes.drawing(v["key"]) == v["drawing"] and v["key"][:5] in a.shapes.POSES
        assert v["rigid"]["gap"] >= rules["limits"]["gap"] and v["rigid"]["reactive"] == 0
        assert all(
            a.d.fingerprint(v[name + "_sha256"])
            for name in ("coordinates", "driver", "follower", "original")
        )
    key = next(iter(plan))
    plan[key].details["rigid"]["lag"] += 0.01
    with pytest.raises(ValueError):
        a.starts(plan)
    del plan[key]
    with pytest.raises(ValueError):
        a.starts(plan)


def test_summaries():
    if not (a.REPORT.exists() or a.RAW.exists()):
        pytest.skip("Waiting for paired responses")
    cfg, rules = a.protocol()
    summary = a.d.read(a.REPORT, a.digest(a.REPORT))
    plan = a.d.read(a.STARTS, summary["start_sha256"])
    rows = a.d.read(a.RAW, summary["archive_sha256"], a.SIZE, packed=True)
    got = a.summarize(plan, rows, cfg, rules)
    assert got == {k: v for k, v in summary.items() if k != "archive_sha256"}
    key = next(iter(rows))
    rows[key]["start"]["arm"] = "invalid"
    with pytest.raises(ValueError):
        a.summarize(plan, rows, cfg, rules)
    del rows[key]
    with pytest.raises(ValueError):
        a.summarize(plan, rows, cfg, rules)
