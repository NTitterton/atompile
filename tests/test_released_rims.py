"""Only rigid hub rotation may be removed from each starting state."""

import math

import numpy as np
import pytest

from atompile import released_rims as r


def sample():
    z = np.array([6, 6, 6, 6])
    x = np.array([[1.0, 0, 1], [0, 1, 2], [12, 0, 0], [9, 1, -1]])
    edges = np.array([[0, 1], [1, 3], [3, 2]])
    return r.h.mesh.Body(z, x, edges, np.array([True, True, False, True]))


@pytest.mark.parametrize("turn", [-0.1, 0.0, 0.2, 1.7, 3.21, 6.6, -11.0])
def test_recover_tilt(turn):
    b = sample()
    u = b.rotated(turn).x
    u[2, 2] += 0.27
    x, meta = r.align(b, u, turn, r.protocol()["tolerance"])
    assert np.array_equal(x[b.hub], b.x[b.hub])
    assert meta["error_rad"] < 1e-14
    assert np.allclose(x[2], b.x[2] + [0, 0, 0.27], atol=1e-13, rtol=0)
    assert not np.shares_memory(x, u)


def test_reject_translation():
    b = sample()
    tol = r.protocol()["tolerance"]
    z = np.array([[0.0, 0.0, 0.001]])
    for x, angle in (
        (b.x, 1.0),
        (b.x + z, 0.0),
        (b.x, np.nan),
        (b.x[:-1], 0.0),
        (b.x * np.nan, 0.0),
    ):
        with pytest.raises(ValueError):
            r.align(b, x, angle, tol)


def test_both_thresholds_and_solver_status():
    t = r.protocol()["tolerance"]
    ok = dict(reasons=[])
    assert r.outcome(ok, 0.01, -0.0001, t) == "returned"
    assert r.outcome(ok, 0, math.nextafter(0.0001, 1), t) == "different"
    assert r.outcome(ok, 0, -math.nextafter(0.0001, 1), t) == "different"
    assert r.outcome(ok, math.nextafter(0.01, 1), 0, t) == "different"
    assert r.outcome(dict(reasons=["solver"]), 0, 0, t) == "unresolved"
    with pytest.raises(ValueError):
        r.outcome(ok, 0, np.inf, t)
    with pytest.raises(ValueError):
        r.outcome(ok, -1, 0, t)


def test_stopped():
    head = dict(key="test")
    args = head, None, None, None, None
    item = dict(start=head, result=None, stop="Failed force call")
    assert r.trial(args, item, {})["status"] == "unresolved"
    with pytest.raises(ValueError):
        r.trial(args, dict(item, result={}), {})
    with pytest.raises(ValueError):
        r.trial(args, dict(item, start={}), {})
    with pytest.raises(ValueError):
        r.summarize({}, {}, {})


def test_full_counts():
    if not r.REPORT.exists() and not r.RAW.exists():
        pytest.skip("Waiting for load releases")
    doc = r.d.read(r.REPORT, r.digest(r.REPORT))
    data = r.d.read(r.RAW, doc["archive_sha256"], r.SIZE, packed=True)
    assert r.d.stamp(data) == doc["payload"]
    assert set(doc["results"]) == set(data) and len(data) == 18
    assert set(doc["counts"]) == set(r.protocol()["poses"])
    assert all(sum(a.values()) == 6 for a in doc["counts"].values())
