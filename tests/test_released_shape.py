"""Compare every atom even when two paths have the same peak displacement."""

from __future__ import annotations

import base64
import copy
import json

import numpy as np
import pytest

from atompile import released_shape as r
from scripts.workshop import released_shape as run


def places(cfg):
    coords = {"zero": np.zeros((4, 3))}
    for k in r.labels(cfg):
        row = coords["zero"].copy()
        if k in cfg["misses"]:
            row[0, 0] = 0.1
        coords[k] = row
    return coords


def test_paths():
    cfg = r.plan()
    saved, hashes = run.inputs(cfg)
    assert len(hashes) == 11 and len(set(hashes.values())) == 11
    assert hashes == r.expected(cfg, saved)
    assert cfg["gear"] == "four-04-07-14-15"


def test_shared():
    cfg = r.plan()
    coords = places(cfg)
    out = r.compare(cfg, coords)
    assert out["shared"] and out["within_misses_A"] == 0
    assert out["closest_miss_to_zero_A"] == 0.1
    coords["half.26-"][2, 0] = 2 * cfg["same_A"]
    assert not r.compare(cfg, coords)["shared"]


def test_shifted():
    cfg = r.plan()
    coords = places(cfg)
    coords["half.37+"] = np.roll(coords["half.37+"], 1, axis=0)
    result = r.compare(cfg, coords)
    assert not result["shared"] and result["within_misses_A"] == 0.1
    assert result["closest_miss_to_zero_A"] == 0.1
    del coords["fifth.26+"]
    with pytest.raises(ValueError):
        r.compare(cfg, coords)


def test_compare_all_pairs():
    cfg = r.plan()
    xyz = places(cfg)
    for j, k in enumerate(cfg["misses"]):
        xyz[k][2, 1] = [0, 0.7, -0.7][j] * cfg["same_A"]
    q = r.compare(cfg, xyz)
    assert not q["shared"]
    assert q["within_misses_A"] == pytest.approx(1.4e-5)
    xyz["zero"][1, 1] = np.nan
    with pytest.raises(ValueError):
        r.compare(cfg, xyz)


def test_graph_and_profiles():
    # A four-hydrogen test graph makes the boundary and units easy to check.
    z = np.array([6, 1, 1, 1, 1])
    x = np.vstack([np.zeros(3), np.eye(3), -np.ones(3)])
    e = np.array([[0, i] for i in range(1, 5)])
    part = r.tooth_recipe.Structure(z, x, e)
    shifted = x.copy()
    shifted[1, 0] += 0.25
    shifted[3, 0] += 0.125
    data = r.describe(part, x, shifted, [0.125, 0.25])
    assert data["groups"] == [
        dict(at_least_A=0.125, carbon=0, hydrogen=2, components=[1, 1]),
        dict(at_least_A=0.25, carbon=0, hydrogen=1, components=[1]),
    ]
    assert data["carbon"]["shift_A"] == 0
    assert data["hydrogen"]["index"] == 1
    assert data["bond"] == dict(ends=[0, 1], before_A=1.0, delta_A=0.25)
    assert r.connected(e, np.array([True, False, True, True, False])) == [3]


def test_encoding():
    assert r.unpack("AQI=", 2) == bytes([1, 2])
    for q in ("AQJ=", "AQI", "AQI=*", ""):
        with pytest.raises(ValueError):
            r.unpack(q, 2)
    cfg = r.plan()
    test = places(cfg)
    test["half.26+"] = np.zeros((4, 4))
    with pytest.raises(ValueError):
        r.compare(cfg, test)


def test_recorded():
    if not run.OUT.exists():
        pytest.skip("Recover the five previously measured trajectories")
    cfg = r.plan()
    old, pins = run.inputs(cfg)
    payload = run.ls.op.archive(run.RAW, None, False)
    doc = run.summary(cfg, old, payload)
    assert run.ls.encode(doc) == run.OUT.read_bytes()
    gear, poses = r.decode(payload, cfg, pins)
    for name in r.labels(cfg):
        pace, tag = name.split(".")
        row = json.loads(run.ls.OUT.read_bytes())["results"][cfg["gear"]][pace][tag]
        assert doc["profiles"][name]["max_A"] == pytest.approx(row["back"]["max_A"], abs=1e-12)
        assert len(poses[name]) == len(gear.numbers) == 10095
    changed = copy.deepcopy(payload)
    data = bytearray(base64.b64decode(changed["states"]["zero"]))
    data[-1] ^= 1
    changed["states"]["zero"] = run.encode(data)
    with pytest.raises(ValueError, match="Changed atom state"):
        r.decode(changed, cfg, pins)
    with pytest.raises(ValueError):
        r.decode(payload, cfg, dict(pins, extra=""))
