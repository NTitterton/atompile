"""Check the browser inventory, positions and signed reactions against the recorded claim."""

import base64
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import gallery_cuts as c


@pytest.fixture(scope="module")
def data():
    return c.material(c.OUTPUT, c.PREFIX)


def test_inputs_and_proof(data):
    receipt = json.loads(c.PROOF.read_bytes())
    assert receipt["program"] == c.digest(Path(c.__file__))
    assert receipt["sources"] == data["sources"] == {**c.PINS, str(c.RESULT): c.digest(c.RESULT)}
    for path, digest in receipt["sources"].items():
        assert c.digest(Path(path)) == digest
    assert receipt["tests"] == 88 and receipt["measured"] == 11
    assert receipt["sha256"] == c.digest(c.OUTPUT)
    assert receipt["bytes"] == c.OUTPUT.stat().st_size
    assert 2_500_000 > receipt["bytes"] > 10_000
    assert receipt["sets"] == 453 and receipt["balanced"] == 207
    assert receipt["drawing"] == data["geometry"]
    assert data["geometry"] == "e4370d410a5a26e4c0a2732543cd46eae19829f31e84c543fcafcbc88e926a0f"
    assert data["parent"] == c.rule.START and data["base_mass"] == c.rule.MASS
    assert data["band"] == [20, 40] and data["drift_limit"] == 0.05


def test_catalog(data):
    menu = data["candidates"]
    assert len({tuple(row["paths"]) for row in menu}) == len(menu) == 453
    assert Counter(r["group"] for r in menu) == dict(one=11, two=55, three=165, four=222)
    shafts = [s["local"] for s in data["chains"]]
    assert len(shafts) == 20
    assert data["chains"][15]["original"] == [1858, 1859, 1865, 1869, 1877, 1878, 1882, 1887]
    seen = set()
    for r in menu:
        paths = r["paths"]
        assert paths == sorted(set(paths))
        assert not any(set(pair) <= set(paths) for pair in data["conflicts"])
        atoms = {i for j in paths for i in shafts[j]}
        count, n, _, _, mass = c.rule.GROUPS[r["group"]]
        assert len(paths) == count and len(atoms) == n
        assert r["mass"] == mass == data["base_mass"] - 12011 * n - 2016 * count
        if r["shift"] > data["drift_limit"]:
            assert "change" not in r and "forecast" not in r
            continue
        patch = r["change"]
        assert atoms <= set(patch["drop"])
        assert patch["sites"] == 10127 - n - 2 * count
        assert len(patch["drop"]) - len(patch["add"]) == n + 2 * count
        assert len(base64.b64decode(patch["xyz"], validate=True)) == len(patch["add"]) * 24
        assert set(r["forecast"]) == set(data["original"]["cases"])
        assert max(r["forecast"].values()) > 40
        seen.add(patch["digest"])
    assert len(seen) == 207
    assert len([r for r in menu if "change" in r and r["group"] == "four"]) == 83


def test_nominations(data):
    report = c.study.read(c.RESULT)
    assert c.measured(data, report) == data["tests"]
    assert data["original"]["successes"] == 8
    assert set(data["players"]) == set(data["tests"])
    assert sum(len(b["players"]) for b in data["players"].values()) == 28
    for k, from_model in data["players"].items():
        assert 15 in from_model["paths"]
        cases = data["tests"][k]
        assert len(cases["cases"]) == 8
        assert cases["nominal_pN_nm"] == c.rule.TORQUE
        assert cases["successes"] == sum(x["passed"] for x in cases["cases"].values())
        for m in from_model["players"]:
            row = report["decision"]["methods"][from_model["group"]][m]
            assert row["wheel"] == k and row["signs"] == cases["successes"]
            assert row["passed"] == (cases["successes"] == 8)


def test_no_substitution(data):
    ref = c.study.read(c.RESULT)
    name = next(iter(ref["jobs"]))
    for which in ("decision", "drawing", "states", "players"):
        doc = deepcopy(ref)
        if which == "decision":
            doc["decision"]["primary"] = not doc["decision"]["primary"]
        elif which == "drawing":
            doc["drawings"][name]["follower_atoms"] += 1
        elif which == "states":
            doc["repeated"] = None
        else:
            doc["jobs"][name]["players"].pop()
        with pytest.raises(ValueError):
            c.measured(data, doc)


def original(data):
    stock = c.material(c.atlas.OUT, c.atlas.PREFIX.encode())
    repairs = c.material(c.prior.OUTPUT, c.prior.PREFIX)
    wheel = repairs["designs"][data["parent"]]["follower"]
    elements = np.frombuffer(b"".join(base64.b64decode(x["z"]) for x in (stock, repairs)), "u1")
    coords = np.frombuffer(b"".join(base64.b64decode(x["xyz"]) for x in (stock, repairs)), "<f8")
    indices = np.frombuffer(base64.b64decode(wheel["indices"]), "<u2")
    bonds = np.frombuffer(base64.b64decode(wheel["bonds"]), "<u2").reshape(-1, 2)
    return elements[indices], coords.reshape(-1, 3)[indices], bonds


def test_patches(data):
    before = original(data)
    assert c.fingerprint(*before) == data["geometry"]
    for chain in data["chains"]:
        ids = chain["local"]
        assert np.all(before[0][ids] == 6)
        assert np.array_equal(before[1][ids].mean(axis=0), chain["center"])
    for row in data["candidates"]:
        if "change" not in row:
            continue
        z, x, bonds = c.restore(before, row["change"])
        assert np.isfinite(x).all()
        assert np.array_equal(np.bincount(bonds.ravel()), np.where(z == 1, 1, 4))
        new = np.array(row["change"]["add"])
        assert np.all(z[new[:, 0]] == 1) and np.all(z[new[:, 1]] == 6)
        lengths = np.linalg.norm(x[new[:, 1]] - x[new[:, 0]], axis=1)
        np.testing.assert_allclose(lengths, c.cuts.carve.LENGTH, atol=1e-11, rtol=0)
    patch = next(r["change"] for r in data["candidates"] if "change" in r)
    with pytest.raises(ValueError, match="Reconstruction"):
        c.restore(before, {**patch, "digest": "a" * 64})
    with pytest.raises(ValueError, match="Invalid"):
        c.restore(before, {**patch, "sites": patch["sites"] + 1})
    with pytest.raises(ValueError, match="Lossy"):
        c.fingerprint([6], np.zeros((1, 3)), np.array([[0, 65536]]))


def test_reconstruction():
    if not c.study.f.parts.REFERENCE.exists():
        pytest.skip("Original CAD needed to regenerate all 207 wheels")
    site, proof = c.build(c.digest(c.RESULT))
    assert site == c.OUTPUT.read_bytes() and proof == c.PROOF.read_bytes()
