"""Rebuild every exported bridge wheel and check the complete load and estimate tables."""

import json
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import gallery_bridges as g


def direction():
    return dict(
        load=1070,
        status="resolved",
        valid=True,
        along_mdeg=40.0,
        actual_pN_nm=1051.0,
        estimate_mdeg=39.95,
        returns=True,
        back=dict(status="resolved", passes=[True] * 3),
        passed=True,
    )


def table():
    return dict(
        zero="resolved",
        valid=8,
        returned=8,
        successes=8,
        passed=True,
        fallback=False,
        nominal_pN_nm=1070,
        directions={k: dict(direction(), load=(1070 if k[-1] == "+" else -1070)) for k in g.SIGNS},
    )


def test_unresolved():
    raw = table()
    job = dict(k_A2=[1] * 4)
    assert len(g.cases(job, raw)) == 8
    raw.update(valid=7, returned=7, successes=7, passed=False)
    raw["directions"]["26-"].update(
        valid=False, returns=False, passed=False, status="stopped", back=None
    )
    row = g.cases(job, raw)[5]
    assert row["force"] is None and row["torque"] is None and row["release"] is None
    raw["fallback"] = True
    assert all(v["spring"] is None for v in g.cases(dict(k_A2=None), raw))
    with pytest.raises(ValueError):
        g.cases(job, raw)


@pytest.mark.parametrize(
    "change",
    [
        {"valid": False},
        {"status": "failed"},
        {"load": -1070},
        {"returns": False},
        {"passed": False},
        {"along_mdeg": 40.0000001},
        {"along_mdeg": 19.99999},
        {"along_mdeg": float("inf")},
        {"back": None},
        {"back": dict(status="resolved", passes=[True, False, True])},
    ],
)
def test_angular_veto(change):
    raw = table()
    raw["directions"]["04+"].update(change)
    with pytest.raises(ValueError):
        g.cases(dict(k_A2=[1] * 4), raw)


def test_force_and_drawing_sources():
    proof = json.loads(g.REPORT.read_bytes())
    board = g.wheels.c.material(g.OUTPUT, g.PREFIX)
    assert proof["program"] == g.digest(Path(g.__file__))
    assert g.OUTPUT.read_bytes() == g.PREFIX + g.wheels.c.encode(board).strip() + b";\n"
    assert g.OUTPUT.stat().st_size == proof["bytes"] < 350_000
    assert board["sources"] == proof["sources"] and g.PINS.items() <= proof["sources"].items()
    assert g.digest(g.OUTPUT) == proof["sha256"]
    g.wheels.checked(proof["sources"])
    assert board["torque"] == 1070 and board["signs"] == list(g.SIGNS)
    assert board["scale"] == 10**8
    assert board["ballots"]["24"]["league"] == proof["primary"]
    assert len(board["extra"]) == proof["extra_caps"]
    assert len(board["entries"]) == proof["distinct"] and proof["tests"] == 8 * proof["distinct"]
    assert proof["nominations"] == 30
    assert set(board["entries"]) == {v for r in board["ballots"].values() for v in r.values()}
    results = json.loads(g.RESULT.read_bytes())
    assert proof["passed"] == sorted(
        k for k, v in board["entries"].items() if all(x["passed"] for x in v["tests"])
    )
    assert proof["passed"] == results["decision"]["passes"]
    for key, row in board["entries"].items():
        assert row["tests"] == g.cases(results["jobs"][key], results["results"][key])
        assert row["zero"] == results["results"][key]["zero"]
        assert row["mass_mDa"] == results["drawings"][key]["mass_mDa"]
        assert row["paths"] == results["jobs"][key]["paths"]
        assert row["drift_A"] == results["drawings"][key]["center_change_A"]
    for k, picks in board["ballots"].items():
        assert len(picks) == 10
        for player, name in picks.items():
            assert name == results["decision"]["by_carbon"][k][player]["wheel"]


def test_rebuild_from_stored_carbon():
    data = g.wheels.c.material(g.wheels.OUTPUT, g.wheels.PREFIX)
    board = g.wheels.c.material(g.OUTPUT, g.PREFIX)
    origin, initial, bonds = g.wheels.unpack(data["stock"])
    assert board["driver"] == data["driver_sha256"]
    driver, _ = g.wheels.c.cuts.stock()
    base_mass = g.wheels.c.cuts.mass(driver.atoms)
    combined = data["caps"] + board["extra"]
    caps = {(u, v): pos for u, v, pos in combined}
    assert len(caps) == len(combined)
    assert all(len(x) == 3 and np.isfinite(x).all() for x in caps.values())
    for name, entry in board["entries"].items():
        cut, fill = entry["paths"][:6], entry["paths"][6:]
        old = set(data["old"])
        keep = {x for j in fill for x in data["fill"][j]}
        discard = {x for j in cut for x in data["cut"][j]}
        assert keep.issubset(old) and discard.isdisjoint(old)
        assert len(discard) - len(keep) == entry["level"]
        gone = (old - keep) | discard
        assert all(gone.isdisjoint(group) for group in data["rim"])
        assert g.b.rf.cut.edge.stamp(sorted(gone)) == entry["carbon_sha256"]
        z, x, e = g.wheels.reconstruct((origin, initial, bonds), caps, gone, entry["sha256"])
        assert len(z) == 10119 - entry["level"] == entry["atoms"]
        assert len(e) == 14979 - 2 * entry["level"] == entry["bonds"]
        assert np.array_equal(np.bincount(e.ravel(), minlength=len(z)), np.where(z == 1, 1, 4))
        assert np.isfinite(x).all()
        assert base_mass + len(z[z == 6]) * 12011 + len(z[z == 1]) * 1008 == entry["mass_mDa"]
        assert g.screen.identifier(entry["level"], entry["index"]) == name


def test_rebuild_from_interactions():
    board = g.wheels.c.material(g.OUTPUT, g.PREFIX)
    info = json.loads(g.b.INTERACTIONS.read_bytes())
    features = info["features"]
    assert board["parent"] == [features["angles_mdeg"][q] for q in g.SIGNS]
    coeff = {
        tuple(row["ids"]): term for row, term in zip(info["inputs"], info["terms"], strict=True)
    }
    for entry in board["entries"].values():
        key = g.b.ids(features, entry["level"], entry["paths"])
        singles = [coeff[j,] for j in key]
        pairs = [coeff[i, j] for i, j in combinations(key, 2)]
        assert (
            len(pairs) == 28 and singles == entry["single_terms"] and pairs == entry["pair_terms"]
        )
        for kind, terms in (("single", singles), ("pair", singles + pairs)):
            for i, angle in enumerate(board["parent"]):
                shift = sum(t[i // 2] for t in terms) / board["scale"]
                assert angle * min(4.0, max(0.25, 1 + shift)) == entry[kind][i]
    failure = deepcopy(board["entries"][next(iter(board["entries"]))])
    failure["paths"][2] = failure["paths"][3]
    with pytest.raises(ValueError):
        g.b.ids(features, failure["level"], failure["paths"])
