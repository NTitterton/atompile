"""Force convention, pose selection and paired omissions for the two fixed hubs."""

import json
import math
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import peak_contacts as r
from atompile.fetch import digest


def test_pose_schedule():
    config = Path("configs/peak-contacts.json")
    assert digest(config) == r.PIN
    cfg = json.loads(config.read_bytes())
    r.validate(cfg)
    assert all(digest(Path(f)) == d for f, d in cfg["sources"].items())
    assert len(list(r.launches())) == 128
    jobs = r.poses()
    assert len(set(jobs)) == len(jobs) == 256
    assert all(
        jobs[2 * i][:-1] == jobs[2 * i + 1][:-1] == event for i, event in enumerate(r.launches())
    )
    cfg["step_fs"] = 5
    with pytest.raises(ValueError, match="design"):
        r.validate(cfg)


def test_peak_and_force_signs():
    point = [0.02, 0.4, 4.1, -0.2, 0.01, 0.0, 0.17, 3.0, 0.0, -4.0, 0.8, -2.0, 0.72, 0.12]
    peak = 5 * r.force.NN
    row = dict(
        trace="a" * 64,
        intervals=[dict(peak=point, end=[672.0], result=dict(peak_reaction_nn=peak)), {}],
    )
    e = r.event(r.NAMES[0], 14, r.DIRECTIONS[0], "middle", row)
    assert e["pose"] == [0.4 + 6 * math.pi / 4, 4.1, 81.5, -5.75]
    values = dict(
        energy_eV=0.17,
        force_eV_A=[3.0, 0.0, -4.0],
        gap=0.72,
        support_nN=peak,
        input_pN_nm=-0.8 * r.force.EV_TO_PN_NM,
        output_pN_nm=2 * r.force.EV_TO_PN_NM,
    )
    assert r.rigid_consistency(e, values) < 1e-14
    for key in ("input_pN_nm", "output_pN_nm", "support_nN", "gap", "energy_eV"):
        with pytest.raises(ValueError):
            r.rigid_consistency(e, {**values, key: -values[key]})
    point[0] = 0.0201
    with pytest.raises(ValueError, match="time"):
        r.event(r.NAMES[0], 14, r.DIRECTIONS[0], "middle", row)


def test_reconstruct_derivatives():
    final = {
        "driver": {"total_pN_nm": 3.0},
        "follower": {"total_pN_nm": -3.0, "force_eV_A": [1 / r.force.NN, 0, 0]},
    }
    rotations = [dict(differences_pN_nm=[v + 4, v + 1], extrapolated_pN_nm=v) for v in (3.0, -3.0)]
    shifts = [[v + 4, v + 1] for v in (1.0, 0.0, 0.0)]
    diff = r.derivatives(final, shifts, rotations)
    assert diff["error_nN"] < 1e-14 and not diff["error_pN_nm"]
    broken = deepcopy(rotations)
    broken[0]["extrapolated_pN_nm"] += 0.02
    with pytest.raises(ValueError):
        r.derivatives(final, shifts, broken)
    with pytest.raises(ValueError):
        r.derivatives(final, shifts[:2], rotations)


def test_match_positions_and_interiors_separately():
    rows = {}
    for key in r.poses():
        name, j, d, a, target = key
        rigid = 1.0 + j + int(d == r.DIRECTIONS[1]) + 3 * int(a == r.METHODS[0])
        rows[key] = dict(rigid=rigid, relaxed=rigid / 2 + int(target == r.NAMES[1]))
    doc = r.compare(rows)
    for gear in r.NAMES:
        entry = doc["unloaded_minus_middle_nN"][gear]
        assert entry["rigid"]["full_difference"]["mean"] == 3.0
        assert entry["relaxed"]["full_difference"]["mean"] == 1.5
        assert doc["light_minus_regular_nN"][gear]["unloaded"]["available"]["negative"] == 32
    initial = doc["unloaded_minus_middle_nN"]
    # One absent transfer does not invalidate the original run.
    rows[r.poses()[1]]["relaxed"] = None
    doc = r.compare(rows)
    subset = doc["light_minus_regular_nN"][r.NAMES[0]]["unloaded"]
    assert subset["missing"] == [[0, "cold_forward"]] and subset["matched"] == 31
    assert subset["full_difference"] is None and subset["available"]["difference"]["mean"] == -1
    assert doc["unloaded_minus_middle_nN"] == initial
    rows[r.poses()[0]]["rigid"] += 0.001
    with pytest.raises(ValueError):
        r.compare(rows)
    with pytest.raises(ValueError):
        r.compare({})


def test_unavailable_is_not_zero():
    assert r.grade(dict(stop="No close atom pairs", state=None)) == ["stop"]
    pairs = r.pairs([(0, 1, None), (1, None, 2)])
    assert pairs["available"]["difference"] is None and pairs["full_difference"] is None
    assert pairs["matched"] == 0
    with pytest.raises(ValueError):
        r.stamp([math.inf])
