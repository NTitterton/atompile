"""A failure in either time step or either direction must stay visible."""

import copy
import hashlib
import json
import math
import struct
from pathlib import Path

import pytest

from atompile import prepared_launch as m
from atompile.fetch import digest


def test_protocol():
    p = Path("configs/prepared-launch.json")
    cfg = json.loads(p.read_bytes())
    assert digest(p) == m.PIN
    m.validate(cfg)
    assert all(digest(Path(k)) == v for k, v in cfg["inputs"].items())
    for k, v in (
        ("max_attempts", 896),
        ("positions", 15),
        ("contact_tolerance", 0.1),
        ("traversals", 1),
        ("methods", list(m.METHODS)[::-1]),
        ("intervals", 2),
    ):
        with pytest.raises(ValueError):
            m.validate({**cfg, k: v})


def field():
    return [[0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.9] for _ in range(m.base.seat.SAMPLES)]


def view(eq):
    targets = m.angles(eq, 0.09)
    return dict(
        equilibria=eq,
        missing={
            str(k): "missing" for k, x in zip(m.base.seat.LEVELS, eq, strict=True) if x is None
        },
        paths={v.hex(): field() for v in targets.values() if v is not None},
    )


def test_earlier_middle_is_a_separate_command():
    plan = view([0.005, -0.18, 0.08, -0.02, 0.03])
    p = m.inspect(plan, 0.09)
    assert p["unloaded"][0] == 0.005
    assert math.isclose(p["middle"][0], -0.05)
    assert p["nominal"][0] == 0
    assert p["transferred"][0] == 0.09
    assert p["middle-minus"][0] == pytest.approx(-0.05 - 0.5 / 22.5)
    assert p["nominal-plus"][0] == pytest.approx(0.5 / 22.5)
    assert p["transferred"][2]["offset_pitch"] == pytest.approx(0.085)
    with pytest.raises(ValueError):
        m.inspect(plan, 0.08)
    plan["paths"][(0.09).hex()][0][2] = 0.00001
    with pytest.raises(ValueError):
        m.inspect(plan, 0.09)


def test_missing_equilibrium():
    a = view([0.005, -0.18, None, -0.02, 0.03])
    p = m.inspect(a, 0.09)
    assert [k for k, v in p.items() if v[0] is None] == ["middle", "middle-minus", "middle-plus"]
    assert m.score(None, p["middle"], {}, 1)[0]["rejected"] == ["unseated"]
    with pytest.raises(ValueError):
        m.score({}, p["middle"], {}, 1)
    with pytest.raises(ValueError):
        m.score(None, p["nominal"], {}, 1)
    with pytest.raises(ValueError):
        m.inspect(dict(a, missing={}), 0.09)
    b = m.inspect(view([None, -0.18, 0.08, -0.02, 0.03]), 0.09)
    assert all(phase is None for phase, _, _ in b.values())


def test_collision_at_release_is_a_failure():
    sample = [
        0.0,
        0.0,
        math.pi + math.pi / 16,
        0.0,
        0.0,
        0.0,
        0.01,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.61,
        0.0,
    ]
    row = dict(
        initial=sample, intervals=[], trace=hashlib.sha256(struct.pack("<14d", *sample)).hexdigest()
    )
    f = field()
    for x in f:
        x[7] = 0.61
    choice = 0.0, f[-1], m.base.seat.preparation(0.0, 0.0, f)
    (grade,) = m.score(row, choice, {"clock": 0}, 1)
    assert not grade["ok"] and grade["status"] == "collision"
    with pytest.raises(ValueError):
        m.score(dict(row, trace="a" * 64), choice, {"clock": 0}, 1)


def board():
    return {
        method: {
            step: {
                k: [dict(ok=True, rejected=[], mean_torque_pN_nm=900.0) for _ in range(3)]
                for k in m.JOBS
            }
            for step in m.base.PANELS
        }
        for method in m.METHODS
    }


def drop(board, method, k, step, window=0):
    x = board[method][step][k][window]
    x.update(ok=False, rejected=["support"], mean_torque_pN_nm=None)


def test_paired_starts():
    previous = board()
    a, b, c = m.JOBS[:3]
    drop(previous, "nominal", a, "5fs")
    ref = m.base.summarize({k: previous[k] for k in m.base.ANGLES})
    current = board()
    drop(current, "nominal", c, "1.25fs", 2)
    drop(current, "nominal-minus", a, "5fs")
    drop(current, "nominal-plus", a, "5fs")
    drop(current, "transferred", b, "1.25fs", 1)
    tab = m.summarize(current, ref)
    q = tab["paired"]["nominal"]
    assert (q["before"], q["after"], q["gained"], q["lost"]) == (31, 31, [a], [c])
    assert q["retained"] == 30 and q["both_directions"] == [j for j in range(16) if j != 1]
    assert tab["tolerance"]["nominal"]["after"] == 30
    assert tab["tolerance"]["nominal"]["neither"] == [a]
    assert tab["recalibration"]["gained"] == [b]
    assert tab["transferred"][1]["newly_failed"] == [b]
    other = copy.deepcopy(ref)
    other["through_window"]["nominal"][1]["newly_failed"] = [a]
    with pytest.raises(ValueError):
        m.summarize(current, other)
    del current["transferred"]["5fs"][c]
    with pytest.raises(ValueError):
        m.summarize(current, ref)
