"""Exercise the translated objective at nonzero accumulated rotation and torque."""

import math
from copy import deepcopy

import numpy as np
import pytest

from nanollm.gears.parts import rotate
from nanollm.geometry import Atoms
from nanollm.rival import relaxation as r
from nanollm.rival import seating as seat


def field(sign, offset):
    origin = np.array([10.0, 0.0, 0.0])
    left = Atoms(np.array([6, 1]), np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]))
    right = Atoms(np.array([6, 1]), origin + np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
    frame = seat.Frame(
        (left, right),
        np.array([[0, 1], [2, 3]]),
        np.array([True, False, True, False]),
        origin,
        0.4,
        0.05,
        sign * 3.0,
        [0.0] * 8,
    )
    rest = frame.x
    rest[2:] = rotate(rest[2:] - origin, sign * 0.028) + origin

    def compute(x):
        return float(offset + 2 * np.sum((x - rest) ** 2)), 4 * (rest - x)

    old = {"start": frame.x, "force": compute(frame.x)[1]}
    history = []
    for a in (0.0, sign * 0.023):
        x = frame.x
        x[2:] = rotate(x[2:] - origin, a) + origin
        e, f = compute(x)
        reaction = seat.balance(frame, x, f)
        history.append(
            [
                e,
                a,
                e - a * frame.load / r.EV_TO_PN_NM,
                reaction["free_ev_a"],
                reaction["mesh_pn_nm"],
                reaction["core_pn_nm"],
            ]
        )
    old.update(loaded=x, final_force=f, history=np.array(history), probe=np.zeros((2, 2)))
    return frame, old, compute


@pytest.mark.parametrize("sign", [-1, 1])
def test_continue_with_signed_torque(sign):
    frame, prior, compute = field(sign, 120000.0)
    original = deepcopy(prior)
    solver, result = r.extend(frame, prior, compute)
    r.verify_prefix(prior, solver, result)
    assert all(np.array_equal(prior[k], original[k]) for k in prior)
    t = result["history"]
    assert len(t) > 3 and t[2, 1] == t[1, 1] and t[2, 1] != 0
    i = solver["index"]
    goal = sign * 0.028 + math.asin(frame.load / (4 * r.EV_TO_PN_NM))
    assert t[i, 1] == pytest.approx(goal, abs=2.0e-4)
    assert t[i, 2] < t[1, 2] and t[i, 3] < 0.001
    assert np.allclose(t[:, 2], t[:, 0] - t[:, 1] * frame.load / r.EV_TO_PN_NM, rtol=0, atol=1e-10)
    _, forces = compute(result["loaded"])
    assert np.allclose(result["final_force"], forces)
    assert seat.balance(frame, result["loaded"], forces)["core_error_pn_nm"] < 2.0
    for k, v in (("prefix", 1), ("previous", ""), ("iterations", 201), ("index", 1)):
        with pytest.raises(ValueError, match="restart"):
            r.verify_prefix(prior, solver | {k: v}, result)
    result["history"][1, 3] += 1.0
    with pytest.raises(ValueError, match="restart"):
        r.verify_prefix(prior, solver, result)


def test_reject_field_or_changed_category():
    frame, prior, compute = field(1, 100.0)
    with pytest.raises(ValueError, match="reproduce"):
        r.extend(frame, prior, lambda x: (compute(x)[0] + 0.01, compute(x)[1]))
    failure = dict(status="measured", accepted=False, failed=["free_force"])
    assert r.eligible(failure)
    assert not r.eligible(dict(failure, accepted=True))
    assert not r.eligible(dict(failure, failed=["force"]))
    assert not r.eligible(dict(failure, failed=["free_force", "angle_stop"]))
