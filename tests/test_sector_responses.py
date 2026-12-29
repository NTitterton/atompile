"""One training-only menu and the gate on future evaluation."""

import copy
import math

import numpy as np
import pytest

from nanollm.workshop import sector_answers as a


@pytest.fixture(scope="module")
def pilot():
    a.seal("train", a.MENUS)
    first = a.menus("train")[0]
    assert first["id"] == "opening.0004"
    return first, a.evaluate(first)


def test_gate():
    assert a.digest(a.inputs.PLAN) == a.MENUS
    for stage in ("train", "test", "unknown"):
        with pytest.raises(ValueError):
            a.seal(stage, "0" * 64)


def test_recovery(pilot):
    row, sample = pilot
    z = a.validate(row, sample)
    assert z.shape == (7, 16) and len({q["carbon_sha256"] for q in sample["points"]}) == 7
    assert z[0, 0] == pytest.approx(84.73, abs=0.01)
    for field, value in (
        ("direct", 5),
        ("rim", [0] * 16),
        ("hub", 0),
        ("carbon_sha256", "0" * 64),
        ("stiffness_A2", [math.inf] * 16),
    ):
        bad = copy.deepcopy(sample)
        bad["points"][1][field] = value
        with pytest.raises(ValueError):
            a.validate(row, bad)
    with pytest.raises(ValueError, match="mass"):
        a.drawing(
            np.asarray(row["body_carbons"]),
            row["carbon_sha256"],
            row["pair_mDa"] + 1,
            row["counts"],
        )
    with pytest.raises(ValueError, match="menu"):
        a.evaluate(dict(row, options=[]))


def test_ambiguous(pilot):
    row, sample = pilot
    bad = copy.deepcopy(sample)
    bad["points"][3]["checks"]["equilibrium"] = 0.01
    with pytest.raises(ValueError, match="linear"):
        a.validate(row, bad)
    for epsilon in (0.0005, 0.002, 0.005):
        bad = copy.deepcopy(sample)
        bad["points"][2]["stiffness_A2"][1] = sample["points"][0]["stiffness_A2"][1] * (1 + epsilon)
        with pytest.raises(ValueError, match="Borderline"):
            a.validate(row, bad)


def test_extremely_weak_sector():
    # On the first attempt the uncorrected result on this training menu
    # failed the 1e-9 work test despite a residual force under 6e-12.
    row = a.menus("train")[91]
    assert row["id"] == "opening.0476"
    data = a.evaluate(row)
    z = a.validate(row, data)
    assert np.isclose(z[:, 0], 0.01625043744337351, rtol=5e-9, atol=1e-12).any()
    assert max(q["checks"]["work"] for q in data["points"]) < 1e-9
    assert all(q["checks"]["initial_work"] >= 0 for q in data["points"])
