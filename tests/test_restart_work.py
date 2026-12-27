"""Use the same saved force fields to compare work and individual site predictions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_bevel_work import fixture


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import restart_work

    return restart_work


def pair():
    system, p, q = fixture()
    frames = []
    for step, state in enumerate([p, q]):
        field = SimpleNamespace(
            energy=state.energy,
            force=state.force,
            charge=np.array([[-3.0, 3.0], [-1.0, 1.0]]) * (step + 1),
        )
        stored = dict(x=state.x, v=state.v, angle=np.zeros(2), rate=np.zeros(2))
        frames.append((field, state.row, stored))
    return system, frames


def test_max_site_charge_even_when_neutral(checker):
    system, frames = pair()
    a = checker.branch(system, iter(frames), 1, 2)
    peak, other = a["members"]
    assert peak["charge_e"] == dict(step=1, atom=0, value=-6.0)
    assert peak["force_ev_a"] == dict(step=0, atom=1, value=100.0)
    assert np.sum(frames[1][0].charge[0]) == 0
    assert peak["endpoint_defect_ev"]["value"] == pytest.approx(0.06)
    assert other["endpoint_defect_ev"]["value"] == pytest.approx(-0.01)
    assert other["endpoint_defect_ev"]["step"] == 1
    assert a["balance"]["residual_ev"] == pytest.approx(frames[-1][1][11])
    # Net charge and motion unchanged, the saved individual fields differ.
    frames[0][0].charge *= -1
    b = checker.branch(system, frames, 1, 2)
    assert a["balance"] == b["balance"] and a["data_sha256"] != b["data_sha256"]


def test_classical_branch_has_no_charges(checker):
    system, frames = pair()
    for f, _, _ in frames:
        f.charge = np.empty(0)
        f.energy = f.energy.mean(keepdims=True)
        f.force = f.force.mean(0, keepdims=True)
    run = checker.branch(system, frames, 1, 1)
    assert run["members"][0]["charge_e"] is None
    assert run["balance"]["potential_ev"] == pytest.approx(0.025)


def test_unknown_field_or_missing_frame(checker):
    system, frames = pair()
    with pytest.raises(ValueError, match="increments"):
        checker.branch(system, frames[:1], 1, 2)
    with pytest.raises(ValueError, match="member count"):
        checker.branch(system, frames, 1, 4)
    frames[0][0].charge[1, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite array"):
        checker.branch(system, frames, 1, 2)


def test_cannot_relabel_a_neural_trajectory_for_training(checker, monkeypatch):
    import restart_package as pkg

    key = "p59-refined-forward-ensemble-50as"
    assert checker.OUTPUT in pkg.SOURCES
    expected = {key: {"use": "extrapolation_diagnostic"}}
    monkeypatch.setattr(pkg.base, "read", lambda path: expected)
    monkeypatch.setattr(checker, "study", lambda *a, **kw: expected)
    pkg.check_work()
    monkeypatch.setattr(checker, "study", lambda *a, **kw: {key: {"use": "reference_continuation"}})
    with pytest.raises(ValueError, match="usage"):
        pkg.check_work()
