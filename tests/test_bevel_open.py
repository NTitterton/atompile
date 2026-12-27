"""A controller intervention changes only later impulses and never the starting motion."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.bevel import open_loop as policy


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_open

    return bevel_open


def test_command_schedules(runner):
    _, _, meta, jobs, records, tables = runner.settings()
    assert len(tables) == len(jobs) == 6
    assert meta["protocol"] == policy.PIN
    differences = []
    for j in jobs:
        original = records[j.parent.name]["metrics"]["intervals"]
        values = tables[j.name]
        if j.method == "constant":
            assert values == (1.25,) * 73 and j.start == 0
        else:
            assert j.start == 97 and j.parent.source.load == -810
            donor = records[j.donor]["metrics"]["intervals"]
            expected = [r["command"] for r in original[:49] + donor[49:]]
            assert list(values[:-1]) == expected and values[-1] == values[-2]
            differences.append(values[49] - original[49]["command"])
    assert differences[0] == -differences[1] and differences[0] < -1.0
    with pytest.raises(ValueError):
        policy.command_table(records, "crossed", jobs[0].parent.name, None)


def test_recorded_restart_if_present(runner):
    if not (runner.pitch.ROOT / "run.json").is_file():
        pytest.skip("Optional 36 ps trajectory folders")
    cfg, initial, meta, jobs, records, tables = runner.settings()
    for j in jobs:
        s, state, key, host = runner.recover(
            cfg,
            initial,
            meta,
            runner.base.ROOT,
            runner.pitch.ROOT,
            j,
            records,
            tables[j.name],
            False,
        )
        assert state.step == j.start * j.parent.source.count
        assert key == records[j.parent.name]["frames"][j.start]["proof"]
        assert s.trial.load == j.parent.source.load


def test_measure_first_then_act():
    s = SimpleNamespace(stride=4, dt=0.125, trial=SimpleNamespace(load=-810))
    values = tuple([1.25, 2.0] + [0.0] * 71)
    cols = ("time_ps", "command_ev")
    cmd = policy.torque(s, values, 0)
    next_cmd = policy.torque(s, values, 2)
    assert next_cmd < cmd < 0.0
    x = np.array([[0.375, cmd], [0.5, next_cmd]])
    policy.verify_trace(x, cols, s, values, 2)
    x[0, 1] = next_cmd
    with pytest.raises(ValueError):
        policy.verify_trace(x, cols, s, values, 2)
    with pytest.raises(ValueError):
        policy.torque(s, values, 1)


def test_boundary_is_exact():
    fields = ("time_ps", "command_ev")
    a = ({"step": 3}, {"trace": np.array([[0.375, 1.0], [0.5, 0.0]]), "x": np.zeros((2, 3))})
    b = copy.deepcopy(a)
    b[1]["trace"][-1, 1] = 2.0
    policy.compare_transition(b, a, fields, switch=True)
    with pytest.raises(ValueError):
        policy.compare_transition(b, a, fields, switch=False)
    b[1]["x"][0, 0] = 1.0e-15
    with pytest.raises(ValueError):
        policy.compare_transition(b, a, fields, switch=True)


def test_separate_schedule_and_state_with_interaction():
    stats = policy.partition(0.4, 0.2, 0.5, 0.6)
    assert stats["total"] == pytest.approx(0.2)
    assert stats["commands"] == pytest.approx(-0.05)
    assert stats["history_and_step"] == pytest.approx(0.25)
    assert stats["within_history"] == pytest.approx([-0.2, 0.1])
