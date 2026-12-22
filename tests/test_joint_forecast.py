"""Test the typed motion forecasts without using the direct cycle grades."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from nanollm.gears import fast_command, joint
from nanollm.gears import joint_motion as jm


@pytest.fixture(scope="module")
def data():
    # Reuse intact predictions to test indexing and masked readings before generating new scans.
    stock = fast_command.grid().data[jm.PAIR_INDEX]
    x = np.broadcast_to(stock, jm.SHAPE).copy()
    for i in range(1, joint.N):
        x[i, ..., -1] = np.round(x[i, ..., -1] * (1 - i / 20), 6)
    return jm.Bank(x)


def test_stock_and_full_forecast_grid(data):
    table = data.table()
    assert len(table) == 227700
    second = jm.Bank.decode(table)
    np.testing.assert_array_equal(data.data, second.data)
    bad = table.set_column(0, "program", pa.repeat(pa.scalar(0, type=pa.int8()), len(table)))
    with pytest.raises(ValueError, match="programs"):
        jm.Bank.decode(bad)
    with pytest.raises(ValueError, match="schema"):
        jm.Bank.decode(table.slice(1))
    with pytest.raises(ValueError, match="intact"):
        jm.Bank(np.roll(data.data, 1, axis=0))
    with pytest.raises(ValueError, match="program"):
        data.modified(-1)


def test_physical_actions_and_features(data):
    rows, _ = jm.questions()
    items = [jm.coordinate_inputs.parse(r["prompt"]) for r in rows[::7]]
    cols = np.arange(len(items) * joint.N).reshape(-1, joint.N) % jm.ta.N
    reads = data.lookup(items, cols)
    assert reads.shape == (len(items), joint.N, 4, 9)
    for j in (0, 3, 8, 12, 14):
        full = data.modified(j).lookup(items)[0]
        expected = full[np.arange(len(items)), cols[:, j]]
        np.testing.assert_array_equal(expected, reads[:, j])
    for bad in (cols + 75, cols.astype(float), cols[:, :8]):
        with pytest.raises(ValueError, match="mounting"):
            data.lookup(items, bad)
    with pytest.raises(ValueError, match="request"):
        data.lookup(
            [
                jm.coordinate_inputs.parse(
                    next(r["prompt"] for r in jm.turn_exam.questions() if r["mesh"] != "S8-H16")
                )
            ],
            cols[:1],
        )


def test_best_estimate_uses_the_selected_library_and_first_tie():
    values = np.zeros((3, 15, 75))
    values[1, [0, 3], [2, 0]] = 0.9
    values[1, 12, 66] = 1
    values[2, 7, 23] = 0.4
    np.testing.assert_array_equal(
        jm.estimates(values, joint.LIBRARIES["suggested"]), [[0, 0], [0, 2], [7, 23]]
    )
    np.testing.assert_array_equal(
        jm.estimates(values, joint.LIBRARIES["matched"]), [[0, 0], [12, 66], [0, 0]]
    )


def test_selector_respects_the_stock_model_and_program_bounds(data, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import joint_forecast as fc

    rows, h = jm.questions()
    rows = rows[:6]
    h = h[:6]
    prompts = [r["prompt"] for r in rows]
    picks, controls, margins = jm.propose(data, prompts, h)
    stock = jm.motion_language.load("motion.direct").predict(prompts, hidden=h).round(10).argmax(1)
    np.testing.assert_array_equal(picks[:, 0], stock)
    assert controls.shape == (6, 3, 2)
    assert np.all(margins >= 0)
    table = fc.proposals(rows, picks, controls)
    fc.validate(table, rows)
    bad = deepcopy(table)
    bad[1]["best"][1][0] = 12
    with pytest.raises(ValueError, match="alignment"):
        fc.validate(bad, rows)
    with pytest.raises(ValueError, match="alignment"):
        fc.validate(table[::-1], rows)
