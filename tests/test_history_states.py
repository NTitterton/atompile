"""Recover individual positions in the physical coordinate system of a stopped or finished path."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from test_shape_change import system

from atompile import history_states as st
from nanollm.workshop import history_forces as f
from nanollm.workshop import history_rows as g

ITEM = dict(history="first", drawing="drawing", sector=0, first_path=0)
ROTOR = dict(atomic_numbers=[6, 6, 6, 1], drawing="drawing")


def scalar(sim, library, rotor, line, i, y):
    force = 1.25 * line.unit
    raw = np.column_stack((y, force)).astype("<f8").tobytes()
    record = dict(
        **line.measure(i, y, force),
        index=i,
        energy_eV=0.125 * i,
        state_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return record, raw, force


def series(phase, changed=None):
    line = system()
    knots = None
    if phase == "bent":
        knots = [st.sc.blend(line.a, line.b, j / 8) for j in range(1, 8)]
        knots[1][3, 0] += 0.25
    curve = []
    for i in range(65):
        y = st.sc.position(line.a, line.b, knots, i)
        if changed == i:
            y[3, 2] += 0.01
        record, raw, _ = scalar(None, None, ROTOR, line, i, y)
        data = st.gear_states.array(4, raw, record["state_sha256"])
        curve.append((record, g.point(ITEM, phase, i, 0, 0, record, data)))
    return line, knots, [p for p, _ in curve], [q for _, q in curve]


@pytest.mark.parametrize("phase", st.sc.PATHS)
def test_restore_every_sample(phase):
    line, knots, records, pairs = series(phase)
    engine = SimpleNamespace(sample=scalar)
    computed = list(f.recover(engine, None, None, ROTOR, line, ITEM, phase, records, knots))
    assert [q for q, data in computed] == [q for q, data in pairs]
    points = list(st.check_curve(ITEM, ROTOR, line, records, phase, computed))
    assert len(points) == 65
    assert points[32].record["constraint_eV_A"] == pytest.approx(-1.25)
    assert np.array_equal(points[-1].data[:, :3], line.b)
    records[5]["energy_eV"] += 0.001
    with pytest.raises(ValueError, match="reproduce"):
        list(f.recover(engine, None, None, ROTOR, line, ITEM, phase, records, knots))


@pytest.mark.parametrize("phase", st.sc.PATHS)
def test_displaced_hydrogen(phase):
    # Regenerated values and digests agree. The offset is orthogonal to the line.
    # It leaves progress unchanged, yet moves a site off the prescribed segment.
    line, _, records, pairs = series(phase, changed=18)
    with pytest.raises(ValueError, match="Moved"):
        list(st.check_curve(ITEM, ROTOR, line, records, phase, pairs))


def test_parquet_slices():
    line, _, records, pairs = series("bent")
    table = g.array_table(pairs)
    assert table.schema == g.STATES

    def batches(name, phase, *, offset, take, batch_size):
        assert name == "states" and phase == "bent"
        yield from table.slice(offset, take).to_batches(max_chunksize=batch_size)

    db = SimpleNamespace(batches=batches)
    sub = list(st.stored(db, dict(ITEM, first_path=31), "bent", 13))
    assert len(sub) == 13
    assert all(np.array_equal(data, pairs[i][1]) for i, (_, data) in enumerate(sub, 31))
    full = list(st.stored(db, ITEM, "bent", 65))
    assert len(list(st.check_curve(ITEM, ROTOR, line, records, "bent", full))) == 65
    with pytest.raises(ValueError, match="Missing state"):
        list(st.check_curve(ITEM, ROTOR, line, records, "bent", full[:-1]))
    with pytest.raises(ValueError, match="Trailing state"):
        list(st.check_curve(ITEM, ROTOR, line, records, "bent", full + full[:1]))
    full[20][1][1, 3] = 0.125
    with pytest.raises(ValueError, match="atom state"):
        list(st.check_curve(ITEM, ROTOR, line, records, "bent", full))
    with pytest.raises(ValueError, match="Unknown"):
        list(st.stored(db, ITEM, "different", 1))
    with pytest.raises(ValueError, match="Empty"):
        g.array_table([])
