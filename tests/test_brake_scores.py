"""Check the physical units, the intersection and the public representation separately."""

import base64
import hashlib
import math

import numpy as np
import pytest

from atompile import brake_scores as b


def trials():
    # One unseated launch at each setting. Others coast one turn plus the speed ramp.
    raw = np.zeros((5, 128, 16), dtype="<f8")
    for i in range(5):
        for j in range(128):
            if j == i:
                continue
            advance = 2 * math.pi + (math.pi / 16 if j % 8 in (2, 3) else 0.0)
            raw[i, j] = [
                1,
                0,
                1,
                1,
                1,
                0.12,
                1,
                4,
                50,
                0,
                0.8,
                25 * 160.2176634 / advance,
                40,
                40,
                50,
                0,
            ]
    return raw


def test_one_failure_vetoes_a_start():
    raw = trials()
    row = b.receiver(raw)
    assert row.trace == hashlib.sha256(raw.tobytes()).hexdigest()
    assert row.masks == tuple(b.ALL ^ 1 << j for j in range(5))
    assert row.robust == b.ALL ^ 31
    assert row.rewards().tolist() == 5 * [0] + 123 * [500_000]
    assert row.totals() == [1_500_000] + 15 * [4_000_000]
    assert row.summary() == dict(survived=[127] * 5, robust=123, credit=61_500_000, score=123 / 256)
    assert b.common(row, 1 << 7) == dict(
        supply_u_eV=250000000,
        work_u_eV=200000000,
        uniform_u_eV=125000000,
        work_fraction=0.8,
        uniform_fraction=0.5,
    )
    assert b.common(row, 0) is None
    with pytest.raises(ValueError):
        b.common(row, 1)
    assert b.dual(row, row)["score"] == 123 / 256
    with pytest.raises(ValueError):
        row.sums[0, 0] = 2


def test_zero_credit_and_equal_average_over_brakes():
    row = b.receiver(np.zeros_like(trials()))
    assert row.sums.shape == (0, 3) and row.robust == 0
    assert b.Result.unpack(row.pack()).summary()["credit"] == 0
    values = np.zeros((5, 128, 3), np.float64)
    values[0, 127] = [48, 34, 32]
    values[1:, 127] = [2, 1, 1]
    trial = b.from_measures([1 << 127] * 5, values, "f" * 64)
    assert trial.rewards().tolist() == [0] * 127 + [642857]
    assert b.paired(row, trial) == dict(
        successful=0, gain=1, loss=0, neither=127, first=None, second=None
    )
    assert b.dual(trial, row)["credit"] == 0
    assert b.fraction(np.array([1, 2, 1000001]), np.array([128, 128, 1000000])).tolist() == [
        7813,
        15625,
        1000000,
    ]


def test_populations():
    x, y = "1" * 16, "2" * 16
    one = b.receiver(trials())
    none = b.receiver(np.zeros_like(trials()))
    data = [[x, one.pack()], [y, none.pack()]]
    rows = b.population([x, y], data)
    assert rows[x].pack() == one.pack()
    result = b.summary(rows)
    assert result["launches"] == 1280
    assert result["passes"] == [127] * 5
    assert result["by_score"]["word"] == result["by_count"]["word"] == x
    for order in ([x, x], [y, x], [x]):
        with pytest.raises(ValueError):
            b.population(order, data)


def test_noncanonical_or_impossible():
    masks, encoded, trace = b.receiver(trials()).pack()
    for row in [
        [masks, encoded, "z" * 64],
        [masks[1:], encoded, trace],
        [masks, "", trace],
        [masks, base64.b64encode(bytes(123 * 12)).decode(), trace],
        [[masks[0].upper(), *masks[1:]], encoded, trace],
        [masks, encoded + "+", trace],
        [[("f" * 32)] * 5, encoded, trace],
    ]:
        with pytest.raises(ValueError):
            b.Result.unpack(row)
    for masks in ([1, 2], [False] * 5, [1 << 128] * 5, [-1] * 5):
        with pytest.raises(ValueError):
            b.combined(masks)
    for row in ([0, 0, 0], [1, 4, 2], [20, 10, -1], [10, 4, 5], [2, 2**62, 1]):
        with pytest.raises(ValueError):
            b.Result((1,) * 5, np.array([row]), trace)
    for which in [float("nan"), float("inf"), 0.0, -5.0, 100.0]:
        raw = trials()
        raw[2, 9, 11] = which * 160.2176634
        with pytest.raises(ValueError):
            b.receiver(raw)
    with pytest.raises(ValueError):
        b.receiver(trials().astype(np.float32))


def test_direct_uses_one_success_per_brake_and_the_same_starts():
    records = {}
    for k in b.loads.CODE:
        records[k] = dict(ok=True, supply_eV=50.0, work_eV=40.0, uniform_eV=25.0)
    panel = b.loads.PANELS[1]
    data = [{panel: dict(records)} for _ in range(5)]
    for i in range(5):
        data[i][panel][b.loads.CODE[i]] = dict(ok=False)
    initial = b.receiver(trials())
    assert b.direct(data, panel).pack()[:2] == initial.pack()[:2]
    del data[0][panel][b.loads.CODE[3]]
    with pytest.raises(ValueError):
        b.direct(data, panel)
