"""Balance, cost, tie rules and the order-invariance gate for pooled readings."""

import numpy as np
import pytest

from atompile import partner_choices as a
from atompile.fetch import digest


def test_complete_schedule():
    cfg = a.settings()
    assert cfg["assignments"] == a.COLS == 16 and a.ADDED == 4085760
    assert sum(len(a.group_indices(k)) for k in range(4)) == 28
    menus = a.layouts()
    assert menus[0] == a.s.orders("test", "shuffled")
    assert menus[-1] == a.s.orders("test", "mirrored")
    for slot in (0, 2, 15):
        for choices in zip(*menus, strict=True):
            assert len({x[0][slot] for x in choices}) == 16
            assert len({x[1][slot] for x in choices}) == 1
    assert [r[0][0][2] for r in menus[:4]] == [menus[0][0][0][k] for k in (2, 3, 0, 1)]


@pytest.mark.parametrize("mask", [1.2, False, -1, 16])
def test_invalid_assignment(mask):
    with pytest.raises(ValueError):
        a.assign(a.layouts()[0][0], mask)


def test_pool_in_physical_order():
    maps = np.array(a.layouts())[:, :7, 0, :]
    values = (maps == 5).astype(np.int64) * a.p.SCALE
    doc = a.pool(values, maps)
    assert doc["compared"]["disagreements"] == 0
    for n, v in doc["budgets"].items():
        assert v["winners"] == [[5] * 7] * (16 // int(n))
        assert v["ties"] == v["first_changed"] == 0


def test_opening_at_fixed_slot_changes_physical_cut():
    maps = np.array(a.layouts())[:, :7, 0, :]
    values = np.zeros_like(maps)
    values[:, :, 0] = a.p.SCALE
    doc = a.pool(values, maps)
    assert doc["compared"]["disagreements"] == 7 * 120
    assert doc["compared"]["distinct"][-1] == 7
    assert doc["budgets"]["1"]["winners"] == maps[:, :, 0].tolist()
    assert doc["budgets"]["16"]["winners"] == [[0] * 7]
    assert doc["budgets"]["16"]["ties"] == 7


def test_exact_tie():
    maps = np.array(a.layouts())[:, :8, 0, :]
    weights = np.full_like(maps, a.p.SCALE // 16)
    doc = a.pool(weights, maps)
    assert doc["budgets"]["1"]["winners"] == maps[:, :, 0].tolist()
    assert doc["budgets"]["1"]["first_changed"] == 15 * 8
    assert doc["budgets"]["2"]["winners"] == [[0] * 8] * 8
    assert doc["budgets"]["1"]["ties"] == 128


def test_random_value_check():
    rng = np.random.default_rng(1902)
    maps = np.array(a.layouts())[:, :32, 0, :]
    weights = rng.multinomial(a.p.SCALE, [1 / 16] * 16, size=(16, 32))
    actual = a.pool(weights, maps)
    for n in a.BUDGETS:
        for i, v in enumerate(actual["budgets"][str(n)]["winners"]):
            for j, choice in enumerate(v):
                row = np.zeros(16, dtype=np.int64)
                for k in range(n * i, n * (i + 1)):
                    row[maps[k, j]] += weights[k, j]
                assert row[choice] == row.max()
    winners = actual["budgets"]["1"]["winners"]
    expected = sum(
        int(x != y)
        for i, left in enumerate(winners)
        for right in winners[:i]
        for x, y in zip(left, right, strict=True)
    )
    assert actual["compared"]["disagreements"] == expected


def test_invalid_inputs():
    ids = np.array(a.layouts())[:, :1, 0, :]
    values = np.full_like(ids, a.p.SCALE // 16)
    for x, y in (
        (values, ids * 0),
        (values * 0, ids),
        (values, ids[:3]),
        (values.astype(float), ids),
    ):
        with pytest.raises(ValueError):
            a.pool(x, y)
    with pytest.raises(ValueError):
        a.counts(ids[0])
    with pytest.raises(ValueError):
        a.group_indices(-1)
    with pytest.raises(ValueError):
        a.group_indices(True)


def test_gate():
    def control(scores=291840, bits=0, primary=True, prefix=(True, True)):
        return dict(
            primary=primary,
            prefix_matches=list(prefix),
            reversal=dict(raw=dict(scores=scores, bit_changes=bits)),
        )

    a.require(control())
    for x in (
        control(bits=1),
        control(primary=False),
        control(prefix=(True, False)),
        control(scores=291839),
    ):
        with pytest.raises(ValueError):
            a.require(x)


def test_all_inputs():
    if not a.TOKENS.exists():
        pytest.skip("Waiting for the paired token record")
    doc = a.registered(digest(a.TOKENS))
    assert doc["markers"] == 122880 and doc["contexts"] == 7680
    groups = doc["groups"]
    groups[3]["maps"] = groups[4]["maps"]
    with pytest.raises(ValueError):
        a.inputs(groups)


def test_predictions():
    if not a.REPORT.exists() and not a.RAW.exists():
        pytest.skip("Conditional on intact reversal")
    doc = a.locked(digest(a.REPORT))
    assert doc["readouts"] == 4669440 and doc["shared"] == 583680
    assert doc["raw"] == digest(a.RAW)
