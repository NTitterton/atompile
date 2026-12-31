import copy
import json
from itertools import product

import pytest

from atompile import common_drive as a
from atompile.fetch import digest
from scripts.workshop import common_drive as run


def success(value=32.0):
    return dict(
        ok=True,
        first=True,
        work_eV=value,
        uniform_eV=value * 0.96,
        torque_pN_nm=980.0,
        supply_eV=value + 1.0,
        rejected=[],
        first_failure=None,
        steps=422,
        controller_steps=100,
    )


def fail():
    return dict(
        success(),
        ok=False,
        first_failure=3,
        rejected=["phase", "support"],
        supply_eV=None,
        torque_pN_nm=None,
    )


def test_registered():
    cfg = json.loads(run.CONFIG.read_bytes())
    a.validate(cfg)
    assert digest(run.CONFIG) == a.PIN
    assert cfg["followers"]["intact"]["atoms"] + cfg["driver"]["atoms"] == 16400
    assert len(a.MOUNTS) == len(set(a.MOUNTS)) == 39
    assert set(a.ODD).isdisjoint(a.EVEN)
    assert sorted((*a.ODD, *a.EVEN)) == list(range(16))
    for key in (
        "order",
        "require_full_robust",
        "profiles",
        "primary",
        "test",
        "supply_eV_per_window",
    ):
        with pytest.raises(ValueError):
            a.validate(dict(cfg, **{key: []}))


def test_valve_and_compute_budget():
    for i, (stage, selection) in enumerate(
        zip(a.STAGES, [None, dict.fromkeys(a.NAMES, 7)], strict=True)
    ):
        order = a.layout(stage, selection)
        assert len(order) * 2 == a.CASES[i] and len(set(order)) == len(order)
        steps = extra = 0
        for n, k, _, s in order:
            _, _, mode, windows = a.location(n, k, selection)
            per_ps = 200 if s == "5fs" else 800
            steps += per_ps * 672 * windows * 2
            if mode == "every2":
                extra += per_ps * 84 * 2
        assert (steps, extra) == (a.LIMITS[i], a.EXTRA[i])
    for bad in (None, {}, dict.fromkeys(a.NAMES, True), dict.fromkeys(a.NAMES, 39)):
        with pytest.raises(ValueError):
            a.layout("confirm", bad)
    with pytest.raises(ValueError):
        a.layout("calibrate", dict.fromkeys(a.NAMES, 0))


def test_choose_without_test_or_other_drawings():
    n = a.TARGET
    data = {(*key, d): success() for key, d in product(a.layout("calibrate"), a.DIRECTIONS)}
    expected = a.MOUNTS.index(a.REFERENCE)
    assert a.select(data)["selection"] == dict.fromkeys(a.NAMES, expected)
    data[n, 1, 0, a.STEPS[0], a.DIRECTIONS[1]] = success(35.0)
    choice = a.select(data)["selection"]
    assert choice[n] == 1 and choice[a.REGULAR] == expected
    data[n, 1, 2, a.STEPS[0], a.DIRECTIONS[0]] = fail()
    assert a.select(data)["selection"][n] == expected
    # All placements tie on count. The first has paired successes despite lower work.
    for k in list(data):
        if k[0] != n:
            continue
        _, i, j, _, d = k
        reject = (j == 0) if i == 0 else (j, d) in ((0, a.DIRECTIONS[0]), (2, a.DIRECTIONS[1]))
        data[k] = fail() if reject else success(21.0 if i == 0 else 22.0)
    rank = a.select(data)["rankings"][n][0]
    assert (rank["index"], rank["passing"], rank["two_way"], rank["work_eV"]) == (0, 14, 7, 294.0)
    data[n, 0, 1, a.STEPS[0], a.DIRECTIONS[0]] = success(50.0)
    with pytest.raises(ValueError):
        a.select(data)


def test_aggregate_uses_lower_work_before_average_and_excludes_one_sided_passes():
    panel = {
        ("chosen", j, d): dict(zip(a.STEPS, (success(), success()), strict=True))
        for j, d in product([1, 3], a.DIRECTIONS)
    }
    side = list(panel)
    panel[side[0]][a.STEPS[0]] = success(24.0)
    panel[side[1]][a.STEPS[1]] = success(26.0)
    old = copy.deepcopy(panel)
    panel[side[2]][a.STEPS[0]] = fail()
    panel[side[3]] = dict.fromkeys(a.STEPS, fail())
    result = a.aggregate(panel, 100_000_000)
    assert result["passing"] == 2 and result["two_way"] == 1 and result["first"] == 4
    assert result["mean_eV"] == 12.5 and result["mean_eV_per_kDa"] == 0.125
    assert result["disagreements"] == [list(side[2])]
    assert result["failed_checks"] == {"phase": 2, "support": 2}
    assert result["first_miss_window"] == {"3": 2}
    assert result["accepted"]["mean_eV"] == 25.0
    diff = a.pair_delta(old, panel)
    assert diff["both"] == 2 and len(diff["only_first"]) == 2 and diff["only_second"] == []
    assert diff["mean_difference_on_common_passes"]["1.25fs"]["work_eV"] == 0.0
    del panel[side[1]][a.STEPS[0]]
    with pytest.raises(ValueError):
        a.aggregate(panel, 200_000_000)


def test_win_needs_complete_primary_and_robust_panels():
    selection = dict.fromkeys(a.NAMES, 1)
    data = {
        (*key, d): success() for key, d in product(a.layout("confirm", selection), a.DIRECTIONS)
    }
    mass = dict.fromkeys(a.NAMES, 140_000_000)
    assert a.compare(data, mass)["decision"] == dict(primary=False, robust=False)
    mass[a.TARGET] = 120_000_000
    result = a.compare(data, mass)
    assert result["decision"] == dict(primary=True, robust=True)
    assert result["effect_of_feedback"][a.BASE]["both"] == 32
    data[a.TARGET, "step", 1, a.STEPS[1], a.DIRECTIONS[0]] = fail()
    assert a.compare(data, mass)["decision"] == dict(primary=True, robust=True)
    data[a.TARGET, "plus", 0, a.STEPS[0], a.DIRECTIONS[1]] = fail()
    assert a.compare(data, mass)["decision"] == dict(primary=True, robust=False)
    data[a.TARGET, "chosen", 1, a.STEPS[1], a.DIRECTIONS[0]] = fail()
    result = a.compare(data, mass)
    assert result["decision"] == dict(primary=False, robust=False)
    assert (
        result["scores"]["primary"][a.TARGET]["mean_eV_per_kDa"]
        > result["scores"]["primary"][a.BASE]["mean_eV_per_kDa"]
    )
    assert result["scores"]["robust"][a.TARGET]["passing"] == 94


def test_no_common_success():
    pair = dict.fromkeys(a.STEPS, fail())
    rows = {("chosen", j, d): pair for j, d in product(a.ODD, a.DIRECTIONS)}
    panel = a.aggregate(rows, 120_000_000)
    assert panel["accepted"]["minimum_torque_pN_nm"] is None
    assert panel["mean_eV_per_kDa"] == 0.0
    assert a.pair_delta(rows, rows)["neither"] == 16
