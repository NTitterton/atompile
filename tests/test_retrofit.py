from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import parts, retrofit, transfer
from nanollm.gears import retrofit_policy as policy
from nanollm.gears import retrofit_study as lab

CFG = transfer.read(Path("configs/retrofit.json"))


def test_edits_rank_marginal_products_and_break_ties_by_code():
    fields = [dict(logp=[-2, -1]), dict(logp=[-1, -3, -2]), dict(logp=[float("nan")])]
    menus = ((1, 7), (0, 9, 57))
    assert policy.top_edits(fields, menus, 4) == [[7, 0], [1, 0], [7, 57], [1, 57]]
    with pytest.raises(ValueError, match="budget"):
        policy.top_edits(fields, menus, 7)
    with pytest.raises(ValueError, match="Nonfinite"):
        policy.top_edits([*fields[:1], dict(logp=[-1, float("nan"), -2])], menus, 4)


def test_matched_reassignment_and_sampling():
    pairs = ("S8-H16", "S16-S32", "H16-S16") * 4
    rows = [dict(id=str(i), brief=dict(mesh=pair)) for i, pair in enumerate(pairs)]
    for k in lab.ANCHORS:
        p = lab.derangement(CFG, rows, k)
        assert sorted(p) == list(range(len(rows)))
        assert all(i != j and pairs[i] == pairs[j] for i, j in enumerate(p))
        assert p == lab.derangement(CFG, rows, k)
        a = lab.uniform(CFG, rows[0], k, ([0, 1], retrofit.LARGE_MENU))
        assert len(set(map(tuple, a))) == CFG["budget"]
        assert all(x in [0, 1] and y in retrofit.LARGE_MENU for x, y in a)


def test_short_worst_case_picks_and_reports_every_policy():
    signals = [[j, j] for j in range(8)]
    recipe = dict(
        config=CFG,
        arms={
            k: [dict(move="001", uniform=signals, shuffled=1 - i) for i in range(2)]
            for k in lab.ANCHORS
        },
    )
    ranked = {k: [signals[::-1], signals] for k in lab.ANCHORS}
    observations = {}
    for i, m, p in lab.inputs(recipe, ranked):
        f = 0.5 if p[0] in (3, 4) else 0.4
        observations[i, m, p] = {
            str(j): dict(utility=f, admissible=True, delivery_fraction=f) for j in range(36)
        }
    observations[0, "001", (3, 3)]["9"].update(utility=-1, admissible=False)
    results, tasks = policy.select(recipe, ranked, observations)
    first, second = results["self_play"]
    assert {k for k in first} == set(CFG["policies"])
    assert first["uniform_8"]["cuts"] == [4, 4]
    assert second["uniform_8"]["cuts"] == [3, 3]
    assert second["shuffled_8"]["cuts"] == [4, 4]
    assert first["model"]["cuts"] == [7, 7]
    assert len(tasks) == len(set(tasks))
    assert set(tasks).issubset(observations)


def test_control_checks_detect_different_status_and_scenario_order():
    values = {str(i): dict(utility=-1, admissible=False) for i in range(36)}
    values = {str(retrofit.CENTER): values[str(retrofit.CENTER)], **values}
    expected = dict(short_nominal_pass=False, short_all_pass=False, short_utility=-1)
    row = dict(selected=dict(test=expected))
    retrofit.verify_stock(row, "test", values)
    with pytest.raises(ValueError, match="Uncut"):
        retrofit.verify_stock(row, "test", dict(reversed(list(values.items()))))
    values["0"].update(utility=1)
    with pytest.raises(ValueError, match="Uncut"):
        retrofit.verify_stock(row, "test", values)


@pytest.mark.skipif(not parts.REFERENCE.is_file(), reason="Need Moore CAD archive")
def test_repeated_s32_rows_and_legal_cuts():
    m = retrofit.variants("S32")
    assert tuple(m) == retrofit.LARGE_MENU
    assert len(m[57].part.atoms) == 63054
    assert len(m[0].part.atoms) == 63886
    assert max(v.checks["center_change_angstrom"] for v in m.values()) < 0.01
    assert all(v.checks["deleted_carbons"] % 32 == 0 for v in m.values())
    assert list(map(len, retrofit.choices("H16-S16"))) == [44, 44]
    with pytest.raises(ValueError, match="Unknown"):
        retrofit.mesh("S16-S32", [0, 11])


@pytest.mark.skipif(not parts.REFERENCE.is_file(), reason="Need Moore CAD archive")
def test_reconstruct_every_held_out_condition():
    spec = transfer.MovingBrief("H16-S16", 3, 3, 2, 1, -810, 54, 12, "delivery")
    entries = list(retrofit.short_cases(spec, "241"))
    assert len(entries) == 36 and entries[0][0] == str(retrofit.CENTER)
    assert Counter(case["load_pn_nm"] for _, case, _ in entries) == {-810: 18, -1820: 18}
    assert Counter(case["pitch_ps"] for _, case, _ in entries) == {18: 18, 54: 18}
    assert np.allclose(sorted({c["span_delta"] for _, c, _ in entries}), [-0.25, 0, 0.25])
    assert {c["axial_delta"] for _, c, _ in entries} == {-1, 0, 1}
