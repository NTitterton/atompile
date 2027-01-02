"""Check the single restored tooth and the full direct launch comparison."""

import pytest

from atompile import five_edits as g


def test_selection_and_starts():
    pins = g.settings()["sources"]
    scores = g.selection(pins)
    assert scores[g.FIVE]["robust"] == 82 and scores[g.SIX]["robust"] == 80
    assert g.indices(g.loads.mask({g.loads.CODE[i] for i in (0, 3, 127)})) == {0, 3, 127}
    for bad in ("1", "1" * 33, "1" * 31 + "-", -1):
        with pytest.raises(ValueError):
            g.indices(bad)
    jobs = g.jobs()
    assert len(jobs) == len(set(jobs)) == 1920 and jobs[0] == (g.FIVE, 0, 0, "5fs")
    assert jobs[-1] == (g.FIVE, 127, 4, "1fs")
    with pytest.raises(ValueError):
        g.band(dict.fromkeys(jobs[:-1]))
    with pytest.raises(ValueError):
        g.band(dict.fromkeys([*jobs, (g.SIX, *jobs[0][1:])]))


def test_follow_identities_across_unequal_sets():
    scored = g.follow(({2, 3}, {2, 6, 7}), ({3, 5}, {6, 9}), ({3}, {7, 9}))
    assert scored["gained"] == dict(also_ten=[6], also_fifteen=[7], all_three=[])
    assert scored["lost"] == dict(also_ten=[3], also_fifteen=[3], all_three=[3])
    assert scored["screen"]["common"] == 1 and not scored["fifteen"]["retained"]


def row(good, work):
    return dict(
        ok=good, uniform_eV=work, supply_eV=1, work_eV=0.8, mean_torque_pN_nm=640, power_nW=70
    )


def fixture():
    controls = {
        w: g.band({k: row(k[1] < n, 0.5) for k in g.jobs()}) for w, n in [(g.SIX, 82), (g.REF, 84)]
    }
    scores = {w: dict(mask="0" * 32) for w in g.WORDS}
    trials = {k: row(0 < k[1] < 84, 0.6) for k in g.jobs()}
    return scores, controls, trials


def test_larger_coverage_can_lose_a_specific_start():
    result = g.grade(*fixture())
    x = result["comparisons"]["parent"]
    assert result["primary"] and not result["secondary"]
    assert x["gained"] == [82, 83] and x["lost"] == [0]
    assert x["change"] == 1 and not x["starts"]["fifteen"]["retained"]
    assert x["earlier"]["both"]
    assert x["efficiency"]["1fs"] == pytest.approx(0.1)
    assert result["counts"][g.FIVE]["strict"] == 83


@pytest.mark.parametrize("failure", ["one load", "efficiency", "overlap"])
def test_a_failure_at_one_step_or_missing_shared_work_prevents_a_win(failure):
    scores, controls, values = fixture()
    if failure == "one load":
        values[g.FIVE, 1, 4, "1fs"]["ok"] = False
    elif failure == "efficiency":
        for (_, _, _, step), v in values.items():
            if step == "1fs":
                v["uniform_eV"] = 0.5
    else:
        for by_step in controls[g.SIX]:
            for item in by_step.values():
                for v in item.values():
                    v["ok"] = False
    doc = g.grade(scores, controls, values)
    assert not doc["primary"]
    if failure == "overlap":
        assert doc["comparisons"]["parent"]["efficiency"]["1fs"] is None
    else:
        assert doc["comparisons"]["parent"]["earlier"]["both"]


def test_missing_control_or_earlier_step_rejected():
    scores, controls, values = fixture()
    with pytest.raises(ValueError):
        g.grade(scores, {g.REF: controls[g.REF]}, values)
    del controls[g.REF][1]["1.25fs"]
    with pytest.raises(ValueError):
        g.grade(scores, controls, values)
