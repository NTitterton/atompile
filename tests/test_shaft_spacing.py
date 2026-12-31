"""Check calibration boundaries, exact tiebreaks and paired comparisons."""

import json
from itertools import product
from pathlib import Path

import pytest

from atompile import shaft_spacing as s
from atompile.fetch import digest


def test_protocol_and_split():
    rules = Path("configs/shaft-spacing.json")
    settings = json.loads(rules.read_bytes())
    assert digest(rules) == s.PIN
    s.validate(settings)
    assert all(digest(Path(k)) == v for k, v in settings["inputs"].items())
    for k, v in {
        "traversals": 1,
        "calibration_positions": list(range(8)),
        "test_positions": list(s.EVEN),
        "confirm_steps_fs": [5],
        "motor_pN_nm": 530,
    }.items():
        with pytest.raises(ValueError):
            s.validate({**settings, k: v})
    keys = s.tasks("calibrate")
    assert len(keys) == 320
    assert {(k[0], k[1], k[4]) for k in keys} == {(s.FIRST, x, "5fs") for x in s.EVEN}
    confirmed = s.tasks("confirm", dict(span_A=80.0, setting="nominal"))
    assert len(confirmed) == 128 and len(set(keys) & set(confirmed)) == 16
    for choice in (
        None,
        dict(span_A=79.1, setting="nominal"),
        dict(span_A=80.0, setting="unloaded"),
    ):
        with pytest.raises(ValueError):
            s.tasks("confirm", choice)


def example(ok=True):
    return dict(
        ok=ok,
        first=ok,
        complete=True,
        within_phase=ok,
        phase=0.24 if ok else 0.31,
        support=4.7,
        steps=403200,
        first_failure=None if ok else 1,
        reasons=[] if ok else ["phase"],
        supply_eV=131.5 if ok else None,
        work_eV=99.0 if ok else None,
    )


def test_order_includes_failures_and_favors_both_directions():
    cases = {
        (g, m): {k: example(False) for k in product(s.EVEN, s.base.COLD)}
        for g, m in product(s.SPANS, s.RULES)
    }
    assert s.select(cases)["winner"] == dict(span_A=81.5, setting="nominal")
    fwd, rev = s.base.COLD
    cases[81.5, "nominal"].update({(j, fwd): example() for j in [0, 2]})
    cases[78.5, "middle"].update({(0, d): example() for d in [fwd, rev]})
    selection = s.select(cases)
    assert selection["winner"] == dict(span_A=78.5, setting="middle")
    best = selection["ranking"][0]
    assert best["passes"] == 2 and best["both"] == [0] and best["attempts"] == 16
    assert best["failures"] == {"phase": 14} and best["mean_pass_supply_eV"] == 131.5
    cases[81.5, "nominal"][4, fwd] = example()
    assert s.select(cases)["winner"]["span_A"] == 81.5
    del cases[81.5, "nominal"][2, rev]
    with pytest.raises(ValueError):
        s.select(cases)
    del cases[81.5, "nominal"]
    with pytest.raises(ValueError):
        s.select(cases)


def test_all_ties_resolve_by_the_same_priorities():
    common = dict(passes=5, both=[2], first=8, within_phase=9, span_A=81.25, setting="nominal")
    for changes in [
        dict(passes=4, both=[0, 2]),
        dict(both=[], first=15),
        dict(first=7, within_phase=16),
        dict(within_phase=7, span_A=81.5),
        dict(span_A=81.0),
        dict(setting="middle"),
        dict(span_A=81.75),
    ]:
        assert s.rank(common) < s.rank({**common, **changes})


def test_three_continuous_windows():
    def piece(p):
        return dict(
            result=dict(
                status="completed",
                steps=134400,
                peak_phase_teeth=p,
                peak_reaction_nn=7.9,
                load_work_ev=40.0,
            )
        )

    good = dict(ok=True, rejected=[], supply_eV=44.0)
    row = dict(intervals=[piece(0.15), piece(0.30), piece(0.295)])
    a = s.assessment(row, [good] * 3)
    assert a["work_eV"] == 120 and a["supply_eV"] == 132 and a["within_phase"]
    row["intervals"][-1] = piece(0.301)
    bad = s.assessment(row, [good, good, dict(ok=False, rejected=["phase"])])
    assert bad["first"] and bad["first_failure"] == 3 and bad["work_eV"] is None
    assert not bad["within_phase"]
    missing = s.assessment(None, [dict(ok=False, rejected=["unseated"])])
    assert missing["steps"] == 0 and not missing["complete"] and not missing["ok"]
    with pytest.raises(ValueError):
        s.assessment(row, [good, good])


def test_odd_comparison_cannot_use_even_successes_or_drop_an_offset():
    choice = dict(setting="middle", span_A=79.5)
    data = {}
    for name, j, variant, gap, step, d in s.tasks("confirm", choice):
        for mode in s.labels("confirm", variant, choice):
            data.setdefault((name, variant, gap, step, mode), {})[j, d] = example()
    point = s.FIRST, "prepared", 79.5, "1.25fs"
    data[(*point, "middle")][1, s.base.COLD[0]] = example(False)
    data[(*point, "middle-plus")][3, s.base.COLD[0]] = example(False)
    data[(*point, "middle")][0, s.base.COLD[1]] = example(False)
    prior = json.loads(Path("reports/prepared-launch.json").read_bytes())["grades"]
    ans = s.comparison(data, choice, prior)
    assert ans["primary"]["before"] == 0
    assert ans["primary"]["after"] == 15 and not ans["all_odd"]
    odd = ans["gears"][s.FIRST]["odd"]
    assert odd["all_angles"] == 14 and odd["settings"]["middle"]["disagree"] == [
        (1, s.base.COLD[0])
    ]
    assert ans["gears"][s.OTHER]["all"]["all_angles"] == 32
    assert ans["gears"][s.FIRST]["all"]["all_angles"] == 29
    del data[(*point, "middle-minus")]
    with pytest.raises(ValueError):
        s.comparison(data, choice, prior)
