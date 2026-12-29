"""Descriptive paired comparisons on reproducible synthetic decisions."""

from __future__ import annotations

import pytest

from atompile import practice_compare as c

a, s = c.a, c.s


def trial(row, index):
    event = row["event"]
    q = dict(id=row["id"], event=event, rule=0)
    choices = []
    for i in range(6):
        opt = dict(action=i)
        if event in s.OPTIMIZE:
            ok = i in (1, 4)
            rank = ([-500.0 + i] if event == "output" else [5.0 + i]) if ok else None
            opt.update(
                qualified=ok,
                none=i == 0,
                rank=rank,
                mass_mDa=5000 + 1000 * i,
                floor_pN_nm=500.0 - i,
                minimum_power_nW=7.0,
                peak_input_eV=35.0,
                diameter_A=5.0 + i,
            )
        elif event in s.GAMES:
            opt.update(passed=[int(i == 1)] * 8, installed=i, installed_machine=i)
            if event == "repair":
                q.update(draft=[0] * 4 + [1] * 4)
        else:
            q["truth"] = index % 6
        choices.append(opt)
    return dict(q, choices=choices)


@pytest.fixture(scope="module")
def rehearsal():
    rows = a.questions()
    items = [trial(q, i) for i, q in enumerate(rows[:384])]
    s.validate(dict(version=s.VERSION, receipt=s.RECEIPT, items=items))
    # Frozen and supervised always A. Direct players always B, even after relabelling.
    # Self-play players always choose physical B (display E after relabelling).
    scores = {}
    for policy in a.POLICIES:
        group = []
        for row in rows:
            col = 0
            if policy.endswith("-direct"):
                col = 1
            if policy.endswith("-league"):
                col = 1 if row["view"] == "original" else 4
            group.append([float(i == col) for i in range(6)])
        scores[policy] = group
    data = dict(ids=[[q["view"], q["id"]] for q in rows], scores=scores)
    report, files = c.compare(items, rows, data)
    return report, files, items


def test_paired(rehearsal):
    report, files, items = rehearsal
    assert len(report["scores"]) == 28
    assert len(report["paired"]) == 19 and len(report["pooled"]) == 10
    assert set(report["controls"]) == set(s.BASELINES)
    assert [len(buf.splitlines()) for buf in files] == [384, 288]
    assert s.evaluate(items, *(buf.splitlines() for buf in files)) == report["scores"][c.PLAYER]
    assert report["example"]["player"] == "sectors.2731503-league"
    assert (
        report["controls"]["first"]["original"]["mount"]
        == report["scores"]["base"]["original"]["mount"]
    )
    for family in a.FAMILIES:
        diff = report["paired"][family + ".league-supervised"]
        assert diff["original"]["repair"] == dict(higher=144, tied=0, lower=0, delta=1.0, n=144)
        assert diff["original"]["forecast"] == dict(higher=48, tied=192, lower=48, delta=0.0, n=288)
        assert "forecast" not in diff["rotated"]
        assert report["paired"][family + ".league-direct"]["original"]["diameter"]["tied"] == 144
        assert report["paired"][family + ".league-direct"]["rotated"]["diameter"]["higher"] == 144


def test_pooled(rehearsal):
    report, _, _ = rehearsal
    for family in a.FAMILIES:
        follow = report["pooled"][family + ".league"]
        fixed = report["pooled"][family + ".direct"]
        for e in s.EVENTS:
            if e == "forecast":
                continue
            assert follow["consistency"][e]["same_action_rate"] == 1
            assert fixed["consistency"][e]["same_action_rate"] == 0
            assert follow["rotated"][e]["letters"] == [0, 0, 0, 0, 144, 0]
        assert follow["original"]["light"]["mean_on_qualified"]["mass_Da"] == 6
        assert fixed["rotated"]["output"]["mean_on_qualified"]["primary_regret"] == 3
        assert follow["original"]["forecast"]["accuracy"] == pytest.approx(1 / 6)
        assert report["pooled"]["base"]["original"]["light"]["mean_on_qualified"]["mass_Da"] is None
        counts = follow["forecast_table"]
        assert counts["confusion"] == [[0, 48, 0, 0, 0, 0]] * 6
        assert sum(h["n"] for h in counts["calibration"]) == 288
        assert counts["calibration"][0]["pass_rate"] == pytest.approx(1 / 6)
        assert counts["calibration"][-1]["mean_probability"] is None


def test_weight_by_number_qualified(rehearsal):
    _, _, items = rehearsal
    selected = [q for q in items if q["event"] == "light"][:2]

    def choices(x, y):
        return {view: {selected[0]["id"]: (x, 0), selected[1]["id"]: (y, 0)} for view in s.ORDERS}

    first, second, third = choices(4, 4), choices(0, 1), choices(0, 0)
    record = c.collect(selected, [first, second, third])["original"]["light"]
    assert record["qualified"] == 3 and record["cases"] == 6
    assert record["mean_on_qualified"]["mass_Da"] == 8
    diff = c.changes(selected, [first, second], [second, third])
    assert diff["original"]["light"]["delta"] == 0.0
    with pytest.raises(ValueError):
        c.changes(selected, [first, second], [third])
