"""The first four drafts stay in order, including shared edits and missed start conditions."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from nanollm.workshop import neighbor_contacts as direct

grade = direct.grade
fine = grade.fine


def questions():
    words, _, _ = fine.m.panel.training()
    cases = []
    for word in words:
        edits = fine.g.edits(word)
        cases.append(
            dict(zip(("draft", *fine.METHODS), (word, edits[3], edits[3], edits[12]), strict=True))
        )
    return words, cases


def dummy(n, offset=0):
    def launch(j):
        good = (j - offset) % 128 < n
        return dict(
            ok=good,
            passed=good,
            blocked=False,
            supply_eV=13,
            mean_torque_pN_nm=920 + j,
            power_nW=0.25,
            status="done",
            rejected=[],
        )

    return {grade.motion.pilot.start(j): launch(j) for j in range(128)}


def test_order_and_deduplication():
    words, cases = questions()
    selected = grade.targets(cases, words)
    assert selected == cases[:4]
    names = fine.unique(selected)
    assert len(names) == 12
    assert direct.order(names, "measure") == direct.order(names, "repeat")[::-1]
    assert len(direct.order(names, "measure")) == 12 * 32
    with pytest.raises(ValueError):
        grade.targets(cases[::-1], words)
    with pytest.raises(ValueError):
        direct.order(names[:-6], "measure")
    with pytest.raises(ValueError):
        grade.validate([selected[0]] * 4)
    altered = deepcopy(selected)
    altered[2]["neighbors"] = altered[2]["draft"]
    with pytest.raises(ValueError):
        grade.validate(altered)


def test_report_reconciles_motor_counts():
    words, cases = questions()
    selected = grade.targets(cases, words)
    names = fine.unique(selected)
    data = {}
    for case in selected:
        for key, count, offset in zip(
            ("draft", *fine.METHODS), (102, 101, 101, 106), (0, 0, 0, 1), strict=True
        ):
            data[case[key]] = {"5fs": dummy(count), "1.25fs": dummy(count, offset)}
    guesses = {
        w: tuple(fine.s.Outcome((1 << 104) - 1, 0, "c" * 64) for _ in range(2)) for w in names
    }
    report = grade.report(selected, data, guesses)
    assert len(report["trials"]) == 4
    assert report["shifts"]["corrected-league"]["new_accepts"] == 4
    assert report["starts"]["changed"] == 8
    assert report["results"]["both"]["methods"]["corrected-league"]["mean"] == 3
    for trial in report["trials"]:
        assert trial["observed"]["both"]["initial"] == 102
        assert trial["observed"]["both"]["methods"]["table"]["change"] == -1
        assert trial["performance"]["corrected-league"]["both"]["change"] == 3
    del guesses[names[0]]
    with pytest.raises(ValueError):
        grade.report(selected, data, guesses)


def test_recheck_direct():
    if not direct.OUT.exists():
        pytest.skip("Awaiting direct integrations")
    doc = json.loads(direct.OUT.read_bytes())
    assert doc["choices"] == direct.digest(fine.m.panel.PICKS)
    assert doc["refinement"] == direct.digest(direct.fine.OUT)
    assert doc["recorded"] == doc["repeated"] == 256 * len(doc["names"])
    assert len(doc["trials"]) == 4
    direct.archive("check", None, doc["choices"], doc["refinement"], 10)
