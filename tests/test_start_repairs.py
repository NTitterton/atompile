"""Public, solver-free questions, scoring, payoff and fidelity tests."""

import numpy as np
import pytest

from atompile import start_repairs as m


def outcome(launches):
    return m.s.Outcome(launches, 0, "1" * 64)


def example():
    rows = [outcome(3), outcome(7), outcome(5), outcome(1), outcome((1 << 127) | 14)]
    return m.Game("example", 0, "0" * 16, tuple(rows + [rows[0]] * 44))


def test_one_tooth():
    for w in ["0123" * 4, "3" * 16, "0" * 16]:
        for i, new in enumerate(m.g.edits(w)[1:]):
            j, d = m.g.action(w, i)
            assert m.edit(w, j, d) == m.replacement(w, new) == i
        for bad in [w, w[:-1], ("1203" * 4), w[1:] + "4"]:
            with pytest.raises(ValueError):
                m.replacement(w, bad)
        for pos, cut in [(5, int(w[5])), (16, 1), (True, 1), (8, False), (-1, 0), (2, 4)]:
            with pytest.raises(ValueError):
                m.edit(w, pos, cut)
    for i in [-1, True, 128]:
        with pytest.raises(ValueError):
            m.ask(None, "test", i)
    with pytest.raises(ValueError):
        m.submit(None, [False] * 128)
    with pytest.raises(ValueError):
        m.submit(None, [0] * 127)
    with pytest.raises(ValueError):
        m.evidence(sha256="0")


def test_response_and_pairing():
    q = example()
    assert set(q.task) == {"id", "draft", "prompt", "passed", "initial"}
    assert q.task["id"] == 640 and q.task["initial"] == 2
    assert q.target == 3
    assert q.play(0)["installed"] == "1" + "0" * 15
    assert q.play(1)["installed"] == q.play(2)["installed"] == q.draft
    assert not q.play(1)["accepted"] and q.play(2)["change"] == -1
    e = q.play(3)
    assert e["gain"] == 2 and e["lost_codes"] == [0] and e["gained_codes"] == [2, 3, 127]
    payoff = q.payoff()
    assert payoff.shape == (48, 8)
    assert payoff[3, 0] == 0.375 and payoff[3, 7] == 0.625 and payoff[3, 4] == 0.5
    assert np.all(payoff[1:3] == 0)
    for i in (True, -1, 48):
        with pytest.raises(ValueError):
            q.play(i)


def test_recompute_every_row():
    q = example()
    records = list(m.trials(640, q.draft, q.measurements))
    assert records[0]["action"] == -1 and records[0]["tooth"] == -1
    assert [r["action"] for r in records if r["teacher"]] == [q.target]
    assert m.recover(640, q.draft, records) == list(q.measurements)
    for bad in [records[1:], records[::-1], [*records, records[0]]]:
        with pytest.raises(ValueError):
            m.recover(640, q.draft, bad)
    for change in [dict(teacher=True), dict(cut=0), dict(by_type=[1] * 8), dict(reserve="1" * 32)]:
        with pytest.raises(ValueError):
            m.recover(640, q.draft, [records[0], dict(records[1], **change), *records[2:]])


def test_ballots():
    w = "0" * 16
    tester = m.c.TESTERS[0]
    note = dict(
        picks=dict(
            conditions={tester: [7]}, moves=dict(table=[1]), edited=dict(table=[m.g.edits(w)[2]])
        )
    )
    r = m.decision(w, 0, tester, note, [0.0] * 8)
    assert r["word"] is None and r["cut"] is None and r["choice"] == 7
    assert m.decision(w, 0, "table", note, None)["cut"] == 2
    for name, wrong in [(tester, None), (tester, [1.0] * 7), (tester, [np.inf] * 8), ("table", [])]:
        with pytest.raises(ValueError):
            m.decision(w, 0, name, note, wrong)
    with pytest.raises(ValueError):
        next(m.proposals(None, "train"))
    note["picks"]["conditions"][tester] = [8]
    with pytest.raises(ValueError):
        m.decision(w, 0, tester, note, [0.0] * 8)


def test_followup():
    w = "0" * 16
    v = m.g.edits(w)[1]
    cases = [dict(draft=w, ensemble=v, table=v)]
    labels = [[x, outcome(2).pack(), outcome(1).pack()] for x in [w, v]]
    rows = list(m.refinement_rows(cases, labels))
    assert len(rows) == 4 and all(x["id"] == 512 for x in rows)
    assert [x["panel"] for x in rows] == list(m.fine.PHASES[:2]) * 2
    assert rows[0]["draft"] and rows[2]["table"] and rows[2]["ensemble"]
    with pytest.raises(ValueError):
        list(m.refinement_rows(cases, labels[::-1]))
    for a, b in [(3, 287), (7, 380), (4, 257), (6, 388)]:
        with pytest.raises(ValueError):
            m.sizes(a, b)
    assert sum(m.sizes(5, 300)["trials"].values()) == 32144
