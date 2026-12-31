"""Public inspection questions and one precise tester move per proposal."""

import numpy as np
import pytest

from atompile import gear_inspections as m
from examples.benchmark import inspect_launches as example

WORD = m.refine.FIRST[0]


def outcome(passed=3, reserve=2):
    return m.s.Outcome(passed, reserve, "1" * 64)


def game():
    return m.Game(
        0, WORD, tuple([outcome(), outcome(7), outcome(4, 0), outcome(1, 0)] + [outcome()] * 45)
    )


@pytest.mark.parametrize("role", ["tester", "designer"])
def test_question(role):
    old = outcome(1 << 127 | 3, 1 << 127 | 1)
    body = m.question(role, 12, WORD, old)
    assert body["prompt"] == example.prompt(role, WORD, old.passed, old.reserve)
    assert body["id"] == example.ident(role, 12)
    assert "00  21000000" in body["prompt"] and "15  00000002" in body["prompt"]
    assert set(body) == {"id", "prompt"}


def test_outcomes():
    status = m.flags(3, 2)
    assert m.bits(status) == m.trits(3, 2) == "12" + "0" * 126
    assert np.array_equal(status, m.state(m.bits(status)))
    assert m.bits(m.state("0" * 128)) == "0" * 128
    for text in ("0" * 127, "x" * 128, "0" * 127 + "3", False, b"2" * 128):
        with pytest.raises(ValueError):
            m.state(text)
    for value in (np.full(128, 3, np.uint8), status.astype(float), status[1:], None):
        with pytest.raises(ValueError):
            m.bits(value)
    for passed, reserve in ((0, 0), (-1, 0), (1, 4), (1 << 128, 0), (True, 0)):
        with pytest.raises(ValueError):
            m.trits(passed, reserve)


def test_move_and_loss():
    draft = game()
    ok = draft.play(0, 0)
    assert ok["wins"] == 1 and not ok["caught"] and ok["net"] == 1
    assert ok["edited"] == m.g.edits(WORD)[1]
    loss = draft.play(1, 1)
    assert loss["wins"] == 0 and loss["recovered"] == 1 and loss["broken"] == 2 and loss["caught"]
    assert draft.play(2, 1)["caught"] and not draft.play(2, 0)["caught"]
    assert not draft.play(3, 1)["wins"]
    for j, k in (
        (48, 0),
        (0, -1),
        (-1, 0),
        (True, 1),
        (0, 2),
        (0, 128),
        (1, False),
        (0, np.int64(1)),
    ):
        with pytest.raises(ValueError):
            draft.play(j, k)


def test_archive_roles_and_sizes():
    sizes = m.sizes(400)
    assert sizes["training"] == {"train": 2560} and sizes["refinements"] == {"proposed": 3136}
    assert sizes["trials"] == {"test": 100352}
    assert sum(sizes["decisions"].values()) == 135168
    assert sum(sizes["predictions"].values()) == 77824
    for invalid in (195, 200.0, 201, 1200, True):
        with pytest.raises(ValueError):
            m.sizes(invalid)
    for x in (True, -1, 2048, 2.2):
        with pytest.raises(ValueError):
            m.index(x)
    with pytest.raises(ValueError):
        m.prompt("extras", WORD, 1, 1)


def test_play_from_tables(monkeypatch):
    monkeypatch.setattr(m, "N", 1)
    games = game()
    rows = list(m.trial_rows(0, WORD, games.panel))
    assert rows[0]["action"] == rows[0]["cut"] == rows[0]["tooth"] == -1
    source = {"trials": rows, "requests": [m.request(0, WORD, games.panel[0])]}
    monkeypatch.setattr(m.joined, "rows", lambda _, key, split: iter(source[key]))
    assert m.play(None, 0, 0, 1) == games.play(0, 1)
    assert m.ask(None)["passed"] == 2
    rows[-2], rows[-1] = rows[-1], rows[-2]
    with pytest.raises(ValueError):
        m.play(None, 0, 0, 1)
    rows.reverse()
    source["requests"][0]["passed"] = 1
    with pytest.raises(ValueError):
        m.ask(None)
