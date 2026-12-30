"""Keep the original decisions, every equal-mass trade and each reference state distinct."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import gear_recovery as m


@pytest.fixture(scope="module")
def inputs():
    docs, pins = {}, {}
    for key, name in m.PLANS.items():
        if key == "screen":
            continue
        file = Path("configs" if name.startswith("rules-") else "reports") / (
            name.removeprefix("rules-") + ".json"
        )
        if not file.exists():
            pytest.skip("Need the original proposals")
        raw = file.read_bytes()
        docs[key] = json.loads(raw)
        pins[key] = hashlib.sha256(raw).hexdigest()
    return docs, pins


def test_trials_expected(inputs):
    docs, pins = inputs
    m.check_inputs(docs, pins)
    assert m.counts(4)["loads"]["repaired"] == 96
    assert m.counts(7)["trials"]["repaired"] == 21
    for n in (3, 8, 5.0, True):
        with pytest.raises(ValueError):
            m.counts(n)
    levels, names, signature = m.assignment("screen", docs, pins)
    assert levels == ("high",) and len(names) == 88 and signature == pins["players"]
    assert set(names.values()) == {m.task.MASS}
    for group in ("prepared", "untreated"):
        levels, gears, _ = m.assignment(group, docs, pins)
        assert len(gears) == 4 and m.task.PARENT in gears and len(levels) == 3
    with pytest.raises(ValueError):
        m.assignment("service", docs, pins)


def test_votes(inputs):
    docs, _ = inputs
    rows = list(m.proposals(docs))
    assert [r["move"] for r in rows] == list(range(88))
    assert {r["move"] for r in rows if r["submitted"]} == {6, 51, 55, 63}
    assert {r["move"] for r in rows if r["reversed"]} == {41, 51, 55, 58, 64}
    assert rows[63]["submitted"] == ["direct", "league", "supervised"]
    assert all(len(r["cut"]) == len(r["fill"]) for r in rows)
    assert len(rows[63]["cut"]) == 8
    assert len({r["gear"] for r in rows}) == 88


def test_substitution(inputs):
    docs, pins = inputs
    for key in ("players", "prior", "original", "drawing"):
        alt = deepcopy(docs)
        if key == "players":
            alt[key]["primary"]["moves"]["league"] = 51
        elif key == "prior":
            alt["before"]["bodies"][m.task.PARENT]["levels"]["high"]["directions"]["04-"][
                "passed"
            ] = True
        elif key == "original":
            alt[key]["fit"] = "a" * 64
        else:
            alt[key]["children"][40]["carbon_sha256"] = "b" * 64
        with pytest.raises(ValueError):
            m.check_inputs(alt, pins)
    with pytest.raises(ValueError):
        m.check_inputs(docs, {**pins, "opposed": "b" * 64})


def test_only_the_original_pulse():
    entry = {"record": {}, "release": {"record": {}}}
    row = dict(zero={"record": {}}, level="high", magnitude=1265, loads={"04-": entry})
    assert [x[:3] for x in m.sequence("screen", row)] == [
        ("zero", "zero", None),
        ("04-", "load", "zero"),
        ("04-.off", "release", "04-"),
    ]
    entry["release"] = None
    assert len(list(m.sequence("screen", row))) == 2
    for bad in (
        dict(level="low"),
        dict(magnitude=-1265),
        dict(loads={"04+": entry}),
        dict(loads={"04-": entry, "04+": entry}),
    ):
        with pytest.raises(ValueError):
            list(m.sequence("screen", {**row, **bad}))


def test_assignments_follow_decisions(inputs):
    docs, pins = inputs
    docs = {**docs, "screen": {"finalists": [6, 51, 55, 63]}}
    keys = {**pins, "screen": "c" * 64}
    levels, gears, pin = m.assignment("repaired", docs, keys)
    assert tuple(levels) == m.service.LEVELS and len(gears) == 4 and pin == keys["screen"]
    assert gears[m.score.name(docs["drawing"], 63)] == m.task.MASS
