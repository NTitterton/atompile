"""Inspect only the recorded inputs. No new practice answers are needed."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

import pytest

from nanollm.workshop import practice_briefs as b

PIN = "0cae5470beff5c361b679e22690029a0821515550eeaf90b87eb4cc10cff2985"


@pytest.fixture(scope="module")
def cases():
    return b.recover(PIN)


def test_inventory(cases):
    assert len(cases) == 384
    original = b.public(cases)
    other = b.public(cases, True)
    assert len(other) == 288 and len({q["prompt"] for q in original + other}) == 672
    assert all(set(r) == {"id", "event", "prompt", "view"} for r in original)
    assert b.printed(cases) == b.QUESTIONS.read_bytes()
    assert b.printed(cases, True) == b.SHIFTED.read_bytes()
    assert all(r["event"] != "forecast" for r in other)
    bad = deepcopy(cases)
    bad[0]["id"] = bad[1]["id"]
    with pytest.raises(ValueError):
        b.check(bad)
    with pytest.raises(ValueError):
        b.recover("0" * 64)


def test_rotated(cases):
    for case in cases:
        first = b.question(case)
        if case["event"] == "forecast":
            with pytest.raises(ValueError):
                b.question(case, True)
            continue
        second = b.question(case, True)
        assert first["prompt"] == case["text"]
        assert first == b.question(dict(case, text=second["prompt"]), True) | {"view": "original"}
        one = first["prompt"].splitlines()
        two = second["prompt"].splitlines()
        for a, z in zip(one, two, strict=True):
            if len(a) > 1 and a[0] in b.LETTERS and a[1] == " ":
                assert a[:2] == z[:2] and b.LETTERS[(b.LETTERS.index(a[0]) + 3) % 6] + a[1:] in two
            else:
                assert a == z


def test_mass(cases):
    d = b.report("five-loads-plan")["drawings"]
    output = [q for q in cases if q["event"] == "output"]
    assert set(Counter((r["data"]["service"], r["data"]["budget"]) for r in output).values()) == {8}
    for q in output:
        options = [v for v in q["options"] if v]
        assert len({v["body"] for v in options}) == 5
        assert {v["load"] for v in options} == {650, 787.5, 925, 1062.5, 1200}
        assert all(d[v["body"]]["within_envelope"] for v in options)
    for k in b.STOCK:
        assert Counter(q["options"].index(None) for q in cases if q["event"] == k) == dict.fromkeys(
            range(6), 8
        )


def test_cycle_membership(cases):
    known = b.known_measurements()
    assert len(known) == 23
    assert sum(b.static_pass(q) for q in known.values()) >= 5
    for q in cases:
        if q["event"] == "light":
            for v in q["options"]:
                if v is not None:
                    assert v == dict(known[v["body"]], body=v["body"])
        if q["event"] == "diameter":
            opts = [v for v in q["options"] if v]
            assert sum(v["mask"] == 963 for v in opts) == 1
            assert len({v["diameter_A"] for v in opts}) == 2
            assert len({v["mask"] for v in opts}) == 5
            for v in opts:
                assert known[v["body"].split(".")[1]] == v["previous"]
                assert set(v) == {"body", "previous", "mass_mDa", "mask", "diameter_A"}


def test_launch_balance(cases):
    rows = [q["data"] for q in cases if q["event"] == "forecast"]
    assert len({(q["body"], q["tooth"]) for q in rows}) == 96
    assert set(Counter((q["drive"], q["start"]) for q in rows).values()) == {12}
    assert set(Counter(q["load"] for q in rows).values()) == {19, 20}
    assert b.encode(list(b.exchanges())) == b.encode(cases[-48:])
