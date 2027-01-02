"""No target leakage through the four historical anchors per background and setting."""

from __future__ import annotations

import json
import runpy
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from atompile import tooth_grades as q
from atompile import tooth_thresholds as m


def test_indexing():
    all_held = []
    for triple in m.f.PANELS:
        a, b = m.indices(*triple)
        all_held.extend(b)
        assert len(set(a + b)) == 16
        assert not set(a).intersection(m.HELD)
        assert {m.f.CODES[i // 3 % 32][1] for i in a + b} == {triple[2]}
    assert sorted(all_held) == m.HELD and len(all_held) == 1152
    with pytest.raises(ValueError):
        m.expand("1" * 1536)


def test_thresholds():
    z = [-2912, -76, -3, 90000000001]
    for bits in product((False, True), repeat=4):
        if not 0 < sum(bits) < 4:
            with pytest.raises(ValueError):
                m.fit(z, bits)
            continue
        model = m.fit(z, bits)
        high, low = (
            Fraction(sum(a for a, b in zip(z, bits, strict=True) if b == k), bits.count(k))
            for k in (True, False)
        )
        for x in z + [0, 1]:
            got = m.vote(model, x)
            assert got["offset"] == (x > (high + low) / 2)
            assert got["original"] == (x > 0)
            assert got["nearest"] == (abs(x - high) < abs(x - low))
            assert got["majority"] == (bits.count(True) > 2)
    for labels in ((True, False, 1, 1), (), (1, 1, 1, 0)):
        with pytest.raises(ValueError):
            m.fit(z, labels)


def test_direction_and_ties():
    tags = [False, True] * 2
    a = m.fit([3, -3] * 2, tags)
    assert m.vote(a, 1) == dict(original=True, offset=True, nearest=False, majority=False)
    assert not any(m.vote(a, 0).values())
    b = m.fit([4] * 4, tags)
    assert not m.vote(b, 5)["nearest"] and m.vote(b, 5)["offset"]
    assert not m.vote(b, 4)["offset"]
    with pytest.raises(ValueError):
        m.vote(b, 1.25)


def test_only_this_group_sets_the_threshold():
    history = q.examples()
    totals = [-2] * m.f.N
    panel = dict(answers="0" * m.f.N, totals=totals)
    x = m.align(panel, history)
    known, held = m.indices(0, 0, "0")
    totals[held[1]] = -4
    y = m.align(panel, history)
    assert x["groups"] == y["groups"]
    totals[known[0]] = -7
    z = m.align(panel, history)
    assert x["groups"][1:] == z["groups"][1:]
    assert x["groups"][0] != z["groups"][0]
    assert z["changes"]["offset"] in range(11, 13)
    with pytest.raises(ValueError):
        m.align(dict(panel, answers="1" * m.f.N), history)


def test_stratified_ranks():
    n = m.f.N
    y = "10" * (n // 2)
    z = [int(i) for i in y]
    a = m.rank(y, z)
    assert a["higher"] == a["pairs"] > 0 and a["fraction"] == 1
    assert m.rank(y, [-i for i in z])["fraction"] == 0
    ties = m.rank(y, [10000 * (i // 96) + i % 3 for i in range(n)])
    assert ties["tied"] == ties["pairs"] and ties["fraction"] == 0.5
    empty = m.rank("0" * n, z)
    assert empty["empty"] == 96 and empty["fraction"] is None


def test_filed_scores():
    picks = Path("reports/tooth-thresholds.json")
    if not picks.exists():
        pytest.skip("Awaiting adjusted votes")
    record = json.loads(picks.read_bytes())
    report = json.loads(q.READOUT.read_bytes())
    history = q.examples()
    answers = m.answers(report, history)
    assert history == record["history"] and answers == record["answers"]
    for doc in answers.values():
        for group in doc.values():
            for seq in group["answers"].values():
                assert len(seq) == len(m.HELD) and set(seq) <= {"0", "1"}
            assert len(group["groups"]) == 96 and group["changes"]["original"] == 0
            assert group["answers"]["majority"] == doc["base"]["answers"]["majority"]
    simulated = "001110" * 256
    scores = m.evaluate(simulated, report, answers)
    assert scores["primary"]["cases"] == len(m.HELD)
    for mode in m.f.MODES:
        for name in m.MODELS:
            x = scores["groups"][mode][name]
            for k in ("original", "offset"):
                pair = x["pairs"][k]["neighbor"]
                assert pair["net"] == x["held"][k]["correct"] - x["held"]["neighbor"]["correct"]


def test_filed_outcome():
    scores = Path("reports/tooth-threshold-grades.json")
    if not scores.exists():
        pytest.skip("Awaiting direct launches and original grades")
    record = json.loads(scores.read_bytes())
    older = json.loads(q.RESULT.read_bytes())
    assert record["reference"] == older["reference"]
    assert (
        record["primary"] == record["groups"]["examples"]["league"]["pairs"]["offset"]["original"]
    )
    for mode, t in record["groups"].items():
        for player, z in t.items():
            assert z["held"]["original"] == older["players"][mode][player]["held"]
            for k in z["pairs"]:
                for j, pair in z["pairs"][k].items():
                    assert (
                        pair["net"]
                        == pair["gain"] - pair["loss"]
                        == z["held"][k]["correct"] - z["held"][j]["correct"]
                    )
                    assert sum(pair["by_background"]) == pair["net"]


def test_cli_setup():
    if not q.READOUT.exists():
        pytest.skip("Awaiting the first forecast pass")
    setup = runpy.run_path("scripts/workshop/tooth_thresholds.py")["setup"]
    record, forecasts = setup()
    assert record["history"] == q.examples()
    assert forecasts["panels"]["base"]["examples"]["answers"]
    assert len(record["answers"]["examples"]["league"]["groups"]) == 96
