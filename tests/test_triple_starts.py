"""Explicit ordering for 16 paired queries on 512 physical wheels."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

from atompile import triple_starts as m

q = m.queries


def plan():
    return json.loads(m.rules.PLAN.read_bytes())


def test_layout_and_prior_labels():
    known = q.examples()
    table = list(m.examples(known))
    assert m.history(table) == known and len(table) == 24
    for bad in (table[1:], table[::-1], [dict(table[0], passed=1), *table[1:]]):
        with pytest.raises(ValueError):
            m.history(bad)
    sha = json.loads(q.TOKEN.read_bytes())["prompts"]
    rows = m.presentations(plan(), known, sha)
    assert len(rows) == 768
    assert len({m.d.stamp(r) for r in rows}) == 768
    assert rows[0]["options"] == rows[1]["options"][::-1]
    assert rows[0]["drawings"] == rows[2]["drawings"]
    assert rows[0]["pass_digit"] != rows[2]["pass_digit"]
    assert {w[8:11] for w in rows[0]["drawings"]} == {c for c in q.TRIPLES if c[1] == "0"}
    assert set(r["mode"] for r in rows) == set(q.MODES)
    assert all(len(r["options"]) == 16 and "passed" not in r for r in rows)
    for mode in q.MODES:
        ids = Counter(
            (w, r["brake_pN_nm"]) for r in rows if r["mode"] == mode for w in r["drawings"]
        )
        assert len(ids) == 1536 and set(ids.values()) == {4}
    known["000"][0] = not known["000"][0]
    with pytest.raises(ValueError, match="support"):
        m.presentations(plan(), known, sha)


def test_prompt_order_and_no_loss():
    rng = np.random.default_rng(23)
    scores = {k: rng.normal(size=(768, 32)).astype(np.float32) for k in q.DESIGNERS}
    rows = list(m.digits(scores))
    assert len(rows) == 7680
    recovered = m.restore(rows)
    for i, data in recovered.items():
        for name, z in m.paired.unpack(data, q.DESIGNERS, q.N).items():
            assert z.tobytes() == scores[name][int(i) * q.N : int(i) * q.N + q.N].tobytes()
    head = rows[0]
    altered = [
        dict(head, player="other"),
        dict(head, prompt_id=False),
        dict(head, zero=[0] * 15),
        dict(head, one=[1 / 3] * 16),
        dict(head, one=[float("inf")] * 16),
    ]
    for r in altered:
        with pytest.raises(ValueError):
            m.restore([r])
    with pytest.raises(ValueError):
        m.restore(rows[:-1])


def test_launch_keys_and_wheel_positions():
    assert m.start() == dict(start=3, opening=0, drive="speed", condition="cold_reverse")
    p = plan()
    words = m.rules.names(p)
    order = list(m.schedule(words))
    assert len(set(order)) == 3072
    assert order[0] == (words[0], 3, 925, "5fs") and order[-1] == (words[-1], 3, 929.625, "1.25fs")
    outputs = {
        w: [dict(key=list(t), ok=t[-1] == "5fs" or w != words[0]) for t in m.rules.JOBS]
        for w in words
    }
    doc = dict(
        plan=p,
        choices={
            "panels": {
                player: {mode: dict(answers="10" * 768, totals=[44, -66] * 768) for mode in q.MODES}
                for player in q.VOTES
            }
        },
    )
    mixed = list(m.cases(doc, outputs))
    assert Counter(k for k, _ in mixed) == m.COUNT["grades"]
    assert [r["case_id"] for _, r in mixed] == list(range(1536))
    for k, v in mixed:
        i = v["case_id"]
        assert v["drawing"] == words[i // 3]
        assert v["background"] == i // 96
        assert v["brake_pN_nm"] == q.LOADS[i % 3]
        assert (k == "held") == (v["cuts"] not in q.SUPPORT)
        assert v["passed"] == (i >= 3)
        assert v["pass_5fs"] and v["pass_1_25fs"] == (i >= 3)
        assert v["rule_league"] == (i % 2 == 0)
        assert v["examples_fixed_margin"] == (44 if i % 2 == 0 else -66)
        assert v["prediction"] == m.rules.predict(v["cuts"], 2 + i % 3)


@pytest.mark.parametrize("func", [m.questions, m.decisions])
def test_reject_mixed_roles(func):
    with pytest.raises(ValueError):
        next(func(None, "all"))
