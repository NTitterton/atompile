"""All answer mappings and aggregate comparison players."""

import copy

import numpy as np
import pytest

from atompile import shuffled_choices as c
from atompile.fetch import digest

s, d, p = c.study, c.d, c.p


def test_names_and_bound():
    assert len(set(c.PLAYERS)) == 37 and c.READOUTS == 1_704_960
    assert len(c.TEAMS) == 7 and c.PLAYERS[0] == "base"
    for arm in s.ARMS:
        for role in p.ROLES:
            assert sum(q.startswith(role + "-") and q.endswith("-" + arm) for q in c.PLAYERS) == 9
    for name, arm in (("other", "mixed"), ("base", "bad")):
        with pytest.raises(ValueError):
            c.key(name, arm)
    a = np.zeros((240, 32), dtype=np.float32)
    group = c.paired.pack(dict.fromkeys(c.PLAYERS, a), c.PLAYERS, 240)
    packed = d.encode({str(i): group for i in range(6)})
    assert c.paired.LIMIT < len(packed) < c.LIMIT


def test_map_winners(monkeypatch):
    def forecasts(logits):
        assert set(logits) == set(p.names())
        original = logits["designer-fixed-27010171"][0, 0] == 1

        def single(j):
            return [[int(k == j) * p.SCALE for k in range(16)]] * 480

        return {
            "designer": {
                "base": single(0),
                **dict.fromkeys(p.STAGES, single(1 if original else 2)),
            },
            "inspector": dict.fromkeys(p.STAGES, single(4 if original else 5)),
        }

    monkeypatch.setattr(c.baseline, "forecasts", forecasts)
    x = np.zeros((1440, 32), np.float32)
    source = {q: x + int(q.endswith("-original")) for q in c.PLAYERS}
    result = c.decide(source)
    for view in s.VIEWS:
        choices = result[view]
        maps = s.orders("test", view)
        assert set(choices) == set(p.ROLES)
        for i, role in enumerate(p.ROLES):
            assert set(choices[role]) == set(c.TEAMS)
            assert choices[role]["base"] == [pair[i][0] for pair in maps]
            for j, arm in enumerate(s.ARMS):
                assert choices[role][arm + "-league"] == [pair[i][1 + 3 * i + j] for pair in maps]
    source.pop("base")
    with pytest.raises(ValueError):
        c.decide(source)


def test_two_weight_sets():
    old = d.read(p.FIT, s.settings()["sources"][str(p.FIT)])
    mixed = copy.deepcopy(old)
    for row in mixed["run"]["seeds"].values():
        for phase in row.values():
            for role in p.ROLES:
                phase["adapters"][role] = d.stamp(phase["adapters"][role])
    assert len(c.expected({"mixed": mixed, "original": old})) == 36
    with pytest.raises(ValueError):
        c.expected(dict.fromkeys(s.ARMS, old))


def test_question_identity():
    if not s.TOKENS.exists():
        pytest.skip("Awaiting the input report")
    ticket = d.read(s.TOKENS, digest(s.TOKENS))
    old = d.read(p.FIT, s.settings()["sources"][str(p.FIT)])
    current = {
        **old,
        "plan": {
            **old["plan"],
            "questions": digest(s.PLAN),
            "protocol": s.PIN,
            "view": "shuffled",
            "reference": digest(p.FIT),
            "prompts": digest(s.TOKENS),
            "payoffs": ticket["payoffs"],
        },
        "version": s.VERSION,
        "physical_error": 0,
        "physical_gradient_error": 0,
    }
    assert len(c.validate(current, ticket)[0]) == 6
    for field in ["payoffs", "maps", "view", "index", "tokenizer"]:
        bad = copy.deepcopy(ticket)
        if field == "payoffs":
            bad[field] = "x"
        else:
            bad["groups"]["test"]["2"][field] = "x"
        current["plan"]["prompts"] = d.stamp(bad)
        with pytest.raises(ValueError):
            c.validate(current, bad)


def test_full_predictions():
    if not c.REPORT.exists():
        pytest.skip("Awaiting new readouts")
    document = c.locked(digest(c.REPORT))
    assert document["readouts"] == c.READOUTS and document["questions"] == 480
    assert document["plan"] == digest(s.PLAN)
    for view in document["choices"].values():
        for role in view.values():
            assert set(role) == set(c.TEAMS)
            assert all(len(v) == 480 and min(v) >= 0 and max(v) <= 15 for v in role.values())
