"""One-decision inference must match the full design and tester comparisons."""

import builtins
import json
from pathlib import Path

import numpy as np
import pytest

from atompile import start_actions as a

c = a.c


def test_inputs():
    w = "0123" * 4
    q = a.question(w, "8" + "0" * 30 + "5")
    assert q["initial"] == 3
    assert q == a.question(w, q["passed"])
    assert np.flatnonzero(q["passed"]).tolist() == [0, 2, 127]
    for broken in ["1", "f" * 31, [], [0] * 128, True, "A" * 32, "x" * 32]:
        with pytest.raises(ValueError):
            a.question(w, broken)
    for changed in [dict(prompt=""), dict(extra="answer"), dict(draft="1" * 16)]:
        with pytest.raises(ValueError):
            a.observed(dict(q, **changed))
    for policy, seed in [
        ("league", True),
        ("league", 1),
        ("base", a.SEEDS[0]),
        ("ensemble", 1),
        ("table", None),
    ]:
        with pytest.raises(ValueError):
            a.required(policy, seed)
    with pytest.raises(ValueError):
        a.reserved(None, "train", 0)


def test_complete_agreement():
    words = ["0123" * 4, "3" * 16, "0211011203313220", "0" * 16]
    z = np.random.default_rng(880513)
    scores = {k: z.normal(size=(len(words), c.raw.width(k))).astype(np.float32) for k in c.PLAYERS}
    # One exact tie in every player. Illegal repeated digits rank above all legal choices.
    for k, v in scores.items():
        v[0] = 0
        if k not in c.TESTERS:
            for j, w in enumerate(words):
                for i, d in enumerate(w):
                    v[j, 4 * i + int(d)] = 1000
    expected, _ = c.decode(words, scores)
    for j, w in enumerate(words):
        q = a.question(w, "f" * 32)
        for policy in a.POLICIES:
            for seed in a.SEEDS if policy in c.ARM else (None,):
                data = {k: scores[k][j].tolist() for k in a.required(policy, seed)}
                out = a.describe(q, policy, seed, data)
                r = out["decision"]
                assert out["prompt"] == q["prompt"]
                assert r["choice"] == expected["moves"][r["player"]][j]
                assert a.games.replacement(w, r["word"]) == r["choice"]
                if j == 0:
                    assert r["tied"] == 48
                if policy == "league":
                    t = r["tester"]
                    assert t["choice"] == expected["conditions"][t["player"]][j]
                else:
                    assert "tester" not in r
                assert json.loads(json.dumps(out, allow_nan=False)) == out


def test_cpu_without_training_or_trials(monkeypatch):
    w = "0" * 16
    q = a.question(w, "0" * 32)
    i = 512
    response = dict(id=i, **q)
    draft = a.games.Game("test", 0, w, (a.s.Outcome(0, 0, "0" * 64),))
    assert response == draft.task
    cases = []
    for player in a.games.SEATS:
        tester = player in c.TESTERS
        cases.append(
            dict(
                id=i,
                draft=w,
                choice=0,
                player=player,
                word=None if tester else "1" + "0" * 15,
                tooth=None if tester else 0,
                cut=None if tester else 1,
                logits=[0.0] * c.raw.width(player) if player in c.PLAYERS else None,
            )
        )

    def source(db, name, part):
        assert part == "test"
        assert name in ("requests", "decisions")
        return iter([response]) if name == "requests" else iter(cases)

    original = builtins.__import__

    def check(key, *args, **kwargs):
        assert key.split(".")[0] not in {"torch", "nanollm"}
        return original(key, *args, **kwargs)

    monkeypatch.setattr(a.games.joined, "rows", source)
    monkeypatch.setattr(builtins, "__import__", check)
    assert a.recorded(None)["decision"]["choice"] == 0
    assert a.recorded(None, policy="ensemble", seed=None)["decision"]["cut"] == 1
    cases[0]["choice"] = 1
    with pytest.raises(ValueError):
        a.recorded(None, policy="base", seed=None)
    cases.pop()
    with pytest.raises(ValueError):
        a.recorded(None)


def test_live_context():
    from nanollm.workshop import start_player as player

    plan = json.loads(Path("reports/launch-repair-plan.json").read_bytes())
    bank = [a.question(w, "1" * 32) for w in c.batch(plan)]
    for i in [0, 15, 16, 127, 128, 143]:
        xs, j, micro = player.context(bank[i], bank, i)
        assert xs[j] == bank[i]["prompt"] and len(xs) == 16 and micro == 4
        with pytest.raises(ValueError):
            player.context(bank[0 if i else 1], bank, i)
    assert player.context(bank[3], []) == ([bank[3]["prompt"]], 0, 1)
    for bad in [False, -1, 144]:
        with pytest.raises(ValueError):
            player.context(bank[0], bank, bad)
