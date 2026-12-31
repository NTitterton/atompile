"""Single decisions must agree with the research code using only the available information."""

import json

import numpy as np
import pytest

from atompile import neighbor_policy as a
from nanollm.workshop import neighbor_policy as live

c = a.c


def test_contributions():
    rng = np.random.default_rng(260190)
    weights = rng.integers(-5_000_000, 5_000_000, size=336).tolist()
    for word in ["0123" * 4, "0" * 16, "3102220103201220"]:
        estimates = a.estimate(word, weights)
        for i, target in enumerate(a.g.edits(word)[1:]):
            terms = a.contribution(word, target, weights)
            assert len(terms) == 5
            assert all(i // 3 in (v["tooth"], v["other"]) for v in terms)
            assert sum(v["change"] for v in terms) == pytest.approx(estimates[i])
            inv = a.games.history.replacement(target, word)
            assert a.estimate(target, weights)[inv] == -estimates[i]
    with pytest.raises(ValueError):
        a.contribution("0" * 16, "1" * 16, weights)


def test_full_and_individual_agree():
    words = ["0123" * 4, "3" * 16, "0211011203313220", "0" * 16]
    rng = np.random.default_rng(51082)
    scores = {
        k: rng.normal(size=(len(words), c.old.raw.width(k.partition("-")[2] or k))).astype(
            np.float32
        )
        for k in c.RAW
    }
    for k, v in scores.items():
        v[0] = 0
        if k not in c.TESTERS:
            for i, w in enumerate(words):
                for j, d in enumerate(w):
                    v[i, 4 * j + int(d)] = 1000
    for weights in ([0] * 336, rng.integers(-30_000_000, 30_000_000, size=336).tolist()):
        prior = a.MODEL.Prior(a.MODEL.LOCAL, tuple(weights)).scores(words)
        expected, _ = c.decode(words, scores, prior)
        for j, w in enumerate(words):
            q = a.question(w, "3" * 32)
            for policy in a.POLICIES:
                for seed in a.SEEDS if policy in c.ARMS else (None,):
                    data = {
                        k: scores[k if k == "base" else "corrected-" + k][j].tolist()
                        for k in a.required(policy, seed)
                    }
                    out = a.describe(q, policy, seed, data, weights)
                    r = out["decision"]
                    assert r["choice"] == expected["actions"][r["player"]][j]
                    assert r["estimated_changes"] == list(prior[j] / a.MODEL.SCALE)
                    assert r["geometric_choice"] == int(prior[j].argmax())
                    assert a.games.history.replacement(w, r["word"]) == r["choice"]
                    if j == 0 and not any(weights):
                        assert r["tied"] == 48
                    if policy == "league":
                        t = r["tester"]
                        assert t["choice"] == expected["testers"][t["player"]][j]
                    else:
                        assert "tester" not in r
                    assert json.loads(json.dumps(out, allow_nan=False)) == out


def test_context():
    bank = [a.question(format(i, "016b"), f"{i:032x}") for i in range(512)]
    assert live.context(bank[7], None) == ([bank[7]["prompt"]], 0, 1)
    rows, offset, micro = live.context(bank[511], bank, 511)
    assert rows == [q["prompt"] for q in bank[-16:]]
    assert offset == 15 and micro == 4
    for index in (-1, 512, True, 0):
        with pytest.raises(ValueError):
            live.context(bank[1], bank, index)


def test_recorded_without_access_to_measurements(monkeypatch):
    word = "3" * 16
    request = a.question(word, "0" * 32)
    obs = a.question("0" * 16, "1" * 32)
    seat = {
        k: v
        for k, v in zip(
            c.RAW, [c.old.raw.width(k.partition("-")[2] or k) for k in c.RAW], strict=True
        )
    }

    def read(db, name, part):
        assert db is None
        if name == "requests":
            assert part == "test"
            return iter([dict(id=656, **request), dict(id=657, **obs)])
        if name == "interactions":
            return a.games.coefficients([0] * 336)
        assert name == "decisions" and part in c.CASES
        moves = dict.fromkeys(a.games.SEATS, [0])
        return (
            a.games.decision(0, word, k, moves, [0.0] * seat[k] if k in seat else None)
            for k in a.games.SEATS
        )

    monkeypatch.setattr(a.games.joined, "rows", read)
    for mode in c.CASES:
        report = a.recorded(None, case=mode)
        assert report["request"]["draft"] == word
        assert report["request"]["passed"] == (request if mode == "observed" else obs)["passed"]
        assert report["decision"]["choice"] == report["decision"]["tester"]["choice"] == 0
    with pytest.raises(ValueError):
        a.recorded(None, case="outcomes")


def test_edit_from_user_request(tmp_path, monkeypatch, capsys):
    import runpy
    import sys

    from nanollm.workshop import neighbor_policy as live

    def predict(request, policy, seed, folder, ck, *, index, sha256, guard):
        assert (policy, seed, index, sha256, guard) == ("ensemble", None, None, None, False)
        return request

    monkeypatch.setattr(live, "predict", predict)
    path = tmp_path / "request.json"
    script = "scripts/workshop/try_neighbor.py"
    monkeypatch.setattr(
        sys, "argv", [script, "--live", "--policy", "ensemble", "--request", str(path)]
    )
    digit = "0" * 16
    for flags in ("f" * 31 + "e", [False] + [True] * 127):
        path.write_text(json.dumps(dict(draft=digit, passed=flags)))
        runpy.run_path(script, run_name="__main__")
        assert json.loads(capsys.readouterr().out) == a.question(digit, flags)
    for row in (dict(draft=digit), dict(draft=digit, passed="f" * 32, gain=1)):
        path.write_text(json.dumps(row))
        with pytest.raises(SystemExit) as stopped:
            runpy.run_path(script, run_name="__main__")
        assert stopped.value.code == 2
        assert "Supply exactly draft and passed" in capsys.readouterr().err
