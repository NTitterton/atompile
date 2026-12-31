"""A recorded or live repairer sees the draft and measurements it is allowed to use."""

import json

import numpy as np
import pytest

from atompile import preserve_designer as a
from nanollm.workshop import preserve_designer as live


def bank():
    return [a.question(a.s.name(i), f"{i:032x}") for i in range(a.games.N)]


def known():
    doc, payload = a.p.audit()
    data = a.p.Statistics.unpack(payload["estimates"])
    raw = a.p.previous.conditions()[0]
    assert doc["wins"] == 591
    return data, raw


def test_context():
    inputs = bank()
    for case in a.CASES:
        context = live.api_bank(inputs, case)
        for i in (0, 15, 16, 2047):
            q = context[i]
            messages, j, micro = live.context(q, inputs, i)
            assert j == i % 16 and micro == 4 and messages[j] == q["prompt"] and len(messages) == 16
            assert a.s.mask(np.array(q["passed"])) == (i + int(case == "shifted")) % 2048
            assert ("Allow no losses" in q["prompt"]) == (case == "explicit")
            assert live.context(q, [], None) == ([q["prompt"]], 0, 1)
    with pytest.raises(ValueError):
        live.context(inputs[3], inputs, 2)
    with pytest.raises(ValueError):
        live.context(inputs[0], inputs[:-1], 0)
    with pytest.raises(ValueError):
        live.context(dict(**inputs[0], wins=2), [], None)


def test_validation():
    for seed in (True, 2731506, 1):
        with pytest.raises(ValueError):
            a.required("fixed", seed, "observed")
    for case in ("explicit", "shifted"):
        with pytest.raises(ValueError):
            a.required("fixed", None, case)
    for k in ("observed", "fixed", "x"):
        with pytest.raises(ValueError):
            a.required("unknown", None, k)
    for k in ("base", "ensemble"):
        with pytest.raises(ValueError):
            a.required(k, a.SEEDS[0], "observed")
    assert a.required("fixed", None, "observed") == ["base", *[f"fixed-{s}" for s in a.SEEDS]]
    with pytest.raises(ValueError):
        a.observed(dict(a.question("0" * 16, "0" * 32), extra=1))


def test_replay_matches_network():
    data, rule = known()
    n = 8
    requests = bank()[:n]
    words = [row["draft"] for row in requests]
    masks = np.array([r["passed"] for r in requests])
    prior = a.p.score_rows(data, words, masks, rule.scores(words))
    rng = np.random.default_rng(8804)
    raw = {k: rng.normal(size=(n, a.network.dims(k))).astype(np.float32) for k in a.games.SCORES}
    fixed = {
        "base": raw["base"],
        **{str(i): rng.normal(size=(n, 64)).astype(np.float32) for i in a.SEEDS},
    }
    choices, info = a.network.read_network(words, a.network.pack(raw, n), prior)
    fixed_act = a.games.one.ensemble(
        words, raw["base"], {i: fixed[str(i)] for i in a.SEEDS}, prior["prior"]
    )
    for j, q in enumerate(requests):
        for mode in a.POLICIES:
            logits = fixed if mode == "fixed" else raw
            view = {k: v[j].tolist() for k, v in logits.items()}
            seeds = [None] if mode in ("base", "ensemble") else a.SEEDS
            if mode == "fixed":
                seeds = [None, *a.SEEDS]
            for i, seed in enumerate(seeds):
                needed = a.select(view, mode, seed, q["case"])
                r = a.describe(q, mode, seed, needed, rule.weights, data)["decision"]
                assert r["prior_choice"] == prior["prior"][j].argmax()
                assert r["word"] == a.g.edits(q["draft"])[r["choice"] + 1]
                if mode == "fixed":
                    assert r["tester"]["choice"] == 5
                    if seed is None:
                        assert r["choice"] == fixed_act[j]
                elif mode in ("base", "ensemble"):
                    assert r["choice"] == choices["base" if mode == "base" else "league"][j]
                else:
                    key = "uniform" if mode == "direct" else mode
                    assert r["choice"] == info[key]["seed_choices"][i][j]
                if mode == "league":
                    assert r["tester"]["condition"] == a.g.CONDITIONS[r["tester"]["choice"]]


def test_no_access_to_answers(monkeypatch):
    data, rule = known()
    mock = bank()

    def rows(db, k, case):
        if k == "requests":
            for i, item in enumerate(mock):
                yield a.games.request(i, item["draft"], a.s.Outcome(i, 0, "e" * 64))
        elif k == "interactions":
            yield from a.games.previous.coefficients(rule.weights)
        elif k == "transitions":
            yield from a.games.transitions(data)
        elif k == "predictions":
            for i, item in enumerate(mock):
                for key in a.games.FIXED if case == "fixed" else a.games.SCORES:
                    width = (
                        (72 if key == "base" else 64) if case == "fixed" else a.network.dims(key)
                    )
                    yield a.games.prediction(case, i, item["draft"], key, [0.0] * width)
        else:
            raise AssertionError("Requested " + k)

    monkeypatch.setattr(a.games.joined, "rows", rows)
    for case in a.CASES:
        out = a.recorded(None, 0, case=case)
        assert out["decision"]["choice"] == out["decision"]["prior_choice"]
        assert out["request"] == live.api_bank(mock, case)[0]
    fixed = a.recorded(None, 0, policy="fixed")
    assert fixed["decision"]["tester"]["choice"] == 5


def test_edit_from_user_request(tmp_path, monkeypatch, capsys):
    import runpy
    import sys

    from nanollm.workshop import preserve_designer as live

    def predict(request, policy, seed, folder, ck, *, index, sha256, guard):
        assert (policy, seed, index, sha256, guard) == ("ensemble", None, None, None, False)
        return request

    monkeypatch.setattr(live, "predict", predict)
    path = tmp_path / "request.json"
    script = "scripts/workshop/try_preserve.py"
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
