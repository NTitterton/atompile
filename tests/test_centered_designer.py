"""Test the same observation across changing action masks and repeated input batches."""

import json

import numpy as np
import pytest

from atompile import centered_designer as a


def test_centered():
    w = "0123" * 4
    request = a.question(w, "e" * 32)
    rng = np.random.default_rng(2707811)
    coeff = rng.integers(-10000000, 10000000, 336).tolist()
    raw = {
        k: rng.normal(size=a.c.old.raw.width(k.partition("-")[2] or k)).astype("f").tolist()
        for k in a.order.SCORES
    }
    fitted = a.prior.MODEL.Prior(a.prior.MODEL.LOCAL, tuple(coeff))
    ranking = a.order.decode([w], fitted, {k: [v] for k, v in raw.items()})[0][w]["league"]
    logits = a.select(raw, "ensemble", None)
    result = a.describe(request, "ensemble", None, logits, coeff)["decision"]
    assert result["choice"] == result["unrestricted"] == ranking[0]
    assert np.argsort(-np.array(result["scores"]), kind="stable").tolist() == ranking
    assert sum(row["change"] for row in result["terms"]) == pytest.approx(
        result["estimated_changes"][ranking[0]]
    )
    for limit in (1, 2, 47):
        eligible = f"{sum(1 << j for j in ranking[limit:]):012x}"
        updated = a.describe(request, "ensemble", None, logits, coeff, eligible=eligible)[
            "decision"
        ]
        assert updated["choice"] == ranking[limit]
        assert updated["scores"] == result["scores"]
    for key in a.POLICIES:
        seed = None if key in ("base", "ensemble") else a.SEEDS[-1]
        inputs = a.select(raw, key, seed)
        move = a.describe(request, key, seed, inputs, coeff)["decision"]
        assert ("tester" in move) == (key == "league")
        assert move["word"] == a.g.edits(w)[move["choice"] + 1]


@pytest.mark.parametrize("value", ["", "0" * 12, "f" * 11, "1" * 13, "G" * 12, 0, True, None])
def test_no_invalid_mask(value):
    with pytest.raises(ValueError):
        a.available(value)


def test_observation_only(monkeypatch):
    request = a.question("0" * 16, "5" * 32)
    opening = dict(
        id=a.games.number(0),
        draft=request["draft"],
        current=request["draft"],
        turn=2,
        policy="league",
        passed="5" * 32,
        prompt=request["prompt"],
        eligible="f" * 11 + "e",
        source=1,
        offset=0,
    )
    accessed = []

    def rows(db, key, part):
        accessed.append((key, part))
        if key == "openings":
            assert part == "second"
            return iter([{**opening, "policy": k} for k in a.games.x.MODEL])
        if key == "predictions":
            assert part == "first"
            return iter(
                a.games.prediction(
                    1, "0" * 16, k, [0.0] * a.c.old.raw.width(k.partition("-")[2] or k)
                )
                for k in a.order.SCORES
            )
        if (key, part) == ("interactions", "fit"):
            return a.games.previous.coefficients([0] * 336)
        raise AssertionError("Touched an outcome")

    monkeypatch.setattr(a.games.joined, "rows", rows)
    answer = a.recorded(None, turn=2)
    assert answer["decision"]["choice"] == 1 and answer["decision"]["unrestricted"] == 0
    assert answer["decision"]["tied"] == 47
    assert len(accessed) == 3


def test_context():
    from nanollm.workshop import centered_designer as live

    bank = {
        key: [a.question(a.s.name(i), "f" * 32) for i in range(a.games.NEW[j])]
        for j, key in a.games.ROUND.items()
    }
    for j, k, n in ((1, 127, 16), (2, 131, 4), (3, 129, 3)):
        q = bank[a.games.ROUND[j]][k]
        prompts, index, width = live.context(q, bank, (j, k))
        assert (len(prompts), index, width) == (n, k % 16, 4)
        assert prompts[index] == q["prompt"]
    assert live.context(q, {}, None) == ([q["prompt"]], 0, 1)
    with pytest.raises(ValueError):
        live.context(q, bank, (3, 131))
    with pytest.raises(ValueError):
        live.context(q, bank, (3, 0))


def test_edit_from_user_request(tmp_path, monkeypatch, capsys):
    import runpy
    import sys

    from nanollm.workshop import centered_designer as live

    def predict(request, policy, seed, folder, ck, *, position, eligible, sha256, guard):
        assert eligible == a.ALL
        assert (policy, seed, position, sha256, guard) == ("ensemble", None, None, None, False)
        return request

    monkeypatch.setattr(live, "predict", predict)
    path = tmp_path / "request.json"
    script = "scripts/workshop/try_centered.py"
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
        assert "Supply draft, passed and optionally eligible" in capsys.readouterr().err
