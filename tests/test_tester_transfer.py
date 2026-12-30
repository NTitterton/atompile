"""Guard against evaluation leakage and measure both regularized replies."""

import json
from copy import deepcopy

import numpy as np
import pytest

from atompile import tester_transfer as s
from scripts.workshop import tester_transfer as trial


def test_constant_and_unseen():
    known = np.array([0, 0, 3, 3])
    x = 4 * np.ones((4, 8))
    x[:2, 3] = 0
    x[2:, 1] = 0
    table = s.fit(x, known)
    actions, missing = s.choose(table, np.array([3, 0, 7]))
    assert missing == 1
    assert actions["table"][0].argmax() == 1
    assert actions["table"][1].argmax() == 3
    assert np.array_equal(actions["table"][2], actions["single"][2])
    assert np.allclose(np.exp(actions["table"]).sum(1), 1.0)
    more = deepcopy(table)
    more["table"][4][1] += 1.0
    with pytest.raises(ValueError):
        s.choose(more, known)
    more = deepcopy(table)
    more["conditional"][6][0] = 1000.0
    with pytest.raises(ValueError):
        s.choose(more, known)
    with pytest.raises(ValueError):
        s.fit(x, np.array([-1, 0, 0, 0]))


def test_shuffled_held_out_keys():
    x = np.arange(8, dtype=float)[None, :] + np.zeros((8, 8))
    x[np.arange(8), np.arange(8)] = 20
    choices = s.fit(x, np.arange(8))
    before, _ = s.choose(choices, np.arange(8))
    after, _ = s.choose(choices, np.arange(7, -1, -1))
    assert np.array_equal(before["single"], after["single"])
    assert np.array_equal(before["table"][::-1], after["table"])
    assert np.array_equal(before["table"], s.game.response(x))
    with pytest.raises(ValueError):
        trial.check(np.arange(8), np.arange(7, -1, -1))


def test_scores_match_objective_and_change_sign():
    x = 20 * (1 - np.eye(8))
    perfect = s.game.response(x)
    constant, scores = s.choose(s.fit(x, np.arange(8)), np.arange(8))
    assert scores == 0
    uniform = np.full_like(x, -np.log(8))
    num, report = s.objectives(x, uniform)
    assert np.allclose(num, 17.5)
    assert abs(report["penalty"]) < 1.0e-12
    ref = dict(mixed={"uniform": report, "learned": report})
    r = s.measure(x, constant, uniform, ref, np.arange(8) % 4)
    assert r["table"]["better"] == 8 and min(r["table"]["omit"]) > 0
    assert r["table"]["gap"] == pytest.approx(0, abs=1e-12)
    assert r["single"]["change"] == pytest.approx(0, abs=1e-12)
    rec = np.roll(perfect, 1, axis=1)
    r = s.measure(x, {**constant, "table": rec}, uniform, ref, np.arange(8) % 4)
    assert r["table"]["worse"] == 8 and max(r["table"]["direction"]) < 0
    with pytest.raises(ValueError):
        s.objectives(x, perfect + 0.25)
    with pytest.raises(ValueError):
        s.measure(x, constant, uniform, ref, np.arange(8) % 2)


def test_none_of_the_answer_tables_are_used_to_choose(monkeypatch):
    events = []

    class NoTrials:
        def read(self, *args):
            raise AssertionError("unavailable")

    def rows(source, table, part):
        assert table == "games" and part == "test"
        events.append(table)
        return range(960)

    monkeypatch.setattr(trial.db, "rows", rows)
    monkeypatch.setattr(trial.db, "unpack", lambda part, i, r, b: i)
    monkeypatch.setattr(
        trial.db.g, "guess", lambda p, b: (np.roll(np.arange(8)[None, :], p, 1), None)
    )
    monkeypatch.setattr(trial.db.api, "incumbent", lambda p, g: 0)
    model = s.fit(np.zeros((1024, 8)), np.arange(1024) % 8)
    players = {k: {str(a): dict(model=model) for a in trial.SEEDS} for k in trial.old.FITS}
    probes, k, actions = trial.deploy(NoTrials(), None, players)
    assert events == ["games"] and len(probes) == 960
    assert len(actions) == 6 and k[:3].tolist() == [7, 0, 1]
    assert all(z == 0 for _, z in actions.values())


def test_saved_transfers():
    if not trial.FIT.exists():
        pytest.skip("Awaiting fitted controls")
    doc = json.loads(trial.FIT.read_bytes())
    assert doc["training"] == trial.TRAIN and doc["tools"] == trial.tools()
    for players in doc["players"].values():
        for item in players.values():
            assert item["train"]["table"] <= item["train"]["single"] + 1e-7
            assert sum(item["model"]["counts"]) == 1024
            s.choose(item["model"], np.arange(8))
    if not trial.RESULT.exists():
        pytest.skip("Awaiting measured responses")
    r = json.loads(trial.RESULT.read_bytes())
    assert r["tools"] == trial.tools() and r["fit"] == trial.digest(trial.FIT)
    assert sum(r["counts"]) == 960
    for players in r["scores"].values():
        for item in players.values():
            for name in ("single", "table"):
                value = item[name]
                assert value["better"] + value["worse"] + value["ties"] == 960
                assert value["change"] == pytest.approx(
                    item["learned"]["objective"] - value["objective"], abs=1.0e-7
                )
                assert value["change"] == pytest.approx(np.mean(value["omit"]), abs=1.0e-7)
