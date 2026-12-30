"""Decoding and release framing do not need any combined test outcomes."""

import importlib

import numpy as np
import pytest

from atompile import pair_moves as d


def outputs(n):
    return {name: np.zeros((n, d.width(name)), dtype="<f4") for name in d.PLAYERS}


def test_logit_wire_format():
    raw = outputs(2)
    raw["base"][0, 0] = 1.0
    raw["base"][1, 5] = -0.0
    buf = d.pack(raw, 2)
    assert buf["base"].startswith("0000803f")
    assert d.unpack(buf, 2)["base"].tobytes() == raw["base"].tobytes()
    with pytest.raises(ValueError):
        d.unpack({**buf, "base": buf["base"][:-8]}, 2)
    with pytest.raises(ValueError):
        d.unpack({**buf, "base": buf["base"].upper()}, 2)
    raw["base"][1, 5] = np.inf
    with pytest.raises(ValueError):
        d.pack(raw, 2)
    with pytest.raises(ValueError):
        d.width("unknown")


def test_untrained_agreement_and_two_player_moves(monkeypatch):
    g = d.g
    q = g.q
    n = 2
    qset = q.TEST[:n]
    monkeypatch.setattr(q, "TEST", qset)
    probes = [q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64)) for _ in qset]
    refs = g.game.requests("train")
    lib = (refs, ["0" * 16] * len(refs), np.broadcast_to(np.int64(0), (len(refs), 432, 8)))
    raw = outputs(n)
    key = d.a.DESIGNERS[1]
    tester = d.a.TESTERS[0]
    raw["base"][0, 0] = 1
    raw["base"][0, 435] = 5
    raw[key][0, 15 * 27] = 2
    raw[tester][0, 3] = 4
    raw[tester][0, 4] = 1
    picked, probs = d.decode(raw, probes, set(), lib)
    assert picked["actions"]["additive"] == picked["actions"]["base"]
    assert picked["actions"]["raw"][0] == 0
    assert picked["words"][key][0] == "1" + "0" * 14 + "1"
    assert picked["words"]["base"][0] == "0" * 14 + "11"
    assert picked["incumbent"] == [0, 0]
    assert picked["testers"][tester] == [4, 0]
    assert picked["ties"]["base"] == 2
    np.testing.assert_allclose(probs[tester].sum(1), 1)
    assert set(picked["actions"]) == set(d.METHODS)
    lib[1][g.neighbors(qset[0], refs, leave_out=False)[0]] = "1" * 16
    with pytest.raises(ValueError, match="draft"):
        d.decode(raw, probes, set(), lib)


def test_raw_payload_and_winning_estimate():
    pytest.importorskip("torch")
    players = importlib.import_module("nanollm.workshop.pair_trial_players")
    if not players.PICKS.exists():
        pytest.skip("Awaiting play commitments")
    info = players.b.sweep.verify_file(players.PICKS, players.digest(players.PICKS))
    _, plan = players.sealed(info["models"])
    assert all(info[k] == v for k, v in plan.items())
    assert info["payload"] == players.digest(players.LOGITS)
    assert info["runs"][0]["scores"] == info["runs"][1]["scores"]
    raw = d.unpack(players.load())
    obs = players.f.labels.feedback("test")
    menus = players.audit.decoder(obs)
    scores, loads = d.scores(raw, menus)
    for k, z in scores.items():
        assert d.decide(z, menus)[0] == info["picks"]["actions"][k]
    for k, z in loads.items():
        assert z.argmax(1).tolist() == info["picks"]["testers"][k]
