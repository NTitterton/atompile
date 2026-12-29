"""Physical tie breaking, rank translation and intact inference batches."""

import numpy as np
import pytest

from nanollm.workshop import combination_player as player


@pytest.fixture(scope="module")
def bundle():
    n = player.players.plays.N
    probes = []
    for i in range(n):
        costs = np.zeros((16, 4, 8), dtype=np.int64)
        costs[:, 0, :] = 42
        costs[:, 1, :] = 82
        costs[:, 2, :] = 7 + i % 2
        costs[:, 3, :] = 74
        probes.append(player.q.Feedback("0" * 16, 2, costs))
    raw = {
        k: np.zeros((n, player.choices.width(k)), dtype=np.float32) for k in player.choices.PLAYERS
    }
    # Raw answer zero chooses cut 2. Ties must still choose the first physical digit.
    raw["base"][:, 64:] = 2
    for k, v in raw.items():
        if k in player.a.TESTERS:
            v[:, 7] = 4
        else:
            v[:, 4::72] = 5
    return probes, {k: v.tolist() for k, v in raw.items()}


@pytest.mark.parametrize("order", ["physical", "ranked"])
def test_two_layouts(bundle, order):
    probes, raw = bundle
    doc = dict(order=order, picks=player.players.plays.decode(raw, probes, order)[0])
    for policy in ("base", *player.g.ARMS[:3]):
        seed = None if policy == "base" else player.g.SEEDS[0]
        got = player.recorded(doc, raw, probes, policy, seed, 16)
        req = player.q.TEST[16]
        assert got["prompt"] == player.q.prompt(req, probes[16], order)
        choice = got["decision"]
        assert choice["word"][0] == "0"
        assert choice["word"][1] == ("2" if order == "ranked" else "0")
        assert choice["columns"][0] == (1 if order == "ranked" else 0)
        if policy == "league":
            assert choice["tester"]["index"] == 7
            assert choice["tester"]["logits"][7] == 2
            assert choice["tester"]["load_pN_nm"] == req.loads[7]
    doc["picks"]["designs"]["base"][0] = "3" * 16
    with pytest.raises(ValueError, match="decisions"):
        player.recorded(doc, raw, probes, "base", None)


def test_batch(bundle):
    probes, _ = bundle
    order = "ranked"
    for i in [0, 15, 16, 479]:
        req = player.q.TEST[i]
        texts, j, micro = player.context(req, probes[i], order, i, probes)
        assert len(texts) == player.enc.settings()["batch"] and j == i % len(texts)
        assert micro == player.enc.MICRO
        single, k, n = player.context(req, probes[i], order, None)
        assert single == [texts[j]] and k == 0 and n == 1
    with pytest.raises(ValueError, match="question"):
        player.context(req, probes[0], order, i, probes)
    with pytest.raises(ValueError, match="neighbors"):
        player.context(req, probes[i], order, None, probes)
    with pytest.raises(ValueError, match="512"):
        player.validate(
            player.g.Request(req.span, req.axial, req.register, 1, req.first), probes[i]
        )


def test_published():
    if not all(k.exists() for k in player.players.PICKS.values()):
        pytest.skip("Both combination submissions are still required")
    seal = player.players.digest(player.b.OBS)
    probes = player.b.observations("test", seal)
    for order in player.q.ORDERS:
        pin = player.players.digest(player.players.PICKS[order])
        doc, raw = player.players.locked(order, pin, seal)
        for i in [0, 15, 16, 240, 479]:
            for name in player.a.DESIGNERS:
                policy, seed = (name, None) if name == "base" else name.split("-")
                result = player.recorded(doc, raw, probes, policy, int(seed) if seed else None, i)
                assert result["decision"]["word"] == doc["picks"]["designs"][name][i]
