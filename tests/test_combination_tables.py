"""Test the feedback game without using any held-out force tables."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atompile import combination_tables as api

g, c, q = api.game, api.c, api.q


def blocked():
    return g.balance(json.loads(Path("reports/pattern-inputs.json").read_bytes())["drift_ids"])


@pytest.fixture
def match():
    sites = ((0, 15),) + ((),) * 255
    values = np.arange((16 + 255) * 36, dtype="<i4").reshape(-1, 36)
    values[0, :2] = [c.encode("no seat"), c.CLIP + 3]
    pair = (api.Phase(sites, values), api.Phase(sites, np.full_like(values, 4)))
    terms = sum(c.windows(panel.sums()) for panel in pair)
    probes = tuple(q.Feedback.measure("0" * 16, c.band(terms, j), 2) for j in range(15))
    return api.Match("test", 0, pair, blocked(), probes)


def test_visible(match):
    assert match.verify() == 15
    task, probe = match.observe(0)
    assert task.loads == (713, -713, 738, -738, 763, -763, 788, -788)
    item = api.question("test", 0, probe)
    assert api.feedback(item, "test").pack() == probe.pack()
    assert len(item["costs"]) == 49 and all(len(u) == 8 for u in item["costs"])
    assert item["ranked"] != item["physical"]
    with pytest.raises(ValueError, match="feedback"):
        api.feedback(dict(item, physical=item["ranked"]), "test")
    with pytest.raises(ValueError, match="phases|phase count"):
        api.feedback(item, "train")
    with pytest.raises(ValueError, match="Index"):
        match.observe(15)
    assert api.request("test", 479).loads[-1] == -1138
    with pytest.raises(ValueError, match="partition"):
        api.request("training", 0)


def test_rotation(match):
    word = "0" * 16
    ticks = match.rotation(0, word)
    assert ticks.shape == (512, 8)
    assert (ticks[1::2] == 4).all()
    assert ticks[0, :2].tolist() == [c.MIN, c.CLIP + 3]
    assert match.play(0, word, 0)["missed"] == 1
    assert match.play(0, word, 1)["clipped"] == 1
    choices = [word, "1" + "0" * 14 + "2", g.name(min(match.blocked))]
    for band in (0, 14):
        expected = [match.evaluate(band, w)["cost"] for w in choices]
        np.testing.assert_array_equal(match.all_costs(band, choices), expected)
        assert match.play(band, choices[-1], 3)["illegal"]
        result = match.play(band, word, 3)
        assert result["cost"] == expected[0][3] / (2 * c.DENOM)
        assert result["designer"] == -result["tester"] == -result["cost"] / 40_000
    assert match.evaluate(0, choices[1])["overlap"] == 3
    with pytest.raises(ValueError, match="65536"):
        match.all_costs(0, [])
    with pytest.raises(ValueError, match="Index"):
        match.play(14, word, 8)


def test_invalid_phase(match):
    with pytest.raises(ValueError, match="number of phases"):
        replace(match, readings=match.readings[:1])
    with pytest.raises(ValueError, match="Expected both"):
        replace(match, readings=(None,) * 2)
    bad = np.full_like(match.readings[1].ticks, 18)
    with pytest.raises(ValueError, match="feedback"):
        replace(
            match, readings=(match.readings[0], api.Phase(match.readings[1].sites, bad))
        ).verify()
    with pytest.raises(ValueError, match="ledger"):
        api.Phase(match.readings[0].sites, bad[:, :35])
    with pytest.raises(ValueError, match="manifest"):
        api.evidence(sha256="xyz")


def test_one_training_phase():
    panel = c.Panel("train", ((),) * 256, np.full((256, 38), 435, dtype="<i4"))
    terms = c.windows(panel.sums())
    probes = tuple(q.Feedback.measure("0" * 16, c.band(terms, i), 1) for i in range(16))
    match = api.Match("train", 0, (panel,), blocked(), probes)
    assert match.verify() == 16
    assert match.rotation(15, "0" * 16).shape == (256, 8)
    assert match.observe(15)[0].loads[-1] == -1150
    assert match.play(0, "0" * 16, 0)["cost"] == 256 * 435**2 / c.DENOM
    assert api.request("train", 0) == g.requests("train")[0]
    with pytest.raises(ValueError, match="training loads"):
        replace(match, readings=(None,))


def test_action_decoding():
    n = api.act.N
    costs = np.broadcast_to(np.array([9, 3, 1, 5])[None, :, None], (16, 4, 8)).copy()
    probe = q.Feedback("0" * 16, 2, costs)
    probes = [probe] * n
    raw = {k: np.full((n, api.p.width(k)), 0.5, dtype=np.float32) for k in api.p.PLAYERS}
    raw["base"][:, 0] = 2.5
    picks, _ = api.act.decode(raw, probes, "ranked")
    assert picks["designs"]["base"][0][0] == "2"
    entries = [
        dict(
            id=i,
            player=k,
            word=None if k in api.p.a.TESTERS else picks["designs"][k][i],
            load_index=picks["testers"][k][i] if k in api.p.a.TESTERS else None,
            logits=raw[k][i].tolist(),
        )
        for i in range(n)
        for k in api.p.PLAYERS
    ]
    out, restored = api.choices(entries, probes, "ranked")
    assert out["picks"] == picks
    assert restored == {k: v.tolist() for k, v in raw.items()}
    with pytest.raises(ValueError, match="physical word"):
        api.choices(entries, probes, "physical")
    entries[0]["id"] = 1
    with pytest.raises(ValueError, match="action"):
        api.choices(entries, probes, "ranked")
