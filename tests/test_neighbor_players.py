"""The original readout stays unchanged. Only new players can adjust the near-tooth prior."""

import json
from copy import deepcopy

import numpy as np
import pytest

from nanollm.workshop import neighbor_players as p

m, s = p.moves, p.s
game = m.game


def fake(n):
    rng = np.random.default_rng(98843)
    return {
        name: rng.normal(
            size=(n, m.old.raw.width(name.partition("-")[2] if name != "base" else name))
        ).astype(np.float32)
        for name in m.RAW
    }


def test_compare_old_decoder_and_reference_profile():
    words = [s.screen.name(i) for i in range(m.old.N)]
    data = fake(len(words))
    prior = np.arange(len(words) * 48, dtype=np.int64).reshape(len(words), 48) * 74531
    old = {k: data["base" if k == "base" else "original-" + k] for k in m.old.PLAYERS}
    (r, z) = m.old.decode(words, old)
    new, logp = m.decode(words, data, prior)
    assert set(new["actions"]) == set(m.MODELS)
    assert set(new["testers"]) == set(m.TESTERS)
    assert len(m.RAW) == 25
    assert len(m.MODELS) == 37
    for name, v in z.items():
        key = "original-" + name if name != "base" else name
        np.testing.assert_array_equal(v, logp[key])
    assert r["moves"]["ensemble"] == new["actions"]["original-league"]
    assert new["logits"] == len(words) * 1272
    cols = m.legal(words)
    for name in m.MODELS:
        if name.startswith("corrected-") and name[-1].isdigit():
            raw = np.take_along_axis(data[name] - data["base"][:, :64], cols, axis=1).astype(
                np.float64
            )
            expected = p.audit.corrected(raw, prior)
            assert expected.argmax(1).tolist() == new["actions"][name]
            assert raw.argmax(1).tolist() == new["actions"][name.replace("corrected-", "alone-")]
    # Arbitrarily high scores for a no-op cannot change an answer.
    altered = deepcopy(data)
    for i, w in enumerate(words):
        for j, d in enumerate(w):
            for name, z in altered.items():
                if name not in m.TESTERS:
                    z[i, j * 4 + int(d)] = 1e6
    assert m.decode(words, altered, prior)[0] == new


def test_all_legal_moves_and_neutral_limit():
    words = [s.screen.name(i) for i in range(s.DRAWS)]
    c = m.legal(words)
    assert np.array_equal(c, p.r.original.columns(words))
    assert set(map(len, c)) == {48}
    raw = fake(s.DRAWS)
    for a in raw.values():
        a.fill(0)
    prior = np.zeros_like(c)
    prior[:, 39] = 5
    choices, lp = m.decode(words, raw, prior)
    for name, row in choices["actions"].items():
        assert row == [39 if name.startswith("corrected-") else 0] * len(words)
        np.testing.assert_allclose(np.exp(lp[name]).sum(1), 1)
    assert choices["ties"]["base"] == len(words)
    assert choices["ties"]["corrected-league"] == 0
    assert set(choices["testers"]) == set(m.TESTERS)


def test_ensemble_is_log_pool_and_not_majority():
    w = ["0" * 16]
    raw = fake(1)
    for z in raw.values():
        z.fill(0)
    for seed, value in zip(m.SEEDS, (0.01, 0.02, -2.0), strict=True):
        raw[f"corrected-league-{seed}"][0, 1] = value
    picks, _ = m.decode(w, raw, np.zeros((1, 48), dtype=np.int64))
    result = picks["actions"]
    assert [result[f"corrected-league-{k}"][0] for k in m.SEEDS] == [0, 0, 1]
    assert result["corrected-league"] == [1]


def test_invalid_scores_and_cases():
    raw = fake(1)
    prior = np.zeros((1, 48), dtype=np.int64)
    with pytest.raises(ValueError):
        m.decode(["1" * 16], raw, prior.astype(float))
    with pytest.raises(ValueError):
        m.legal(["1" * 16, "1" * 16])
    with pytest.raises(ValueError):
        m.choices({}, "unknown")
    raw["base"][0, 1] = np.nan
    with pytest.raises(ValueError):
        m.decode(["1" * 16], raw, prior)
    del raw["base"]
    with pytest.raises(ValueError):
        m.read(raw, 1)
    for name in ["prior", "random", "direct"]:
        with pytest.raises(ValueError):
            m.read({**fake(1), name: []}, 1)


def test_choose_without_alternatives():
    words, delta, table = s.training()
    ref = s.development(words, delta.sum(2))
    selected, prior = m.controls(words, ref, table)
    assert set(selected) == set(m.RULES)
    assert selected["neighbors"] == prior.argmax(1).tolist()
    assert sum(np.maximum(delta.sum(2)[np.arange(len(words)), selected["neighbors"]], 0)) == 1891
    ref["weights"]["neighbors"] = ref["weights"]["neighbors"][:-1]
    with pytest.raises(ValueError):
        m.controls(words[:1], ref, table)


def test_submitted_panel_if_present():
    if not s.PICKS.exists():
        pytest.skip("Awaiting sealed proposals")
    digest = p.digest(s.PICKS)
    note, words, _ = p.locked(digest)
    assert note == json.loads(s.PICKS.read_bytes())
    assert len(words) == m.WIDTH and len(set(words)) == m.WIDTH
    assert note["picks"]["logits"] == 1272 * m.WIDTH * 2
    for mode in m.CASES:
        assert len(m.choices(note["picks"], mode)) == 42
        assert len(note["prompts"][mode]) == s.DRAWS
    with pytest.raises(ValueError):
        p.locked("0" * 64)
