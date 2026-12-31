"""A nomination is a single originally passing start for each edit, for every player."""

import json

import numpy as np
import pytest

from atompile import inspection_choices as c
from atompile.fetch import digest


def fixture():
    words = ["1" * 16, "2" * 16]
    seen = np.ones((2, 128), np.uint8)
    seen[:, 4] = 0
    scores = {name: np.zeros((2, w), np.float32) for name, w in c.WIDTH.items()}
    scores["base"][:, 12] = 1
    scores["base"][:, 48 + 4] = 30
    scores["base"][:, 48 + 17] = 1
    hazard = np.zeros((2, 48, 128), np.int64)
    hazard[:, 3, 0] = c.p.r.SCALE
    hazard[:, 1, 3] = c.p.r.SCALE
    probe = {k: c.p.r.top(hazard, seen) for k in c.p.TESTERS[:4]}
    actor = {k: np.zeros((2, 48), np.int64) for k in c.p.DESIGNERS[:3]}
    return words, seen, (actor, probe, hazard), scores


def test_bare_model_and_action_conditional_inspector():
    words, seen, prior, scores = fixture()
    raw = {k: scores for k in c.p.CASES}
    choices = c.block(words, seen, prior, raw)
    t = choices["observed"]["tester"]
    d = choices["observed"]["designer"]
    assert np.all(t["base"] == 17)
    assert np.all(t["league"][:, 1] == 3)
    assert np.all(t["league"][:, 3] == 0)
    assert np.all(t["league"] == t["margin"])
    assert d["base"].tolist() == [12, 12]
    assert d["league"].tolist() == [0, 0]
    assert np.all(t["league"] != 4)
    assert c.TOTAL == 7_208_960
    assert len(c.MODELS) == 18
    stored = c.record(choices, seen)
    decoded = c.read(stored, seen)
    assert c.record(decoded, seen) == stored
    decoded["shifted"]["tester"]["league"][0, 0] = 4
    with pytest.raises(ValueError, match="working"):
        c.legal(decoded, seen)


def test_ensemble_is_mean_of_log_probabilities():
    _, seen, prior, scores = fixture()
    incoming = (0.2, 0.2, -5.0)
    for seed, k in zip(c.p.SEEDS, incoming, strict=True):
        scores[f"designer-league-{seed}"][:, 11] = k
    picks = c.trained("designer", scores, seen, prior[0]["margin"])
    assert picks["league-" + str(c.p.SEEDS[0])].tolist() == [11, 11]
    assert picks["league"].tolist() == [0, 0]
    mask = seen.astype(bool)
    for seed in c.p.SEEDS:
        scores[f"tester-league-{seed}"][:, 4] = 120
    probed = c.trained("tester", scores, seen, prior[2])
    assert np.all(np.take_along_axis(mask, probed["league"], axis=1))


def test_byte_exact_logits():
    _, _, _, raw = fixture()
    raw["base"][0, 0] = -0.0
    raw["base"][1, 0] = np.nextafter(np.float32(1), np.float32(2))
    packed = c.pack(raw, 2)
    other = c.unpack(packed, 2)
    assert all(raw[k].tobytes() == v.tobytes() for k, v in other.items())
    packed["base"] += "="
    with pytest.raises(ValueError):
        c.unpack(packed, 2)
    raw["base"][0, 0] = np.nan
    with pytest.raises(ValueError):
        c.pack(raw, 2)


def test_shift_never_changes_statistical_players():
    words, seen, prior, scores = fixture()
    choices = c.block(words, seen, prior, {k: scores for k in c.p.CASES})
    votes = c.read(c.record(choices, seen), seen)
    votes["shifted"]["tester"]["ridge"][0, 2] = 22
    with pytest.raises(ValueError, match="Shifted"):
        c.legal(votes, seen)


def test_choices_when_ready():
    if not c.p.PICKS.exists():
        pytest.skip("Await sealed nominations")
    doc = json.loads(c.p.PICKS.read_bytes())
    assert doc["scores"] == c.TOTAL
    assert doc["plan"] == digest(c.p.PLAN)
    assert doc["training"] == digest(c.p.FIT)
    assert doc["initial"] == digest(c.p.INIT)
    assert doc["archive"] == digest(c.TAPE)
    assert doc["inspections"] == 2 * 17 * 48 * 2048
    assert doc["edits"] == 2 * 16 * 2048
