"""No training row can select a failed probe, its own outcome, or a weaker teacher."""

import json

import numpy as np
import pytest

from atompile import inspection_training as dev

p = dev.p


def test_integer_digest_includes_metadata():
    x = np.arange(120, dtype=np.int32).reshape(3, 40)
    assert dev.mark(x) == dev.mark(x.astype(">i4")) == dev.mark(np.asfortranarray(x))
    assert dev.mark(x) != dev.mark(x.ravel())
    assert dev.mark(x) != dev.mark(x.astype(np.uint32))
    with pytest.raises(ValueError):
        dev.mark(x * 0.0)


def test_teacher_needs_starts_and_a_positive_net_gain():
    loss = np.zeros((3, 48, 128), dtype=bool)
    gain = loss.copy()
    loss[:, :3, 0] = True
    gain[:, :3, 1] = True
    gain[:2, 1:3, 2] = True
    loss[1, 2, 3] = True
    gain[0, (6, 8), 0] = True
    strict, target = dev.teaching(loss, gain)
    assert np.nonzero(strict)[0].tolist() == [0, 0]
    assert [np.flatnonzero(row).tolist() for row in target] == [[6, 8], [1], []]
    with pytest.raises(ValueError):
        dev.teaching(gain, gain)
    with pytest.raises(ValueError):
        dev.teaching(loss, gain.astype(np.uint8))


def test_training_has_no_new_panel(monkeypatch):
    monkeypatch.setattr(p, "EVAL", 0)
    with pytest.raises(ValueError):
        dev.solve(["0" * 16], np.ones((1, 49, 128), dtype=np.uint8))


def test_initial_only_controls():
    rng = np.random.default_rng(10)
    words = ["".join(map(str, row)) for row in rng.integers(0, 4, (64, 16))]
    states = rng.integers(0, 3, (64, 49, 128), dtype=np.uint8)
    states[:, 0, 0] = 0
    rates = p.r.estimate(words, states)
    geometry, _ = dev.model.solve(words, np.zeros((64, 48), dtype=np.int64), validate=False)
    rules = dev.Rules(
        geometry, rates, *(p.r.correct(words, states, rates, rich) for rich in (False, True))
    )
    observed = states[:16, 0]
    design, test, hazard = rules.predict(words[:16], observed)
    assert tuple(design) == p.DESIGNERS[:3]
    assert set(test) == set(p.TESTERS[:4])
    assert hazard.shape == (16, 48, 128)
    assert np.all(hazard[:, :, 0] == np.rint(np.log(p.FLOOR) * p.r.SCALE))
    for picks in test.values():
        assert np.all(np.take_along_axis(observed, picks, axis=1))
    with pytest.raises(ValueError):
        rules.predict(words[:16], states[:16])


def test_receipt_if_available():
    if not p.DEV.exists():
        pytest.skip("Await the input record")
    d = json.loads(p.DEV.read_bytes())
    assert d["protocol"] == p.PIN
    assert d["training"]["proposals"] == 122880
    assert d["training"]["strict_wins"] == 591 + 2330
    assert [v["size"] for v in d["folds"]] == [320] * 8
    assert [v["ids"] for v in d["folds"]] == [
        dev.mark(np.arange(j, p.TRAIN, 8, dtype=np.int64)) for j in range(8)
    ]
    teach = d["teaching"]
    assert teach["probes"] == d["training"]["any_loss"]
    assert sum(teach[k] for k in ("strict", "fallback", "skip")) == p.TRAIN
