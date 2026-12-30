"""Single-tooth correction, angular reconstruction and input validation."""

import numpy as np
import pytest

from atompile import one_tooth as r

q, c = r.q, r.c


def example(phase_count):
    # Changing tooth 15 and tooth 0 together looks cheap under the
    # additive model, but only one of them should actually change.
    a, b = np.indices((4, 4)).reshape(2, -1)
    y = ((a != 3) * 20 + (b != 1) * 10 + ((a == 3) & (b == 1)) * 40).astype("<i4")
    sites = ((0, 15),) + ((),) * (c.ANGLES - 1)
    ticks = np.zeros((16 + c.ANGLES - 1, 38), dtype="<i4")
    ticks[:16, :] = y[:, None]
    panel = c.Panel("train", sites, ticks)
    terms = c.windows(panel.sums())
    p = q.Feedback.measure("0" * 16, c.band(terms, 0) * phase_count, phase_count)
    return p, [panel] * phase_count, [terms] * phase_count


def test_action_order():
    p, _, _ = example(1)
    seq = r.drawings(p)
    assert len(np.unique(seq, axis=0)) == 49
    assert q.encode(seq[0]) == "3" + "0" * 14 + "1"
    assert q.encode(seq[1]) == "0" * 15 + "1"
    assert q.encode(seq[46]) == "3" + "0" * 15
    np.testing.assert_array_equal((seq[1:] != seq[0]).sum(1), np.ones(48))
    np.testing.assert_array_equal(
        seq[1 + np.arange(48), np.repeat(np.arange(16), 3)], p.order[:, 1:].ravel()
    )


@pytest.mark.parametrize("phases", [1, 2])
def test_seam_and_balance(phases):
    p, panels, ws = example(phases)
    estimated, y, illegal, missing, clipped = r.response(p, set(), panels, 0, ws)
    assert not illegal.any() and not missing.any() and not clipped.any()
    assert estimated.max(1).argmin() == 0 and r.candidates(y[None], phases).item() == 46
    assert y[0, 0] == 1600 * phases and y[46, 0] == 100 * phases
    ban = q.game.read("3" + "0" * 15)
    altered = r.response(p, {ban}, panels, 0, ws)
    assert altered[2].sum() == 1 and altered[2][46]
    assert altered[1][46, 0] == p.fine + 100 * phases
    assert r.candidates(altered[1][None], phases).item() == 47
    with pytest.raises(ValueError):
        r.response(p, set(), panels, 0, [t + 1 for t in ws])


def test_signed_and_stops():
    rng = np.random.default_rng(56972)
    p, [panel], _ = example(1)
    values = rng.integers(-1400, 1400, panel.ticks.shape, dtype="<i4")
    values[17, 0] = c.MIN
    values[18, 1] = c.CLIP + 17
    panel = c.Panel("train", panel.sites, values)
    seq = r.drawings(p)
    direct = r.signed_rows(panel, seq, 15)
    for word, row in zip(seq, direct, strict=True):
        np.testing.assert_array_equal(row, panel.at(q.encode(word))[:, 30:38])
    terms = c.windows(panel.sums())
    obs = q.Feedback.measure("0" * 16, c.band(terms, 0), 1)
    result = r.response(obs, set(), [panel], 0, [terms])
    assert result[3].sum() == result[4].sum() == 49
    with pytest.raises(ValueError):
        r.signed_rows(panel, seq, 16)


def test_plain_and_guided():
    x = np.zeros((3, 49, 8), dtype=np.int64)
    x[:, 1] = 1
    x[0, 0] = 1
    x[1, 2] = -150 * c.DENOM
    x[2, 0] = 9000 * c.DENOM
    z = np.zeros((3, 64), dtype=np.float32)
    a = r.prior("guided", x, 1)
    np.testing.assert_array_equal(a, r.prior("guided", x * 2, 2))
    assert a[2, 0] == r.FLOOR and a[1, 0] == -1
    assert r.logits(z, a).argmax(1).tolist() == [2, 2, 2]
    z[:, :4] = 1
    np.testing.assert_array_equal(r.logits(z, a), a)
    z[:, 1] = 1.5
    assert r.logits(z, a).argmax(1).tolist() == [1, 2, 1]
    assert r.logits(z, r.prior("plain", x, 1)).argmax(1).tolist() == [1, 1, 1]
    z[1, 6] = np.nan
    with pytest.raises(ValueError):
        r.logits(z, a)


def test_hindsight_and_validation():
    y = np.zeros((3, 49, 8), dtype=np.int64)
    y[0, 1, 0] = 100
    y[1, 0, 3] = 1
    actions = np.array([1, 2, 0])
    d = r.summary(actions, y, 1)
    assert d["held"] == d["improved"] == d["equal"] == d["worse"] == 1
    assert d["optimal"] == 2 and d["exact"] == 1
    with pytest.raises(ValueError):
        r.candidates(-y, 1)
    with pytest.raises(ValueError):
        r.candidates(y, True)
    with pytest.raises(ValueError):
        r.prior("other", y, 1)
    with pytest.raises(ValueError):
        r.summary(actions + 48, y, 1)


def test_training_receipt():
    from nanollm.workshop import one_tooth_inputs as d

    spec = d.settings()
    assert spec["version"] == "one-tooth-1"
    if not d.TRAIN.exists():
        pytest.skip("Awaiting the single-tooth training outcomes")
    predicted, actual, teacher = d.training(d.digest(d.TRAIN))
    assert predicted.shape == actual.shape == (1024, 49, 8)
    assert len(teacher) == 1024
    assert (teacher != 0).sum() == 1018
    greedy = predicted.max(2).argmin(1)
    details = r.summary(greedy, actual, 1)
    assert details["improved"] == 883 and details["worse"] == 138
