"""The tester knows the proposed edit and the starts on the original, never the answers."""

import numpy as np
import pytest

from atompile import inspection_rules as r


def test_crossing_the_margin_is_not_a_loss():
    passed = np.ones((1, 49, 128), dtype=bool)
    extra = passed.copy()
    extra[:, 1:] = False
    levels = r.flags(passed, extra)
    assert levels.dtype == np.uint8 and levels.max() == 2
    out, back = r.changes(levels)
    assert not out.any() and not back.any()
    passed[0, 0, 0] = False
    with pytest.raises(ValueError):
        r.flags(passed, extra)


def test_previous_end_becomes_the_start_of_a_reverse_move():
    w = ["0" * 16, "1" + "0" * 15]
    groups = np.ones((2, 49, 128), dtype=np.uint8)
    # At start 7, A -> B breaks a pass. Starting with B -> A restores a
    # stronger pass, which supplies a second observation of the risk at A.
    groups[0, 1, 7] = 0
    groups[1, 0, 7] = 0
    groups[1, 1, 7] = 2
    v = r.estimate(w, groups)
    assert v.seen[1, :, 7].tolist() == [0, 1, 1]
    assert v.flipped[1, :, 7].tolist() == [0, 1, 1]
    assert v.seen[4, :, 7].tolist() == [2, 0, 0]
    assert v.flipped[4, :, 7].tolist() == [2, 0, 0]
    loss, gain = v.conditional(w, groups[:, 0])
    assert loss[0, 0, 7] == pytest.approx((1 + 20 * 2 / 5) / 21)
    assert gain[1, 0, 7] == pytest.approx(2 / 5)
    assert gain[0, 0, 7] == loss[1, 0, 7] == 0.0
    with pytest.raises(ValueError):
        v.conditional(["3" * 16], groups[:1, 0])
    with pytest.raises(ValueError):
        r.Rates(v.seen, v.flipped + 1)
    with pytest.raises(ValueError):
        v.risks(-1)


def test_only_working_starts_can_be_probed():
    status = np.ones((2, 128), dtype=np.uint8)
    status[0, 0] = 0
    status[:, 2] = 2
    q = np.zeros((2, 48, 128))
    q[:, 20, 2] = 1
    chosen = r.top(q, status)
    assert chosen[:, 20].tolist() == [2, 2]
    assert chosen[:, 21].tolist() == [1, 0]
    assert r.hits(q > 0, chosen).sum() == 2
    with pytest.raises(ValueError):
        r.top(q, status * 0)
    with pytest.raises(ValueError):
        r.hits(q > 0, chosen - 1)
    q[0, 20, 0] = np.nan
    with pytest.raises(ValueError):
        r.top(q, status)


def test_geometry_and_launch_observations_are_distinct():
    a = np.zeros((1, 48, 128))
    b = a.copy()
    a[0, :, 0] = 0.6
    b[0, :, 1] = 0.2
    geo = np.zeros((1, 48), dtype=np.int64)
    geo[0, 1] = r.SCALE
    score = r.protection(a, b, geo)
    assert score[0, 0] == round(np.log(0.4 * 0.2) * r.SCALE)
    assert score[0, 1] - score[0, 0] == int(r.SCALE * 0.15)
    with pytest.raises(ValueError):
        r.protection(a, a, geo)


def test_ridge_never_sees_the_outcomes_being_predicted():
    words = [str(k) * 16 for k in range(4)]
    v = np.ones((4, 49, 128), dtype=np.uint8)
    v[:, 0, 5] = 2
    v[:2, 2:, 1] = 0
    fit = r.estimate(words, v)
    corr = r.correct(words, v, fit)
    frozen = corr.predict(words, v[:, 0])
    assert frozen.shape == (4, 128)
    v[:, 1:] = 0
    np.testing.assert_array_equal(frozen, corr.predict(words, v[:, 0]))
    for wrong in (v, v[:, 0].astype(float), v[:, 0] + 2):
        with pytest.raises(ValueError):
            corr.predict(words, wrong)
    with pytest.raises(ValueError):
        corr.predict([words[0]] * 4, v[:, 0])
