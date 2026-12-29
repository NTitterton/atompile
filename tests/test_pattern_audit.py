"""Independent mean-loss checks and policy names."""

import numpy as np
import pytest

from nanollm.workshop import pattern_audit as audit


def test_reference_replay_in_small_blocks():
    rng = np.random.default_rng(526)
    n = 34
    idx = rng.permutation(n)
    features = rng.normal(size=(n, 16, 4))
    anchor = rng.normal(size=(n, 16, 4))
    tester = rng.normal(size=(n, 8))
    raw = rng.integers(0, 10**12, (n, 8, 16, 256), dtype=np.int64)
    codes = audit.a.digit_table([0, 1, 2, 3, 4**16 - 1])
    cfg = audit.run.enc.settings()
    expected = audit.a.reference(features, raw[idx], anchor[idx], tester, codes, cfg)
    actual = audit.replay(features, tester, idx, raw, anchor, codes, cfg)
    assert set(expected) == set(actual)
    for k in expected:
        np.testing.assert_allclose(expected[k], actual[k], atol=1e-12, rtol=0)
    means = {k: float(vals.mean()) for k, vals in actual.items()}
    summary = {"examples": n}
    note = dict(**summary, **means, norms=[1.1, 0.3])
    assert audit.compare(note, summary, expected, True) < 1e-12
    for replacement in (
        dict(norms=[0]),
        dict(norms=[1, -2]),
        dict(illegal=1),
        dict(loss=np.nan),
        dict(examples=n + 1),
        dict(reward=np.inf),
    ):
        with pytest.raises(ValueError):
            audit.compare(note | replacement, summary, expected, True)


def test_identity():
    assert audit.run.source()[audit.run.__name__] == audit.digest(audit.Path(audit.run.__file__))
    assert set(audit.run.a.ARMS) == set(audit.fit.POLICIES)
    assert tuple(audit.run.enc.settings()["seeds"]) == audit.run.SEEDS
