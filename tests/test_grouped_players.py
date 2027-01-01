"""Small CPU tensors test exact prefix comparison and model group boundaries."""

import numpy as np
import pytest

pytest.importorskip("torch")

from nanollm.workshop import sign_controls as g

torch = g.torch


def test_matching_bytes():
    ids = list(range(1, 24))
    base = torch.zeros((384, 1, 2), dtype=torch.bfloat16)
    x = torch.zeros_like(base[:256])
    f = g.run.fit.States(x, torch.arange(256))
    b = g.run.fit.States(base, torch.arange(384) + 160)
    hits = g.shared(f, b, ids)
    assert len(hits) == 23
    x[-1, 0, 0] = -0.0
    with pytest.raises(ValueError, match="activations"):
        g.shared(f, b, ids)
    x[-1, 0, 0] = 0.0
    f.lengths[164] = 0
    with pytest.raises(ValueError, match="markers"):
        g.shared(f, b, ids)


def test_live_group_must_match_whole_past_batch():
    raw = {name: np.zeros((256, 16), np.float32) for name in g.t.c.order(False)}
    group = {key: np.arange(384 * 16, dtype=np.float32).reshape(384, 16) for key in raw}
    old = g.t.c.pack(group, 0)
    ids = [0, 1, 2, 4, 5, 7]
    a, b, pin = g.pack(raw, group, ids, old)
    assert pin == g.t.c.stamp(old)
    assert a == g.t.pack(raw)
    out = g.t.unpack(b)
    assert not out["base"][:232].any()
    for j, i in enumerate(ids, 58):
        assert np.array_equal(out["base"][4 * j : 4 * j + 4], group["base"][4 * i : 4 * i + 4])
    group["base"][-1, -1] += 1
    with pytest.raises(ValueError, match="96 drawings"):
        g.pack(raw, group, ids, old)
    with pytest.raises(ValueError, match="disagree"):
        g.audit("miss", "a" * 64, {}, None, dict(mixed=a, scores=b), dict(mixed=b, scores=b))
