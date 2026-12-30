"""Best Reply choices have no access to paired measurements."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import reply_actions as m


def fixture(n):
    ref = m.ref
    probe = m.g.q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64))
    train = m.g.game.requests("train")
    lib = train, [probe.draft] * len(train), np.broadcast_to(np.int64(0), (len(train), 432, 8))
    requests = ref.api.REQUESTS[:n]
    original = {
        v: {k: np.zeros((n, width), dtype="<f4") for k, width in ref.columns(v).items()}
        for v in m.MODES
    }
    panels = {}
    for i, mode in enumerate(m.MODES):
        x = original[mode]
        x["base"][1, i] = 1.5
        x[m.anchor(mode, m.SEEDS[1])][0, 6] = 1
        panels[mode] = {
            k: x[k].copy() if k in x else np.zeros((n, width), dtype="<f4")
            for k, width in m.columns(mode).items()
        }
    probes = [probe] * n
    earlier = ref.decode(original, probes, set(), lib, requests=requests)
    return panels, earlier, probes, lib, requests


def test_compare_actions_and_check_unchanged_controls():
    raw, prev, obs, lib, requests = fixture(3)
    k = m.key("plain", m.SEEDS[0], "floor")
    j = m.key("informed", m.SEEDS[0], "reply")
    raw["plain"][k][0, 405] = 1
    raw["informed"][j][1, 1] = 2

    def run():
        return m.decode(raw, prev, obs, set(), lib, requests=requests)

    data = run()
    assert data["logits"] == 3 * 2 * (440 + 9 * 432)
    assert set(data["actions"]) == set(m.DESIGNERS) and len(data["actions"]) == 12
    assert data["words"][k][0] == "1" + "0" * 14 + "1" and data["ties"][k] == 2
    assert data["actions"][j][1] == 1
    assert data["actions"][m.key("plain", m.SEEDS[0], "reply")] == prev["actions"]["additive"]
    for key in m.references("plain"):
        raw["plain"][key][2, 1] = 0.1
        with pytest.raises(ValueError, match="supervised"):
            run()
        raw["plain"][key][2, 1] = 0
    prev["actions"][m.anchor("informed", m.SEEDS[2])][0] = 431
    with pytest.raises(ValueError, match="decision"):
        run()


def test_corruption():
    raw, prev, obs, lib, requests = fixture(2)
    k = m.DESIGNERS[0]
    data = m.decode(raw, prev, obs, set(), lib, requests=requests)
    for field, value in [
        ("words", "0" * 16),
        ("actions", True),
        ("actions", 432),
        ("words", "123"),
    ]:
        bad = deepcopy(data)
        bad[field][k][0] = value
        with pytest.raises(ValueError):
            m.verify(bad, prev, obs)
    bad = deepcopy(data)
    bad["ties"][k] = 3
    with pytest.raises(ValueError):
        m.verify(bad, prev, obs)
    with pytest.raises(ValueError):
        m.signature(raw["plain"], "informed", 2)
    for x in (
        np.ones((2, 432)),
        np.ones((1, 432), np.float32),
        np.full((2, 432), np.nan, np.float32),
    ):
        bad = {**raw["plain"], k: x}
        with pytest.raises(ValueError, match="logits"):
            m.signature(bad, "plain", 2)
    with pytest.raises(ValueError):
        m.key("plain", 0, "reply")
