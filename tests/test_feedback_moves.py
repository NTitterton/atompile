"""No measured trials are available to this decoder."""

import copy

import numpy as np
import pytest

from atompile import feedback_moves as d


def inputs(n):
    obs = d.g.q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64))
    train = d.g.game.requests("train")
    raw = {p: {k: np.zeros((n, z), dtype="<f4") for k, z in d.columns(p).items()} for p in d.VIEWS}
    lib = (train, [obs.draft] * len(train), np.broadcast_to(np.int64(0), (len(train), 432, 8)))
    return raw, [obs] * n, lib


def test_prompt_matched_baselines(monkeypatch):
    monkeypatch.setattr(d.old, "N", 2)
    values, obs, lib = inputs(3)
    req = d.api.REQUESTS[:3]
    name = d.key("plain", "informed", d.a.DESIGNERS[1])
    other = d.key("informed", "informed", d.a.DESIGNERS[1])
    tester = d.key("plain", "informed", d.a.TESTERS[0])
    raw = values["informed"]
    raw["base"][0, 0] = 8
    raw["base"][2, 435] = 1
    raw[name][0, 15 * 27] = 2
    raw[tester][2, 3] = 0.95
    raw[tester][2, 4] = 0.1
    result = d.decode(values, obs, set(), lib, requests=req)
    assert len(result["words"]) == 41 and len(result["testers"]) == 12
    assert result["actions"][name][0] == 15 * 27
    assert result["words"][name][0] == "1" + "0" * 14 + "1"
    assert result["words"][other][0] == "0" * 14 + "11"
    assert result["words"][other] == result["words"]["additive"]
    assert result["testers"][tester] == [0, 0, 4]
    assert result["actions"]["raw/informed"][0] == 0
    assert result["ties"]["raw/plain"] == 3
    assert result["logits"] == 3 * 2 * (440 + 2 * (432 * 9 + 8 * 3))
    probs = d.verify(result, obs, set(), lib, requests=req)
    assert set(probs) == set(d.TESTERS)
    assert probs[tester][2, 3] < probs[tester][2, 4]
    np.testing.assert_allclose(probs[tester].sum(1), 1)
    assert result["incumbent"] == [0] * 3
    for field, key, value in (
        ("actions", name, True),
        ("actions", "additive", 0),
        ("words", name, "0" * 16),
        ("testers", tester, 7),
        ("actions", other, 432),
    ):
        changed = copy.deepcopy(result)
        changed[field][key][0] = value
        with pytest.raises(ValueError):
            d.verify(changed, obs, set(), lib, requests=req)
    altered = copy.deepcopy(result)
    altered["tester_residuals"][tester] = "0000807f" + altered["tester_residuals"][tester][8:]
    with pytest.raises(ValueError, match="logits"):
        d.validated(altered, 3)


def test_wrong_arrays():
    raw, obs, lib = inputs(2)
    v = raw["plain"]
    assert len(d.signature(v, "plain", 2)) == 25
    for val in (np.empty((2, 441), dtype="<f4"), v["base"].astype("<f8"), v["base"] + np.inf):
        with pytest.raises(ValueError):
            d.signature(dict(v, base=val), "plain", 2)
    with pytest.raises(ValueError):
        d.signature(v, "informed", 2)
    with pytest.raises(ValueError):
        d.decode({"plain": v}, obs, set(), lib, requests=d.api.REQUESTS[:2])
    with pytest.raises(ValueError):
        d.key("plain", "informed", "base")
    with pytest.raises(ValueError):
        d.unpack_testers({})
