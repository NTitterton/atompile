"""Float32 scores, shifted observations and direct contacts use a fixed ordering."""

import numpy as np
import pytest

from atompile import inspection_replay as r

m = r.m


def test_readouts(monkeypatch):
    monkeypatch.setattr(m, "N", 2)
    words = m.refine.FIRST
    requests = [m.request(i, w, m.s.Outcome(i + 1, 0, "b" * 64)) for i, w in enumerate(words)]
    predictions = [
        dict(id=i, word=w, player=name, logits=[0.25] * length)
        for i, w in enumerate(words)
        for name, length in m.c.WIDTH.items()
    ]
    source = {"requests": requests, "predictions": predictions}
    monkeypatch.setattr(m.joined, "rows", lambda db, k, s: iter(source[k]))
    for i in range(2):
        raw = m.readout(None, i, "shifted")
        assert raw["model_input"] == requests[1 - i]["initial"]
        assert raw["seen"] == requests[i]["initial"] == m.readout(None, i)["model_input"]
        assert raw["draft"] == words[i]
        assert len(raw["logits"]) == 19
        assert raw["logits"]["base"].shape == (1, 176)
        assert raw["logits"]["base"].dtype == np.float32
        assert sum(v.size for v in raw["logits"].values()) == 1760
    predictions[1]["logits"][0] = np.nan
    with pytest.raises(ValueError):
        m.readout(None)
    predictions[1]["logits"][0] = 0.25
    predictions[1], predictions[2] = predictions[2], predictions[1]
    with pytest.raises(ValueError):
        m.readout(None)


def test_direct_blank():
    key = m.starts.key_data(0)
    name = m.refine.FIRST[0]
    data = dict(drive=key["motor"], start=key["start"], result={})
    with pytest.raises(ValueError, match="conditions"):
        r.launch(name, 0, "20fs", data, {}, 1.0)
    with pytest.raises(ValueError, match="conditions"):
        r.launch(name, 0, "5fs", dict(data, drive="bad"), {}, 1.0)
    with pytest.raises(ValueError, match="selected"):
        list(r.direct_rows(None, {}, [(name, 0)], [[name, False, data, data]]))


def test_checks_stay_assigned():
    rows = [list(m.g.edits(w)) for w in m.refine.FIRST]
    ids = {k: np.zeros((2, 48), dtype=np.int64) for k in m.p.DETAIL}
    keys = m.refine.selected(rows, ids)
    assert len(keys) == 98
    ids["league"][0, 0] = 127
    assert len(m.refine.selected(rows, ids)) == 100
