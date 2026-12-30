"""No sector response or model receipt is an input to the combined dictionary."""

import json

import pytest

from nanollm.workshop import bounded_inputs as b


def test_cannot_change_gears(monkeypatch):
    letters = [[-1, [1, 3], 11, 219, 8, 700], [1, [4, 6], 99, 304, 5, 5]]
    parent = "0" * 64
    chain = sorted(letters, key=lambda c: b.t.order(parent, c[0], c[1]))
    row = dict(
        pairs=[[chain.index(x) for x in letters]], chains=chain, parent=parent, screen="+", id="x"
    )
    monkeypatch.setattr(b.w, "frozen", lambda pin: ([], [row]))
    with pytest.raises(ValueError, match="Changed fresh chain counts"):
        b.resolve("a" * 64)


def test_vocabulary_guard(tmp_path, monkeypatch):
    path = tmp_path / "tokens.json"
    path.write_text("{}")
    monkeypatch.setattr(b, "TOKENS", path)
    with pytest.raises(ValueError, match="sealed token plan"):
        b.checked(None, None, "a" * 64)


def test_dictionary():
    if not b.TOKENS.exists():
        pytest.skip("New dictionary not sealed")
    result = json.loads(b.TOKENS.read_bytes())
    rows, panel = b.resolve(b.digest(b.w.PLAN))
    assert result["labels"] == b.t.fingerprint(list(panel.labels))
    assert result["indices"] == b.t.fingerprint(panel.index.tolist())
    assert panel.stats(rows) == tuple(
        result[k] for k in ("drawings", "chains", "distinct", "trades")
    )
    assert result["tail"] == 9 and result["group"] == 96
    assert result["independent_tokens"] == 136 * result["distinct"]
    assert all(
        0 <= x["distinct"] <= result["distinct"]
        and x["distinct"] <= x["instances"] <= result["chains"]
        for x in result["familiar"].values()
    )
