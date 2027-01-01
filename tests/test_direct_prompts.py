"""Make sure only pre-answer states are queried for every field."""

import json

import pytest

from atompile import direct_events as d
from atompile.fetch import digest
from examples.benchmark import events
from nanollm.workshop import direct_prompts as p


class Letters:
    pad = 1
    single = staticmethod(ord)

    def encode(self, t):
        return list(map(ord, t))

    def render(self, t):
        return "Q\n" + t[-300:] + "\nA\n"


def test_suffix():
    name = "torque_bid"
    q = events.packet("torque-bid")[2]
    text = Letters()
    src = p.tokens(text, name, q, exhaustive=True)
    for i, row in enumerate(q):
        at = src.positions[i, 0]
        assert src.lengths[i] == at + 1
        assert src.ids[i, : at + 1].tolist() == text.encode(
            text.render(row["prompt"]) + d.markers(name).text[0]
        )
        assert (src.ids[i, at + 1 :] == text.pad).all()

    class Changed(Letters):
        def encode(self, t):
            return super().encode(t.replace("Choice\nB", "Choice\nC"))

    with pytest.raises(ValueError, match="continuation"):
        p.tokens(Changed(), name, q, exhaustive=True)
    with pytest.raises(ValueError):
        p.tokens(text, name, q[:-1])


def test_padded_batches():
    for size in [1, 256, 381, 513, 1024]:
        w = d.width(size)
        assert w >= size and w - size < 64
        groups = d.blocks(2048, w)
        assert sum(b - a for a, b in groups) == 2048
        for a, b in groups:
            assert b > a and (b - a) * w <= d.BUDGET and a % d.FINAL == b % d.FINAL == 0
    for size in [0, True, 1025, 1.5, -1]:
        with pytest.raises(ValueError):
            d.width(size)


def test_receipt():
    if not d.TOKENS.is_file():
        pytest.skip("Awaiting the complete prompt record")
    doc = json.loads(d.TOKENS.read_bytes())
    assert doc["protocol"] == d.PIN and doc["questions"] == d.ARCHIVE
    assert doc["sources"]["library"] == digest(
        d.CONFIG.parents[1] / "src/atompile/direct_events.py"
    )
    assert doc["sources"]["encoder"] == digest(
        d.CONFIG.parents[1] / "src/nanollm/workshop/direct_prompts.py"
    )
    assert doc["script"] == digest(d.CONFIG.parents[1] / "scripts/workshop/direct_prompts.py")
    a, b = [doc["models"][x] for x in d.MODELS]
    assert a["total"]["tokens"] != b["total"]["tokens"]
    for k in d.e.EVENTS:
        x, y = [r["tasks"][k] for r in (a, b)]
        for field in [
            "markers",
            "options",
            "rows",
            "prompts",
            "queries",
            "scores",
            "allowed",
            "permitted",
            "continuations",
        ]:
            assert x[field] == y[field]
        for row in (x, y):
            assert row["markers"] == list(d.markers(k).text)
            assert row["rows"] == d.e.definition(k).count
            assert row["longest"] <= row["width"] <= 1024
            assert row["scores"] == row["continuations"] * row["rows"]
