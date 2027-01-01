"""Test the answer-free marker boundaries before the pinned tokenizer check."""

import re

import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import brake_tokens as e  # noqa: E402


class Stub:
    revision = e.p.REVISION
    pad = 99999

    def single(self, v):
        return ord(v)

    def render(self, text):
        return "<s>" + text + "<a>"

    def encode(self, text):
        if text.startswith("<s>"):
            _, text = text.split("<a>")
            ids = list(range(200))
        else:
            ids = []
        for v in re.findall(r" [0-3]{2}:[0-3]{3}/[0-3]{3}@[01][0-9]:[0-5]{3}=", text):
            ids.extend([int(v[1:3])] * 11)
        if text.endswith(("0", "1")):
            ids.append(ord(text[-1]))
        return ids


def test_prefix():
    cfg = e.p.settings()
    drafts = [e.d.pattern(e.d.REFERENCE, k) for k in e.d.PAIRS[:4]]
    a = e.batch(Stub(), drafts, cfg, exhaustive=True)
    assert a.ids.shape == (4, 384) and a.lengths.shape == (4, 16)
    assert a.description["rows"] == 4 and a.description["tokens"] == 1504
    assert a.lengths.tolist() == [list(range(210, 376, 11))] * 4
    assert (a.ids[:, 376:] == 99999).all()
    assert a.ids[:, a.lengths[0]].tolist() == [list(map(int, e.d.ACTIONS))] * 4
    for bad in (drafts[:3], drafts + [drafts[0]] * 4):
        with pytest.raises(ValueError):
            e.batch(Stub(), bad, cfg, exhaustive=True)
    changed = Stub()
    changed.revision = "a" * 40
    with pytest.raises(ValueError):
        e.batch(changed, drafts, cfg)


def test_token_boundary():
    class Merge(Stub):
        def encode(self, text):
            ids = super().encode(text)
            return ids[:-1] if text.endswith("=1") else ids

    cfg = e.p.settings()
    with pytest.raises(ValueError, match="ambiguity"):
        e.encode(Merge(), "XY" + "0" * 14, cfg["encoding"], [48, 49], exhaustive=True)


def test_receipt():
    if not e.p.TOKENS.exists():
        pytest.skip("Awaiting all prompt groups")
    note = e.d.read(e.p.TOKENS, e.digest(e.p.TOKENS))
    assert note["nonpad"] == 947520 and note["markers"] == 40320
    assert len(note["groups"]["train"]) == 5
    assert len(note["groups"]["test"]) == 2
    assert note["groups"]["repeat"]["0"]["last_batch"] == 8
    for split in e.d.PANELS:
        for entry in note["groups"][split].values():
            assert entry["tokens"]["queries"] == 16
            assert entry["tokens"]["used"] == 376
