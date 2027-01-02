"""Test the answer-free marker boundaries before the pinned tokenizer check."""

import re

import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import outer_pairs as e  # noqa: E402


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
            ids = list(range(168))
        else:
            ids = []
        for v in re.findall(
            r" [0-3]{2}:[0-3]{3}[0-39]{2}/[0-3]{3}[0-39]{2}@[01][0-9]:[0-5]{3}=", text
        ):
            ids.extend([int(v[1:3])] * 13)
        if text.endswith(("0", "1")):
            ids.append(ord(text[-1]))
        return ids


@pytest.mark.parametrize("view", e.outer.VIEWS)
def test_prefix(view):
    cfg = e.outer.settings()
    drafts = [e.d.pattern(e.d.REFERENCE, k) for k in e.d.PAIRS[:4]]
    a = e.batch(Stub(), drafts, cfg, view, exhaustive=True)
    assert a.ids.shape == (4, 384) and a.lengths.shape == (4, 16)
    assert a.description["rows"] == 4 and a.description["tokens"] == 1504
    assert a.lengths.tolist() == [list(range(180, 376, 13))] * 4
    assert (a.ids[:, 376:] == 99999).all()
    assert a.ids[:, a.lengths[0]].tolist() == [list(map(int, e.d.ACTIONS))] * 4
    for bad in (drafts[:3], drafts + [drafts[0]] * 4):
        with pytest.raises(ValueError):
            e.batch(Stub(), bad, cfg, view, exhaustive=True)
    changed = Stub()
    changed.revision = "a" * 40
    with pytest.raises(ValueError):
        e.batch(changed, drafts, cfg, view)


def test_token_boundary():
    class Merge(Stub):
        def encode(self, text):
            ids = super().encode(text)
            return ids[:-1] if text.endswith("=1") else ids

    cfg = e.outer.settings()
    with pytest.raises(ValueError, match="ambiguity"):
        e.encode(Merge(), "XY" + "0" * 14, cfg["encoding"], [48, 49], "visible", exhaustive=True)


def test_receipt():
    if not e.outer.TOKENS.exists():
        pytest.skip("Awaiting input groups")
    doc = e.d.read(e.outer.TOKENS, e.digest(e.outer.TOKENS))
    assert doc["version"] == e.outer.VERSION and doc["protocol"] == e.outer.PIN
    assert doc["nonpad"] == 1804800 and doc["markers"] == 76800
    for split in e.outer.SPLITS:
        for i, count in enumerate(e.p.PARTS[split]):
            a, b = [doc["groups"][v][split][str(i)] for v in e.outer.VIEWS]
            assert a["drafts"] == b["drafts"] and a["view"] == "masked" and b["view"] == "visible"
            assert a["tokens"]["rows"] == b["tokens"]["rows"] == count
            assert a["tokens"]["inputs"] != b["tokens"]["inputs"]
            assert a["tokens"]["positions"] == b["tokens"]["positions"]
            assert a["last_batch"] == b["last_batch"] == 16


def test_only_the_two_outer_tokens_can_change():
    import numpy as np

    expected = [180 + i * 13 + offset for i in range(16) for offset in (-8, -5)]
    a = np.zeros((3, 384), np.int64)
    b = a.copy()
    b[:, expected] = 5
    assert e.check_pair(a, b) == expected
    for index in (0, 172, 180, 375, 380):
        c = b.copy()
        c[1, index] = 0 if index == 172 else 2
        with pytest.raises(ValueError):
            e.check_pair(a, c)
    a[1, 172] = 2
    with pytest.raises(ValueError):
        e.check_pair(a, b)
    with pytest.raises(ValueError):
        e.check_pair(a, b[:2])
