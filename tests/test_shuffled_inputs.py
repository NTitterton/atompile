"""Keep exact option token identities and the unshuffled token boundaries."""

import json
import re

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import shuffled_cuts as t  # noqa: E402

s = t.policy


class Tiny:
    pad = 99999
    revision = s.p.REVISION

    def single(self, v):
        return ord(v)

    def render(self, v):
        return "<s>" + v + "<a>"

    def encode(self, text):
        ids = []
        if text.startswith("<s>"):
            _, text = text.split("<a>")
            ids.extend(range(200))
        for m in re.finditer(r" (\d\d):(\d{3})/(\d{3})@(\d\d):(\d{3})=", text):
            a, b, c, d, e = map(int, m.groups())
            ids.extend([90, a, 91, b, 92, c, 93, d, 91, e, 94])
        if text.endswith(("0", "1")):
            ids.append(ord(text[-1]))
        return ids


def test_ordered_token_identity():
    maps = s.orders("test", "shuffled")[:3]
    original = np.arange(3 * 16 * 11).reshape(3, 16, 11)
    check = t.ordered(original, maps)
    assert not np.shares_memory(check, original)
    for i, (a, b) in enumerate(maps):
        for j in range(16):
            for k in range(11):
                origin = a[j] if k in (1, 3, 5) else b[j] if k in (7, 9) else j
                assert check[i, j, k] == original[i, origin, k]
    with pytest.raises(ValueError):
        t.ordered(original, maps[:-1])


@pytest.mark.parametrize("view", s.VIEWS)
def test_full_batch(view):
    words = ["X01231" + format(i, "09b").replace("1", "2") + "Y" for i in range(480)]
    assert len(set(words)) == 480
    j, a, plan = next(t.chunks(Tiny(), "b" * 64, words, "test", view, reverse=True))
    assert j == 1 and plan["index"] == 1 + 2 * s.VIEWS.index(view)
    assert plan["tokens"]["tokens"] == 90240
    assert a.lengths.tolist() == [list(range(210, 376, 11))] * 240
    ids = a.ids.numpy()[:, 200:376].reshape(240, 16, 11)
    pairs = s.orders("test", view)[240:]
    assert ids[:, :, 1].tolist() == [[int(s.d.ACTIONS[i]) for i in v[0]] for v in pairs]
    assert ids[:, :, 7].tolist() == [list(v[1]) for v in pairs]


def test_digit_boundary():
    case = "X00000101221000Y"
    enc = s.p.settings()["encoding"]
    pair = s.orders("test", "shuffled")[13]
    prompt, tokens = t.encode(Tiny(), case, enc, pair, [48, 49], True)
    assert len(tokens) == 384 and prompt.endswith("=")
    with pytest.raises(ValueError):
        t.encode(Tiny(), case, enc, pair, [49, 48], True)


def test_full_input_receipt():
    if not s.TOKENS.exists():
        pytest.skip("Awaiting input inventory")
    receipt = json.loads(s.TOKENS.read_bytes())
    assert receipt["rows"] == 3360
    assert receipt["tokens"] == 1_263_360
    assert receipt["markers"] == 53_760
    assert len(receipt["groups"]["train"]) == 5 and len(receipt["groups"]["test"]) == 6
    assert receipt["plan"] == t.digest(s.PLAN)
