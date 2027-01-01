"""The evidence preserves every action and binds all truncated score matrices."""

import base64

import numpy as np
import pytest

from atompile import direct_players as a


def test_receipt_layout():
    if not a.d.TOKENS.exists():
        pytest.skip("Need the two tokenizer checks")
    for model in a.d.MODELS:
        note = a.prompt(model)
        assert note["total"]["scores"] == 12811616
        parts = a.parts(model)
        assert len({a.part_name(k, i) for k, i, _, _ in parts}) == len(parts)
        assert sum(b - i for _, _, i, b in parts) == 9024
    for bad in ("", True, 4, "gpt-oss/.."):
        with pytest.raises(ValueError):
            a.names(bad)
        with pytest.raises(ValueError):
            a.pin(bad)


def test_restricted_scores():
    row = "\n".join(f"{i:02d}  00012000" for i in range(16))
    rows = [dict(prompt=row)] * 4
    rng = np.random.default_rng(17091)
    keys = ["base", "test"]
    k = "inspect_test"
    z = {q: rng.normal(size=a.d.shape(k, len(rows))).astype(np.float32) for q in keys}
    z["base"][:] = 0
    z["base"][1, 1, 4] = 1
    packed = a.compress(k, rows, keys, z)
    out, shifts = a.unpack(k, rows, keys, packed)
    for name, v in z.items():
        assert np.array_equal(out[name], a.d.decode(k, rows, v))
        assert shifts[name] == int((out[name] != v.argmax(-1)).sum())
    assert shifts["base"] == 191
    data = base64.b64decode(packed["base"]["values"])

    def change(delta):
        record = dict(
            packed, base=dict(packed["base"], values=base64.b64encode(delta).decode("ascii"))
        )
        with pytest.raises(ValueError):
            a.unpack(k, rows, keys, record)

    for tag in (0, 4, 127, 128, 255):
        change(bytes([tag]) + data[1:])
    change(data[1:])
    change(data + b"0")


@pytest.mark.parametrize("split", [k for k in a.d.e.EVENTS if k != "inspect_test"])
def test_full_scores(split):
    rows = [{}] * 3
    x = np.zeros(a.d.shape(split, 3), np.float32)
    packed = a.compress(split, rows, ["base"], dict(base=x))
    out, mask = a.unpack(split, rows, ["base"], packed)
    assert not mask and np.array_equal(out["base"], a.d.decode(split, rows, x))
    with pytest.raises(ValueError):
        a.unpack(split, rows, [], packed)
    packed["base"]["sha256"] = "3" * 64
    with pytest.raises(ValueError):
        a.unpack(split, rows, ["base"], packed)


def test_shortlist_ties():
    scores = np.zeros((2, 48, 128), np.float32)
    okay = np.full((2, 128), True)
    okay[:, 0] = False
    data = a.shortened(scores, okay)
    assert data[:6] == bytes([1, 2, 0] * 2)
    with pytest.raises(ValueError):
        a.recover(bytes([2, 1, 0]) + data[3:], okay)
    with pytest.raises(ValueError):
        a.recover(bytes([1, 2, 6]) + data[3:], okay)
    with pytest.raises(ValueError):
        a.shortened(scores, np.zeros_like(okay))


def test_portable_probabilities(monkeypatch):
    """A different last bit of exp must not propagate into a submitted answer."""
    k = "support_repair"
    x = np.arange(16, dtype=np.float32).reshape(4, 1, 4)
    rows = [{}] * 4
    packet = a.compress(k, rows, ["base"], {"base": x})
    expected = a.d.decode(k, rows, x)
    assert expected.shape == (4, 4)
    monkeypatch.setattr(a.d, "decode", lambda *args: np.nextafter(expected, 1.0))
    portable, _ = a.unpack(k, rows, ["base"], packet)
    assert expected.tobytes() == portable["base"].tobytes()
    packet["base"]["votes"] = base64.b64encode((expected + 0.001).astype("<f8").tobytes()).decode(
        "ascii"
    )
    with pytest.raises(ValueError, match="probability"):
        a.unpack(k, rows, ["base"], packet)
