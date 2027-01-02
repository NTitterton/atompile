"""Frozen references, exact reversed marker order and score comparisons."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import separate_cuts as m
from atompile.fetch import digest


def test_layout_and_protocol():
    spec = m.settings()
    assert spec["seeds"] == list(m.p.SEEDS)
    a = m.layout()
    assert len(a["positions"]) == len(a["branches"]) == 384
    assert a["branches"][:200] == [0] * 200 and a["positions"][:200] == list(range(200))
    assert a["branches"][-8:] == [-1] * 8
    for i, j in enumerate(a["targets"], 1):
        assert a["branches"][j - 10 : j + 1] == [i] * 11
        assert a["positions"][j - 10 : j + 1] == list(range(200, 211))
    assert len(a["targets"]) == 16


def test_intact_reversal():
    for split, views in (("train", ["shuffled"]), ("test", m.original.VIEWS)):
        for view in views:
            np.testing.assert_array_equal(m.indices(split, view), m.original.indices(split, view))
    a = m.indices("test", "shuffled")
    b = m.indices("test", "reversed")
    c = m.indices("test", "mirrored")
    assert a.shape == b.shape == c.shape == (480, 2, 16)
    np.testing.assert_array_equal(a[:, :, ::-1], b)
    np.testing.assert_array_equal(c[:, 0], b[:, 0])
    np.testing.assert_array_equal(c[:, 1], a[:, 1])
    with pytest.raises(ValueError):
        m.orders("train", "reversed")


def test_logit_compare():
    rows = np.arange(8 * 16 * 2, dtype=np.float32).reshape(8, 16, 2)
    raw = dict(packed=np.concatenate((rows, rows[:, ::-1])).tolist(), alone=rows[0].tolist())
    score = m.compare(raw)
    assert score["reversed"] == dict(scores=256, changed=0, maximum=0, mean=0)
    assert score["alone"]["scores"] == 32
    raw["packed"][8][15][0] = 1
    assert m.compare(raw)["reversed"] == dict(scores=256, changed=1, maximum=1, mean=1 / 256)
    raw["alone"][1][1] = float("nan")
    with pytest.raises(ValueError):
        m.compare(raw)
    with pytest.raises(ValueError):
        m.differences([[0]], [0])


def test_public_token_ledger():
    if not m.TOKENS.exists():
        pytest.skip("Separate token pass pending")
    token = m.token_report(digest(m.TOKENS))
    assert token["markers"] == 61440
    for fields, new in (
        (("layout", "targets"), []),
        (("groups", "test", "7", "maps"), "0" * 64),
        (("groups", "train", "3", "tokens", "inputs"), "f" * 64),
    ):
        copy = deepcopy(token)
        obj = copy
        for k in fields[:-1]:
            obj = obj[k]
        obj[fields[-1]] = new
        with pytest.raises(ValueError):
            m.validate_tokens(copy)


def test_public_prefix_equivalence():
    if not m.PROBE.exists():
        pytest.skip("36-block training probe pending")
    pin = digest(m.TOKENS)
    token = m.token_report(pin)
    doc = m.d.read(m.PROBE, digest(m.PROBE))
    m.validate_probe(doc, token, pin)
    doc["training_indices"][1] = 8
    with pytest.raises(ValueError):
        m.validate_probe(doc, token, pin)
