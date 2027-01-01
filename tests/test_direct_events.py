"""Read only the posted questions. Verify shapes, illegal actions, rotations and tie breaks."""

import json

import numpy as np
import pytest

from atompile import direct_events as d
from examples.benchmark import events


def test_preregistered():
    cfg = d.settings()
    tags = set()
    for k in d.e.EVENTS:
        name, role, first = cfg["groups"][k]
        keys = d.players(cfg, k, "gpt-oss")
        assert len(keys) == 10 and d.players(cfg, k, "inkling") == keys[:1]
        for key in keys[1:]:
            tags.add((name, role, key))
        assert keys[1] == f"supervised-{first}"
    assert len(tags) == cfg["adapters"]
    assert cfg["prompts"] == 9024
    assert cfg["groups"]["torque_bid"] == cfg["groups"]["sign_forecast"]


def test_permitted_starts():
    row = "\n".join(f"{i:02d}  00021000" for i in range(16))
    assert np.flatnonzero(d.starts(row)).tolist() == [i * 8 + j for i in range(16) for j in (3, 4)]
    for item in (
        row.replace("00  ", "01  "),
        row.replace("210", "000"),
        row.replace("2", "3"),
        row[:-1],
    ):
        with pytest.raises(ValueError):
            d.starts(item)
    v = np.zeros(d.shape("inspect_test", 1), np.float32)
    v[0, :, 0] = 100
    v[0, 1, 4] = 1
    assert d.decode("inspect_test", [{"prompt": row}], v).tolist() == [[3, 4] + [3] * 46]


def test_controls():
    q = [{}]
    data = np.array([[[-30, 0, 30, 30]]], dtype=np.float32)
    expected = 1 / (2 + np.exp(-30.0) + np.exp(-60.0))
    assert d.decode("support_repair", q, data)[0, 2] == pytest.approx(expected, rel=0, abs=2e-16)
    for bad in [data.astype(float), np.zeros((4,), np.float32), np.full_like(data, np.nan)]:
        with pytest.raises(ValueError):
            d.decode("support_repair", q, bad)
    a = np.array([11, 16, 23, 4])
    b = np.array([2, 16, 0, 8])
    c = np.array([2, 20, 42, 4])
    for k in ["preserve", "inspect_design"]:
        assert d.ensemble(k, [a, b, c]).tolist() == [2, 16, 23, 4]
    assert np.isclose(d.ensemble("sign_forecast", [a, b, c]), (a + b + c) / 3).all()
    v = np.eye(8, dtype=np.float32)[:, None, :]
    assert d.decode("torque_bid", q * 8, v).tolist() == list(d.TORS)
    assert np.all(d.decode("sign_forecast", q, np.zeros((1, 8, 2), np.float32)) == 0.5)


@pytest.mark.parametrize("k", d.e.EVENTS)
def test_synthetic_answers(k):
    spec = d.e.definition(k)
    task, lib, rows, _ = events.packet(spec.event)
    n = len(rows)
    shape = d.shape(k, n)
    z = np.broadcast_to(np.linspace(-2, 3, shape[2], dtype=np.float32), shape)
    answers = d.decode(k, rows, z)
    vals = d.ensemble(k, [answers] * 3)
    encoded = d.lines(k, rows, vals)
    assert len(encoded) <= events.files.MAX_BYTES
    for q, line in zip(rows, encoded.splitlines(), strict=True):
        reply = json.loads(line)
        assert events.normalize(reply, q, task, lib) == reply
        assert reply[spec.field] is not None
        if k == "inspect_test":
            assert np.all(d.starts(q["prompt"])[reply["checks"]])
    if k == "torque_bid":
        with pytest.raises(ValueError):
            d.lines(k, list(reversed(rows)), vals)
