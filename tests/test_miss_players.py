"""Check the transfer inference boundaries with synthetic local records."""

import json

import pytest

pytest.importorskip("torch")

from nanollm.workshop import miss_players as gpu

t = gpu.t


def test_synthetic_local_read(tmp_path):
    import numpy as np

    pin = "a" * 64
    doc = dict(revision="r", tokenizer="tok", microbatch=4, final_batch=16, tokens={})
    raw = {name: np.zeros((256, 16), dtype=np.float32) for name in t.c.order(False)}
    tape = t.pack(raw)
    rec = dict(
        prefix=dict(plan=t.context(pin, doc), seconds=20, sha256="c" * 64),
        seconds=23,
        raw=t.stamp(tape),
        order=t.c.order(False),
    )
    data = dict(scores=tape, record=rec)
    path = gpu.where(tmp_path, False)
    path.write_text(json.dumps(data))
    assert gpu.read(tmp_path, pin, doc, False) == data
    with pytest.raises(ValueError):
        gpu.read(tmp_path, pin, doc, True)
    with pytest.raises(ValueError):
        gpu.read(tmp_path, "d" * 64, doc, False)
    second = gpu.where(tmp_path, True)
    second.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        gpu.read(tmp_path, pin, doc, True)
    rec["order"] = t.c.order(True)
    second.write_text(json.dumps(data))
    assert gpu.read(tmp_path, pin, doc, True) == data
    raw["base"][0, 0] = 1
    data["scores"] = t.pack(raw)
    second.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        gpu.read(tmp_path, pin, doc, True)
    second.write_bytes(b"0" * (t.LIMIT + 1))
    with pytest.raises(ValueError):
        gpu.read(tmp_path, pin, doc, True)
