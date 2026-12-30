"""The packed Arrow rows must retain each exact question and decision."""

import importlib
import json

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("torch")

m = importlib.import_module("nanollm.workshop.pair_archive")


def test_schema_and_count():
    assert m.api.COUNTS["trials"] == {"train": 442368, "test": 207360}
    assert m.api.COUNTS["checks"] == {"train": 1024, "test": 480}
    assert m.api.COUNTS["decisions"]["test"] == 6240
    assert m.d.settings()["dataset"] and m.api.W == 432
    p = m.api.q.Feedback("1" * 16, 1, np.zeros((16, 4, 8), dtype=np.int64))
    row = m.api.question("train", 0, p, set())
    assert row == pa.Table.from_pylist([row], schema=m.GAMES).to_pylist()[0]
    values, bad = m.g.guess(p, set())
    y = values, bad, np.zeros_like(values), np.zeros_like(values)
    trials = pa.Table.from_pylist(list(m.api.answers(0, p, set(), y)), schema=m.TRIALS)
    proofs = pa.Table.from_pylist([m.api.proof(0, *y)], schema=m.CHECKS)
    game = m.api.recover(0, p, set(), trials.to_pylist(), proofs.to_pylist()[0])
    assert not game.play(0, 7)["accepted"]


def test_published_counts():
    if not m.RECEIPT.exists():
        pytest.skip("Awaiting both splits")
    note = json.loads(m.RECEIPT.read_bytes())
    proof = json.loads(m.PROOF.read_bytes())
    assert proof["dataset"] == note["sha256"]
    for k, v in m.details().items():
        assert note[k] == proof[k] == v
    assert proof["verified"] == m.api.COUNTS["trials"]
    assert proof["logits"] == (440 + 432 * 9 + 8 * 3) * 480
