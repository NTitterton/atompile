"""The contact tables must preserve signs, phases, scores and grouping."""

from types import SimpleNamespace

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("torch")

from nanollm.workshop import feedback_archive as arc  # noqa: E402

api = arc.api


def test_restored_angles():
    scopes = tuple((i % 16,) if i % 3 else (1, 4) for i in range(256))
    n = sum(4 ** len(x) for x in scopes)
    bound = len(api.api.LOADS)
    ticks = np.arange(n * bound, dtype="<i4").reshape(n, bound) % 5000 - 2500
    table = api.api.Responses(2, 3, scopes, ticks)
    view = arc.phase_table(table)

    def batches(name, part, offset, take):
        assert (name, part, take) == ("panels", "test", 256)
        return view.to_batches(max_chunksize=113)

    db = SimpleNamespace(batches=batches)
    assert api.panel(db, 2, 3).pack() == table.pack()
    for s, k in ((2, 1), (1, 3)):
        with pytest.raises(ValueError, match="phase"):
            api.panel(db, s, k)
    values = view["ticks"].to_pylist()
    values[1].pop()
    view = view.set_column(4, "ticks", pa.array(values, type=pa.list_(pa.int32())))
    with pytest.raises(ValueError, match="tick counts"):
        api.panel(db, 2, 3)


def test_batch_layout(monkeypatch):
    g = api.g
    probe = api.q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64))
    values, illegal = g.guess(probe, set())
    outcomes = values, illegal, np.zeros_like(values), np.zeros_like(values)
    monkeypatch.setitem(api.SIZES, "test", 1)
    (trials, games, checks) = arc.tables_for_part("test", [(0, probe, outcomes)], set())
    obs = api.unpack("test", 0, games[-1].to_pylist()[0], set())
    replay = api.prior.recover(0, obs, set(), trials[-1].to_pylist(), checks[-1].to_pylist()[0])
    assert len(trials[-1]) == 432 and replay.baseline == probe.draft
    assert replay.play(0, 0)["gain"] == 0


def test_released_summary():
    if not arc.RECEIPT.is_file():
        pytest.skip("New locations are still blind")
    if not arc.PROOF.is_file():
        pytest.skip("Audit pending")
    item = arc.b.sweep.verify_file(arc.RECEIPT, arc.digest(arc.RECEIPT))
    check = arc.b.sweep.verify_file(arc.PROOF, arc.digest(arc.PROOF))
    result, note, records = arc.committed()
    assert check["dataset"] == item["sha256"]
    assert item["counts"] == api.COUNTS
    assert item["choices"] == check["choices"] == result["choices"]
    assert len(records) == api.m.N
    assert check["logits"] == note["picks"]["logits"] == 15866880
    assert all(check[k] == item[k] == v for k, v in arc.details().items())
