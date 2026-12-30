"""Check Arrow field types and recover the recorded training decisions."""

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")


@pytest.fixture(scope="module")
def data():
    from nanollm.workshop import repair_archive

    return repair_archive


def test_training_choices(data):
    t = data.api
    probes = data.b.observations("train", data.f.labels.settings()["feedback"])
    excluded = data.b.t.excluded()
    estimates, measured, target = data.f.labels.training(data.digest(data.f.labels.TRAIN))
    for i in [0, 1, 15, 115, 1023]:
        p = probes[i]
        values = measured[i]
        z = np.zeros_like(values)
        rows = list(t.answer_rows(i, p, excluded, values, z, z))
        items = pa.Table.from_pylist(rows, schema=data.REPAIRS).to_pylist()
        assert items == rows
        assert t.recover(i, p, excluded, items).best == int(target[i])
        assert rows[0]["additive"] == estimates[i, 0].tolist()


def test_companion_training_grid(data, monkeypatch):
    t = data.api
    panel = t.c.Panel("train", ((),) * 256, np.full((256, 38), 746, dtype="<i4"))
    stored = data.parent.phase_table(0, panel, "train")

    class Companion:
        @staticmethod
        def batches(config, split, *, offset, take):
            assert (config, split, offset, take) == ("panels", "train", 0, 256)
            return stored.to_batches(max_chunksize=77)

    monkeypatch.setitem(t.source.SITES, "train", 1)
    windows = t.c.windows(panel.sums())
    blocked = data.b.t.excluded()
    probes = [data.q.Feedback.measure("0" * 16, t.c.band(windows, i), 1) for i in range(16)]
    measured = [data.g.guess(p, blocked)[0] for p in probes]
    (chunk,) = data.checked(Companion(), "train", probes, blocked, measured, [])
    assert chunk[0] == "train-000"
    assert len(chunk[1]) == 16 * 49
    assert chunk[1]["measured"][0].as_py() == [256 * 746**2] * 8


def test_public_commitments(data):
    if not data.grade.OUT.exists() or not data.parent.RECEIPT.exists():
        pytest.skip("Awaiting both repair and companion measurements")
    info, probes, picks, raw, training, records = data.committed()
    assert len(probes["test"]) == len(records) == 480 and len(training) == 1024
    assert info["results"]["readings"] == 49 * 480 * 8 * 512
    assert data.details()["choices"] == data.digest(data.p.PICKS)
    for mode in data.g.MODES:
        batch = data.submissions(mode, picks, raw)
        assert len(batch) == 6240 and batch["action"].null_count == 1440
        assert batch["load_index"].null_count == 4800


def test_documented_loss(data):
    r = data.api
    train = data.f.labels
    inputs = data.b.observations("train", train.settings()["feedback"])
    blocked = data.b.t.excluded()
    estimates, measured, targets = train.training(data.digest(train.TRAIN))
    ids = estimates.max(2).argmin(1)
    high = measured.max(2)
    i = int((high[np.arange(len(ids)), ids] - high[:, 0]).argmax())
    assert (i, int(ids[i]), int(targets[i])) == (333, 31, 33)
    zero = np.zeros_like(measured[i])
    probe = inputs[i]
    rows = list(r.answer_rows(i, probe, blocked, measured[i], zero, zero))
    trial = r.recover(i, probe, blocked, rows)
    assert trial.best == 33
    assert r.submit(probe, 31) == "1011101130313000"
    assert r.submit(probe, 33) == "1011101130013000"
    assert trial.costs[[0, 31, 33]].argmax(1).tolist() == [7, 7, 7]
    assert trial.costs[[0, 31, 33]].max(1).round(2).tolist() == [39638.39, 44341.27, 39202.78]
    assert trial.payoff(31, 7) < 0 < trial.payoff(33, 7)
