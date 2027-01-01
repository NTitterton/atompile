"""Read a program without consulting any rankings, springs or forces."""

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from atompile import bridge_drawings as m


def test_dimensions():
    d = m.sizes(4107, 3270, 22)
    assert d["programs"] == {"minus16": 100043, "minus20": 551946, "minus24": 1772033}
    assert d["nominations"]["test"] == 3 * (1024 + 17 * 8)
    assert d["loads"] == {"test": 176}
    assert d["readouts"] == {"pairs": 1696 * 19}
    for args in [(3300, 3071, 3), (3300, 3072, 31), (3072, 3073, 8), (True, 3089, 12)]:
        with pytest.raises(ValueError):
            m.sizes(*args)


def test_last():
    path = [[4, 7, 9, 12, 15, 19, 22, 96]]

    def batches(name, part, *, offset, take, batch_size):
        assert (name, part, offset, take) == ("programs", "minus24", 1772032, 1)
        yield pa.record_batch(m.columns(np.array(path, np.uint8)))

    db = SimpleNamespace(batches=batches)
    expected = path[0][:6] + [2, 76]
    assert m.program(db, 24, 1772032) == expected
    for level, i in [(24, 1772033), (16, -1), (16, False), (17, 1), (16.0, 0)]:
        with pytest.raises(ValueError):
            m.program(db, level, i)
    with pytest.raises(ValueError):
        list(m.programs(db, 24, offset=1772032, take=2))


def test_skipped():
    a = np.array([[0, 2, 4, 8, 16, 19, 20, 96]], np.uint8)
    with pytest.raises(ValueError):
        m.columns(a.astype(float))
    for i, k in [(1, 0), (6, 19), (7, 97), (5, 20)]:
        test = a.copy()
        test[0, i] = k
        with pytest.raises(ValueError):
            m.columns(test)

    def batches(*args, **kw):
        yield pa.record_batch(m.columns(a))

    with pytest.raises(ValueError, match="Incomplete"):
        list(m.programs(SimpleNamespace(batches=batches), 16, take=2))


@pytest.mark.parametrize("bad", [None, 77, 255])
def test_program_cast(bad):
    data = m.columns(np.array([[0, 1, 3, 4, 8, 15, 20, 22]], np.uint8))
    data["fill_1"] = pa.array([bad], type=pa.uint8())
    db = SimpleNamespace(batches=lambda *args, **kw: [pa.record_batch(data)])
    with pytest.raises(ValueError):
        m.program(db, 16, 0)


def test_eligibility():
    lab = m.Workshop(None, {}, {"b24-0000008": dict(status="imbalance")})
    for name in ["b24-0000008", "b24-0000009", None, 1]:
        with pytest.raises(ValueError, match="eligible"):
            lab.build(name)


def test_readouts(monkeypatch):
    rng = np.random.default_rng(701)
    raw = {}
    for i, n in enumerate(m.readout.SIZES):
        raw[str(i)] = m.readout.pack(
            {name: rng.normal(size=(n, 6)).astype("f") for name in m.readout.order(False)}, n
        )
    rows = list(m.readouts(raw))
    assert len(rows) == 19 * 1696
    assert sum(v["padding"] for v in rows) == 190
    assert rows[-1]["marker"] == 9

    def only(db, name, part):
        assert (name, part) == ("readouts", "pairs")
        return iter(rows)

    monkeypatch.setattr(m.joined, "rows", only)
    assert m.recover(None) == raw
    rows[1686]["padding"] = False
    with pytest.raises(ValueError):
        m.recover(None)
