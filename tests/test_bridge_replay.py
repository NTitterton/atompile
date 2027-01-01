"""Check the search replay without reading a force or training report."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from atompile import bridge_replay as r

m = r.m


def test_program_order(monkeypatch):
    a = np.array([[0, 1, 2, 5, 7, 15, 21, 35], [0, 1, 2, 5, 7, 15, 24, 35]], np.uint8)
    monkeypatch.setattr(r.b, "SIZES", {k: 2 for k in m.LEVELS})

    def batches(*args, **kw):
        for row in a:
            yield pa.record_batch(m.columns(row[None, :]))

    db = SimpleNamespace(batches=batches)
    catalog = {
        str(k): dict(
            count=2, cut_patterns=r.b.LAYOUTS[k], sha256=hashlib.sha256(a.tobytes()).hexdigest()
        )
        for k in m.LEVELS
    }
    r.inventory(db, catalog)
    a[:] = a[::-1].copy()
    with pytest.raises(ValueError, match="order"):
        r.inventory(db, catalog)


def test_inspection():
    code = [0, 2, 3, 5, 9, 18, 7, 12]
    row = dict(status="imbalance", paths=code, carbon_sha256=None, caps=None, drift_A=None)
    lab = m.Workshop(None, {}, {"b16-0000324": row})
    inspect = r.geometry(lab)
    assert inspect(16, 324, code) == {"status": "imbalance"}
    with pytest.raises(ValueError):
        inspect(16, 324, code[::-1])
    with pytest.raises(ValueError):
        inspect(24, 324, code)


def test_ballot():
    group = {k: dict(accepted=[2, 4], ranks=[1, 5]) for k in ("sample", *m.s.METHODS)}
    doc = dict(by_carbon={str(k): dict(choices=group) for k in m.LEVELS})
    votes = list(m.nominations(doc))
    assert len(votes) == 3 * 18 * 2
    assert votes[1] == dict(
        gear="b16-0000004", level=16, index=4, player="sample", position=1, rank=5
    )
    assert {row["level"] for row in votes} == set(m.LEVELS)
    group["sample"]["ranks"] = [2]
    with pytest.raises(ValueError):
        list(m.nominations(doc))


def test_pad_is_not_a_question(monkeypatch):
    rows = [
        dict(marker=i, left=i // 90, right=4 + i // 90 + i % 75, prompt="test") for i in range(20)
    ]
    monkeypatch.setattr(m.joined, "rows", lambda *args: iter(rows))
    with pytest.raises(ValueError, match="Missing"):
        m.questions(None)
    rows[0]["marker"] = 1
    with pytest.raises(ValueError, match="sequence"):
        m.questions(None)


def test_rejected():
    with pytest.raises(ValueError, match="Missing"):
        r.require({}, {})
