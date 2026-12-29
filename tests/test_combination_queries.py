"""Can each output column be decoded into the physical cut for its request?"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import combination_queries as p


def test_inverse():
    # Every row is a different ranking. Include three-cycles to catch
    # accidental use of a permutation in place of its inverse.
    rng = np.random.default_rng(31)
    cases = [SimpleNamespace(order=rng.random((16, 4)).argsort(1)) for _ in range(9)]
    identity = np.broadcast_to(np.arange(4), (9, 16, 4))
    inv = p.mapping(cases, "ranked")
    order = np.stack([case.order for case in cases])
    assert inv.dtype == np.int64 and not np.array_equal(order, inv)
    np.testing.assert_array_equal(np.take_along_axis(order, inv, axis=2), identity)
    np.testing.assert_array_equal(np.take_along_axis(inv, order, axis=2), identity)
    np.testing.assert_array_equal(p.mapping(cases, "physical"), identity)
    with pytest.raises(ValueError):
        p.mapping(cases, "unknown")
    with pytest.raises(ValueError):
        p.mapping([], "physical")
    for bad in [order[0].astype(float), order[0, :15], np.zeros((16, 4), int), order[0] + 1]:
        with pytest.raises(ValueError):
            p.mapping([SimpleNamespace(order=bad)], "ranked")


def test_paired_receipt(monkeypatch):
    a = {"physical": dict(order="physical"), "ranked": dict(order="ranked")}
    monkeypatch.setattr(p.data.sweep, "verify_file", lambda *a, **k: dict(audit))
    monkeypatch.setattr(p, "prepare", lambda *a, **k: (None, None, dict(order=a[1]), None))
    audit = a.copy()
    assert p.checked("ranked", "hash", "inputs", None)[2] == a["ranked"]
    audit["ranked"] = a["physical"]
    with pytest.raises(ValueError, match="Changed"):
        p.checked("ranked", "hash", "inputs", None)
    del audit["ranked"]
    with pytest.raises(ValueError, match="both"):
        p.checked("physical", "hash", "inputs", None)


def test_published():
    if not p.TOKENS.exists():
        pytest.skip("Waiting for both encodings")
    plans = json.loads(p.TOKENS.read_bytes())
    observed = p.data.digest(p.data.REPORT)
    probes = p.data.observations("train", observed)
    assert set(plans) == set(p.q.ORDERS)
    for key, row in plans.items():
        assert row["order"] == key
        assert row["mode"] == "train" and row["feedback"] == observed
        assert row["columns"] == p.data.a.stamp(p.mapping(probes, key).tolist())
        assert row["queries"] == p.digest(p.Path(p.__file__))
        assert row["study"] == p.data.source()
        assert row["source"] == p.enc.source()
        assert row["tokens"]["longest"] <= 384
    x, y = (plans[k]["tokens"] for k in p.q.ORDERS)
    assert x["positions"] == y["positions"] and x["inputs"] != y["inputs"]
