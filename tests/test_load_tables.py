"""Defend the links between a trial, its reference and the ordered endpoint table."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from atompile import load_tables as a


class DB:
    def __init__(self, items):
        self.items = items
        self.counts = {"states": {"service": 3}}

    def batches(self, table, split):
        for row in self.items:
            yield SimpleNamespace(to_pylist=lambda row=row: [row])


def test_plan_order_and_digest():
    r = dict(name="one", content="{}", sha256=hashlib.sha256(b"{}").hexdigest())
    assert a.documents(DB([r]), ("one",))[0] == {"one": {}}
    for changed in ([r, r], [{**r, "content": "[]"}], [{**r, "name": "two"}]):
        with pytest.raises(ValueError):
            a.documents(DB(changed), ("one",))


def ordered(items):
    return list(a.trials(DB(items), "service", ("low",), {"a": 5, "b": 6}, 2))


def cases():
    return [
        dict(
            study="service",
            level="low",
            gear=name,
            drawing="7" * 64,
            pair_mDa=5 + i,
            saved=1 + i,
            first_state=i,
            record_json=json.dumps(dict(name=name, level="low")),
        )
        for i, name in enumerate(("a", "b"))
    ]


def test_join():
    x = cases()
    assert ordered(x) == x
    for broken in (x[:1], x[::-1], [x[0], x[0]], x + x):
        with pytest.raises(ValueError):
            ordered(broken)


@pytest.mark.parametrize(
    "key,val",
    [
        ("study", "other"),
        ("level", "high"),
        ("drawing", "0" * 63),
        ("saved", True),
        ("saved", 0),
        ("saved", 3),
        ("gear", "a"),
        ("first_state", 0),
        ("pair_mDa", 5),
        ("record_json", '{"name":"a","level":"low"}'),
    ],
)
def test_reject_bad_label(key, val):
    a, b = cases()
    b[key] = val
    with pytest.raises(ValueError):
        ordered([a, b])


def test_readings():
    x = [{"load": -1}, {"load": 1}]
    a.loads(DB(x), "service", x)
    for bad in ([], x[:1], x + x, x[::-1]):
        with pytest.raises(ValueError):
            a.loads(DB(bad), "service", x)


def test_wrong_measurement():
    with pytest.raises(ValueError):
        list(a.endpoints(None, None, "invalid"))
