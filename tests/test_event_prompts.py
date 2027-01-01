"""Check the presentation grouping and exact bytes independently of any answer key."""

import json

import pytest

from atompile import event_prompts as e
from examples.benchmark import events


def test_inventory():
    d = events.manifest()
    assert d["attempts"] == sum(e.COUNTS["questions"].values()) == 9024
    assert sum(s.size for s in e.EVENTS.values()) == 8810988
    for k, v in e.EVENTS.items():
        t = d["events"][v.event]
        assert v.event.replace("-", "_") == k
        assert t["sha256"] == v.sha256
        assert (t["role"], t["reply"]["field"]) == (v.role, v.field)
        assert t["reply"]["type"] == v.description


def test_cluster():
    for k in ("support_repair", "support_load"):
        assert e.grouping(k, 0) == (0, 0, 0)
        assert e.grouping(k, 7) == (0, 1, 3)
        assert e.grouping(k, 8) == (1, 2, 0)
        assert e.grouping(k, 639) == (79, 159, 3)
    assert e.grouping("torque_forecast", 26) == (2, 26, 0)
    assert e.grouping("sign_inspect", 783) == (195, 195, 3)
    assert e.grouping("inspect_test", 2047) == (2047, 2047, 0)
    for spec, i in [("bad", 0), ("torque_bid", False), ("preserve", -1), ("torque_bid", 4)]:
        with pytest.raises(ValueError):
            e.grouping(spec, i)


def test_prompt_only():
    rows = events.packet("torque-bid")[2]

    def table(items):
        return [e.fields("torque_bid", row, i) for i, row in enumerate(items)]

    def recover(data):
        return e.recover("torque_bid", data)

    records = table(rows)
    assert recover(records) == rows
    with pytest.raises(ValueError):
        table([dict(rows[0], answer=0)])
    for first in [
        dict(records[0], answer=0),
        dict(records[0], position=False),
        dict(records[0], response="answer"),
        dict(records[0], unit=2),
        dict(records[0], prompt="new"),
    ]:
        with pytest.raises(ValueError):
            recover([first, *records[1:]])
    altered = json.loads(json.dumps(rows))
    altered[3]["prompt"] += " "
    for group in [table(altered), table(rows[::-1]), table(rows[:-1])]:
        with pytest.raises(ValueError):
            recover(group)
