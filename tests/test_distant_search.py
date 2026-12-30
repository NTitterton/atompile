"""Compare signed-angle recovery with the window method, including stops."""

import json

import numpy as np
import pytest

from nanollm.workshop import distant_teeth as task


def test_local_tables():
    c = task.c
    scopes = ((0, 1, 2, 15), (4, 7), (8,), ()) * 64
    total = sum(4 ** len(t) for t in scopes)
    ticks = np.random.default_rng(112).integers(-4500000, 4500000, size=(total, 38), dtype="<i4")
    ticks[0, 0] = c.MIN
    table = c.Panel("train", scopes, ticks)
    names = task.neighbors("0" * 16)[::20]
    all_costs = task.evaluate(c.windows(table.sums()), names)
    assert np.array_equal(all_costs, task.direct(table, names))
    for i, name in enumerate(names):
        assert np.array_equal(all_costs[i], c.square(table.at(name)).sum(0))


def test_untouchable_joint_error():
    table = np.full((1129, 2432), 20, np.int64)
    record = task.compare("0" * 16, table, set())
    assert record["alternatives"]["far"]["tied"] == 648
    table[task.neighbors(task.d.START).index("10001" + "0" * 11), 1] = 3
    with pytest.raises(ValueError, match="Distant"):
        task.compare(task.d.START, table, set())


@pytest.mark.skipif(not task.REPORT.exists(), reason="Waiting on complete neighborhood checks")
def test_public_replay():
    data = task.replay()
    assert data["plan"] == task.PIN
    trials = data["rounds"][task.d.START]["alternatives"]
    assert trials["single"]["improved"] == trials["near"]["improved"] == 0
    assert trials["far"]["improved"] == 1
    assert sum(t["allowed"] for t in trials.values()) == 1128
    assert (
        data["paths"]["separate"]["path"][-1]
        == data["paths"]["two"]["path"][-1]
        == data["global_choice"]
    )
    assert data["paths"]["one"]["path"] == [task.d.START]
    p = json.loads(task.TASK.read_bytes())
    assert task.d.solve(p["table"]) == [("0000000000030003", 9)]
    parsed = [
        r.split()
        for r in task.TEXT.read_text().split("```text\n")[1].split("```")[0].strip().splitlines()
    ]
    assert len(parsed) == 50
    assert list(map(int, parsed[1][1:])) == [row[0] for row in p["table"]]
    for j, row in enumerate(parsed[2:]):
        assert list(map(int, row)) == [j // 3, j % 3 + 1] + [values[1 + j] for values in p["table"]]
