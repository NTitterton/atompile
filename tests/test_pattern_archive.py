"""Round trip portable panels, actions and large physical losses."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import pattern_archive as pack

api, c, p, g = pack.api, pack.c, pack.p, pack.g


class DB:
    def __init__(self, table):
        self.table = table

    def batches(self, *args, **kwargs):
        return iter(self.table.to_batches(max_chunksize=37))


def samples():
    scope = ((0, 14, 15), (1, 3), (), (7,)) * 64
    n = 38 * sum(4 ** len(x) for x in scope)
    data = np.arange(n, dtype="<i4").reshape(-1, 38)
    data[2, 3] = c.encode("unstable")
    return c.Panel("train", scope, data)


def test_panel(tmp_path):
    x = samples()
    target = tmp_path / "panel.parquet"
    pq.write_table(pack.panel_table(1, x), target, row_group_size=29)
    db = DB(pq.read_table(target))
    recovered = api.panel(db, "train", 1)
    assert x.pack() == recovered.pack()
    h = api.hashlib.sha256(x.pack()).hexdigest()
    expected = dict(site=1, bytes=len(x.pack()), sha256=h, **x.info())
    assert api.verify(1, x, expected) == x.ticks.size
    with pytest.raises(ValueError):
        api.verify(1, recovered, dict(expected, site=2))
    with pytest.raises(ValueError):
        api.panel(db, "test", 1)
    with pytest.raises(ValueError):
        api.panel(db, "train", 2)
    with pytest.raises(ValueError):
        api.panel(DB(db.table.slice(0, 255)), "train", 1)


def test_scores(tmp_path):
    x = dict(
        illegal=False,
        cost=[123] * 8,
        missed=[0, 1] + [0] * 6,
        clipped=[1] * 8,
        unclipped=[256 * 10**18, None] + [15] * 6,
    )
    marker = "0" * 16
    a = [
        dict(
            id=i,
            selected={k: marker for k in pack.sc.ROSTER},
            results={marker: x},
            hindsight={k: dict(word=marker, cost=984, skipped=0) for k in api.teacher.AFTER},
        )
        for i in range(p.N)
    ]
    file = tmp_path / "obs.parquet"
    pq.write_table(pack.scored(a), file)
    rows = pq.read_table(file).to_pylist()
    assert list(api.outcomes(rows)) == a
    other = deepcopy(rows[1])
    other["cost"][0] += 1
    with pytest.raises(ValueError, match="Different"):
        list(api.outcomes([rows[0], other, *rows[2:]]))
    rows[0]["unclipped"][0] = "00001"
    with pytest.raises(ValueError, match="unclipped"):
        list(api.outcomes(rows))
    with pytest.raises(ValueError):
        list(api.outcomes(rows[1:]))


def test_logits():
    scores = {name: np.zeros((p.N, p.width(name)), np.float32).tolist() for name in p.PLAYERS}
    picks, expected = p.decode(scores, p.N)
    table = pack.actions(picks, scores)
    raw, obs, prob = api.decoded(DB(table))
    assert raw == scores and obs == picks
    for key, z in prob.items():
        assert np.array_equal(z, expected[key])
    data = table.to_pylist()
    data[-1]["load_index"] = 1
    with pytest.raises(ValueError, match="actions"):
        api.decoded(DB(pa.Table.from_pylist(data, schema=pack.DECISIONS)))


def test_catalog():
    assert len(pack.sources()) == 15
    assert {"Diamond_Machine_Parts.LICENSE", "catalog.json", "objects.csv"} <= pack.sources().keys()
    assert pack.FIT.name == "pattern-fit.json"
    assert Path("reports/pattern-logits.json.gz") == pack.RAW
    assert pack.api.COUNTS["games"] == {"train": 1024, "test": 480}
    assert pack.api.COUNTS["decisions"]["test"] == 6240
    assert pack.api.COUNTS["outcomes"]["test"] == 9120
    assert pack.api.COUNTS["checks"]["test"] == 32
    assert sum(pack.api.COUNTS["panels"].values()) == 24576
