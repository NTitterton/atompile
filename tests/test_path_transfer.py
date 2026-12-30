"""Keep measured edit paths separate from unrestricted optima on the search grid."""

import json
from pathlib import Path

import pytest

from atompile import path_transfer as g

P = g.p
FROZEN = json.loads(Path("reports/tooth-path.json").read_bytes())["proofs"]
SPANS = json.loads(Path("reports/direction-changes.json").read_bytes())["changes"]


def values(p, n=None):
    return dict(
        positive=dict(squared_ticks=p),
        negative=dict(squared_ticks=p if n is None else n),
        combined=dict(misses=0),
    )


def test_eight_drawing_paths():
    data = {x: values(100) for x in P.hybrids()}
    data[P.SOURCE] = values(1)
    data[P.TARGET] = values(9)
    data[P.place("000")] = values(5)
    result = g.routes(data, FROZEN)
    assert result["success"]
    assert result["fraction_saved"] == 1
    assert result["routes"]["1"]["best_rise"] == pytest.approx(7 / 64000)
    assert result["routes"]["2"]["best_rise"] == 0
    data[P.place("003")] = values(9)
    check = g.routes(data, FROZEN)
    assert not check["success"]
    assert check["fraction_saved"] is None
    assert check["routes"]["1"]["frozen_rise"] > 0
    data[P.place("103")]["combined"]["misses"] = 1
    assert g.routes(data, FROZEN) == dict(status="incomplete")
    del data[P.TARGET]
    with pytest.raises(ValueError, match="Missing"):
        g.routes(data, FROZEN)


def test_sweep():
    words = json.loads(Path("configs/path-transfer.json").read_bytes())["words"]
    data = {x: values(100) for x in words}
    a = g.regret(data, SPANS)
    assert a["favored"] == {"tie": 101}
    assert a["summary"]["free"] == dict(optimal=101, maximum_regret=0)
    data["0" * 16] = values(200, 10)
    b = g.regret(data, SPANS)
    assert b["choices"][0]["uniform"]["optimal"]
    assert not b["choices"][0]["free"]["optimal"]
    assert b["choices"][0]["better"] == "uniform"
    assert b["choices"][100]["better"] == "tie"
    data["0" * 16]["combined"]["misses"] = 1
    assert g.regret(data, SPANS) == dict(status="incomplete")


def test_quarter():
    check = {int(g.angles(i) * 1024) for i in range(4096)}
    assert check == set(range(3, 16384, 4))
    for invalid in (-1, 4096, True, 50.0):
        with pytest.raises(ValueError):
            g.angles(invalid)
