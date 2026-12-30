"""Check exact mass and score ordering without solving a new child."""

import gzip
import json
from pathlib import Path

import pytest

from atompile import edge_trimming as et
from atompile.fetch import digest

PLAN = Path("reports/load-paths-plan.json")
OLD = Path("reports/load-paths-search.json.gz")
NEW = Path("reports/edge-trimming-plan.json")


def row(ids, k):
    return dict(chain=ids, k_A2=k, caps=5, status="measured")


def test_choice_denominators_and_ties():
    starting = dict(k_A2=[100, 105, 105, 105])
    a = row([3, 4], [99, 90, 90, 90])
    b = row([7, 9], [98, 98, 98, 98])
    c = row([11, 13], [98, 105, 105, 105])
    options = [a, b, c]
    assert et.decide("weakest", starting, options) == 1
    assert et.decide("mean", starting, options) == 2
    assert et.saved([7, 9]) == 26038
    d = row([15, 18, 22, 25], [97, 104, 104, 104])
    assert et.decide("weakest", starting, [c, d]) == 1
    assert et.decide("weakest", starting, []) is None
    assert et.decide("mean", starting, [dict(chain=[3, 4], status="imbalance")]) is None
    e = row([2, 3], starting["k_A2"])
    f = row([5, 6, 7], starting["k_A2"])
    assert et.decide("mean", starting, [e, f]) == 1
    for wrong in (
        [d, c],
        [a, a],
        [row([1, 1], [100] * 4)],
        [row([2, 4], [101] * 4)],
        [row([4, 6], [99.1111111111] * 4)],
    ):
        with pytest.raises(ValueError):
            et.decide("mean", starting, wrong)


def test_known_selections_and_caps():
    cfg = json.loads(Path("configs/edge-trimming.json").read_bytes())
    assert digest(PLAN) == cfg["parent"] and digest(OLD) == cfg["history"]
    plan = json.loads(PLAN.read_bytes())
    with gzip.open(OLD, "rb") as f:
        matched, chosen = et.matched(plan, json.load(f))
    assert len(chosen) == 4 and matched["90"]["free"] is None
    assert [matched[k]["eligible"] for k in ("98", "96", "94", "92", "90")] == [238, 176, 74, 14, 0]
    assert [chosen[matched[k]["free"]]["mass_mDa"] for k in ("98", "96", "94", "92")] == [
        131901688,
        130406446,
        127768058,
        124432777,
    ]
    parent = et.first(plan)
    assert et.allowed(parent, 92) and not et.allowed(parent, 91)
    assert not et.allowed(dict(mass_mDa=122701652), 90)
    assert et.allowed(dict(mass_mDa=122701651), 90)
    assert et.finish(95, parent, 0) is None
    assert et.finish(96, parent, 1) == "step limit"
    stop = dict(step=0, before=et.BASE, options=[], pick=None)
    assert et.replay(plan, "weakest", [stop])[0]["stop"] == "no solution"
    for bad in ([stop, stop], [dict(stop, pick=0)], [dict(stop, before="wrong")]):
        with pytest.raises(ValueError):
            et.replay(plan, "weakest", bad)


def test_published_traces():
    if not NEW.exists():
        pytest.skip("Awaiting both independent sequences")
    record = json.loads(NEW.read_bytes())
    hist = NEW.with_name("edge-trimming-search.json.gz")
    assert digest(hist) == record["search"]
    with gzip.open(hist, "rb") as f, gzip.open(OLD, "rb") as g:
        entries = et.nominations(json.loads(PLAN.read_bytes()), json.load(g), json.load(f))
    assert all(v == record[k] for k, v in entries.items())
    assert set(record["roster"]) == set(entries["nominees"])
