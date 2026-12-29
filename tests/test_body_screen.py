"""Rebuild the pilot and both winners. Replay parent choices from public scores."""

import copy
import gzip
import json
from pathlib import Path

import pytest

from nanollm.workshop import body_cuts as c


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import screen_bodies

    return screen_bodies


def test_pilot(screen):
    known = json.loads(Path("reports/body-proxy.json").read_bytes())
    assert screen.control() == known
    q = known["results"]
    # The pilot uses only the original three drawings.
    assert set(q) == {"reference", "ring", "selected"}
    for s in ("0.1", "0.25", "0.5"):
        scores = [q[k]["proxy"][s]["score_A2"] for k in screen.LABELS]
        assert scores[0] > scores[1] > scores[2] > 0


def test_sort_by_response_then_lighter_then_earlier(screen):
    rows = [
        dict(id=i, pair_mDa=m, proxy=dict(score_A2=k))
        for i, (k, m) in enumerate(((2, 1), (3, 5), (3, 4), (3, 4), (1, 1)))
    ]
    rows += [dict(id=5, proxy_error="Unrestrained mode"), dict(id=6)]
    assert [r["id"] for r in screen.leaders(list(reversed(rows)))] == [2, 3, 1, 0, 4]
    assert screen.leaders(rows[5:]) == []


def test_record_failure(monkeypatch, screen):
    def fail(*_):
        raise ValueError("Unrestrained mode")

    monkeypatch.setattr(screen.v, "screen", fail)
    row = {"result": "eligible"}
    screen.score(row, None)
    assert row["proxy_error"] == "Unrestrained mode"
    assert not screen.leaders([row])
    assert screen.count([row])["failed"] == {"Unrestrained mode": 1}


def data():
    doc = json.loads(Path("reports/body-screen.json").read_bytes())
    with gzip.open("reports/body-programs.json.gz") as f:
        trace = json.load(f)
    return doc, trace


def test_all_proposals(screen):
    doc, trace = data()
    screen.verify_trace(doc, trace)
    assert doc["sources"] == screen.sources()
    assert doc["counts"]["grid"]["geometry"]["eligible"] == 93
    assert sum(x["proposals"] for x in doc["counts"].values()) == 2560
    assert (
        sum(
            b["geometry"]["eligible"]
            for k, b in doc["counts"].items()
            if k in {"grid", "old_varied", "old_regular"}
        )
        == 610
    )
    for k in ("ring", "selected"):
        a, r = c.recover(doc, k)
        assert screen.describe(trace[doc[k]["id"]], a, c.stock()[1]) == doc[k]
        assert screen.sensitivity(r) == doc[k]["sensitivity"]
        assert doc[k]["pair_mDa"] * 10 <= doc["reference"]["pair_mDa"] * 9


def test_corrupt_cuts(screen):
    doc, trace = data()
    with pytest.raises(ValueError, match="history"):
        screen.verify_trace(doc, trace[:-1])
    bad = copy.deepcopy(doc)
    bad["ring"]["id"] = -1
    with pytest.raises(ValueError, match="winner"):
        screen.verify_trace(bad, trace)
    trace[2048]["parent"] = trace[1536]["id"]
    doc["history_sha256"] = screen.digest(c.encode(trace))
    with pytest.raises(ValueError, match="proposal"):
        screen.verify_trace(doc, trace)
    trace[0]["slots"] = []
    doc["history_sha256"] = screen.digest(c.encode(trace))
    with pytest.raises(ValueError, match="Original trace"):
        screen.verify_trace(doc, trace)
