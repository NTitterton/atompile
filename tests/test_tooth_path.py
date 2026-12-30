"""An admissible route and the lower bound over every conditional triple."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from atompile import tooth_path as t
from atompile.fetch import digest


@pytest.fixture(scope="module")
def task():
    with gzip.open("reports/angle-library.json.gz") as stream:
        data = json.load(stream)
    blocked = t.q.game.balance(
        json.loads(Path("reports/pattern-inputs.json").read_bytes())["drift_ids"]
    )
    return data, blocked


def test_basic_paths():
    costs = {"00": 0, "01": 20, "10": 7, "11": 1}
    assert t.paths(costs, 1, "00", "11") == (7, ["00", "10", "11"])
    assert t.paths(costs, 2, "00", "11") == (1, ["00", "11"])
    assert t.reachable(costs, 1, "00", 7) == ["00"]
    assert t.reachable(costs, 1, "00", 8) == ["00", "10", "11"]
    with pytest.raises(ValueError, match="Disconnected"):
        t.paths({"00": 0, "11": 1}, 1, "00", "11")
    for k in (-1, 0, 4, True, 2.0):
        with pytest.raises(ValueError):
            t.step(k)


def test_routes(task):
    assert t.place("033") == t.SOURCE
    assert t.place("100") == t.TARGET
    assert len(set(t.hybrids())) == 8
    simple = [t.SOURCE, t.TARGET]
    with pytest.raises(ValueError, match="cap"):
        t.score(task, simple, 2)
    with pytest.raises(ValueError, match="specified drawings"):
        t.score(task, simple[::-1], 3)
    with pytest.raises(ValueError, match="cap"):
        t.score(task, [t.SOURCE, *simple], 3)
    assert t.score(task, simple, 3)["extra"] == 0
    path = [t.place(x) for x in ("033", "133", "103", "100")]
    assert t.score(task, path, 1)["rise"] == pytest.approx(0.76988929046)
    with pytest.raises(ValueError, match="balance"):
        t.score((task[0], {int(path[1], 4)}), path, 1)
    assert t.score(task, [t.SOURCE, t.place("000"), t.TARGET], 2)["rise"] == pytest.approx(
        0.00584870998
    )


def test_projection(task):
    terms = t.terms(task[0])
    item = t.restricted(terms, task[1], int("103", 4), True)
    assert item["word"] == t.place("103") and not item["misses"]
    assert t.value(task, item["word"])["weighted"] == item["squared_ticks"]
    worse = t.restricted(terms, {int(item["word"], 4)}, int("103", 4), False)
    assert worse["word"] != item["word"] and worse["squared_ticks"] >= item["squared_ticks"]
    assert not worse["misses"] and t.local(worse["word"]) == "103"


def test_certificate(task):
    evidence = Path("reports/tooth-path.json")
    if not evidence.exists():
        pytest.skip("Waiting for both elimination orders")
    doc = json.loads(evidence.read_bytes())
    assert doc["script"] == digest(Path("scripts/workshop/tooth_path.py"))
    assert doc["source_code"][t.__name__] == digest(Path(t.__file__))
    assert doc["curve"] == digest(Path("reports/direction-changes.json"))
    assert len(doc["minima"]) == 64
    costs = {k: r["weighted"] for k, r in doc["minima"].items()}
    for k, entry in doc["proofs"].items():
        measured = t.score(task, entry["path"], int(k))
        assert all(v == entry[key] for key, v in measured.items())
        assert entry["worst"] == entry["lower"]
        cut = set(entry["below"])
        assert "100" not in cut
        if entry["lower"] > t.BASE:
            assert "033" in cut
        for x in cut:
            for y, v in costs.items():
                if y not in cut and t.distance(x, y) <= int(k):
                    assert v >= entry["lower"]


def test_cli():
    cmd = [sys.executable, "scripts/tooth_path.py", "--edits", "2"]
    good = subprocess.run([*cmd, t.place("000")], capture_output=True, check=True)
    assert json.loads(good.stdout)["widths"] == [2, 1]
    bad = subprocess.run(cmd, capture_output=True)
    assert bad.returncode and b"cap" in bad.stderr
