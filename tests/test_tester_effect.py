"""Check budget matching, published numbers and direction of the paired comparison."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/workshop/tester_effect.py"
t = SimpleNamespace(**runpy.run_path(str(SCRIPT)))


def test_pair_seeds_before_reporting():
    data = dict(league=[4, 5, 1], direct=[4, 4, 4], supervised=[5, 5, 5])
    higher = t.margins(data, True)
    assert higher["direct"] == dict(per_seed=[0, 1, -3], mean=-2 / 3, better=1, tied=1, worse=1)
    lower = t.margins(data, False)
    assert lower["supervised"]["per_seed"] == [1, 0, 4]
    assert lower["supervised"]["mean"] == 5 / 3
    data["direct"].pop()
    with pytest.raises(ValueError, match="paired"):
        t.margins(data, False)


@pytest.mark.parametrize("key", ["order", "updates", "examples", "tokens"])
def test_unmatched_designer_training(key):
    run = json.loads(Path("reports/pattern-fit.json").read_bytes())["run"]
    schedule = t.schedule(run)
    assert schedule["direct"] == schedule["league"]
    assert schedule["direct"]["updates"] == 384
    run["seeds"]["2731503"]["history"]["league"][0][key] = "changed"
    with pytest.raises(ValueError, match="budgets"):
        t.schedule(run)


def test_all_ten_comparisons():
    record = t.summarize()
    assert json.loads(t.OUTPUT.read_bytes()) == record
    rows = {(r["study"], r["view"]): r for r in record["rows"]}
    assert len(rows) == len(record["rows"]) == 10
    assert len(record["sources"]) == 7
    assert sorted(row["requests"] for row in rows.values()) == [256, 335, 335, 384, 440] + [480] * 5
    assert rows["tooth-combinations", "ranked"]["self_play_advantage"]["direct"]["tied"] == 3
    assert rows["shims", None]["means"]["supervised"] == rows["shims", None]["means"]["direct"]
    assert rows["shims", None]["self_play_advantage"]["direct"]["worse"] == 3
    assert rows["whole-pattern", None]["means"]["supervised"] == pytest.approx(35734.1742)
    assert rows["one-tooth", "guided"]["means"]["direct"] == pytest.approx(32707.02)
    for row in rows.values():
        assert row["budget_per_seed"]["league"] == row["budget_per_seed"]["direct"]
        for k, margin in row["self_play_advantage"].items():
            gain = row["means"]["league"] - row["means"][k]
            assert margin["mean"] == pytest.approx(gain if row["higher_is_better"] else -gain)
            assert sum(margin[k] for k in ("better", "tied", "worse")) == 3
