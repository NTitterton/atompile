"""The alternative export combines two training leagues and never reads held-out tables."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
from test_repair_set import fixture

from atompile import cli
from atompile import repair_pool as pool
from atompile import repair_set as labels


def game(i=2, *, short=False, prompt="Machine 1"):
    d = next(iter(fixture()[0].values()))
    key = f"league.{i:03}.00"
    args = {}
    if short:
        args = dict(episode=i // 2, within_episode=i % 2, shared_id=key if i < 2 else None)
        key = key.replace("league", "reset")
    parent = d["parent"]
    decision = dict(
        id=key,
        round=i,
        lane=0,
        prompt=prompt,
        parent=parent,
        installation=d["installation"],
        grade=0.5,
        diagnosis=5,
        **args,
    )
    replies = [
        dict(
            id=key,
            candidate=j,
            code="000000059000000000",
            correct_diagnosis=False,
            build=dict(parent, follower=59),
            grade=0.75,
            **args,
        )
        for j in range(1, 5)
    ]
    return decision, replies


def test_collapse_shared_rounds_then_merge_identical_prompts(tmp_path):
    common = game(1, prompt="Shared")
    more = game(short=True)
    # Another diagnosis for the same physical effect. Raw string must survive.
    more[1][0].update(code="005000059000000000", correct_diagnosis=True)
    pairs = pool.independent([common, game()], [game(1, short=True, prompt="Shared"), more])
    output = dict(pool.pooled(fixture(), pairs))
    assert len(output) == 6
    assert output["Shared"]["decisions"] == ["league.001.00"]
    current = output["Machine 1"]
    assert current["decisions"] == ["league.002.00", "reset.002.00"]
    assert len(current["observations"]) == 8
    assert {v["code"] for v in current["observations"]} == {
        "000000059000000000",
        "005000059000000000",
    }
    assert current["scores"] == {"005000059000000000": 0.75, "005000000000000000": 0.5}
    assert current["best"] == "005000059000000000"
    row = labels.write(tmp_path, output.items(), 0)
    assert row["counts"]["prompts"] == 6 and row["counts"]["decisions"] == 11
    for line in (tmp_path / "supervised.jsonl").read_text().splitlines():
        result = json.loads(line)
        assert set(result) == {"id", "prompt", "completion"}
        if result["id"] == current["id"]:
            assert result["completion"][0]["content"] == current["best"]
    assert "observations" not in (tmp_path / "preferences.jsonl").read_text()


@pytest.mark.parametrize(
    "field,value",
    [
        ("shared_id", None),
        ("episode", 1),
        ("grade", 0.875),
        ("code", "005000059000000000"),
    ],
)
def test_shared_games_agree_on_every_draw(field, value):
    short = game(0, short=True)
    short[1][1][field] = value
    with pytest.raises(ValueError):
        list(pool.independent([game(0)], [short]))


def test_late_cross_reference_rejected():
    short = game(2, short=True)
    short[0]["shared_id"] = "league.002.00"
    with pytest.raises(ValueError, match="shared"):
        list(pool.independent([game()], [short]))


@pytest.mark.parametrize("error", ["build", "grade", "fault", "code", "parent", "context"])
def test_no_contradictory_labels(error):
    g = game()
    t = deepcopy(g)
    b = t[1][0]
    if error == "build":
        b["build"]["span"] += 0.01
    elif error == "fault":
        b["correct_diagnosis"] = True
    elif error == "code":
        b["code"] = "099000059000000000"
    elif error == "grade":
        b["grade"] = 0.875
    elif error == "parent":
        b.update(code="000000000000000000", build=t[0]["parent"])
    elif error == "context":
        t[0]["installation"]["start"] += 1
    with pytest.raises(ValueError):
        list(pool.pooled(fixture(), [g, t]))


def test_only_pinned_training_tables(monkeypatch):
    import pyarrow as pa

    class ReadTraining:
        def __init__(self, rows):
            self.rows = rows

        def batches(self, key, split):
            assert split == "train"
            yield pa.RecordBatch.from_pylist(self.rows[key])

    monkeypatch.setattr(pool, "ROUNDS", 1)
    monkeypatch.setattr(pool, "LANES", 1)
    d, r = game(0)
    data = ReadTraining(dict(decisions=[d], replies=r[::-1]))
    assert list(pool.study(data, "league")) == [(d, r)]
    data.rows["replies"][-1] = r[2]
    with pytest.raises(ValueError, match="duplicate"):
        list(pool.study(data, "league"))
    data.rows["replies"] = r[1:]
    with pytest.raises(ValueError, match="Missing"):
        list(pool.study(data, "league"))


def test_cli_uses_reader_pins_before_staging(tmp_path):
    root = tmp_path / "rivals"
    root.mkdir()
    (root / "manifest.json").write_text("{}")
    dest = tmp_path / "train"
    args = cli.parser().parse_args(["repair-set", str(root), str(dest), "--with-self-play"])
    with pytest.raises(ValueError, match="manifest"):
        cli.run(args)
    assert not dest.exists()
