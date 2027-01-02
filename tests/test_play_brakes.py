"""Custom Two Cuts scores, rank ties and opening challenges."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from atompile import play_brakes as g
from scripts.workshop import play_brakes as cli


def sample():
    return g.d.read(g.PREDICTION, g.SAMPLE)


def test_reader():
    out = g.from_player(sample())
    assert out == g.ballot("X00Y002311200000", "11", 11)
    assert out["completed"] == "1001002311200000"
    for field, value in (
        ("marker", 1),
        ("answer", "10"),
        ("completed", "0" * 16),
        ("probabilities", [0] * 16),
    ):
        row = sample()
        row["designer"][field] = value
        with pytest.raises(ValueError):
            g.from_player(row)
    for field, value in (("opening", 0), ("marker", True), ("probabilities", [True] * 16)):
        row = sample()
        row["inspector"][field] = value
        with pytest.raises(ValueError):
            g.from_player(row)
    stored = sample()
    del stored["inspector"]
    stored.update(mode="stored", policy="base")
    assert g.from_player(stored)["opening"] is None
    for bad in (-1, 16, True, 0.0):
        with pytest.raises(ValueError):
            g.ballot(out["drawing"], "11", bad)
    with pytest.raises(ValueError):
        g.ballot(out["drawing"], "34")


def illustrative():
    def toy(mask, x):
        return g.score.Result(
            (g.score.ALL,) * 4 + (mask,),
            np.array([[100, 100, x]] * mask.bit_count(), np.int64).reshape(-1, 3),
            "d" * 64,
        ).pack()

    prop = g.from_player(sample())
    raw = {}
    for i, w in enumerate(g.d.choices(prop["drawing"])):
        # One start at opening 11 and one at opening 15. Only the first survives both grids.
        start = (1 << 88) | (1 << 121)
        raw[w] = {"20fs": toy(start, 40), "5fs": toy(start, 80), "1.25fs": toy(1 << 88, 20)}
        if i in (1, 3):
            raw[w]["20fs"] = toy(start, 50)
            raw[w]["1.25fs"] = toy(1 << 88, 0)
        if i == 14:
            raw[w]["1.25fs"] = toy(0, 0)
    return prop, raw


def test_scoring():
    proposal, data = illustrative()
    full = g.report(proposal, data, {"field": "1" * 64}, True)
    assert full["launches"] == 30720
    assert g.replay(full) == full
    short = g.brief(full)
    assert short["screen"]["rank"] == 3 and short["screen"]["best"] == ["01", "03"]
    assert short["screen"]["opening_gain"] == 0.1 / 8
    assert short["screen"]["openings"] == [11, 15]
    assert short["fine"]["rank"] == 1 and short["fine"]["robust"] == 1
    assert short["fine"]["score"] == 0.5 / 128 and short["fine"]["opening_gain"] == 0
    assert short["fine"]["better_at_opening"] == []
    assert full["choices"]["32"]["fine"]["score"] == 0
    for view in full["summary"].values():
        assert sum(view["chosen"]["openings"]) == view["chosen"]["credit"]
    subset = {w: {"20fs": v["20fs"]} for w, v in data.items()}
    coarse = g.report(dict(proposal, opening=None), subset, {"field": "1" * 64}, False)
    assert "fine" not in g.brief(coarse) and g.brief(coarse)["screen"]["opening_gain"] is None
    assert coarse["launches"] == 10240 and coarse["summary"]["screen"]["rank"] == 3


def test_reject_tampering():
    p, r = illustrative()
    doc = g.report(p, r, {"input": "2" * 64}, True)
    for key in ("proposal", "digest", "summary", "records", "choices", "traversals"):
        c = deepcopy(doc)
        if key == "proposal":
            c[key]["answer"] = "01"
        elif key == "records":
            c[key].pop(next(iter(r)))
        elif key == "summary":
            c[key]["fine"]["rank"] = 5
        else:
            c[key] = 0
        with pytest.raises(ValueError):
            g.replay(c)
    with pytest.raises(ValueError):
        g.report(p, r, {"input": "3" * 64}, False)
    del r[next(iter(r))]["1.25fs"]
    with pytest.raises(ValueError):
        g.report(p, r, {"input": "3" * 64}, True)


def test_commands(tmp_path, monkeypatch, capsys):
    from nanollm.workshop import play_brakes as lab

    proposal, records = illustrative()

    def synthetic(a, path, fine):
        assert a == proposal and fine
        return g.report(a, records, {"test": "c" * 64}, fine)

    monkeypatch.setattr(lab, "simulate", synthetic)
    report = tmp_path / "trial.json"
    cmd = ["--prediction", str(g.PREDICTION), "--fine", "--output", str(report)]
    cli.main(cmd)
    text = json.loads(capsys.readouterr().out)
    assert text["fine"]["score"] == 0.5 / 128
    cli.main(["--check", str(report)])
    assert text == json.loads(capsys.readouterr().out)
    cli.main(
        ["--drawing", proposal["drawing"], "--answer", "11", "--opening", "11", "--fine", "--table"]
    )
    assert len(json.loads(capsys.readouterr().out)["choices"]) == 16
    for argv in (
        cmd,
        ["--check", str(report), "--fine"],
        ["--drawing", proposal["drawing"]],
        ["--prediction", str(g.PREDICTION), "--answer", "01"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2
    report.write_text('{"a":4,"a":5}')
    with pytest.raises(ValueError):
        cli.load(report, g.LIMIT)


def test_published_example():
    if not g.EXAMPLE.exists():
        pytest.skip("Two traversals pending")
    doc = g.replay(cli.load(g.EXAMPLE, g.LIMIT))
    assert doc["proposal"] == g.from_player(sample()) and doc["fine"]
    assert doc["launches"] == 30720 and doc["traversals"] == 2
