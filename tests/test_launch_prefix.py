"""Controls for what the model is allowed to see before it recommends a change."""

import json

import pytest

from nanollm.workshop import launch_prefix as p

game = p.game


def dataset():
    panel = json.loads(p.io.PLAN.read_bytes())
    cases = {}
    observed = {}
    for part in game.PARTS:
        texts = []
        for i in game.panel_ids(part):
            first = game.screen.Outcome(1 << (i % 128), 0, "b" * 64)
            cases[i] = [first] * (49 if part == "train" else 1)
            texts.append(game.prompt(game.draft(panel, i), first))
        observed[part] = game.stamp(texts)
    return panel, dict(prompts=observed), cases


def test_drafts_only():
    assert p.settings()["batch"] == 16
    assert p.source()[p.__name__] == p.digest(p.Path(p.__file__))
    data = dataset()
    panel, record, rows = data
    train = p.prompts(data, "train")
    test = p.prompts(data, "test")
    assert len(train) == 512 and len(test) == 144
    assert p.old.MICRO == 4
    assert len(set(train + test)) == 656
    assert test[0] == game.prompt(panel["test"][0], rows[512][0])
    assert test[-16] == game.prompt("0" * 16, rows[640][0])
    rows[6][2:] = [None] * 47
    assert p.prompts(data, "train") == train
    rows[512].append(rows[5][0])
    with pytest.raises(ValueError, match="alternative"):
        p.prompts(data, "test")
    rows[512].pop()
    rows[512][0] = rows[1][0]
    with pytest.raises(ValueError, match="observed"):
        p.prompts(data, "test")
    with pytest.raises(ValueError):
        p.prompts(data, "example")
    record["prompts"]["train"] = "0" * 64
    with pytest.raises(ValueError):
        p.prompts(data, "train")


def test_receipt_rejected(tmp_path):
    with pytest.raises(ValueError, match="training cache"):
        p.read(tmp_path, {"mode": "test"})
    with pytest.raises(ValueError, match="fresh"):
        p.tokens("", "", tmp_path, not p.TOKENS.exists())


def test_published_markers():
    if not p.TOKENS.exists():
        pytest.skip("Waiting on observed launch masks")
    token = json.loads(p.TOKENS.read_bytes())
    assert token["plan"] == p.digest(p.io.PLAN)
    assert token["inputs"] == p.digest(p.io.OUT["inputs"])
    data = p.inputs(token["plan"], token["inputs"])
    for part, n in [("train", 512), ("test", 144)]:
        group = token["groups"][part]
        assert group["rules"] == p.io.PIN
        assert group["observations"] == data[1]["archive"]
        assert group["source"] == p.source()
        body = group["tokens"]
        assert body["prompts"] == p.old.a.stamp(p.prompts(data, part))
        assert len(body["offsets"]) == len(set(body["offsets"])) == 17
        assert body["unique"] == body["rows"] == n
        assert 0 < body["shortest"] <= body["longest"] <= 384
        assert body["bytes"] == n * 384 * p.old.prefix.DEPTH * 2
