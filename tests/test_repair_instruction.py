"""A paired change of instruction with unchanged clocks, observations and decisions."""

import json

import pytest

from atompile import repair_instruction as w


def test_content():
    assert w.rules()["primary"] == "league"
    old = w.g.prompt("1" * 16, w.p.s.Outcome(15, 3, "a" * 64))
    new = w.revise(old)
    assert new.splitlines()[1:-1] == old.splitlines()[1:-1]
    assert "Keep every pass and fix a failed start." in new
    assert "Allow no losses." in new
    assert "only for more" not in new and "Increase total passes." not in new
    for bad in ("", old + old, new, True):
        with pytest.raises(ValueError):
            w.revise(bad)


def test_action_panels():
    rows = {k: [0] * w.N for k in w.p.PLAYERS}
    w.validate(rows)
    for bad in ([1], [0] * w.N + [1], [48] * w.N, [True] * w.N):
        with pytest.raises(ValueError):
            w.validate(dict(rows, base=bad))
    with pytest.raises(ValueError):
        w.decode(None, None, None, {})
    assert [w.label(i) for i in w.IDS] == ["observed-" + str(i) for i in range(4)]


def test_direction_and_unchanged_scores(monkeypatch):
    monkeypatch.setattr(w, "N", 4)
    monkeypatch.setattr(w.p, "SAMPLING", dict(w.p.SAMPLING, draws=300))

    def obs(n):
        return w.p.s.Outcome(n, 0, "a" * 64)

    initial = [[obs(5)]] * 4
    targets = [[obs(1), obs(7), obs(11), obs(13), *([obs(0)] * 44)]] * 4
    a = {k: [0, 0, 1, 1] for k in w.p.PLAYERS}
    b = {**a, "league": [1, 3, 2, 3]}
    report = w.compare(initial, targets, a, b)
    assert report["primary"] == report["players"]["league"]["difference"]
    assert report["primary"]["left_only"] == 2 and report["primary"]["right_only"] == 1
    assert report["primary"]["count"] == 1 and report["primary"]["rate"] == 0.25
    assert report["players"]["league"]["changed"] == 4
    assert report["players"]["league"]["explicit"]["improved_but_broke"] == 1
    assert all(
        item["difference"]["interval"] == [0.0, 0.0]
        for k, item in report["players"].items()
        if k != "league"
    )
    with pytest.raises(ValueError):
        w.compare(initial, targets[1:], a, b)


@pytest.mark.skipif(not w.PICKS.exists(), reason="Wait for both explicit instruction passes")
def test_committed():
    from nanollm.workshop import repair_instruction as trial

    meta = trial.study()
    doc = json.loads(w.PICKS.read_bytes())
    raw = trial.s.raw(w.TAPE, trial.LIMIT)
    assert trial.ballot(meta, doc["runs"], raw, doc["changed_tokens"]) == doc
    assert doc["logits_per_pass"] == 1769472
    doc["runs"][0]["observed-0"]["index"] = 1
    with pytest.raises(ValueError):
        trial.verified(meta, doc["runs"], raw)


@pytest.mark.skipif(not w.SCORES.exists(), reason="Grade both submitted action vectors")
def test_grade():
    result = json.loads(w.SCORES.read_bytes())
    original = json.loads(w.p.REPORT.read_bytes())
    assert result["primary"] == result["players"]["league"]["difference"]
    for k, item in result["players"].items():
        assert item["original"] == original["methods"]["observed"][k]
        assert item["difference"]["count"] == item["explicit"]["wins"] - item["original"]["wins"]
        assert item["explicit"]["gears"] == w.N
