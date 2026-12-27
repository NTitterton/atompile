"""Separate actions selected under jitter from the actions a decoder can actually issue."""

from dataclasses import replace

import pytest
from test_rival_evaluation import small  # noqa: F401

from nanollm.rival import game, league, targets


def test_reuse_and_unique_launches(monkeypatch):
    a, b, c = game.openings()[:3]
    stress = game.offered(1, 0)[0][0]
    item = targets.Trial("x", "hold", a, b, a, stress, ["before"], ["after"], 1)
    winner = replace(item, identity="y", command=b)
    fresh = replace(item, identity="z", command=c)
    assert [v.reuse for v in (item, winner, fresh)] == ["parent", "winner", "new"]
    mode = targets.settings()

    def observe(pool, designs, conditions, cfg):
        assert designs == [c] and conditions == [stress] and cfg == mode
        return [["measured"]]

    monkeypatch.setattr(game, "matches", observe)
    assert targets.measure([item, winner, fresh], mode, None) == [None, None, ["measured"]]
    assert item.measured(None, mode) == ["before"]
    assert winner.measured(None, mode) == ["after"]
    with pytest.raises(ValueError, match="Repeated"):
        item.measured([], mode)
    with pytest.raises(ValueError, match="Missing"):
        fresh.measured(None, mode)


def test_round_origin_resume_and_replay(small, tmp_path, monkeypatch):  # noqa: F811
    trials = [(3421, "league")]

    def run(n=None, verify=False):
        targets.run(tmp_path, trials, 1, verify=verify, reserve=0, limit=n)

    run(1)
    with pytest.raises(ValueError, match="No commanded"):
        run(verify=True)
    run()
    run(verify=True)
    values = list(targets.replay(tmp_path, *trials[0]))
    assert len(values) == 2
    for data, _, batch, outcomes in values:
        assert data["additional"] == [None, None]
        assert [v.before for v in batch] == outcomes
    original = league.identity()
    monkeypatch.setattr(league, "identity", lambda: dict(original, system="alternative"))
    with pytest.raises(ValueError, match="host"):
        run()
    run(verify=True)
    path = targets.location(tmp_path, *trials[0], 0)
    stored = league.restore(path)
    path.unlink()
    league.store(path, dict(stored, source="changed"))
    with pytest.raises(ValueError, match="Different source"):
        run(verify=True)
