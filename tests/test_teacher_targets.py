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


def test_gain_and_overlap_are_measured_on_the_right_rows():
    from nanollm.rival import label_report as report

    item = dict(
        parent_score=0.25,
        winner_score=0.375,
        score=0.5,
        parent_reward=0.25,
        winner_reward=0.375,
        reward=0.5,
        parent_passed=2,
        winner_passed=3,
        passed=4,
        common=2,
        common_credit_change=0.125,
        promoted=True,
        candidate=2,
        changed=True,
        winner="new",
        command="005000059000000000",
        hold="000000059000000000",
        reuse="new",
        prompt="a",
        parent="p",
        stress="s",
        edit="e",
    )
    second = dict(
        item,
        score=0,
        reward=0,
        passed=0,
        common=0,
        common_credit_change=None,
        prompt="b",
        stress="z",
    )
    third = dict(item, winner_score=0.125, score=0.25, prompt="c", parent="q")
    result = report.aggregate([item, second, third])
    assert result["commanded"]["gain"] == 0.0
    assert result["commanded"]["better"] == 1 and result["winner"]["better"] == 2
    assert result["retained_fraction"] == 0.5 and result["retained"] == 1
    assert result["shared_with_parent"] == 4 and result["credit_change_on_shared"] == 0.0625
    overlap = report.overlap([item], [second, third])
    assert overlap["prompt"]["seen"] == 0 and overlap["stress"]["seen"] == 1
    assert overlap["parent"]["common"] == 1 and overlap["edit"]["seen"] == 2
    check = report.baselines([item], [second, third])
    assert check["repeat"]["complete"] == check["independent"]["complete"] == 2
    assert check["hold"]["complete"] == check["hold"]["fields"]["fault"] == 0
    assert check["hold"]["fields"]["driver"] == 2
