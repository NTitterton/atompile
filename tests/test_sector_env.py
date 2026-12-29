"""Every simultaneous Sectors action on one training menu."""

from copy import deepcopy

import numpy as np
import pytest


@pytest.fixture(scope="module")
def row():
    from nanollm.workshop import sector_archive as archive

    a = archive.a
    first = a.menus("train")[0]
    return archive.game_row("train", first, a.evaluate(first))


def test_every_move(monkeypatch, row):
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    from nanollm.workshop import sector_env as e

    monkeypatch.setattr(e.table, "training", lambda *_, **kw: iter([deepcopy(row)]))
    agent = e.SectorDuel()
    d, t = e.DESIGNER, e.TESTER
    with pytest.raises(RuntimeError):
        agent.step({})
    for opts in (dict(split="test"), dict(id="fixed.240317.0002")):
        with pytest.raises(ValueError):
            agent.reset(options=opts)
    agent.reset()
    for bad in ({}, {d: True, t: 0}, {d: 0, t: 8}, {d: 6, t: 7}, {d: 0.5, t: 0}):
        with pytest.raises(ValueError):
            agent.step(bad)
    for i in range(6):
        rewards = []
        for j in range(8):
            view, info = agent.reset(options=dict(id=row["id"]))
            for k in (d, t):
                assert agent.observation_space(k).contains(view[k])
                assert info[k]["prompt"] == row["prompt"]
                assert set(view[k]) == {"parent", "options"}
            view[d]["options"][0, 0] = -1
            assert view[t]["options"][0, 0] > 0
            _, r, end, trunc, report = agent.step({d: i, t: np.int32(j)})
            assert all(end.values()) and not any(trunc.values())
            assert r[d] == -r[t] == 0.5 * (row["passed"][i][j] + all(row["passed"][i]))
            assert report[d]["carbon_sha256"] == row["options"][i]["carbon_sha256"]
            report[t]["remove"].clear()
            assert report[d]["remove"] == row["options"][i]["remove"]
            rewards.append(r[d])
        assert np.mean(rewards) == row["score"][i]
    parallel_api_test(agent, num_cycles=15)
