"""Check cut rank conversion without Torch or any responses from the held-out game."""

import copy

import numpy as np
import pytest

from atompile import combination_actions as a


def samples(n=5):
    rng = np.random.default_rng(81001)
    probes = []
    for _ in range(n):
        m = rng.integers(5, 100, (16, 4, 8))
        m[:, 1] = 3
        m[:, :, 0] = 4
        m[0, 0, 1:] = 10
        m[0, 2, 1:] = 1
        m[0, 3, 1:] = 12
        probes.append(a.q.Feedback("1" * 16, 2, m))
    raw = {key: rng.normal(size=(n, a.p.width(key))).astype(np.float32) for key in a.p.PLAYERS}
    return probes, raw


def test_ties():
    probes, raw = samples()
    assert probes[0].order[0].tolist() == [2, 1, 0, 3]
    raw["base"][:, :4] = [3, 2, 3, 1]
    z = a.physical(raw, probes, "ranked")
    for k in a.p.PLAYERS:
        if k in a.a.DESIGNERS:
            for i, probe in enumerate(probes):
                for j, ranks in enumerate(probe.order):
                    np.testing.assert_array_equal(
                        z[k][i, 4 * j + ranks], raw[k][i, 4 * j : 4 * j + 4]
                    )
        else:
            np.testing.assert_array_equal(z[k], raw[k])
    np.testing.assert_array_equal(z["base"][:, 64:], raw["base"][:, 64:])
    draws, probs = a.decode(raw, probes, "ranked")
    assert all(word[0] == "0" for word in draws["designs"]["base"])
    assert draws["ties"]["base"] == len(probes)
    first, pfirst = a.p.decode(raw, len(probes))
    assert a.decode(raw, probes, "physical")[0] == first
    for k in pfirst:
        np.testing.assert_array_equal(pfirst[k], probs[k])


def test_invalid_scores():
    probes, raw = samples()
    for results, scope, key in [
        (raw, probes[:-1], "physical"),
        (raw, probes, "other"),
        ({}, probes, "ranked"),
        (raw, [], "physical"),
        (dict(raw, base=raw["base"][:, :64]), probes, "physical"),
    ]:
        with pytest.raises(ValueError):
            a.decode(results, scope, key)
    bad = a.q.Feedback("1" * 16, 1, probes[0].costs)
    with pytest.raises(ValueError, match="two-phase"):
        a.decode(raw, [bad, *probes[1:]], "physical")
    for value in [np.nan, np.inf, -np.inf]:
        raw["base"][0, 7] = value
        with pytest.raises(ValueError):
            a.decode(raw, probes, "ranked")


def test_all_actions():
    probes, raw = samples()
    rules = [dict.fromkeys(a.q.ARMS, p.draft) for p in probes]
    plays = {
        k: (dict(order=k, questions=len(probes), picks=a.decode(raw, probes, k)[0]), raw)
        for k in a.q.ORDERS
    }
    proposals, testers, probs = a.entries(probes, rules, plays)
    assert set(proposals) == set(a.ENTRIES) and len(proposals) == 27
    assert set(testers) == set(probs) == set(a.TESTERS) and len(testers) == 6
    for change in ("layout", "pick", "rules", "draft", "word"):
        altered = copy.deepcopy(plays)
        methods = copy.deepcopy(rules)
        if change == "layout":
            del altered["physical"]
        elif change == "pick":
            altered["ranked"][0]["picks"]["designs"]["base"][0] = "210"
        elif change == "rules":
            del methods[0]["nearest"]
        elif change == "word":
            methods[1]["nearest"] = "4" * 16
        else:
            methods[0]["draft"] = "2" * 16
        with pytest.raises(ValueError):
            a.entries(probes, methods, altered)
