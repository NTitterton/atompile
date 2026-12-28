"""A GPU replay should detect a change in any user's or opponent's score."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from atompile.fetch import digest
from nanollm.posttrain.encode import save
from nanollm.workshop import shim_audit, shim_fit, shims


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import replay_shim_players

    return replay_shim_players


def test_prefix_format(replay, tmp_path):
    x = torch.arange(305, dtype=torch.bfloat16).reshape(5, -1).T
    path = tmp_path / "test.safetensors"
    save({"hidden": x}, path)
    assert replay.hidden_digest(x) == digest(path)
    x[0, 0] += 1
    assert replay.hidden_digest(x) != digest(path)


def artificial():
    n = 4
    seeds = shims.settings()["fit"]["seeds"]
    z = {"base": torch.zeros(n, 14)}
    z["base"][:, 6] = 4
    for s in seeds:
        for k in shim_fit.POLICIES:
            t = torch.zeros(n, 8 if k == "tester" else 6)
            t[:, 0] = 2
            t[:, 1] = 1
            z[shim_fit.name(s, k)] = t
    raw, choices = shim_audit.decisions(z, n)
    for s in seeds:
        assert choices[shim_fit.name(s, "tester")] == [1] * n
    return z, dict(logits=raw, choices=choices)


@pytest.mark.parametrize("key", ["scores", "alternate"])
def test_replay_requires_the_original_scores_and_actions(replay, key):
    z, ref = artificial()
    actual = dict(scores=deepcopy(z), alternate=deepcopy(z))
    expected = dict(scores=deepcopy(ref), alternate=deepcopy(ref))
    count = dict(policies=13, decisions=52, logits=368)
    assert replay.compare(actual, expected, 4) == dict(scores=count, alternate=count)
    bad = deepcopy(expected)
    bad[key]["choices"]["base"][0] = 3
    with pytest.raises(ValueError, match="actions"):
        replay.compare(actual, bad, 4)
    for name in z:
        changed = deepcopy(actual)
        changed[key][name][1, -1] = -0.00001
        with pytest.raises(ValueError, match="logits"):
            replay.compare(changed, expected, 4)
    actual[key].pop("base")
    with pytest.raises(ValueError, match="policies"):
        replay.compare(actual, expected, 4)
