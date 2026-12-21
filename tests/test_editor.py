import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nanollm.geometry import Tube
from nanollm.posttrain.arena import BearingBrief, sleeve_choices
from nanollm.search.env import Episode, Request, feedback
from nanollm.search.features import geometry, reference
from nanollm.search.learn import copy_policy, leave_one_out, nominal_loss, policy_loss, returns
from nanollm.search.model import Editor, lookup, rollout

CFG = json.loads(Path("configs/edits.json").read_bytes())


def scenario():
    spec = BearingBrief("A7x17", 47, 23, 30)
    _, moves = sleeve_choices(Tube.parse(spec.shaft))
    codes = tuple(moves)
    request = Request("bearing", "example", codes, spec)
    x = torch.tensor(geometry(request))[None]
    legal = torch.ones(1, len(codes), dtype=torch.bool)
    data = torch.rand(1, len(codes), 6)
    data[:, :, 4] = (data[:, :, 4] > 0.5).float()
    return request, x, legal, data


def test_interactive_equals_batched_with_external_first_proposal():
    torch.manual_seed(1234)
    request, x, legal, data = scenario()
    policy = Editor(CFG)
    torch.nn.init.normal_(policy.correction[-1].weight)

    def observe(code):
        return feedback(data[0, request.actions.index(code)])

    episode = Episode(request, observe)
    first = episode.state
    opening = torch.tensor([7])
    trace = rollout(policy, x, legal, lookup(data), greedy=True, opening=opening)
    assert not trace.free[0, 0] and trace.free[0, 1:].all()
    episode.step(request.actions[7])
    assert not first.history and first.remaining == 5
    with pytest.raises(ValueError):
        episode.step(request.actions[7])
    while not episode.state.done:
        episode.step(policy.propose(episode.state))
    public = episode.state.record()
    assert public["remaining"] == 0
    assert public["attempts"][0]["placement"]["load_nn"] == 4.7
    assert [request.actions.index(a) for a, _ in episode.state.history] == trace.moves[0].tolist()
    assert episode.state.best[1].utility == pytest.approx(trace.best[0, -1])
    with pytest.raises(RuntimeError):
        episode.step(request.actions[-1])
    with pytest.raises(ValueError):
        rollout(policy, x, legal, lookup(data), opening=torch.tensor([len(request.actions)]))


def test_no_peeking_and_budget():
    torch.manual_seed(321)
    _, x, legal, data = scenario()
    policy = Editor(CFG)
    torch.nn.init.normal_(policy.correction[-1].weight)
    seen = []

    def observe(a, t):
        assert t == len(seen)
        assert a.item() not in seen
        seen.append(a.item())
        return data[0, a]

    trace = rollout(policy, x, legal, observe, greedy=True)
    assert len(seen) == 5 and seen == trace.moves[0].tolist()
    # Change every unvisited result, plus the observation at the final step.
    poisoned = torch.full_like(data, torch.nan)
    poisoned[0, seen[:4]] = data[0, seen[:4]]
    poisoned[0, seen[4]] = 0
    again = rollout(policy, x, legal, lookup(poisoned), greedy=True)
    assert torch.equal(trace.moves, again.moves)
    blind = rollout(policy, x, legal, lookup(data), greedy=True, feedback=False)
    alternate = rollout(policy, x, legal, lookup(1 - data), greedy=True, feedback=False)
    assert torch.equal(blind.moves, alternate.moves)
    assert trace.moves[0, 0] == blind.moves[0, 0]


def test_zero_sum_and_leave_one_out():
    a, b = torch.rand(6, 5), torch.rand(6, 5)
    left, right = returns(a, b)
    assert torch.equal(left, -right)
    assert torch.equal(returns(b, a)[0], -left)
    advantage = leave_one_out(left, 3)
    for i, j in itertools.product(range(2), range(3)):
        other = [i * 3 + k for k in range(3) if k != j]
        torch.testing.assert_close(advantage[i * 3 + j], left[i * 3 + j] - left[other].mean(0))
    with pytest.raises(ValueError):
        leave_one_out(left, 1)


def test_nominal_supervision_and_interactive_gradient():
    torch.manual_seed(421)
    _, x, legal, data = scenario()
    policy = Editor(CFG)
    altered = data.clone()
    altered[:, :, 1:] = torch.nan
    torch.testing.assert_close(
        nominal_loss(policy, x, legal, altered, CFG["sft"]),
        nominal_loss(policy, x, legal, data, CFG["sft"]),
    )
    frozen = copy_policy(policy)
    x, legal, data = [v.repeat_interleave(12, dim=0) for v in (x, legal, data)]
    loss, summary = policy_loss(policy, x, legal, data, CFG["rl"], [frozen])
    assert np.isfinite(list(summary.values())).all()
    loss.mean().backward()
    assert policy.prior.weight.grad.norm() > 0
    assert policy.correction[-1].weight.grad.norm() > 0
    assert all(p.grad is None for p in frozen.parameters())


def test_reference_uses_only_stated_trial():
    row = "Trial 220 has engagement 1.00, closest r/σ 0.74, peak reaction 1.2e+02 nN, phase peak 0.28 and SD 0.012 teeth, relative torque ripple 0.32."
    assert reference(row, False)["reference_scatter"] == pytest.approx(0.12)
    assert reference("Trial 220 at nominal settings collision.", True)["reference_collided"]
    moving = "Trial 220 at nominal settings completed, ratio 1.024, phase peak 0.1 teeth, reaction 4 nN, closest r/σ 0.72, work fraction 0.53."
    assert reference(moving, True)["reference_work"] == 0.53
