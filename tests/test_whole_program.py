"""An offline rehearsal of selection, joint supervision and sampled duels."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atompile.fetch import atomic_json
from nanollm.library import fit, physical, policy
from nanollm.posttrain import encode, progress, runner
from nanollm.synthesis import questions, space


def test_log_product_and_gradient():
    x = torch.zeros(1, 5, 3, requires_grad=True)
    entries = torch.tensor([[[0, 0, 0, 0, 0], [1, 0, 2, 2, 0], [0, 0, 1, 2, 2]]])
    bias = torch.arange(15).reshape(1, 5, 3).float() / 4
    fields = (x + bias).log_softmax(-1)
    y = policy.joint(fields, entries)
    expected = torch.stack(
        [
            torch.stack([fields[0, i, k] for i, k in enumerate(program)]).exp().prod()
            for program in entries[0]
        ]
    )
    torch.testing.assert_close(y.exp()[0], expected / expected.sum())
    (-y[0, 1]).backward()
    assert x.grad[0, 0, 1] < 0 < x.grad[0, 0, 0]
    assert x.grad[0, 2, 2] < 0 < x.grad[0, 2, 1]
    torch.testing.assert_close(x.grad[0, 1], torch.zeros(3), atol=3e-7, rtol=0)
    with pytest.raises(ValueError):
        policy.play_values(y, torch.ones(1, 1), torch.zeros(1, 2))


class Prefix:
    def __init__(self, i):
        self.indexes = [i]
        self.tokens = 5

    def read(self, device):
        return torch.tensor([[1.0, 0.0] if self.indexes[0] == 0 else [0.0, 1.0]], device=device)


class Decoder(torch.nn.Module):
    name = "gpt-oss"

    def __init__(self):
        super().__init__()
        self.adapters = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.action = torch.nn.Linear(2, len(encode.ACTIONS))

    def forward(self, x):
        return self.action(self.adapters[0](x)), torch.zeros(len(x))

    def trained(self):
        return list(self.parameters())

    def checkpoint(self, path):
        encode.save(self.state_dict(), path)

    def restore(self, data):
        self.load_state_dict(data)


def fixture(role):
    pair = "S8-S16"
    windows = [space.Window(pair, 80, i, 420, 30) for i in (0, 1)]
    reqs = [space.Request(w, 6, "delivery") for w in windows]
    archive = {pair: [None, dict(edits=[1, 4], span=80.5, axial=0, registration=6)]}
    domain = SimpleNamespace(
        choices=lambda pair: ((0, 1, 4), (0, 1, 4), range(9), range(7), range(16)),
        build=lambda w, p: None,
    )
    # The upstream labels point to the center. The new outcomes favor an edit on one request.
    extra = (space.CENTER, 0.0) if role == "supervision" else ()
    obs = [questions.Observation(role, r, dict(status="unseated"), *extra) for r in reqs[::-1]]
    ds = SimpleNamespace(
        signature={},
        rows=[e.cache_input(domain) for e in obs],
        batches=[Prefix(i) for i in range(2)],
    )
    values = dict(zip(reqs, [[-0.6, 0.9], [0.5, -0.3]], strict=True))
    pool = policy.LibraryBatch(ds, obs, domain, "cpu", archive, values)
    blocks = [
        dict(
            index=i,
            request=r.record(),
            programs=physical.programs(r.window, archive),
            conditions=[{}],
            physical=[
                [
                    dict(
                        admissible=u > 0,
                        utility=u,
                        accurate=u > 0,
                        delivery_fraction=0.95,
                        status="completed",
                    )
                ]
                for u in values[r]
            ],
        )
        for i, r in enumerate(reqs)
    ]
    return pool, blocks


def test_two_stages_recovery_selection_and_tamper(tmp_path):
    torch.manual_seed(425)
    cfg = physical.read(physical.PLAN)
    for phase in ("sft", "rl"):
        cfg[phase].update(batch=1, epochs=2)
    train, _ = fixture("supervision")
    play, _ = fixture("play")
    valid, blocks = fixture("validation")
    assert train.target.tolist() == [0, 1]
    benchmark = policy.Validation(valid, blocks)
    assert [b["index"] for b in benchmark.blocks] == [1, 0]
    with pytest.raises(ValueError, match="index"):
        policy.Validation(valid, blocks[::-1])
    decoder = Decoder()
    for phase in ("sft", "rl"):
        folder = tmp_path / phase
        recipe = dict(settings=cfg, base=dict(model=decoder.name))
        key = progress.initialize(folder, recipe)

        def create(phase=phase, folder=folder, key=key):
            return policy.Engine(decoder, cfg, phase, train, play, None, folder, key)

        assert runner.optimize(create(), valid, benchmark, folder, key, max_updates=1) is None
        result = runner.optimize(create(), valid, benchmark, folder, key)
        assert result["updates"] == 4
        curve = fit.select.stage(tmp_path, phase, recipe)
        fit.check_validation(folder, curve, benchmark.blocks)
    verified = policy.check_contests(folder, cfg, play.rewards.tolist(), key)
    assert verified["duels"] == 64
    values = np.asarray(play.rewards.tolist())
    assert values.shape == (2, 2)
    file = folder / "matches" / "step-0001.json"
    data = physical.read(file)
    data["batches"][0]["reward"][0][0] = 100
    atomic_json(file, data)
    with pytest.raises(ValueError, match="outcome"):
        policy.check_contests(folder, cfg, values, key)
