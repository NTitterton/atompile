"""Compare every packed branch to an actual independent GPT-OSS continuation."""

from importlib import import_module
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
lab = import_module("nanollm.workshop.branch_attention")
stream = import_module("nanollm.workshop.stream")

p = lab.p


class FeedForward(torch.nn.Module):
    """Minimal tokenwise MLP for a CPU decoder with native attention."""

    def forward(self, x):
        return x.tanh() * 0.125, None


def native():
    m = pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
    cfg = m.GptOssConfig(
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=2,
        num_experts_per_tok=1,
        sliding_window=7,
        layer_types=["sliding_attention", "full_attention"],
    )
    cfg._attn_implementation = "eager"
    rotary = m.GptOssRotaryEmbedding(cfg)
    layers = []
    for i in range(2):
        layer = m.GptOssDecoderLayer(cfg, i)
        layer.mlp = FeedForward()
        with torch.no_grad():
            layer.self_attn.sinks.copy_(torch.tensor([-0.75, 0.1, 0.4, 0.03]))
        layers.append(layer.eval().double())
    assert layers[0].self_attn.sliding_window == 7 and layers[1].self_attn.sliding_window is None
    return SimpleNamespace(config=cfg, rotary=rotary), layers


def unpack(x):
    question = x[:, None, : p.BASE].expand(-1, 16, -1, -1)
    tails = x[:, p.BASE : p.USED].reshape(len(x), 16, p.STRIDE, -1)
    return torch.cat((question, tails), 2).flatten(0, 1)


def test_compact_values_and_all_attention_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(270102821)
        net, layers = native()
        x = torch.randn(2, p.WIDTH, 32, dtype=torch.float64, requires_grad=True)
        v = x
        single = unpack(x)
        for layer in layers:
            start = v
            v = lab.block(net, layer, v)
            single = stream.block(net, layer, single)
            torch.testing.assert_close(unpack(v), single, rtol=1e-8, atol=1e-9)
        pos = torch.arange(210, 376, 11)[None].expand(2, -1)
        reduced = lab.suffix(layer, net.rotary, start, pos)
        targets = single[:, -1].reshape(2, 16, -1)
        torch.testing.assert_close(reduced, targets, rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(reduced, v[:, pos[0]], rtol=1e-8, atol=1e-9)
        vector = torch.randn_like(reduced)
        params = [
            x,
            *[
                m.weight
                for dec in layers
                for m in (
                    dec.self_attn.q_proj,
                    dec.self_attn.k_proj,
                    dec.self_attn.v_proj,
                    dec.self_attn.o_proj,
                )
            ],
        ]
        direct = torch.autograd.grad(targets, params, vector)
        batched = torch.autograd.grad(reduced, params, vector)
        for a, b in zip(direct, batched, strict=True):
            assert torch.isfinite(a).all() and a.norm() > 0
            torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-8)
        assert torch.count_nonzero(batched[0][:, p.USED :]) == 0
        with pytest.raises(ValueError):
            lab.suffix(layer, net.rotary, start, pos.flip(1))
        with pytest.raises(ValueError):
            lab.suffix(layers[0], net.rotary, start, pos)
        with pytest.raises(ValueError):
            lab.block(net, layer, x[:, :375])


def test_every_branch_keeps_the_original_prefix_and_its_own_keys():
    v = torch.arange(2 * 3 * p.WIDTH * 5).reshape(2, 3, p.WIDTH, 5)
    z = lab.continuations(v)
    assert z.shape == (32, 3, 211, 5)
    for b in range(2):
        for i in range(16):
            row = z[b * 16 + i]
            assert torch.equal(row[:, :200], v[b, :, :200])
            assert torch.equal(row[:, 200:], v[b, :, 200 + 11 * i : 211 + 11 * i])
    with pytest.raises(ValueError):
        lab.continuations(v[:, :, :376])


def test_gather_preserves_question_and_has_no_cross_branch_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(991)
        net, layers = native()
        for dtype in (torch.float64, torch.bfloat16):
            x = torch.randn(2, p.WIDTH, 32, dtype=dtype, requires_grad=True)
            perm = torch.randperm(16)

            def rotate(t, perm=perm):
                branches = t[:, 200:376].reshape(len(t), 16, 11, -1)[:, perm]
                return torch.cat((t[:, :200], branches.flatten(1, 2), t[:, 376:]), 1)

            z = rotate(x)
            original = x
            for layer in layers:
                layer.to(dtype=dtype)
                x = lab.block(net, layer, x)
                z = lab.block(net, layer, z)
                assert torch.equal(z, rotate(x))
            grad = torch.autograd.grad(x[:, 210].sum(), original)[0]
            assert torch.count_nonzero(grad[:, 211:]) == 0
            assert torch.count_nonzero(grad[:, :200]) > 0
            assert torch.count_nonzero(grad[:, 200:211]) > 0
            with pytest.raises(ValueError):
                lab.block(net, layer.train(), x)
            layer.eval()


def test_restore_complete_hidden_states_and_router_sets():
    probe = import_module("nanollm.workshop.marker_arithmetic")
    shapes = torch.arange(8 * 384, dtype=torch.long).reshape(8, 384)
    inverse = torch.tensor(probe.study.permutations()["permuted"])
    inputs = probe.arrange(shapes, inverse)
    block = inputs.unsqueeze(-1).expand(-1, -1, 3).float().clone()
    assert probe.describe(block, inverse)["tokens"] == 0
    block[9, 345, 0] += 1
    block[9, 345, 1] -= 2
    block[14, 1, 0] += 17
    block[12, 377, 0] += 12
    assert probe.describe(block, inverse) == dict(
        channels=3, tokens=1, changed=2, prefix=1, pads=1, maximum=2.0
    )
    ids = torch.tensor([1, 2, 6, 9]).expand(16, 16, -1).clone()
    ids[8:] = ids[8:].flip(-1)
    assert probe.describe(ids, inverse, True)["tokens"] == 0
    ids[14, 11, 2] = 7
    assert probe.describe(ids, inverse, True)["tokens"] == 1
    with pytest.raises(ValueError):
        probe.arrange(shapes, torch.zeros_like(inverse))


def test_the_observer_does_not_modify_model_calls():
    probe = import_module("nanollm.workshop.marker_arithmetic")
    m = import_module("transformers.models.gpt_oss.modeling_gpt_oss")

    class Router(torch.nn.Module):
        def forward(self, x):
            item = torch.topk(x, 4, dim=-1)
            return x, item.values.softmax(-1), item.indices

    class WithRouter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = Router()

        def forward(self, x):
            scores = self.router(x.reshape(-1, x.shape[-1]))[1]
            return x.tanh() * 0.25, scores

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        net, layers = native()
        layer = layers[-1]
        assert isinstance(layer, m.GptOssDecoderLayer)
        layer.mlp = WithRouter().eval()
        perm = torch.tensor(probe.study.permutations()["permuted"])
        ids = probe.arrange(torch.arange(8 * p.WIDTH).reshape(8, -1), perm)
        x = ids.unsqueeze(-1).double() * torch.randn(32, dtype=torch.float64) * 0.0003
        for step in (lab, lab.original):
            data = probe.capture(layer, lambda step=step: step.block(net, layer, x[:4]), 4)
            assert torch.equal(data["output"], step.block(net, layer, x[:4]))
            assert data["experts"].shape == (4, p.WIDTH, 4)
        for pos in [None, torch.arange(210, 376, 11)[None, :].expand(16, -1)]:
            z, stat = probe.one_layer(net, layer, lab, x, perm, lambda: None, 0, pos=pos)
            assert z.shape == (16, 384 if pos is None else 16, 32)
            assert not stat["stages"]["output"]["tokens"]
            assert probe.d.fingerprint(stat["first_half"])
