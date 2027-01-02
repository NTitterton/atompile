"""Compare every packed branch to an actual independent GPT-OSS continuation."""

from importlib import import_module
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
lab = import_module("nanollm.workshop.separate_cuts")
stream = import_module("nanollm.workshop.stream")

p = lab.p


@pytest.mark.parametrize("window", [None, 7, 128, 211])
def test_every_visible_key(window):
    pos, flags, last = lab.schedule(torch.device("cpu"), torch.float32, window, False)
    visible = flags[0, 0].eq(0)
    assert pos.shape == (1, 384) and flags.shape == (1, 1, 384, 384)
    for i in range(p.WIDTH):
        start = p.BASE + (i - p.BASE) // p.STRIDE * p.STRIDE
        if i < p.BASE:
            expected = list(range(i + 1))
        elif i < p.USED:
            expected = [*range(p.BASE), *range(start, i + 1)]
        else:
            expected = [i]
        if i < p.USED:
            assert pos[0, i].item() == len(expected) - 1
        if window:
            expected = expected[-window:]
        assert visible[i].nonzero().flatten().tolist() == expected
    assert last[0].tolist() == list(range(210, 376, 11))
    _, short, _ = lab.schedule(torch.device("cpu"), torch.float32, window, True)
    assert torch.equal(short, flags[:, :, last[0], :])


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


def test_values_and_all_attention_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8517)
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


def test_no_information_crosses_between_branches():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(663)
        net, layers = native()
        x = torch.randn(2, p.WIDTH, 32, dtype=torch.float64)
        x[1] = x[0]
        x[1, p.BASE : p.BASE + p.STRIDE] *= -1
        x[1, p.USED :] += 10
        for layer in layers:
            x = lab.block(net, layer, x)
        assert torch.equal(x[0, : p.BASE], x[1, : p.BASE])
        assert torch.equal(x[0, p.BASE + p.STRIDE : p.USED], x[1, p.BASE + p.STRIDE : p.USED])
        assert not torch.equal(x[0, 210], x[1, 210])


def test_reverse_and_extract_continuations():
    x = torch.arange(2 * p.WIDTH).reshape(2, p.WIDTH)
    y = lab.reverse_markers(x)
    assert torch.equal(y[:, :200], x[:, :200])
    assert torch.equal(y[:, 200:211], x[:, 365:376])
    assert torch.equal(y[:, 376:], x[:, 376:])
    assert torch.equal(lab.reverse_markers(y), x)
    single = lab.individual(x[0], -1)
    assert torch.equal(single[:, 200:211], x[0, 200:376].reshape(16, 11))
    assert torch.equal(single[:, :200], x[0, :200].expand(16, -1))
    assert single[:, 211:].eq(-1).all()
