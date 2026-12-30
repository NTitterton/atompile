"""Compare grouped scores and gradients against uncompressed causal attention."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nanollm.workshop import single_player as s


class Feed(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, d)

    def forward(self, x):
        return (torch.tanh(self.w(x)),)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(32)
        self.post_attention_layernorm = nn.LayerNorm(32)
        self.mlp = Feed(32)
        a = nn.Module()
        self.self_attn = a
        a.sinks = nn.Parameter(torch.randn(8))
        a.scaling = 0.5
        a.num_key_value_groups = 4
        a.sliding_window = None
        a.head_dim = 4
        a.q_proj = nn.Linear(32, 32)
        a.k_proj = nn.Linear(32, 8)
        a.v_proj = nn.Linear(32, 8)
        a.o_proj = nn.Linear(32, 32)


def rotary(x, pos):
    angle = pos[..., None].float() * torch.tensor([0.2, 0.01], device=x.device)
    return angle.cos(), angle.sin()


@pytest.mark.parametrize("query", [(s.END,), (s.WEAK,), s.BOTH])
def test_logits_and_gradients(query):
    pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
    torch.manual_seed(271)
    layer = Layer().eval()
    context = torch.randn(1, 23, 32, requires_grad=True)
    z = torch.randn(7, s.p.TAIL, 32, requires_grad=True)
    whole = torch.cat((context.expand(len(z), -1, -1), z), dim=1)
    position = torch.tensor([23 + i for i in query])[None].repeat(len(z), 1)
    direct = s.head.suffix(layer, rotary, whole, position)
    fast = s.suffix(layer, rotary, context, z, query)
    torch.testing.assert_close(direct, fast, atol=2e-6, rtol=1e-5)
    signal = torch.randn_like(fast)
    params = list(layer.parameters()) + [context, z]
    for old, new in zip(
        torch.autograd.grad(direct, params, signal),
        torch.autograd.grad(fast, params, signal),
        strict=True,
    ):
        torch.testing.assert_close(old, new, atol=5e-6, rtol=3e-5)


def test_future_hidden_from_designer():
    pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
    torch.manual_seed(272)
    layer = Layer().eval()
    context = torch.randn(1, 41, 32)
    z = torch.randn(8, s.p.TAIL, 32)
    expected = s.suffix(layer, rotary, context, z, s.BOTH)
    changed = z.clone()
    changed[:, s.p.MARK :] += torch.randn_like(changed[:, s.p.MARK :]) * 4
    new = s.suffix(layer, rotary, context, changed, s.BOTH)
    assert torch.equal(new[:, 0], expected[:, 0])
    assert not torch.equal(new[:, 1], expected[:, 1])
    layer.train()
    with pytest.raises(ValueError):
        s.suffix(layer, rotary, context, z, s.BOTH)


def test_readout():
    player = SimpleNamespace(score=lambda x: x)
    x = torch.arange(28).reshape(1, 2, 14)
    assert s.outputs(player, x, s.BOTH).tolist() == [[0, 1, *range(20, 28)]]
    assert torch.equal(s.outputs(player, x[:, 1:], (s.WEAK,)), s.outputs(player, x, s.BOTH)[:, 2:])
    with pytest.raises(ValueError):
        s.outputs(player, x, (7, 3))
