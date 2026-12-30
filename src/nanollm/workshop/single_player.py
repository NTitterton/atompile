"""Final GPT-OSS attention with all independent chains sharing a causal instruction."""

from __future__ import annotations

import torch

from . import head, stream
from . import single_prefix as p

e = p.e


def attention(layer, q, k, v, bias):
    """Group queries by KV head. Repeating every key eight times is unnecessary."""
    n, h, count, d = q.shape
    keys, length = k.shape[1:3]
    if (
        layer.training
        or k.shape != v.shape
        or (k.shape[0], k.shape[-1]) != (n, d)
        or h != keys * layer.num_key_value_groups
        or layer.sinks.numel() != h
    ):
        raise ValueError("Invalid grouped full attention")
    grouped = q.reshape(n, keys, -1, d)
    product = (grouped @ k.transpose(-2, -1)) * layer.scaling
    physical = product.reshape(n, h, count, length) + bias
    sink = layer.sinks.view(1, h, 1, 1).expand(n, h, count, 1)
    all_logits = torch.cat((physical, sink), -1)
    weights = (all_logits - all_logits.amax(dim=-1, keepdim=True)).softmax(-1)[..., :length]
    mixed = weights.to(v.dtype).reshape(n, keys, -1, length) @ v
    return mixed.reshape(n, h, count, d).transpose(1, 2).contiguous()


def suffix(layer, rotary, header, tails, positions):
    """Full keys, selected queries. Apply the four LoRA projections before aggregation."""
    from transformers.models.gpt_oss.modeling_gpt_oss import apply_rotary_pos_emb

    n, t, d = tails.shape
    width = header.shape[1]
    length = width + t
    a = layer.self_attn
    if (
        n == 0
        or t == 0
        or header.shape != (1, width, d)
        or not width
        or header.dtype != tails.dtype
        or not positions
        or any(type(i) is not int or i < 0 or i >= t for i in positions)
        or a.sliding_window is not None
        or a.training
    ):
        raise ValueError("Need one common instruction and valid query sites")
    size = a.head_dim
    pick = list(positions)
    sites = torch.tensor([width + i for i in pick], dtype=torch.long, device=tails.device)[None, :]
    x = layer.input_layernorm(torch.cat((header[0], tails.reshape(n * t, d)), dim=0))
    loc = x[width:].view(n, t, d)[:, pick]
    q = a.q_proj(loc).view(n, len(pick), -1, size).transpose(1, 2)

    def project(linear):
        flat = linear(x)
        begin = flat[:width][None].expand(n, -1, -1)
        end = flat[width:].view(n, t, -1)
        return torch.cat((begin, end), dim=1).view(n, length, -1, size).transpose(1, 2)

    k, v = project(a.k_proj), project(a.v_proj)
    cos, sin = rotary(tails, torch.arange(length, device=tails.device)[None, :])
    q, _ = apply_rotary_pos_emb(q, q, cos[0][sites], sin[0][sites])
    k, _ = apply_rotary_pos_emb(k, k, cos, sin)
    bias = stream.attention_bias(layer, sites, length, tails.dtype)
    values = attention(a, q, k, v, bias)
    residual = tails[:, pick] + a.o_proj(values.reshape(n, len(pick), -1))
    return residual + layer.mlp(layer.post_attention_layernorm(residual))[0]


END = p.MARK - 1
WEAK = p.TAIL - 1
BOTH = (END, WEAK)


def outputs(agent, states, positions):
    z = agent.score(states)
    if positions == (END,):
        return z[:, 0, :2]
    if positions == (WEAK,):
        return z[:, 0, 6:]
    if positions != BOTH:
        raise ValueError("Unknown readout")
    return torch.cat((z[:, 0, :2], z[:, 1, 6:]), dim=1)


class Player(e.fit.Player):
    def forward(self, header, tails, positions):
        return outputs(self, suffix(self.layer, self.rotary, header, tails, positions), positions)

    def original(self, whole, positions):
        target = torch.tensor([p.HEADER + i for i in positions], device=whole.device)
        states = head.suffix(self.layer, self.rotary, whole, target[None, :].expand(len(whole), -1))
        return outputs(self, states, positions)


@torch.no_grad()
def compare(agent, states):
    header = states["header"].cuda()
    tails = states["tails"][list(p.SUBSET)].cuda()
    actual = agent(header, tails, BOTH)
    unshared = torch.cat((header.expand(len(tails), -1, -1), tails), 1)
    native = agent.original(unshared, BOTH)
    direct = agent.original(states["direct"].cuda(), BOTH)
    mixed = agent(header, tails[:, : p.MARK], (END,))
    return dict(
        final=p.blocks.residual(actual, native),
        all_layers=p.blocks.residual(actual, direct),
        shorter=p.blocks.residual(actual[:, :2], mixed),
        changed_votes=int((actual[:, :2].argmax(-1) != direct[:, :2].argmax(-1)).sum()),
        changed_sectors=int((actual[:, 2:].argmax(-1) != direct[:, 2:].argmax(-1)).sum()),
    )
