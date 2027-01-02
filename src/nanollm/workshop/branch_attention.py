"""Compute attention once per prefix and once over a short key list per marker."""

from __future__ import annotations

import torch

from . import separate_cuts as original

p = original.p


def continuations(t):
    """Convert [drawing, head, token, channel] to sixteen local sequences per drawing."""
    b, h, n, c = t.shape
    if n != p.WIDTH:
        raise ValueError("Expected the complete key or value projection")
    prefix = t[:, :, : p.BASE].unsqueeze(1).expand(-1, p.COLS, -1, -1, -1)
    tails = t[:, :, p.BASE : p.USED].reshape(b, h, p.COLS, p.STRIDE, c).transpose(1, 2)
    return torch.cat((prefix, tails), dim=3).flatten(0, 1)


def attention(a, q, k, v, bias, *, final):
    """Compact attention does not sort, rank or otherwise canonicalize the markers."""
    from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

    b, h, n, c = q.shape
    if n != (p.COLS if final else p.WIDTH) or k.shape != v.shape or a.training:
        raise ValueError("Expected evaluation mode and the registered sequence lengths")

    def mix(query, key, value, mask):
        return eager_attention_forward(a, query, key, value, mask, scaling=a.scaling)[0]

    # Both masks are restrictions of the exact earlier mask. All branches
    # have identical logical positions and sliding windows.
    length = 1 if final else p.STRIDE
    branch = q if final else q[:, :, p.BASE : p.USED]
    branch = branch.reshape(b, h, p.COLS, length, c).transpose(1, 2).flatten(0, 1)
    start = 0 if final else p.BASE
    mask = bias[:, :, start : start + length, : p.BASE + p.STRIDE]
    tail = mix(branch, continuations(k), continuations(v), mask)
    tail = tail.reshape(b, p.COLS * length, -1)
    if final:
        return tail

    # The common prefix has no dependency on any answer. Pads see only themselves.
    outside = torch.cat(
        (torch.arange(p.BASE, device=q.device), torch.arange(p.USED, p.WIDTH, device=q.device))
    )
    reduced = bias.index_select(2, outside).index_select(3, outside)
    shared = mix(*(x.index_select(2, outside) for x in (q, k, v)), reduced).flatten(2)
    return torch.cat((shared[:, : p.BASE], tail, shared[:, p.BASE :]), 1)


def apply(layer, rotary, x, positions=None):
    from transformers.models.gpt_oss.modeling_gpt_oss import apply_rotary_pos_emb

    if x.ndim != 3 or x.shape[1] != p.WIDTH or not x.is_floating_point() or layer.training:
        raise ValueError("Expected packed hidden states and a frozen decoder in evaluation mode")
    final = positions is not None
    a = layer.self_attn
    b = len(x)
    logical, bias, targets = original.schedule(x.device, x.dtype, a.sliding_window, final)
    if final and (
        a.sliding_window is not None
        or positions.device != x.device
        or positions.dtype != torch.long
        or not torch.equal(positions, targets.expand(b, -1))
    ):
        raise ValueError("Use all terminal marker positions on the last full layer")

    normalized = layer.input_layernorm(x)
    queries = original.take(normalized, positions) if final else normalized

    def heads(t):
        return t.view(b, t.shape[1], -1, a.head_dim).transpose(1, 2)

    q = heads(a.q_proj(queries))
    k = heads(a.k_proj(normalized))
    v = heads(a.v_proj(normalized))
    cos, sin = rotary(x, logical)
    if final:
        q, _ = apply_rotary_pos_emb(q, q, cos[0][positions], sin[0][positions])
        k, _ = apply_rotary_pos_emb(k, k, cos, sin)
    else:
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    mixed = attention(a, q, k, v, bias, final=final)
    residual = original.take(x, positions) if final else x
    z = residual + a.o_proj(mixed.contiguous())
    return z + layer.mlp(layer.post_attention_layernorm(z))[0]


def block(net, layer, x):
    if x.shape[-1] != net.config.hidden_size:
        raise ValueError("Different hidden size")
    return apply(layer, net.rotary, x)


def suffix(layer, rotary, x, pos):
    return apply(layer, rotary, x, pos)


class Player(original.Player):
    def forward(self, hidden, positions):
        z = suffix(self.layer, self.rotary, hidden, positions)
        return self.score(z)[:, :, 6:8].reshape(len(hidden), 2 * p.COLS).contiguous()
