"""Run a causally masked GPT-OSS layer, with optional full prefix K/V for continuation."""

from __future__ import annotations

import torch


def attention_bias(layer, position, size, dtype):
    # Right padding cannot be seen by any answer. Query positions may be
    # different across rows when extending prefixes of unequal length.
    if position.ndim != 2 or size < 1:
        raise ValueError("Missing absolute position")
    distance = position[:, :, None] - torch.arange(size, device=position.device)
    blocked = distance < 0
    if layer.self_attn.sliding_window is not None:
        blocked = blocked | (distance >= layer.self_attn.sliding_window)
    return torch.zeros_like(distance, dtype=dtype).masked_fill_(blocked, torch.finfo(dtype).min)[
        :, None
    ]


def block(weights, layer, x, *, cache=None, pos=None, total=None):
    if x.ndim != 3 or x.shape[2] != weights.config.hidden_size:
        raise ValueError("Invalid hidden states")
    if pos is None:
        pos = torch.arange(x.shape[1], device=x.device)[None]
    size = x.shape[1] if total is None else total
    mask = attention_bias(layer, pos, size, x.dtype)
    return layer(
        x,
        attention_mask=mask,
        position_embeddings=weights.rotary(x, pos),
        position_ids=pos,
        cache=cache,
        use_cache=cache is not None,
    )


class Prefix:
    """Capture at the native boundary, after RoPE and before repeated KV heads."""

    def __init__(self, which):
        self.which = which
        self.data = None

    def update(self, k, v, index, **kwargs):
        if self.data is not None or index != self.which:
            raise ValueError("Unexpected prefix update")
        self.data = (k, v)
        return self.data


class Extend:
    """Reinsert a generated token at the true end of the prompt, overwriting padding."""

    def __init__(self, which, states, pos):
        self.which = which
        self.states = states
        self.pos = pos
        self.used = False

    def update(self, k, v, index, **kwargs):
        if (
            self.used
            or self.which != index
            or len(self.states) != 2
            or k.shape != v.shape
            or k.shape[2] != 1
        ):
            raise ValueError("Unexpected extension")
        self.used = True
        for dst, src in zip(self.states, (k, v), strict=True):
            dst.scatter_(2, self.pos[:, None, :, None].expand_as(src), src)
        return self.states
