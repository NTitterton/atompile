"""Cut, shift and diagnose using six successive logits of GPT-OSS-120B."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from nanollm.posttrain.adapter import SparseLoRA
from nanollm.posttrain.decoder import AdaptedLinear, Decoder, LoRAConfig, projection_path
from nanollm.rival.program import Edit, domains

from .stream import attention_bias

N_FIELDS = 6
WORDS = 61


def vocabulary(codec):
    mapping = [codec.single(f"{i:03d}") for i in range(WORDS)]
    if (
        len(set(mapping)) != len(mapping)
        or codec.encode("".join(f"{i:03}" for i in range(WORDS))) != mapping
    ):
        raise ValueError("Expected an exact single-token vocabulary")
    return mapping


def prompt(codec, text, action):
    seq = Edit.parse(action).values
    ids = vocabulary(codec)
    prefix = codec.prompt(text)
    all_ids = prefix + [ids[x] for x in seq]
    if not prefix or codec.encode(codec.render(text) + action) != all_ids:
        raise ValueError("The answer retokenized a boundary")
    return all_ids[:-1], list(seq)


def field_mask(device):
    legal = torch.zeros((N_FIELDS, WORDS), dtype=torch.bool, device=device)
    for i, axis in enumerate(domains()):
        legal[i, list(axis)] = True
    return legal


def positions(lengths, n):
    return lengths[:, None] + torch.arange(-n, 0, device=lengths.device)[None, :]


def take(x, pos):
    return x[torch.arange(len(x), device=x.device)[:, None], pos]


def suffix(layer, rotary, x, pos):
    """All keys and values, only the requested causal queries.

    The final layer's MLP is tokenwise. No other token's MLP output can
    enter the selected positions after the final attention operation.
    """
    from transformers.models.gpt_oss.modeling_gpt_oss import (
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    b, length, _ = x.shape
    if (
        pos.ndim != 2
        or pos.shape[0] != b
        or pos.dtype != torch.long
        or pos.min() < 0
        or pos.max() >= length
    ):
        raise ValueError("Invalid target positions")
    a = layer.self_attn
    if a.sliding_window is not None or a.training:
        raise ValueError("Expected the final full-attention layer in evaluation mode")
    source = layer.input_layernorm(x)
    q = a.q_proj(take(source, pos)).view(b, pos.shape[1], -1, a.head_dim).transpose(1, 2)
    k = a.k_proj(source).view(b, length, -1, a.head_dim).transpose(1, 2)
    v = a.v_proj(source).view(b, length, -1, a.head_dim).transpose(1, 2)
    # The new token positions can differ across rows. Avoid changes to
    # either RoPE scaling or the learned attention sinks.
    cos, sin = rotary(x, torch.arange(length, device=x.device)[None, :])
    q, _ = apply_rotary_pos_emb(q, q, cos[0][pos], sin[0][pos])
    k, _ = apply_rotary_pos_emb(k, k, cos, sin)
    mask = attention_bias(layer, pos, length, x.dtype)
    mixed, _ = eager_attention_forward(a, q, k, v, mask, scaling=a.scaling)
    z = take(x, pos) + a.o_proj(mixed.reshape(b, pos.shape[1], -1).contiguous())
    return z + layer.mlp(layer.post_attention_layernorm(z))[0]


class SelectedRows(nn.Module):
    """Keep just the original vocabulary rows used during constrained decoding."""

    def __init__(self, rows, size):
        super().__init__()
        self.register_buffer("weight", rows)
        self.out_features = size

    def forward(self, x):
        return F.linear(x, self.weight).float()


@dataclass(frozen=True)
class Tuning:
    rank: int = 32
    alpha: int = 64
    width: int = 64
    scale: float = 1.0


class Editor(Decoder):
    """Native top block. Use the same compact weights and PEFT export as v1."""

    def __init__(self, layer, norm, rotary, rows, tokens, vocab_size, options=Tuning()):
        # The full prefix model never needs to coexist with this block.
        nn.Module.__init__(self)
        self.spec = LoRAConfig(1, options.rank, options.alpha)
        self.name = "gpt-oss"
        self.start = layer.self_attn.layer_idx
        self.block = layer
        self.norm = norm
        self.rotary = rotary
        self.projection = SelectedRows(rows, vocab_size)
        self.register_buffer("tokens", torch.tensor(tokens, device=rows.device, dtype=torch.long))
        if (
            rows.ndim != 2
            or rows.shape[0] != WORDS
            or rows.shape[-1] != layer.hidden_size
            or self.tokens.shape != (WORDS,)
            or self.tokens.unique().numel() != WORDS
            or self.tokens.min() < 0
            or self.tokens.max() >= vocab_size
            or self.start + 1 != layer.self_attn.config.num_hidden_layers
        ):
            raise ValueError("Not the final layer or wrong vocabulary")
        self.requires_grad_(False)
        self.adapters = {}
        for key in ("q", "k", "v", "o"):
            field = key + "_proj"
            update = AdaptedLinear(getattr(layer.self_attn, field), options.rank, options.alpha)
            setattr(layer.self_attn, field, update)
            self.adapters[projection_path(self.name, self.start, key)] = update
        self.action = SparseLoRA(
            rows.shape[-1], options.width, 0.0, scale=options.scale, outputs=WORDS
        ).to(rows.device)
        self.register_buffer("legal", field_mask(rows.device))
        self.eval()

    def hidden(self, cache):
        return self.norm(suffix(self.block, self.rotary, cache["hidden"], cache["positions"]))

    def logits(self, states):
        return self.action(states, self.projection(states))

    def forward(self, cache, *, field=None):
        h = self.hidden(cache)
        live = self.legal if field is None else self.legal[field : field + 1]
        if len(live) != h.shape[1]:
            raise ValueError("One field per output position")
        return self.logits(h).masked_fill(~live, -torch.inf)

    def multi(self, x, lengths):
        return self(dict(hidden=x, positions=positions(lengths, N_FIELDS)))

    def single(self, x, lengths, field):
        if type(field) is not int or field not in range(N_FIELDS):
            raise ValueError("Unknown token position")
        return self(dict(hidden=x, positions=positions(lengths, 1)), field=field)[:, 0]


def build(weights, codec, options=Tuning()):
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRMSNorm

    cfg = weights.config
    norm = GptOssRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight = nn.Parameter(weights.tensor("model.norm.weight").bfloat16(), requires_grad=False)
    tokens = vocabulary(codec)
    rows = weights.tensor("lm_head.weight", rows=torch.tensor(tokens))
    return Editor(
        weights.layer(cfg.num_hidden_layers - 1),
        norm,
        weights.rotary,
        rows,
        tokens,
        cfg.vocab_size,
        options,
    )
