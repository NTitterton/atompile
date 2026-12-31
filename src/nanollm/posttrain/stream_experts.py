"""Run one GPT-OSS prediction with just one layer's expert weights on the GPU.

The native attention, router, LoRA projections, expert grouping and output
projection are unchanged. This trades a new checkpoint read per forward pass
for a smaller GPU allocation. It is deliberately restricted to inference.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn

from . import backbone

PARTS = tuple(
    f"{projection}_{part}"
    for projection in ("gate_up_proj", "down_proj")
    for part in ("blocks", "scales", "bias")
)
LIMIT_BYTES = 16 * 1024**3


class OnDemand(nn.Module):
    """Load and release both projections as one local module with no persistent weights."""

    def __init__(self, source, number, factory):
        super().__init__()
        self.source = source
        self.prefix = f"model.layers.{number}.mlp.experts."
        self.factory = factory

    def forward(self, x, indices, weights):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Expert streaming only supports inference")
        experts = self.factory(self.source.config)
        for part in PARTS:
            experts.install(part, self.source.tensor(self.prefix + part))
        return experts.eval()(x, indices, weights)


def check_index(index, parameters, count, files):
    """Require the exact layer roster and restrict all lookups to known weight shards."""
    expected = set(parameters)
    expected.update(f"model.layers.{i}.mlp.experts.{part}" for i in range(count) for part in PARTS)
    if not expected or expected != set(index):
        raise ValueError("Unexpected GPT-OSS tensor inventory")
    if set(index.values()) != {k for k in files if k.endswith(".safetensors")} or any(
        not isinstance(x, str) or Path(x).name != x or not x.endswith(".safetensors")
        for x in index.values()
    ):
        raise ValueError("Different local weight shards")


def install(target, source, factory):
    """Replace the meta experts before loading the remaining, resident tensors."""
    root = target.model
    if len(root.layers) != source.config.num_hidden_layers:
        raise ValueError("Unexpected GPT-OSS block count")
    root.rotary_emb = source.rotary
    for i, layer in enumerate(root.layers):
        layer.mlp.experts = OnDemand(source, i, factory)
    keys = dict(target.named_parameters())
    check_index(source.index, keys, len(root.layers), backbone.metadata("gpt-oss")["files"])
    for name, param in sorted(keys.items()):
        value = source.tensor(name)
        if value.shape != param.shape or not value.is_floating_point():
            raise ValueError(f"Unexpected source tensor {name}")
        owner, sub = name.rsplit(".", 1)
        setattr(
            target.get_submodule(owner), sub, nn.Parameter(value.bfloat16(), requires_grad=False)
        )
    return backbone.Backbone("gpt-oss", root, target.lm_head, 0.0)


def load():
    """Load the pinned GPT-OSS tokenizer's matching checkpoint with local reads only."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        raise RuntimeError("Streaming requires a Linux host with posix_fadvise")
    if not torch.cuda.is_available():
        raise RuntimeError("Streaming requires a CUDA GPU with the training dependencies")
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    from nanollm.workshop.blocks import Weights

    from .packed import PackedExperts

    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.80, LIMIT_BYTES / capacity), device=0)
    source = Weights(backbone.checkpoint("gpt-oss"))
    with torch.device("meta"):
        model = GptOssForCausalLM(source.config)
    return install(model, source, PackedExperts)
