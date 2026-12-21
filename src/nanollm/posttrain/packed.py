"""Frozen GPT-OSS MXFP4 experts on the Spark. Expand just one projection at a time."""

import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open
from torch import nn


@triton.jit
def _e2m1(x):
    u = x & 7
    # Levels 0, .5, 1, 1.5, 2, 3, 4, 6. Preserve the low-nibble-first order.
    magnitude = tl.where(u < 4, u * 0.5, tl.where(u < 6, u - 2.0, u * 2.0 - 8.0))
    return tl.where(x & 8 != 0, -magnitude, magnitude)


@triton.jit
def _unpack(src, scales, dest, count, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    packed = tl.load(src + i, mask=i < count, other=0).to(tl.int32)
    scale = tl.exp2(tl.load(scales + i // 16, mask=i < count, other=127).to(tl.float32) - 127.0)
    row = tl.interleave(_e2m1(packed) * scale, _e2m1(packed >> 4) * scale)
    j = tl.program_id(0) * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    tl.store(dest + j, row, mask=j < 2 * count)


def unpack(blocks, scales):
    if (
        blocks.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or not blocks.is_cuda
        or blocks.device != scales.device
        or not blocks.is_contiguous()
        or not scales.is_contiguous()
        or blocks.ndim != 4
        or blocks.shape[:-1] != scales.shape
        or blocks.shape[-1] != 16
        or not 0 < blocks.numel() < 2**30
    ):
        raise ValueError("Invalid packed GPT-OSS matrix")
    out = torch.empty(
        *blocks.shape[:2], blocks.shape[2] * 32, device=blocks.device, dtype=torch.bfloat16
    )
    n = blocks.numel()
    _unpack[(triton.cdiv(n, 512),)](blocks, scales, out, n, BLOCK=512)
    return out.transpose(1, 2)


class PackedExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.alpha = config.swiglu_alpha
        self.limit = config.swiglu_limit
        self.count = config.num_local_experts
        self.hidden = config.hidden_size
        self.inner = config.intermediate_size
        self.register_buffer(
            "right", torch.arange(1, self.count + 1, device="cuda"), persistent=False
        )

    def install(self, key, value):
        name, kind = key.rsplit("_", 1)
        p, q = {
            "gate_up_proj": (2 * self.inner, self.hidden),
            "down_proj": (self.hidden, self.inner),
        }[name]
        shape = {
            "blocks": (self.count, p, q // 32, 16),
            "scales": (self.count, p, q // 32),
            "bias": (self.count, p),
        }[kind]
        if value.shape != shape:
            raise ValueError(f"Invalid {key} dimensions: {value.shape} vs {shape}")
        if kind == "bias":
            value = value.bfloat16()
        self.register_buffer(key, value)

    def forward(self, x, indices, weights):
        # Compute all routed tokens in one grouped GEMM for each of the two projections.
        expert, permutation = indices.flatten().sort()
        offsets = torch.searchsorted(expert, self.right, out_int32=True)
        token = permutation // indices.shape[1]
        up = torch.nn.functional.grouped_mm(
            x[token], unpack(self.gate_up_proj_blocks, self.gate_up_proj_scales), offs=offsets
        )
        up += self.gate_up_proj_bias[expert]
        gate = up[:, ::2].clamp(max=self.limit)
        linear = up[:, 1::2].clamp(-self.limit, self.limit)
        activation = (linear + 1) * (gate * torch.sigmoid(gate * self.alpha))
        down = torch.nn.functional.grouped_mm(
            activation, unpack(self.down_proj_blocks, self.down_proj_scales), offs=offsets
        )
        down += self.down_proj_bias[expert]
        down *= weights.flatten()[permutation, None]
        # Undo the sort before summing over selected experts to avoid nondeterministic atomics.
        ordered = torch.empty_like(down)
        ordered[permutation] = down
        return ordered.view(*indices.shape, -1).sum(dim=1)


def gpt_oss(folder: Path, config):
    """Strict streaming SafeTensors load into the native Transformer body."""
    from transformers.models.gpt_oss.modeling_gpt_oss import (
        GptOssForCausalLM,
        GptOssRotaryEmbedding,
    )

    if config.quantization_config["quant_method"] != "mxfp4":
        raise ValueError("Unexpected quantizer")
    del config.quantization_config
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = GptOssForCausalLM(config)
    model.model.rotary_emb = GptOssRotaryEmbedding(config).cuda()
    for layer in model.model.layers:
        layer.mlp.experts = PackedExperts(config)
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    expected = set(dict(model.named_parameters()))
    for i in range(config.num_hidden_layers):
        for name in ("gate_up_proj", "down_proj"):
            for kind in ("blocks", "scales", "bias"):
                expected.add(f"model.layers.{i}.mlp.experts.{name}_{kind}")
    if expected != set(index):
        raise ValueError(f"Incomplete GPT-OSS key mapping: {sorted(expected ^ set(index))[:5]}")
    for file in sorted(set(index.values())):
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError("Bad shard name")
        with safe_open(folder / file, framework="pt", device="cpu") as data:
            for key in sorted(data.keys()):
                if index.get(key) != file or key not in expected:
                    raise ValueError(f"Unexpected weight {key}")
                expected.remove(key)
                owner, short = key.rsplit(".", 1)
                module = model.get_submodule(owner)
                value = data.get_tensor(key).cuda()
                if isinstance(module, PackedExperts):
                    module.install(short, value)
                else:
                    if value.shape != getattr(module, short).shape:
                        raise ValueError(f"Wrong shape for {key}")
                    setattr(module, short, nn.Parameter(value.bfloat16(), requires_grad=False))
    if expected:
        raise ValueError("Missing GPT-OSS weights")
    return model
