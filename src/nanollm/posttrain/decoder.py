"""Train Q/K/V/O LoRA in native decoder blocks above a frozen residual stream.

The cache ends before the first adapted layer. Every training step recomputes
all positions of every layer above that boundary, including expert routing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from atompile.fetch import atomic_json

from .adapter import SparseLoRA, cap
from .backbone import metadata
from .encode import save


class AdaptedLinear(nn.Module):
    """A frozen native projection with an additive FP32 low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: int):
        super().__init__()
        if not isinstance(base, nn.Linear) or not 1 <= rank <= min(base.weight.shape):
            raise ValueError("Expected a linear projection with sufficient rank")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        base = self.base(x)
        residual = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return (base.float() + residual).to(base.dtype)


class DenseExperts(nn.Module):
    """Keep the selected GPT-OSS blocks dequantized while the frozen prefix is off-device."""

    def __init__(self, packed):
        super().__init__()
        from .packed import unpack

        self.alpha = packed.alpha
        self.limit = packed.limit
        for name in ("gate_up_proj", "down_proj"):
            weights = unpack(getattr(packed, name + "_blocks"), getattr(packed, name + "_scales"))
            self.register_buffer(name, weights)
            self.register_buffer(name + "_bias", getattr(packed, name + "_bias"))
        self.register_buffer("right", packed.right)

    def forward(self, x, indices, weights):
        expert, order = indices.flatten().sort()
        offsets = torch.searchsorted(expert, self.right, out_int32=True)
        token = order // indices.shape[1]
        up = (
            F.grouped_mm(x[token], self.gate_up_proj, offs=offsets) + self.gate_up_proj_bias[expert]
        )
        gate = up[:, ::2].clamp(max=self.limit)
        linear = up[:, 1::2].clamp(-self.limit, self.limit)
        activation = (linear + 1) * (gate * torch.sigmoid(gate * self.alpha))
        y = F.grouped_mm(activation, self.down_proj, offs=offsets) + self.down_proj_bias[expert]
        weighted = (y * weights.flatten()[order, None]).to(y.dtype)
        # The forward operation is the same inverse permutation as in the packed model.
        out = torch.empty_like(weighted)
        out[order] = weighted
        return out.view(*indices.shape, -1).sum(dim=1)


def boundary(model, depth):
    layers = model.body.layers
    if not 1 <= depth <= len(layers):
        raise ValueError("Invalid decoder depth")
    start = len(layers) - depth
    if model.name == "inkling" and start < model.body.config.loop_layer_index_end:
        raise ValueError("Only post-loop Inkling layers can use this frozen boundary")
    if model.name not in {"inkling", "gpt-oss"}:
        raise ValueError("Unknown checkpoint")
    return start


@torch.no_grad()
def capture(model, depth, tokens, lengths):
    """Observe the genuine input to the first trainable layer, plus a parity target."""
    start = boundary(model, depth)
    cache = {}

    def observe(module, inputs):
        if cache:
            raise ValueError("Layer repeated within a loop")
        cache["hidden"] = inputs[0].detach()
        if model.name == "inkling":
            cache["blocks"] = inputs[1].detach()

    handle = model.body.layers[start].register_forward_pre_hook(observe)
    try:
        states = model.hidden(tokens)
    finally:
        handle.remove()
    if (
        lengths.shape != (len(tokens),)
        or lengths.min() < 1
        or lengths.max() > tokens.shape[1]
        or cache["hidden"].shape != states.shape
    ):
        raise ValueError("Invalid token or boundary layout")
    cache["lengths"] = lengths
    cache["reference"] = states[torch.arange(len(tokens), device=tokens.device), lengths - 1]
    return cache


@dataclass(frozen=True)
class LoRAConfig:
    depth: int
    rank: int
    alpha: int

    def __post_init__(self):
        if min(self.depth, self.rank, self.alpha) <= 0:
            raise ValueError("Bad low-rank configuration")


def projection_path(model: str, index: int, target: str):
    if target not in ("q", "k", "v", "o"):
        raise ValueError("Projection must belong to attention")
    key = f"layers.{index}.self_attn.{target}_proj"
    if model == "inkling":
        return "model.language_model." + key + ".linear"
    if model == "gpt-oss":
        return "model." + key
    raise ValueError(model)


class Decoder(nn.Module):
    """Exact final transformer blocks with loss evaluated at the final prompt position."""

    def __init__(self, model, config, output_head, tokens, *, densify=False):
        super().__init__()
        self.name = model.name
        self.spec = config
        self.start = boundary(model, config.depth)
        self.config = model.body.config
        self.layers = nn.ModuleList(list(model.body.layers)[self.start :])
        self.norm = model.body.norm
        if self.name == "inkling":
            self.final_input = model.body.final_input
        else:
            self.rotary = model.body.rotary_emb
        self.projection = model.projection
        self.projection.requires_grad_(False)
        self.softcap = model.softcap
        self.requires_grad_(False)
        self.adapters = {}
        for j, layer in enumerate(self.layers):
            for target in ("q", "k", "v", "o"):
                path = target + "_proj"
                if self.name == "inkling":
                    path += ".linear"
                base = layer.self_attn.get_submodule(path)
                update = AdaptedLinear(base, config.rank, config.alpha)
                layer.self_attn.set_submodule(path, update)
                self.adapters[projection_path(self.name, self.start + j, target)] = update
            if densify and self.name == "gpt-oss":
                layer.mlp.experts = DenseExperts(layer.mlp.experts)
        self.action = output_head.to(self.projection.weight.device)
        self.register_buffer("tokens", tokens.to(self.projection.weight.device))
        if (
            self.action.softcap != self.softcap
            or self.action.A.shape[1] != model.width
            or len(self.tokens) != self.action.B.shape[0]
            or tokens.dtype != torch.long
            or tokens.unique().numel() != len(tokens)
            or int(tokens.min()) < 0
            or int(tokens.max()) >= self.projection.weight.shape[0]
        ):
            raise ValueError("Unmatched output adapter")
        self.eval()

    def hidden(self, cache):
        from transformers.masking_utils import (
            create_causal_mask,
            create_recurrent_attention_mask,
            create_sliding_window_causal_mask,
        )

        x = cache["hidden"]
        dtype = x.dtype
        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        arg = dict(
            config=self.config, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos
        )
        masks = {
            "full_attention": create_causal_mask(**arg),
            "sliding_attention": create_sliding_window_causal_mask(**arg),
        }
        if self.name == "gpt-oss":
            embedding = self.rotary(x, pos)
            for i, layer in enumerate(self.layers):
                x = layer(
                    x,
                    attention_mask=masks[self.config.layer_types[self.start + i]],
                    position_embeddings=embedding,
                    position_ids=pos,
                    cache=None,
                    use_cache=False,
                )
            x = self.norm(x)
        else:
            from transformers.models.inkling2_loop.modeling_inkling2_loop import (
                get_relative_distance,
            )

            conv = create_recurrent_attention_mask(**arg)
            dist = {
                "full_attention": get_relative_distance(x, None, is_sliding=False),
                "sliding_attention": get_relative_distance(x, None, is_sliding=True),
            }
            blocks = cache["blocks"]
            for layer in self.layers:
                y = layer(
                    x,
                    blocks,
                    attention_mask=masks[layer.attention_type],
                    relative_distance=dist[layer.attention_type],
                    conv_mask=conv,
                    cache=None,
                    position_ids=pos,
                )
                if layer.is_block_boundary:
                    blocks = torch.cat([blocks, x.unsqueeze(-2)], dim=-2)
                x = y
            x = self.norm(self.final_input(blocks, x)[0]).to(dtype)
        return x[torch.arange(len(x), device=x.device), cache["lengths"] - 1]

    def logits(self, states):
        native = self.projection(states).float()
        answers = self.action(states, native.index_select(-1, self.tokens))
        background = cap(native, self.softcap).index_fill(-1, self.tokens, -torch.inf)
        return answers, background.logsumexp(-1)

    def forward(self, cache):
        return self.logits(self.hidden(cache))

    def trained(self):
        return [v for v in self.parameters() if v.requires_grad]

    def weights(self):
        result = {"lm_head." + n: t for n, t in self.action.matrices().items()}
        for name, module in self.adapters.items():
            result[name + ".A"] = module.A.detach().cpu()
            result[name + ".B"] = module.B.detach().cpu()
        return result

    @torch.no_grad()
    def restore(self, weights):
        if set(weights) != set(self.weights()):
            raise ValueError("Unexpected set of attention or output weights")
        for key, module in [*self.adapters.items(), ("lm_head", self.action)]:
            for param in ("A", "B"):
                value = weights[key + "." + param]
                target = getattr(module, param)
                if value.shape != target.shape or not torch.isfinite(value).all():
                    raise ValueError("Wrong or non-finite LoRA values")
                if key == "lm_head" and param == "A":
                    value = value / self.action.scale
                target.copy_(value)

    def checkpoint(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        save(self.weights(), path)

    def export(self, folder):
        """PEFT format. Match the exact model paths, including Inkling's language submodule."""
        folder.mkdir(parents=True, exist_ok=False)
        spec = metadata(self.name)
        r = len(self.action.A)
        config = dict(
            base_model_name_or_path=spec["model"],
            revision=spec["revision"],
            peft_type="LORA",
            task_type="CAUSAL_LM",
            r=self.spec.rank,
            lora_alpha=self.spec.alpha,
            lora_dropout=0.0,
            bias="none",
            inference_mode=True,
            fan_in_fan_out=False,
            rank_pattern={"lm_head": r},
            alpha_pattern={"lm_head": r},
            target_modules="(?:" + "|".join(map(re.escape, [*self.adapters, "lm_head"])) + ")",
        )
        factors = self.weights()
        large = torch.zeros((self.projection.out_features, r), dtype=factors["lm_head.B"].dtype)
        large[self.tokens.cpu()] = factors["lm_head.B"]
        factors["lm_head.B"] = large
        packed = {}
        for key, weight in factors.items():
            prefix, letter = key.rsplit(".", 1)
            packed[f"base_model.model.{prefix}.lora_{letter}.weight"] = weight
        save(packed, folder / "adapter_model.safetensors")
        atomic_json(folder / "adapter_config.json", config)


def load_head(readout, scale, path=None, *, rank=64):
    """Convert inference factors to a stable parameterization for further training."""
    if not 0 < scale < 1e6:
        raise ValueError("Invalid feature scale")
    if path is None:
        return SparseLoRA(
            readout.base.shape[1], rank, readout.softcap, scale=scale, outputs=len(readout.tokens)
        )
    weights = load_file(path)
    module = SparseLoRA(
        readout.base.shape[1],
        len(weights["A"]),
        readout.softcap,
        scale=scale,
        outputs=len(readout.tokens),
    )
    with torch.no_grad():
        module.load_state_dict(weights, strict=True)
        module.A.div_(scale)
    return module
