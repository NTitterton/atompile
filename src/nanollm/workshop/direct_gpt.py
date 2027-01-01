"""Score public questions with one native GPT-OSS layer in expanded form.

Reuse the 16-expert matrices across prompt batches. Every freshly expanded
layer must exactly match the original streamed path on its first input.
The recurrent training path and historical receipts remain unchanged.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional as F

from atompile import direct_players as cpu
from atompile.fetch import digest
from nanollm.posttrain import backbone

from . import blocks, cache
from . import drive_fit as fit
from . import inspection_players as existing

d = cpu.d
CAP = 32768
RESERVE = 16_000_000_000


class Expanded(torch.nn.Module):
    """Exact native routing order, bias additions, multiplications and activation."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.checked = False
        self.projections = []
        for a in range(0, source.count, source.group_size):
            b = a + source.group_size
            self.projections.append(
                (
                    blocks.packed.unpack(
                        source.gate_up_proj_blocks[a:b], source.gate_up_proj_scales[a:b]
                    ),
                    blocks.packed.unpack(
                        source.down_proj_blocks[a:b], source.down_proj_scales[a:b]
                    ),
                )
            )
        if len(self.projections) * source.group_size != source.count:
            raise ValueError("Incomplete expert projection")

    def forward(self, x, indices, weights):
        if torch.is_grad_enabled():
            raise RuntimeError("Inference only")
        ref = self.source
        expert, perm = indices.flatten().sort()
        offsets = torch.searchsorted(expert, ref.right, out_int32=True)
        routed = x[perm // indices.shape[-1]]
        scores = weights.flatten()[perm]
        out = torch.empty_like(routed)
        step = ref.group_size
        stops = offsets[step - 1 :: step].tolist()
        i = 0
        for family, ((up, down), j) in enumerate(zip(self.projections, stops, strict=True)):
            if i == j:
                continue
            start = family * step
            ends = offsets[start : start + step] - i
            id_ = expert[i:j]
            z = F.grouped_mm(routed[i:j], up, offs=ends) + ref.gate_up_proj_bias[id_]
            gate = z[:, ::2].clamp(max=ref.limit)
            value = z[:, 1::2].clamp(-ref.limit, ref.limit)
            y = (value + 1) * (gate * torch.sigmoid(gate * ref.alpha))
            result = F.grouped_mm(y, down, offs=ends) + ref.down_proj_bias[id_]
            out[perm[i:j]] = (result * scores[i:j, None]).to(result.dtype)
            i = j
        if i != len(out):
            raise ValueError("Missing GPT-OSS routes")
        answer = out.view(*indices.shape, -1).sum(1)
        if not self.checked:
            other = ref(x, indices, weights)
            if not torch.equal(answer, other):
                raise ValueError("Expanded and streamed experts disagree")
            self.checked = True
        return answer


def bind(cfg, job, split, root, preserve):
    """Accept an original training run or the exported adapter layout."""
    family, role, seed = cfg["groups"][split]
    result = {}
    for key in d.players(cfg, split, "gpt-oss")[1:]:
        phase, n = key.split("-")
        pin = job["weights"][f"{family}/{role}/{phase}/{n}"]
        filename = "adapter_model.safetensors"
        if family == "preserve":
            if phase == "fixed":
                path = preserve / "fixed" / n / filename
            else:
                parent = preserve if int(n) == seed else preserve / n
                path = (
                    parent / filename
                    if phase == "league" and int(n) == seed
                    else parent / phase / filename
                )
        else:
            directory = root / (family + "-players")
            path = directory / f"{n}-{phase}" / (role + ".safetensors")
            if not path.is_file():
                path = directory / role / phase / n / filename
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > 2_000_000
            or digest(path) != pin
        ):
            raise ValueError("Different adapter for " + key)
        result[key] = path
    return result


@torch.no_grad()
def prefix(net, ids, check):
    x = cache.embed(net, ids).cuda()
    groups = cache.microbatches(len(x), d.MICRO)
    if net.config.num_hidden_layers != 36 or len(x) % d.FINAL or x.shape[:2] != ids.shape:
        raise ValueError("Invalid GPT-OSS context batch")
    for number in range(35):
        check(force=True)
        layer = net.layer(number)
        layer.mlp.experts = Expanded(layer.mlp.experts)
        check(force=True)
        for ix in groups:
            check()
            value = cache.stream.block(net, layer, x[ix])
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite hidden states")
            x[ix].copy_(value)
        if not layer.mlp.experts.checked:
            raise ValueError("Missing streamed check")
        del value, layer
    return x


def model(checkpoints, codec):
    net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
    player = fit.Selector(net, codec)
    player.layer.mlp.experts = Expanded(player.layer.mlp.experts)
    return net, player


def padded(t, a, b):
    if not 0 <= a < b <= len(t.ids) or (a, b) not in d.blocks(len(t.ids), t.ids.shape[1]):
        raise ValueError("Unexpected prefix slice")
    off = torch.arange((b - a + d.FINAL - 1) // d.FINAL * d.FINAL) % (b - a) + a
    return torch.from_numpy(t.ids)[off], torch.from_numpy(t.positions)[off]


@torch.no_grad()
def forward(models, t, paths, keys, a, b, check):
    net, player = models
    ids, positions = padded(t, a, b)
    inputs = prefix(net, ids, check)
    positions = positions.cuda()
    words = net.tensor("lm_head.weight", rows=torch.from_numpy(t.labels)).float()
    scores = {}
    for key in keys:
        if key == "base":
            existing.zero(player)
        else:
            player.use(fit.reader(paths[key]))
        values = []
        for i in range(0, len(inputs), d.FINAL):
            check()
            cut = slice(i, i + d.FINAL)
            y = fit.head.suffix(player.layer, player.rotary, inputs[cut], positions[cut])
            values.append(F.linear(player.norm(y).float(), words))
        scores[key] = torch.cat(values)[: b - a].contiguous().cpu().numpy()
    if not player.layer.mlp.experts.checked:
        raise ValueError("Missing final-layer check")
    return scores


def implementation():
    return {
        m.__name__: digest(Path(m.__file__))
        for m in (
            blocks,
            cache,
            blocks.packed,
            cache.stream,
            fit,
            fit.head,
            fit.decoder,
            existing,
            backbone,
        )
    } | {"gpt": digest(Path(__file__))}
