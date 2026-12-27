"""Native GPT-OSS layers with bounded expert expansion and pressure checks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from nanollm.posttrain import packed


def available():
    with Path("/proc/meminfo").open() as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("Expected Linux memory accounting")


def stats():
    return dict(
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        available=available(),
    )


def residual(x, y):
    x, y = x.float(), y.float()
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Nonfinite output")
    return {
        "max": (x - y).abs().max().item(),
        "relative": ((x - y).norm() / y.norm().clamp_min(1e-10)).item(),
    }


class Guard:
    def __init__(self, *, mib, reserve, local):
        self.cap = int(mib * 1024**2)
        self.reserve = reserve
        self.local = local
        self.client = None
        self.previous = 0.0
        self.low = None

    def __enter__(self):
        if self.reserve < 3_000_000_000 or self.cap < 1024**3:
            raise ValueError("Expected a positive reserve and a usable allocator cap")
        if available() <= self.reserve + self.cap + 450_000_000:
            raise MemoryError("Insufficient initial host reserve")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, self.cap / total))
        torch.cuda.set_device(0)
        torch.set_num_threads(1)
        self.low = torch.cuda.stream(torch.cuda.Stream(priority=0))
        self.low.__enter__()
        if self.local:
            self.client = httpx.Client(
                base_url="http://127.0.0.1:8000", trust_env=False, timeout=10
            )
        self(force=True)
        return self

    def __call__(self, *, force=False):
        if not force and time.monotonic() - self.previous < 0.45:
            return
        while True:
            left = available()
            if left < self.reserve:
                raise MemoryError("Lost host reserve")
            if self.client is None:
                break
            from nanollm.rival.repair import idle

            if idle(self.client.get("/metrics").raise_for_status().text):
                break
            torch.cuda.synchronize()
            time.sleep(3)
        self.previous = time.monotonic()

    def __exit__(self, kind, value, traceback):
        if self.client is not None:
            self.client.close()
        if self.low is not None:
            self.low.__exit__(kind, value, traceback)


def group(module, x, route, weight, ends, a, b):
    up = F.grouped_mm(
        x,
        packed.unpack(module.gate_up_proj_blocks[a:b], module.gate_up_proj_scales[a:b]),
        offs=ends,
    )
    up = up + module.gate_up_proj_bias[route]
    gate = up[:, ::2].clamp(max=module.limit)
    linear = up[:, 1::2].clamp(-module.limit, module.limit)
    value = (linear + 1) * (gate * torch.sigmoid(gate * module.alpha))
    y = F.grouped_mm(
        value, packed.unpack(module.down_proj_blocks[a:b], module.down_proj_scales[a:b]), offs=ends
    )
    y = y + module.down_proj_bias[route]
    return (y * weight[:, None]).to(y.dtype)


def reference(module, x, ids, weights):
    """Tiny independent expert check by multiplying only the routed dense matrices."""

    def project(q, e, name):
        data = packed.unpack(
            getattr(module, name + "_blocks")[e : e + 1],
            getattr(module, name + "_scales")[e : e + 1],
        )[0]
        return q @ data + getattr(module, name + "_bias")[e]

    result = []
    for row, experts, scores in zip(x, ids.tolist(), weights, strict=True):
        terms = []
        for e, w in zip(experts, scores, strict=True):
            val = project(row, e, "gate_up_proj")
            gate = val[::2].clamp(max=module.limit)
            act = (val[1::2].clamp(-module.limit, module.limit) + 1) * (
                gate * torch.sigmoid(gate * module.alpha)
            )
            terms.append(project(act, e, "down_proj") * w)
        result.append(torch.stack(terms).sum(0))
    return torch.stack(result)


class Streamed(packed.PackedExperts):
    """Route in the native order and expand a bounded number of experts at once."""

    group_size = 16

    def forward(self, x, indices, weights):
        expert, perm = indices.flatten().sort()
        offsets = torch.searchsorted(expert, self.right, out_int32=True)
        inv = perm // indices.shape[-1]
        routed = x[inv]
        scores = weights.flatten()[perm]
        out = torch.empty_like(routed)
        step = self.group_size
        stops = offsets[step - 1 :: step].tolist()
        i = 0
        for a, j in zip(range(0, self.count, step), stops, strict=True):
            if i == j:
                continue
            b = a + step
            ends = offsets[a:b] - i

            def run(xx, ww, *, a=a, b=b, ends=ends, route=expert[i:j]):
                return group(self, xx, route, ww, ends, a, b)

            if torch.is_grad_enabled() and (routed.requires_grad or scores.requires_grad):
                from torch.utils.checkpoint import checkpoint

                pieces = checkpoint(
                    run, routed[i:j], scores[i:j], use_reentrant=False, preserve_rng_state=False
                )
            else:
                pieces = run(routed[i:j], scores[i:j])
            out[perm[i:j]] = pieces
            i = j
        if i != len(out):
            raise ValueError("Missing experts")
        return out.view(*indices.shape, -1).sum(1)


def sequential(path, key, expected):
    """Read large, validated local safetensors into a bounded staging buffer.

    A synchronous GPU copy from a cold memory map repeatedly faults on
    small pages. Keep the original model read-only, read contiguous data
    and release the processed pages of this tensor on the same descriptor.
    """
    import os

    words = {torch.uint8: "U8", torch.bfloat16: "BF16", torch.float32: "F32"}
    with path.open("rb", buffering=0) as raw:
        header_size = int.from_bytes(raw.read(8), "little")
        if not 2 <= header_size <= 16_000_000:
            raise ValueError("Unsafe tensor header")
        item = json.loads(raw.read(header_size))[key]
        start, end = item["data_offsets"]
        if (
            item["dtype"] != words[expected.dtype]
            or item["shape"] != list(expected.shape)
            or end - start != expected.nbytes
            or not 0 <= start < end <= path.stat().st_size - header_size - 8
        ):
            raise ValueError("Inconsistent tensor extent")
        offset = 8 + header_size + start
        raw.seek(offset)
        fd = raw.fileno()
        os.posix_fadvise(fd, offset, end - start, os.POSIX_FADV_SEQUENTIAL)
        output = torch.empty((end - start,), device="cuda", dtype=torch.uint8)
        buffer = torch.empty(min(end - start, 16 * 1024 * 1024), dtype=torch.uint8)
        target = memoryview(buffer.numpy())
        pos = 0
        while pos < len(output):
            read = raw.readinto(target[: min(len(buffer), len(output) - pos)])
            if not read:
                raise OSError("Truncated tensor")
            output[pos : pos + read].copy_(buffer[:read])
            pos += read
            if pos % (128 * 1024 * 1024) == 0 or pos == len(output):
                os.posix_fadvise(fd, offset, pos, os.POSIX_FADV_DONTNEED)
        return output.view(expected.dtype).view(expected.shape)


class Weights:
    def __init__(self, folder):
        from transformers import AutoConfig
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding

        self.config = AutoConfig.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        config = self.config
        if config.quantization_config["quant_method"] != "mxfp4" or (
            config.hidden_size,
            config.num_local_experts,
            config.num_hidden_layers,
        ) != (2880, 128, 36):
            raise ValueError("Expected the pinned 120B checkpoint")
        del config.quantization_config
        config._attn_implementation = "eager"
        self.folder = folder
        self.index = json.loads((folder / "model.safetensors.index.json").read_bytes())[
            "weight_map"
        ]
        self.rotary = GptOssRotaryEmbedding(config).cuda()

    def tensor(self, key, *, rows=None):
        file = self.index[key]
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError("Bad model shard")
        with safe_open(self.folder / file, framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
            if rows is not None:
                t = t[rows].bfloat16()
            if rows is None and t.nbytes >= 32 * 1024 * 1024:
                return sequential(self.folder / file, key, t)
            return t.cuda()

    def embed(self, ids):
        return self.tensor("model.embed_tokens.weight", rows=ids.cpu())

    def layer(self, i):
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssDecoderLayer

        if i not in range(36):
            raise ValueError("Invalid block index")
        with torch.device("meta"):
            layer = GptOssDecoderLayer(self.config, i)
        layer.mlp.experts = Streamed(self.config)
        root = f"model.layers.{i}."
        expected = set(dict(layer.named_parameters()))
        expected.update(
            f"mlp.experts.{proj}_{post}"
            for proj in ("gate_up_proj", "down_proj")
            for post in ("bias", "blocks", "scales")
        )
        found = {name[len(root) :] for name in self.index if name.startswith(root)}
        if expected != found:
            raise ValueError("Wrong source keys")
        for name in sorted(found):
            parent, short = name.rsplit(".", 1)
            target = layer.get_submodule(parent)
            value = self.tensor(root + name)
            if isinstance(target, Streamed):
                target.install(short, value)
            else:
                if getattr(target, short).shape != value.shape:
                    raise ValueError("Wrong tensor shape")
                setattr(target, short, nn.Parameter(value.bfloat16(), requires_grad=False))
        return layer.eval().requires_grad_(False)
