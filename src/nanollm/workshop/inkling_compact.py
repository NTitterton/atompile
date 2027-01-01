"""Load the pinned Inkling text model with bounded, lossless expert expansion.

Only for serial inference on one stream. The recurrent middle layers can
retain full BF16 projections. Other layers share a scratch space and unpack
immediately before their existing expert operation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from atompile import direct_events as d
from atompile.fetch import digest
from nanollm.posttrain import backbone

from . import blocks
from . import inkling_practice as old

N = 24
CACHE = tuple(range(6, 14))
EXPERTS = 128
ROWS = 2304
CAP = 37376
RESERVE = 16_000_000_000
SOURCES = {
    "reports/inkling-practice.json": "bc77c448c5f2c1158c72e6ccbeb3dee5cd75bccd8e2fb0d387723d1637390e84",
    "reports/inkling-practice-replay.json": "5dbcc9b7cb6e997244bd97bbd3e9c33b42f663a2324af73bac662e8bb73a9ddd",
    "src/nanollm/workshop/inkling_practice.py": "d7cf866d8c2732ee9bfe08e84bc2d9a43a542cdb3c8cc50bb9a3a308ca2dde72",
    "src/nanollm/posttrain/backbone.py": "6bb791bb06ba2880eaeb5543a7b4a08d9093f344e8595bf73c3a5ec66d0394f6",
}
PROJECTIONS = (("w13_weight", "gate_up_proj", 2304), ("w2_weight", "down_proj", 1152))


def names(i):
    if type(i) is not int or i not in range(N):
        raise ValueError("Expected a checkpoint layer number")
    return f"model.llm.layers.{i}.mlp.experts."


def source():
    import transformers.core_model_loading as native
    from transformers.models.inkling2_loop import modeling_inkling2_loop as loop

    from . import inkling_expand as kernels

    return {
        m.__name__: digest(Path(m.__file__))
        for m in (kernels, blocks.packed, blocks, backbone, old, native, loop)
    } | {"loader": digest(Path(__file__))}


def control():
    """First and last question per earlier event and order plus length extremes."""
    for filename, sha in SOURCES.items():
        path = Path(filename)
        if path.is_symlink() or digest(path) != sha:
            raise ValueError("Expected the original two practice runs")
    a, b = [json.loads(p.read_bytes()) for p in (old.study.RECORD, old.study.REPEAT)]
    if a["records"] != b["records"] or a["history"] != b["history"]:
        raise ValueError("Missing exact baseline")
    return a


def selection(rows, seq):
    limits = {}
    if not seq or len(rows) != len(seq):
        raise ValueError("Missing earlier questions")
    for i, q in enumerate(rows):
        limits.setdefault((q["event"], q["view"]), []).append(i)
    return sorted(
        {q[j] for q in limits.values() for j in (0, -1)}
        | {fn(range(len(seq)), key=lambda i: len(seq[i])) for fn in (min, max)}
    )


def tables():
    x = torch.arange(256, device="cuda")
    return x.to(torch.uint8).view(torch.float8_e4m3fn).float(), torch.exp2(x.float() - 127)


def tensors(src, stem, tag, cols):
    full = stem + tag
    weight = src.get_tensor(full)
    scale = src.get_tensor(full + "_scale")
    nv = weight.dtype == torch.uint8
    dims = (EXPERTS, ROWS)
    if (
        weight.shape != (*dims, cols // (2 if nv else 1))
        or scale.shape != (*dims, cols // (16 if nv else 32))
        or weight.dtype not in {torch.uint8, torch.float8_e4m3fn}
        or scale.dtype != (torch.float8_e4m3fn if nv else torch.uint8)
    ):
        raise ValueError("Unexpected expert storage")
    raw = [weight.cuda(), scale.cuda()]
    if nv:
        a, b = [src.get_tensor(full + "_" + k) for k in ("amax", "outer_scale_denominator")]
        if (
            a.dtype != torch.float32
            or a.shape != (EXPERTS,)
            or b.dtype != torch.float32
            or b.shape != (1,)
        ):
            raise ValueError("Invalid outer scaling")
        raw.extend([a.cuda(), b.cuda()])
    return raw


def pack(raw):
    w, s, *extra = raw
    factor = None
    if extra:
        # Match the dtype conversion in the original from_pretrained path.
        a, b = extra
        factor = a.bfloat16().float() / b.bfloat16().float()
        if not torch.isfinite(factor).all():
            raise ValueError("Nonfinite per-expert multiplier")
    return w.view(torch.uint8), s.view(torch.uint8), factor


def reference(raw, gate, slice_):
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

    a = Inkling2LoopDequantizeExperts()
    fields = ("v", "s", "a", "d")
    inputs = {
        k: (x if k == "d" else x[slice_]).bfloat16()
        for k, x in zip(fields[: len(raw)], raw, strict=True)
    }
    value = a.convert(inputs, fields, ["result"])
    if gate:
        value = Interleave(dim=1).convert(value, ["result"], ["result"])
    return value["result"]


def compare(raw, gate, actual, check):
    step = 4
    for start in range(0, len(actual), step):
        check()
        s = slice(start, start + step)
        expected = reference(raw, gate, s)
        if not torch.equal(actual[s].view(torch.int16), expected.view(torch.int16)):
            delta = (expected - actual[s]).abs()
            diff = expected.view(torch.int16) != actual[s].view(torch.int16)
            signed = (diff & (expected == 0) & (actual[s] == 0)).sum().item()
            raise ValueError(
                f"Different BF16 expert values at {start}, maximum {delta.max().item():.9g}, "
                f"{signed} signed zeros among {diff.sum().item()} differences"
            )
        if not torch.isfinite(expected).all():
            raise ValueError("Nonfinite original expert")
    return actual.numel()


def backbone_only(folder, src):
    """Let the checkpoint's loader apply all nonexpert mappings as usual."""
    from unittest.mock import patch

    from transformers import AutoConfig, modeling_utils
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )

    conf = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if (
        conf.quantization_config["quant_method"] != "modelopt"
        or conf.text_config.hidden_size != ROWS
        or conf.text_config.num_hidden_layers != N
        or conf.text_config.n_routed_experts != EXPERTS
    ):
        raise ValueError("Wrong Inkling configuration")
    del conf.quantization_config
    keys = src.keys()
    state = {k: src.get_tensor(k) for k in keys if ".mlp.experts." not in k}
    if len(state) != 1068 or sum(q.nbytes for q in state.values()) != 3855406080:
        raise ValueError("Unexpected shared weights")
    for i in range(N):
        for _, key, n in PROJECTIONS:
            # Zero-stride tensors reserve the correct shape without allocating
            # all 24 full expert matrices. No forward call may use one.
            state[names(i) + key] = torch.zeros((), device="cuda", dtype=torch.bfloat16).expand(
                EXPERTS, ROWS, n
            )
    # The default warmup counts virtual expert placeholders at their dense size.
    # Skip that one optional preallocation in this single-process loader. Keep
    # the actual weight transfers and the allocator's memory limit unchanged.
    with patch.object(modeling_utils, "caching_allocator_warmup", lambda *a, **k: None):
        net, report = Inkling2LoopForConditionalGeneration.from_pretrained(
            None,
            config=conf,
            state_dict=state,
            device_map={"": "cuda:0"},
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="eager",
            experts_implementation="grouped_mm",
            output_loading_info=True,
            use_kernels=False,
        )
    if any(report.values()):
        raise ValueError("Incomplete text model")
    body = net.model.language_model
    for layer in body.layers:
        if any(x.untyped_storage().nbytes() != 2 for x in layer.mlp.experts.parameters()):
            raise ValueError("Expected unmaterialized projections")
    return backbone.Backbone("inkling", body, net.lm_head, conf.text_config.final_logit_softcapping)


def storage():
    return tuple(
        torch.nn.Parameter(
            torch.empty(EXPERTS, ROWS, c, device="cuda", dtype=torch.bfloat16), requires_grad=False
        )
        for _, _, c in PROJECTIONS
    )


def hook(projections, lookup, stream, check):
    from . import inkling_expand as kernels

    def fill(module, args):
        if torch.is_grad_enabled() or module.training or torch.cuda.current_stream() != stream:
            raise RuntimeError("Use one inference stream")
        check()
        kernels.expand(module.gate_up_proj, projections[0], lookup, True)
        kernels.expand(module.down_proj, projections[1], lookup, False)

    return fill


@torch.no_grad()
def load(root, check, *, verify=False):
    from . import inkling_expand as kernels

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "0"
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    cfg = old.study.settings()
    old.weights(root, cfg)
    folder = backbone.checkpoint("inkling", root)
    check(force=True)
    (path,) = folder.glob("*.safetensors")
    if path.stat().st_size != 19526019168:
        raise ValueError("Different expert shard")
    info = dict(cached=list(CACHE), layers=N, checked=0, packed_bytes=0, layout=[])
    with safe_open(path, framework="pt", device="cpu") as src:
        model = backbone_only(folder, src)
        check(force=True)
        stream = torch.cuda.current_stream()
        lookup = tables()
        scratch = storage()
        for i, layer in enumerate(model.body.layers):
            check(force=True)
            module = layer.mlp.experts
            values = storage() if i in CACHE else scratch
            kept = []
            for (code, name, n), dest in zip(PROJECTIONS, values, strict=True):
                raw = tensors(src, names(i), code, n)
                compressed = pack(raw)
                gate = name == "gate_up_proj"
                info["layout"].append("nvfp4" if len(raw) > 2 else "mxfp8")
                if verify or i in CACHE:
                    kernels.expand(dest, compressed, lookup, gate)
                if verify:
                    info["checked"] += compare(raw, gate, dest, check)
                if i not in CACHE:
                    kept.append(compressed)
                    info["packed_bytes"] += sum(t.nbytes for t in compressed if t is not None)
                setattr(module, name, dest)
                del raw, compressed, dest
            if i not in CACHE:
                module.register_forward_pre_hook(hook(kept, lookup, stream, check))
            if verify and (i + 1) % 4 == 0:
                print("Verified", i + 1, "of", N, "layers", flush=True)
        if len(model.body.layers) != N or any(
            x.is_meta or x.device.type != "cuda" for x in model.body.parameters()
        ):
            raise ValueError("Missing a layer")
    return model, info


@torch.no_grad()
def prove(root, local=False):
    from importlib.metadata import version

    baseline = control()
    cfg, rows, seq = old.prepare(root)
    if old.study.seal(rows, baseline["records"]) != baseline["history"]:
        raise ValueError("Changed reference predictions")
    idx = selection(rows, seq)
    torch.manual_seed(cfg["seed"])
    with blocks.Guard(mib=CAP, reserve=RESERVE, local=local) as check:
        model, details = load(root, check, verify=True)
        if details["checked"] != N * EXPERTS * ROWS * (2304 + 1152):
            raise ValueError("Incomplete tensor comparison")
        out = old.choices(model, [seq[i] for i in idx], cfg["codes"], check, device="cuda")
        ref = [baseline["records"][i]["logits"] for i in idx]
        if out != ref:
            raise ValueError("Control logits changed on the compact model")
        check(force=True)
    return dict(
        version="inkling-compact-1",
        protocol=d.PIN,
        base=cfg["revision"],
        source=source(),
        details=details,
        reference=SOURCES,
        questions=idx,
        count=len(out) * 6,
        logits=d.stamp(out),
        versions={
            k: version(k) for k in ("transformers", "torch", "triton", "tokenizers", "safetensors")
        },
    )
