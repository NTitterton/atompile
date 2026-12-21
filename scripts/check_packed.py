"""Compare Spark MXFP4 decompression and routed outputs with Hugging Face."""

import os
from pathlib import Path

import torch

from atompile.fetch import atomic_json
from nanollm.posttrain.packed import PackedExperts, unpack


@torch.no_grad()
def check():
    os.environ["USE_HUB_KERNELS"] = "0"
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssConfig, GptOssExperts

    torch.manual_seed(75)
    config = GptOssConfig(
        hidden_size=256, intermediate_size=128, num_local_experts=6, num_experts_per_tok=4
    )
    config._experts_implementation = "eager"
    fast = PackedExperts(config)
    ref = GptOssExperts(config).cuda().bfloat16()
    report = {}
    for name, p, q in [("gate_up_proj", 256, 256), ("down_proj", 256, 128)]:
        blocks = torch.randint(0, 256, (6, p, q // 32, 16), device="cuda", dtype=torch.uint8)
        scales = torch.randint(117, 124, (6, p, q // 32), device="cuda", dtype=torch.uint8)
        bias = torch.randn(6, p, device="cuda", dtype=torch.bfloat16) * 0.1
        fast.install(name + "_blocks", blocks)
        fast.install(name + "_scales", scales)
        fast.install(name + "_bias", bias)
        dense = convert_moe_packed_tensors(blocks, scales)
        actual = unpack(blocks, scales)
        if not torch.equal(dense, actual):
            raise ValueError(f"MXFP4 mismatch {name}: {float((dense - actual).abs().max())}")
        getattr(ref, name).copy_(dense)
        getattr(ref, name + "_bias").copy_(bias)
        report[name + "_elements"] = actual.numel()
    for n in [1, 37, 2048]:
        hidden = torch.randn(n, 256, dtype=torch.bfloat16, device="cuda")
        top, indices = torch.topk(torch.randn(n, 6, device="cuda"), 4, dim=-1)
        weights = top.softmax(dim=-1).bfloat16()
        out = fast(hidden, indices, weights)
        target = ref(hidden, indices, weights)
        err = float((out - target).float().norm() / target.float().norm())
        if err > 0.01 or not torch.isfinite(out).all():
            raise ValueError(f"Grouped expert mismatch: {err}")
        report[f"relative_error_{n}"] = err
    print(report, flush=True)
    atomic_json(Path("reports/mxfp4-check.json"), report)


if __name__ == "__main__":
    check()
