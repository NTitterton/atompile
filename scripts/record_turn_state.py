"""Record one GPT-OSS placement state, either from the archive or a new GPU forward pass."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from nanollm import demo
from nanollm.gears import turn_head, turn_live, turn_state


def measure(details):
    """Measure the visible trial on a clean build without reading any cached outcome."""
    brief = turn_live.request(details)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        turn_live.setup(folder, brief.mesh)
        demo.kernels(folder)
        code = """import sys
sys.path.insert(0,'.')
from nanollm.gears.turn_live import request, center
print(center(request(sys.stdin.read())),end="")"""
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code],
            cwd=folder,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            input=details,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
        )
    turn_state.metadata(result.stdout, details)
    return result.stdout


def extract(model, codec, prompt):
    import numpy as np
    import torch

    from nanollm.gears.turn_arrays import CODES, WIDTH

    menu = [codec.single(c) for c in CODES]
    if (
        model.name != "gpt-oss"
        or codec.revision != turn_head.REVISION
        or model.width != WIDTH
        or not np.array_equal(menu, turn_head.tokens())
    ):
        raise ValueError("Different GPT-OSS model or token mapping")
    sequence = codec.prompt(prompt)
    if not 1 <= len(sequence) <= 512:
        raise ValueError("Expected one placement question")
    with torch.inference_mode():
        tokens = torch.tensor([sequence], dtype=torch.long, device=model.projection.weight.device)
        hidden = model.hidden(tokens)[:, -1, :].contiguous()
        logits = model.logits(hidden)
        if (
            hidden.dtype != torch.bfloat16
            or logits.shape != (1, turn_head.VOCAB)
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("Bad precision, vocabulary or nonfinite projection")
        native = logits[:, menu]
        logits[:, menu] = -torch.inf
        return {
            k: v.float().cpu().numpy()
            for k, v in dict(
                hidden=hidden,
                native=native,
                other_log_z=logits.logsumexp(-1),
                max_other=logits.amax(-1),
            ).items()
        }


def fresh(path, request):
    if request.stat().st_size > 4096:
        raise ValueError("Expected a placement brief under 4 KiB")
    details = request.read_text(encoding="utf8")
    prompt = measure(details)
    import torch

    from nanollm.posttrain.backbone import load
    from nanollm.posttrain.text import Encoding

    if not torch.cuda.is_available():
        raise RuntimeError("A new prompt requires a compatible CUDA host with GPT-OSS-120B")
    torch.cuda.set_per_process_memory_fraction(0.80)
    codec = Encoding("gpt-oss")
    model = load("gpt-oss")
    data = extract(model, codec, prompt)
    return turn_state.write(path, prompt, details, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--index", type=int, help="Extract one recorded prompt with no GPU")
    source.add_argument(
        "--request", type=Path, help="Measure a new center trial and load the full model on CUDA"
    )
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        p.error("Use a new output path")
    item = turn_state.export(a.out, a.index) if a.index is not None else fresh(a.out, a.request)
    print(json.dumps(dict(id=item.row["id"], mesh=item.row["mesh"], sha256=item.sha256)))
