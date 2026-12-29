"""One unpadded direct completion with the already compared Inkling checkpoint."""

from __future__ import annotations

import hashlib
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch

from atompile import inkling_practice as study
from atompile.fetch import digest
from nanollm.posttrain import backbone, text

from . import blocks

a = study.packet


def prepare(root):
    cfg = study.settings()
    spec = backbone.metadata("inkling")
    base = backbone.checkpoint("inkling", root, weights=False)
    if (
        spec["model"] != cfg["checkpoint"]
        or spec["revision"] != cfg["revision"]
        or digest(base / "tokenizer.json") != cfg["tokenizer"]
    ):
        raise ValueError("Wrong checkpoint or tokenizer")
    codec = text.Encoding("inkling", root)
    codes = [codec.single(k) for k in study.scorer.LETTERS]
    records = a.questions()
    seq = [codec.prompt(q["prompt"]) for q in records]
    if (
        sum(map(len, seq)) != cfg["tokens"]
        or max(map(len, seq)) != cfg["longest"]
        or codes != cfg["codes"]
        or a.sha(a.encode(seq)) != cfg["encoding"]
        or cfg["batch"] != 1
    ):
        raise ValueError("Changed practice tokens")
    for q, tokens in zip(records, seq, strict=True):
        prefix = codec.render(q["prompt"])
        for k, c in zip(study.scorer.LETTERS, codes, strict=True):
            if codec.encode(prefix + k) != tokens + [c]:
                raise ValueError("Answer is not a single token after the prompt")
    return cfg, records, seq


def weights(root, cfg):
    base = backbone.checkpoint("inkling", root)
    big = []
    for key, item in backbone.metadata("inkling")["files"].items():
        path = base / key
        kind, expected = item["checksum"].split(":")
        if kind == "sha256":
            value = digest(path)
        elif kind == "blob" and item["bytes"] < 2_000_000:
            raw = path.read_bytes()
            value = hashlib.sha1(
                f"blob {len(raw)}\x00".encode() + raw, usedforsecurity=False
            ).hexdigest()
        else:
            raise ValueError("Unexpected checkpoint manifest")
        if value != expected:
            raise ValueError("Unexpected checkpoint bytes")
        if key.endswith(".safetensors"):
            big.append(value)
    if big != [cfg["weights"]]:
        raise ValueError("Different Inkling weights")


@torch.no_grad()
def choices(model, seq, codes, guard, *, device):
    indices = torch.tensor(codes, device=device, dtype=torch.long)
    logits = []
    for i, tokens in enumerate(seq, 1):
        guard()
        x = torch.tensor([tokens], device=device, dtype=torch.long)
        last = model.hidden(x)[:, -1].contiguous()
        scores = model.logits(last).index_select(-1, indices)
        if scores.shape != (1, 6) or scores.dtype != torch.float32:
            raise ValueError("Unexpected logits")
        logits.append(scores[0])
        if i % 48 == 0:
            print("scored", i, "of", len(seq), flush=True)
    values = torch.stack(logits).cpu()
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite prediction")
    return values.tolist()


def code():
    units = (study, study.scorer, a, blocks, backbone, text, sys.modules[__name__])
    return {m.__name__: digest(Path(m.__file__)) for m in units}


def play(root, stage, local=False):
    cfg, records, seq = prepare(root)
    weights(root, cfg)
    torch.manual_seed(cfg["seed"])
    runtime = dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=version("transformers"),
        tokenizers=version("tokenizers"),
    )
    start = time.monotonic()
    with blocks.Guard(mib=71680, reserve=12_000_000_000, local=local) as check:
        model = backbone.load("inkling", root)
        check(force=True)
        torch.cuda.synchronize()
        loaded = time.monotonic()
        logits = choices(model, seq, cfg["codes"], check, device="cuda")
        torch.cuda.synchronize()
        end = time.monotonic()
    out = study.entries(records, logits)
    return {
        "version": "inkling-practice-logits-1",
        "pass": stage,
        "plan": study.PIN,
        "checkpoint": cfg["revision"],
        "packet": cfg["questions"],
        "tokens": cfg["encoding"],
        "code": code(),
        "runtime": runtime,
        "history": study.seal(records, out),
        "records": out,
        "logits": len(logits) * 6,
        "load_seconds": loaded - start,
        "forward_seconds": end - loaded,
    }
