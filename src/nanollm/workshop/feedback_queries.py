"""Seventeen answer positions for the two Load Feedback treatments."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest

from . import feedback_grid as grid
from . import pair_trial_queries as old

enc, g, b = old.enc, old.g, old.b
ORIGINAL = "5546d698043a8d8fc0f8fb6ca4c63da7fa44a64868df926a2d89397cfaf349f7"
PLAN = "114868e35cc410041babdfbf67130e52c4adf838972b212d4d83a490d403c5f9"
TOKENS = Path("reports/load-feedback-training.json")
# The extra line takes some inputs past the old 384-token limit. Both
# treatments use identical right padding on the new installations.
WIDTH = 400


def prompts(requests, probes, *, informed):
    blocked = b.t.excluded()
    return [
        grid.api.render(r, p, blocked, informed=informed)
        for r, p in zip(requests, probes, strict=True)
    ]


def tokenize(inputs, codec, actions, *, exhaustive):
    if not 1 <= len(inputs) <= 1024 or len(inputs) != len(set(inputs)):
        raise ValueError("Expected distinct requests")
    # Reuse the original marker boundary checks on the suffix. Independently
    # check its attachment and all allowed answers on actual prompts.
    markers = g.game.MARKERS
    suffix = "".join(markers)
    end = codec.encode(suffix)
    offsets = [len(codec.encode("".join(markers[: i + 1]))) - 1 for i in range(17)]
    if (
        len(markers) != 17
        or offsets != sorted(set(offsets))
        or offsets[0] < 0
        or offsets[-1] != len(end) - 1
        or actions != old.vocabulary(codec)
    ):
        raise ValueError("Changed causal marker or answer vocabulary")
    data, poses, sizes = [], [], []
    for i, row in enumerate(inputs):
        text = codec.render(row)
        first = codec.encode(text)
        whole = codec.encode(text + suffix)
        if not first or len(whole) > WIDTH or whole != first + end:
            raise ValueError("Different marker sequence or context overflow")
        positions = [len(first) + j for j in offsets]
        if exhaustive:
            for j, (marker, pos) in enumerate(zip(markers, positions, strict=True)):
                text += marker
                prefix = whole[: pos + 1]
                span = slice(27) if j < 16 else slice(27, None)
                if codec.encode(text) != prefix or any(
                    codec.encode(text + word) != prefix + [code]
                    for word, code in zip(g.WORDS[span], actions[span], strict=True)
                ):
                    raise ValueError("Illegal continuation at a trial marker")
            if (i + 1) % 128 == 0:
                print("token checks", i + 1, flush=True)
        data.append(whole + [codec.pad] * (WIDTH - len(whole)))
        poses.append(positions)
        sizes.append(len(whole))
    ids = torch.tensor(data, dtype=torch.long)
    receipt = dict(
        prompts=b.a.stamp(inputs),
        inputs=grid.prior.stamp(ids.numpy()),
        positions=b.a.stamp(poses),
        suffix=end,
        offsets=offsets,
        tokens=sum(sizes),
        shortest=min(sizes),
        longest=max(sizes),
        width=WIDTH,
        rows=len(inputs),
        unique=len(set(inputs)),
        bytes=len(inputs) * WIDTH * enc.prefix.DEPTH * 2,
    )
    if receipt["bytes"] > enc.prefix.LIMIT:
        raise ValueError("Cache too large")
    return enc.prefix.Inputs(ids, torch.tensor(poses, dtype=torch.long), receipt)


def prepare(ck, mode, requests, probes, feedback, *, informed, exhaustive=False):
    grid.settings()
    cfg = enc.settings()
    codec, tokenizer = enc.common.encoder(ck)
    words = old.vocabulary(codec)
    text = prompts(requests, probes, informed=informed)
    batch = tokenize(text, codec, words, exhaustive=exhaustive)
    ref = b.sweep.verify_file(old.TOKENS, ORIGINAL)["train"]
    tokens = batch.description
    if (
        mode not in ("train", "test")
        or len(text) != (1024 if mode == "train" else grid.api.QUESTIONS)
        or (mode == "train" and not informed)
        or len(text) % cfg["batch"]
        or len(text) % enc.MICRO
        or ref["tokenizer"] != tokenizer
        or ref["revision"] != codec.revision
        or ref["source"] != enc.source()
        or ref["study"] != grid.prior.source()
        or ref["actions"] != words
        or ref["queries"] != digest(Path(old.__file__))
        or any(tokens[k] != ref["tokens"][k] for k in ("suffix", "offsets"))
    ):
        raise ValueError("Changed tokenizer, prompts or original comparison")
    plan = dict(
        mode=mode,
        informed=informed,
        revision=codec.revision,
        protocol=grid.PIN,
        placements=PLAN,
        original=ORIGINAL,
        feedback=feedback,
        tokens=tokens,
        actions=words,
        tokenizer=tokenizer,
        source=enc.source(),
        study=grid.prior.source(),
        code=b.a.modules(grid, grid.api, old),
        queries=digest(Path(__file__)),
        microbatch=enc.MICRO,
        final_batch=cfg["batch"],
    )
    return codec, batch, plan


def training(ck, *, exhaustive=False):
    grid.s.verify_file(grid.PLAN, PLAN)
    return prepare(
        ck,
        "train",
        b.TRAIN,
        grid.prior.feedback("train"),
        grid.prior.settings()["feedback"],
        informed=True,
        exhaustive=exhaustive,
    )


def record(ck, verify):
    info = training(ck, exhaustive=not verify)[2]
    b.sweep.record(TOKENS, info, verify)


def checked(ck, pin):
    expected = b.sweep.verify_file(TOKENS, pin)
    result = training(ck)
    if expected != result[2]:
        raise ValueError("Changed encoding or training inputs")
    return result


def validate(hidden, plan):
    tokens = plan["tokens"]
    if (
        hidden.dtype != torch.bfloat16
        or hidden.device.type != "cpu"
        or hidden.shape != (tokens["rows"], WIDTH, enc.prefix.DEPTH)
        or tokens["width"] != WIDTH
        or not 0 < hidden.nbytes == tokens["bytes"] <= enc.prefix.LIMIT
        or any(not torch.isfinite(v).all() for v in hidden.split(enc.MICRO))
    ):
        raise ValueError("Invalid frozen prefix states")


def extract(net, batch, plan, check):
    start = time.monotonic()
    if net.config.num_hidden_layers != 36 or net.config.hidden_size != enc.prefix.DEPTH:
        raise ValueError("Unexpected GPT-OSS architecture")
    hidden = enc.cache.prefill(net, batch.ids, check, batch=plan["microbatch"])
    validate(hidden, plan)
    note = dict(
        plan=plan,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sha256=enc.common.raw_digest(hidden),
        seconds=time.monotonic() - start,
        resources=enc.blocks.stats(),
    )
    print("prefix", plan["mode"], note["sha256"], note["seconds"], flush=True)
    return hidden, note


def read(folder, plan):
    meta = folder / "prefix.json"
    path = folder / "prefix.safetensors"
    if (
        plan["mode"] != "train"
        or plan["source"] != enc.source()
        or plan["queries"] != digest(Path(__file__))
        or folder.is_symlink()
        or any(p.is_symlink() or not p.is_file() for p in (meta, path))
        or meta.stat().st_size > 1_000_000
        or path.stat().st_size > plan["tokens"]["bytes"] + 65536
    ):
        raise ValueError("Expected a frozen training prefix")
    item = json.loads(meta.read_bytes())
    note = item["run"]
    if (
        item["plan"] != plan
        or note["plan"] != plan
        or item["sha256"] != digest(path)
        or note["torch"] != str(torch.__version__)
        or note["cuda"] != torch.version.cuda
    ):
        raise ValueError("Changed prefix, inputs or numerical stack")
    src = load_file(path, device="cpu")
    if set(src) != {"hidden"}:
        raise ValueError("Unexpected cache contents")
    hidden = src["hidden"]
    validate(hidden, plan)
    if note["sha256"] != enc.common.raw_digest(hidden):
        raise ValueError("Changed activations")
    return hidden, note


def precompute(folder, pin, ck, *, reserve, guard, verify):
    _, batch, plan = checked(ck, pin)
    if verify:
        return read(folder, plan)[1]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    enc.cache.budget(folder, reserve, plan["tokens"]["bytes"] + 1_000_000)
    with enc.blocks.Guard(mib=enc.fit.CAP_MIB, reserve=enc.fit.RESERVE, local=guard) as check:
        net = enc.blocks.Weights(enc.backbone.checkpoint("gpt-oss", ck))
        hidden, note = extract(net, batch, plan, check)
    path = folder / "prefix.safetensors"
    enc.save({"hidden": hidden}, path)
    atomic_json(folder / "prefix.json", dict(plan=plan, run=note, sha256=digest(path)))
    return note
