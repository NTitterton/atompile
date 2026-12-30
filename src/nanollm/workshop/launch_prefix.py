"""Encode only the observed draft, without alternate outcomes or teacher labels."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save

from . import blocks, cache
from . import launch_screen as io
from . import pattern_prefix as old

fit = old.fit
game = io.game
TOKENS = Path("reports/launch-tokens.json")


def source():
    return {**old.source(), **old.a.modules(game, io, io.search), __name__: digest(Path(__file__))}


def settings():
    cfg = io.settings()["fit"]
    if cfg != old.settings() or cfg["batch"] != 16 or old.QUERY != 17:
        raise ValueError("Changed training schedule")
    return cfg


def inputs(plan, training):
    if digest(io.OUT["inputs"]) != training:
        raise ValueError("Changed training examples")
    return io.archive("inputs", plan, None, "check")


def prompts(dataset, part):
    panel, report, rows = dataset
    if part not in ("train", "test"):
        raise ValueError("Unknown prompt group")
    output = []
    for split in ("train",) if part == "train" else ("test", "example"):
        block = []
        for i in game.panel_ids(split):
            if len(rows[i]) != (game.G if part == "train" else 1):
                raise ValueError("Unexpected alternative results")
            block.append(game.prompt(game.draft(panel, i), rows[i][0]))
        if game.stamp(block) != report["prompts"][split]:
            raise ValueError("Changed observed prompt")
        output.extend(block)
    return output


def prepare(dataset, part, ck, *, exhaustive=False):
    cfg = settings()
    texts = prompts(dataset, part)
    codec, tokenizer = old.common.encoder(ck)
    batch = old.tokenize(texts, codec, exhaustive=exhaustive)
    if (
        len(texts) % cfg["batch"]
        or len(texts) % old.MICRO
        or batch.description["unique"] != len(texts)
        or batch.lengths.shape != (len(texts), 17)
    ):
        raise ValueError("Different launch prompt dimensions")
    plan = dict(
        mode=part,
        revision=codec.revision,
        rules=io.PIN,
        plan=dataset[1]["plan"],
        observations=dataset[1]["archive"],
        tokens=batch.description,
        tokenizer=tokenizer,
        source=source(),
        microbatch=old.MICRO,
        final_batch=cfg["batch"],
    )
    return codec, batch, plan


def tokens(plan, training, ck, verify):
    if TOKENS.is_symlink() or TOKENS.exists() != verify:
        raise ValueError("Use fresh paths for recording")
    data = inputs(plan, training)
    out = dict(
        version="launch-tokens-1",
        plan=plan,
        inputs=training,
        groups={part: prepare(data, part, ck, exhaustive=True)[2] for part in ("train", "test")},
    )
    io.search.src.write_once(TOKENS, io.encode(out), verify)
    print(TOKENS, digest(TOKENS), flush=True)


def checked(ck, part, pin):
    if TOKENS.is_symlink() or digest(TOKENS) != pin:
        raise ValueError("Need the published token record")
    report = json.loads(TOKENS.read_bytes())
    data = inputs(report["plan"], report["inputs"])
    codec, batch, spec = prepare(data, part, ck)
    if report["version"] != "launch-tokens-1" or report["groups"][part] != spec:
        raise ValueError("Different prompt receipt")
    return data, codec, batch, spec


def read(folder, spec):
    if (
        folder.is_symlink()
        or spec["mode"] != "train"
        or spec["source"] != source()
        or any((folder / k).is_symlink() for k in ("prefix.json", "prefix.safetensors"))
    ):
        raise ValueError("Wrong launch training cache")
    info, hidden = old.prefix.read(folder, spec)
    run = info["run"]
    if (
        info["source"] != source()
        or run["plan"] != spec
        or run["torch"] != str(torch.__version__)
        or run["cuda"] != torch.version.cuda
        or run["sha256"] != old.common.raw_digest(hidden)
    ):
        raise ValueError("Changed launch training activations")
    return hidden, run


def precompute(root, ck, pin, *, reserve=10, guard=False, verify=False):
    _, _, batch, spec = checked(ck, "train", pin)
    if verify:
        return read(root, spec)[1]
    root.mkdir(mode=0o700, exist_ok=False, parents=True)
    cache.budget(root, reserve, spec["tokens"]["bytes"] + 1_000_000)
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        hidden, note = old.common.extract(net, batch, spec, check)
    path = root / "prefix.safetensors"
    save({"hidden": hidden}, path)
    atomic_json(
        root / "prefix.json", dict(plan=spec, run=note, source=source(), sha256=digest(path))
    )
    return note
