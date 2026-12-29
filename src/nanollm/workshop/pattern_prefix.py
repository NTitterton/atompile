"""One shared, answer-free GPT-OSS-120B context with seventeen causal queries."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save

from . import blocks, cache
from . import pattern_sweeps as sweep
from . import rebuild_fit as common
from . import shim_fit as fit
from . import shim_prefix as prefix

game, a = sweep.game, sweep.a
MICRO = 4
WIDTH = 384
QUERY = 17


def source():
    return {
        **prefix.source(),
        **a.modules(common, a, game, sweep, backbone),
        __name__: digest(Path(__file__)),
    }


def settings():
    cfg = a.settings()
    baseline = fit.shims.settings()
    if (
        cfg["fit"] != baseline["fit"]
        or cfg["adapter"] != baseline["adapter"]
        or tuple(game.ARMS) != fit.POLICIES
        or prefix.WIDTH != WIDTH
        or prefix.DEPTH != 2880
        or len(game.MARKERS) != QUERY
        or tuple(prefix.WORDS) != tuple("ABCDEF01234567")
    ):
        raise ValueError("Different optimizer, adapter or vocabulary")
    return cfg["fit"]


def checked(tokens, text, j, codec, digits):
    """Every legal continuation must append exactly one token to this query."""
    allowed = 4 if j < 16 else 8
    if (
        not tokens
        or codec.encode(text) != tokens
        or any(codec.encode(text + str(k)) != tokens + [digits[k]] for k in range(allowed))
    ):
        raise ValueError("Changed causal marker or digit boundary")


def tokenize(prompts, codec, *, exhaustive=False):
    if not 1 <= len(prompts) <= 1024 or len(set(prompts)) != len(prompts):
        raise ValueError("Missing, duplicate or excessive requests")
    vocab = [codec.single(q) for q in prefix.WORDS]
    if len(vocab) != 14 or len(set(vocab)) != 14:
        raise ValueError("Ambiguous vocabulary")
    suffix = ""
    offsets = []
    for j, tag in enumerate(game.MARKERS):
        suffix += tag
        part = codec.encode(suffix)
        checked(part, suffix, j, codec, vocab[6:])
        offsets.append(len(part) - 1)
    end = codec.encode(suffix)
    if len(set(offsets)) != QUERY or offsets != sorted(offsets):
        raise ValueError("Invalid token positions")
    data = []
    queries = []
    lengths = []
    for prompt in prompts:
        base = codec.render(prompt)
        first = codec.encode(base)
        whole = codec.encode(base + suffix)
        if not first or whole != first + end or len(whole) > WIDTH:
            raise ValueError("Different marker sequence or context overflow")
        loc = [len(first) + k for k in offsets]
        if exhaustive:
            text = base
            for j, (marker, pos) in enumerate(zip(game.MARKERS, loc, strict=True)):
                text += marker
                checked(whole[: pos + 1], text, j, codec, vocab[6:])
        lengths.append(len(whole))
        data.append(whole + [codec.pad] * (WIDTH - len(whole)))
        queries.append(loc)
    ids = torch.tensor(data, dtype=torch.long)
    pos = torch.tensor(queries, dtype=torch.long)
    receipt = dict(
        prompts=a.stamp(prompts),
        inputs=hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
        positions=a.stamp(queries),
        suffix=end,
        offsets=offsets,
        tokens=sum(lengths),
        shortest=min(lengths),
        longest=max(lengths),
        width=WIDTH,
        rows=len(ids),
        vocabulary=vocab,
        unique=len(set(prompts)),
        bytes=len(ids) * WIDTH * prefix.DEPTH * 2,
    )
    if receipt["bytes"] > prefix.LIMIT:
        raise ValueError("Cache too large")
    # The shared cache interface stores token counts for a single answer.
    # Here that field holds zero-based positions of all seventeen queries.
    return prefix.Inputs(ids, pos, receipt)


def prepare(part, ck, *, exhaustive=False):
    cfg = settings()
    if part not in game.PARTS:
        raise ValueError("Wrong request set")
    ledger = a.restore(sweep.LEDGER)
    codec, tokenizer = common.encoder(ck)
    prompts = [game.prompt(q) for q in game.requests(part)]
    batch = tokenize(prompts, codec, exhaustive=exhaustive)
    if (
        batch.description["prompts"] != ledger["tasks"][part]["prompts"]
        or len(prompts) % cfg["batch"]
        or len(prompts) % MICRO
    ):
        raise ValueError("Unexpected or incomplete questions")
    plan = dict(
        mode=part,
        revision=codec.revision,
        protocol=a.PIN,
        ledger=sweep.LEDGER,
        tokens=batch.description,
        tokenizer=tokenizer,
        source=source(),
        microbatch=MICRO,
        final_batch=cfg["batch"],
    )
    return codec, batch, plan


def read(folder, plan):
    if (
        plan["mode"] != "train"
        or plan["source"] != source()
        or folder.is_symlink()
        or any((folder / k).is_symlink() for k in ("prefix.json", "prefix.safetensors"))
    ):
        raise ValueError("Expected the fixed training prefix")
    data, hidden = prefix.read(folder, plan)
    note = data["run"]
    if (
        data["source"] != source()
        or note["plan"] != plan
        or note["torch"] != str(torch.__version__)
        or note["cuda"] != torch.version.cuda
        or note["sha256"] != common.raw_digest(hidden)
    ):
        raise ValueError("Incompatible prefix inputs, cache or numerical stack")
    return hidden, note


def precompute(folder, ck, *, reserve=10, guard=False, verify=False):
    _, batch, plan = prepare("train", ck, exhaustive=not verify)
    if verify:
        return read(folder, plan)[1]
    print("training queries", plan["tokens"]["positions"], flush=True)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache.budget(folder, reserve, plan["tokens"]["bytes"] + 1_000_000)
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        hidden, note = common.extract(net, batch, plan, check)
    path = folder / "prefix.safetensors"
    save({"hidden": hidden}, path)
    atomic_json(
        folder / "prefix.json", dict(plan=plan, run=note, source=source(), sha256=digest(path))
    )
    return note
