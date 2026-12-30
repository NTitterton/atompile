"""Encode each distinct chain independently while sharing just the common instruction."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from atompile import single_chains as task
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save

from . import blocks, cache, stream
from . import exchange_prefix as e

HEADER = 127
MARK = 6
TAIL = 9
GROUP = 96
DEPTH = e.DEPTH
SUBSET = (0, 1, 7, 19, 32, 71)
CONFIG = Path("configs/single-chains.json")
TOKENS = Path("reports/single-tokens.json")
TRAINING = Path("reports/exchange-train.json")
SPECS = Path("reports/exchange-parents.json")
LIMIT = 2_000_000_000


def settings():
    if CONFIG.is_symlink() or digest(CONFIG) != task.RULES:
        raise ValueError("Different Single Chains rules")
    cfg = json.loads(CONFIG.read_bytes())
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["pins"].items())
        or cfg["prefix"]
        != dict(header=HEADER, marker=MARK, tester=TAIL - MARK, group=GROUP, depth=DEPTH)
        or cfg["inventory"] != {k: list(v) for k, v in task.SHAPE.items()}
        or set(cfg["branches"]) != set(task.BRANCHES)
    ):
        raise ValueError("Changed starting inventory or training history")
    e.settings()
    return cfg


def source():
    return {
        **e.sources(),
        **{
            m.__name__: digest(Path(m.__file__))
            for m in (task, task.previous, stream, cache, blocks)
        },
        __name__: digest(Path(__file__)),
    }


@dataclass(frozen=True)
class Tokens:
    header: torch.Tensor
    tails: torch.Tensor
    panel: task.Catalog
    plan: dict


def encode(codec, panel, *, full):
    head = codec.render(task.prompt.INSTRUCTION)
    prefix = codec.encode(head)
    ask = task.prompt.TESTER
    trial = codec.encode(ask)
    vocab = {k: codec.single(k) for k in e.prefix.WORDS}
    if (
        len(prefix) != HEADER
        or len(trial) != TAIL - MARK
        or len(set(vocab.values())) != 14
        or codec.pad in vocab.values()
    ):
        raise ValueError("Header, tester or vocabulary changed")
    seq = []
    for tag in panel.labels:
        marker = codec.encode(tag)
        if len(marker) != MARK or codec.encode(head + tag + ask) != prefix + marker + trial:
            raise ValueError("A chain retokenized the prefix")
        if full:
            e.check_mark(codec, head + tag, prefix + marker, "AB", vocab)
            e.check_mark(codec, head + tag + ask, prefix + marker + trial, "01234567", vocab)
        seq.append(marker + trial)
    if len(set(map(tuple, seq))) != len(panel.labels):
        raise ValueError("Two words have the same token IDs")
    return torch.tensor([prefix], dtype=torch.long), torch.tensor(seq, dtype=torch.long), vocab


def prepare(ck, part, *, full=False, groups=None):
    if part not in task.SHAPE:
        raise ValueError("Unknown split")
    cfg = settings()
    pin = cfg["pins"][str(SPECS)]
    if groups is None:
        groups = e.g.read(pin)
    rows = [row for _, row in groups[part]]
    panel = task.catalog(rows)
    if panel.stats(rows) != task.SHAPE[part]:
        raise ValueError("Changed chain or game counts")
    if full:
        for view in ("reverse", "interleave"):
            rearranged = task.catalog(rows, order=view)
            if rearranged.labels != panel.labels or not np.array_equal(
                task.back(rows, rearranged.index, view), np.where(panel.index >= 0, panel.index, 0)
            ):
                raise ValueError("An endpoint changed its meaning")
    codec, tokenizer = e.common.encoder(ck)
    header, tails, vocab = encode(codec, panel, full=full)
    earlier = json.loads(e.RECEIPT.read_bytes())["orders"][
        "train" if part == "train" else "original"
    ]["tokens"]
    if earlier["header"] != header[0].tolist() or earlier["vocabulary"] != vocab:
        raise ValueError("Different instruction or readout")
    fp = task.a.fingerprint
    stats = panel.stats(rows)
    count = stats[2]
    plan = dict(
        version="single-prefix-1",
        protocol=task.RULES,
        split=part,
        inventory=pin,
        revision=codec.revision,
        tokenizer=tokenizer,
        drawings=stats[0],
        chains=stats[1],
        distinct=count,
        trades=stats[3],
        labels=fp(list(panel.labels)),
        indices=fp(panel.index.tolist()),
        gears=fp([r["id"] for r in rows]),
        inputs=fp(tails.tolist()),
        header=header[0].tolist(),
        vocabulary=vocab,
        tail=TAIL,
        group=GROUP,
        tokens=HEADER + TAIL * count,
        independent_tokens=(HEADER + TAIL) * count,
        bytes=(HEADER + TAIL * count + (HEADER + TAIL) * len(SUBSET)) * DEPTH * 2,
        source=source(),
    )
    if plan["bytes"] > LIMIT:
        raise ValueError("Over prefix budget")
    return codec, rows, Tokens(header, tails, panel, plan)


def receipt(ck):
    groups = e.g.read(settings()["pins"][str(SPECS)])
    train, test = (prepare(ck, part, full=True, groups=groups)[-1] for part in ("train", "test"))
    a = set(train.panel.labels)
    repeated = [int(tag in a) for tag in test.panel.labels]
    used = test.panel.index
    return dict(
        version="single-queries-1",
        train=train.plan,
        test=test.plan,
        shared_descriptions=sum(repeated),
        known_entries=int(np.take(repeated, used[used >= 0]).sum()),
    )


def checked(ck, part, pin):
    if TOKENS.is_symlink() or digest(TOKENS) != pin:
        raise ValueError("Wrong token manifest")
    cfg = json.loads(TOKENS.read_bytes())
    out = prepare(ck, part)
    if cfg["version"] != "single-queries-1" or out[-1].plan != cfg[part]:
        raise ValueError("Changed endpoint prompts")
    return out


class Append:
    """Feed the same rotated keys and values into every branch, with no writes to the prefix."""

    def __init__(self, index, pair):
        self.index = index
        self.pair = pair
        self.used = False

    def update(self, k, v, index, **kwargs):
        if self.used or self.index != index or k.shape != v.shape or k.ndim != 4:
            raise ValueError("Expected one continuation")
        self.used = True
        key, value = self.pair
        if (
            key.shape != value.shape
            or len(key) != 1
            or key.shape[1] != k.shape[1]
            or key.shape[-1] != k.shape[-1]
            or key.dtype != k.dtype
            or value.dtype != v.dtype
        ):
            raise ValueError("Wrong prefix keys")
        return tuple(
            torch.cat((p.expand(len(k), -1, -1, -1), q), dim=2)
            for p, q in zip((key, value), (k, v), strict=True)
        )


def advance(net, layer, index, header, tails, check, group=GROUP):
    original = stream.Prefix(index)
    prefix = stream.block(net, layer, header, cache=original)
    positions = torch.arange(
        header.shape[1], header.shape[1] + tails.shape[1], device=tails.device
    )[None, :]
    if original.data is None or group <= 0 or not torch.isfinite(prefix).all():
        raise ValueError("Missing instruction cache")
    for block in tails.split(group):
        check()
        extra = Append(index, original.data)
        z = stream.block(
            net, layer, block, cache=extra, pos=positions, total=header.shape[1] + tails.shape[1]
        )
        if not extra.used or z.shape != block.shape or not torch.isfinite(z).all():
            raise ValueError("Invalid continuation")
        block.copy_(z)
    return prefix


def hashes(states):
    return {k: e.common.raw_digest(v) for k, v in states.items()}


def validate(states, plan):
    shapes = dict(
        header=(1, HEADER, DEPTH),
        tails=(plan["distinct"], TAIL, DEPTH),
        direct=(len(SUBSET), HEADER + TAIL, DEPTH),
    )
    if (
        set(states) != set(shapes)
        or sum(v.nbytes for v in states.values()) != plan["bytes"]
        or plan["bytes"] > LIMIT
    ):
        raise ValueError("Different activation budget")
    for k, v in states.items():
        if (
            v.shape != shapes[k]
            or v.dtype != torch.bfloat16
            or v.device.type != "cpu"
            or not v.is_contiguous()
            or not all(torch.isfinite(chunk).all() for chunk in v.split(128))
        ):
            raise ValueError("Invalid Single Chains activations")


@torch.no_grad()
def extract(net, tokens, check):
    """One exact instruction fanout per layer. Keep a native full-length comparison."""
    if (
        net.config.num_hidden_layers != 36
        or net.config.hidden_size != DEPTH
        or tokens.header.shape != (1, HEADER)
        or tokens.tails.shape != (tokens.plan["distinct"], TAIL)
    ):
        raise ValueError("Unexpected checkpoint or inputs")
    start = time.monotonic()
    check(force=True)
    header = cache.embed(net, tokens.header).cuda()
    tails = cache.embed(net, tokens.tails).cuda()
    direct = torch.cat([header.expand(len(SUBSET), -1, -1), tails[list(SUBSET)]], dim=1)
    for index in range(net.config.num_hidden_layers - 1):
        check(force=True)
        layer = net.layer(index)
        check()
        header = advance(net, layer, index, header, tails, check)
        direct = stream.block(net, layer, direct)
        if (index + 1) % 5 == 0:
            print(
                tokens.plan["split"],
                "layer",
                index + 1,
                round(time.monotonic() - start, 1),
                flush=True,
            )
        del layer
    residual = blocks.residual(tails[list(SUBSET)], direct[:, HEADER:])
    header_residual = blocks.residual(header.expand(len(SUBSET), -1, -1), direct[:, :HEADER])
    states = dict(
        header=header.contiguous().cpu(),
        tails=tails.contiguous().cpu(),
        direct=direct.contiguous().cpu(),
    )
    validate(states, tokens.plan)
    info = dict(
        plan=tokens.plan,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sha256=hashes(states),
        seconds=time.monotonic() - start,
        resources=blocks.stats(),
        native=list(SUBSET),
        differences=dict(header=header_residual, chains=residual),
    )
    return states, info


def read(folder, plan):
    path = folder / "prefix.safetensors"
    tag = folder / "prefix.json"
    if (
        folder.is_symlink()
        or tag.is_symlink()
        or path.is_symlink()
        or plan["source"] != source()
        or path.stat().st_size > LIMIT + 65536
    ):
        raise ValueError("Need a checked prefix")
    info = json.loads(tag.read_bytes())
    report = info["run"]
    if (
        report["plan"] != plan
        or report["torch"] != str(torch.__version__)
        or report["cuda"] != torch.version.cuda
        or digest(path) != info["sha256"]
    ):
        raise ValueError("Different cached states")
    data = load_file(path, device="cpu")
    validate(data, plan)
    if hashes(data) != report["sha256"]:
        raise ValueError("Changed hidden vectors")
    return data, report


def compute(ck, part, pin, folder, *, reserve, verify):
    _, _, request = checked(ck, part, pin)
    if verify:
        return read(folder, request.plan)[1]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache.budget(folder, reserve, request.plan["bytes"] + 1_000_000)
    with blocks.Guard(mib=e.fit.CAP_MIB, reserve=e.fit.RESERVE, local=False) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        states, report = extract(net, request, check)
    path = folder / "prefix.safetensors"
    save(states, path)
    atomic_json(folder / "prefix.json", dict(run=report, sha256=digest(path)))
    return report
