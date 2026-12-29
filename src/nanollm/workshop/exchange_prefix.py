"""Use one causal query per listed chain, with an extra tester at the end."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile import exchange_panels as game
from atompile import exchange_prompt as prompt
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save

from . import blocks, cache
from . import chain_pairs as g
from . import rebuild_fit as common
from . import shim_fit as fit
from . import shim_prefix as prefix

WIDTH = 1280
COUNT = 192
DEPTH = 2880
MAX_BYTES = 7_400_000_000
MICRO = 1
CHUNK = 4
RECEIPT = Path("reports/exchange-tokens.json")
ORDERS = ("train", "original", "reverse")
api = g.api


def settings():
    cfg = g.settings()
    ref = fit.shims.settings()
    if (
        cfg["width"] != WIDTH
        or cfg["queries"] != COUNT
        or cfg["prefill_batch"] != MICRO
        or tuple(cfg["fit"]["seeds"]) != game.SEEDS
        or cfg["fit"] != ref["fit"]
        or cfg["fit"]["batch"] % CHUNK
        or cfg["adapter"] != ref["adapter"]
        or tuple(game.ARMS) != fit.POLICIES
        or prefix.DEPTH != DEPTH
        or tuple(prefix.WORDS) != tuple("ABCDEF01234567")
    ):
        raise ValueError("Different Open Exchange training schedule")
    return cfg["fit"]


def sources():
    mods = (game, prompt, common, fit)
    return {
        **prefix.source(),
        **g.sources(),
        **{m.__name__: digest(Path(m.__file__)) for m in mods},
        __name__: digest(Path(__file__)),
    }


def check_mark(codec, text, tokens, letters, lookup):
    if not tokens or any(codec.encode(text + s) != tokens + [lookup[s]] for s in letters):
        raise ValueError("Next-token boundary changed")


def tokenize(rows, view, codec, *, full=False):
    """No support masks, outcomes, branch names or answer letters in the continuation."""
    if (
        not 1 <= len(rows) <= 996
        or view not in game.VIEWS
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Bad request inventory")
    vocab = {q: codec.single(q) for q in prefix.WORDS}
    if len(set(vocab.values())) != 14 or codec.pad in vocab.values():
        raise ValueError("Draft answer vocabulary is ambiguous")
    head = codec.render(prompt.INSTRUCTION)
    start = codec.encode(head)
    encodings = {}
    ids, positions, texts, lengths = [], [], [], []
    stat = dict(endpoints=0, trades=0, duplicate_endpoints=0, duplicate_descriptions=0)
    for row in rows:
        marks = prompt.markers(row, view)
        fields = "".join(marks)
        texts.append(fields)
        indices = []
        sequence = start.copy()
        text = head
        for item in marks:
            allowed = "01234567" if item == prompt.TESTER else "AB"
            if item not in encodings:
                encodings[item] = codec.encode(item)
                check_mark(codec, item, encodings[item], allowed, vocab)
            sequence += encodings[item]
            indices.append(len(sequence) - 1)
            if full:
                text += item
                check_mark(codec, text, sequence, allowed, vocab)
        if (
            sequence != codec.encode(head + fields)
            or len(sequence) > WIDTH
            or len(indices) > COUNT
            or indices[0] <= 0
            or indices != sorted(set(indices))
        ):
            raise ValueError("Marker alignment or width changed")
        # Unused queries select token zero. No legal edge can touch one.
        positions.append(indices[:-1] + [0] * (COUNT - len(indices)) + indices[-1:])
        lengths.append(len(sequence))
        ids.append(sequence + [codec.pad] * (WIDTH - len(sequence)))
        stat["endpoints"] += len(indices) - 1
        stat["trades"] += len(row["pairs"])
        stat["duplicate_endpoints"] += len(indices) - 1 - len(set(marks[:-1]))
        stat["duplicate_descriptions"] += len(row["pairs"]) - len(
            {
                (marks[i], marks[j]) if view == "original" else (marks[-2 - i], marks[-2 - j])
                for i, j in row["pairs"]
            }
        )
    ids = torch.tensor(ids, dtype=torch.long)
    queries = torch.tensor(positions, dtype=torch.long)
    receipt = dict(
        observations=api.fingerprint([prompt.INSTRUCTION, texts]),
        inputs=hashlib.sha256(memoryview(ids.numpy().astype("<i8", copy=False))).hexdigest(),
        positions=api.fingerprint(positions),
        header=start,
        shortest=min(lengths),
        longest=max(lengths),
        tokens=sum(lengths),
        vocabulary=vocab,
        unique=len(set(texts)),
        rows=len(rows),
        width=WIDTH,
        queries=COUNT,
        bytes=len(rows) * WIDTH * DEPTH * 2,
        **stat,
    )
    if receipt["bytes"] > MAX_BYTES:
        raise ValueError("Excessive training cache")
    return prefix.Inputs(ids, queries, receipt)


def prepare(mode, ck, inventory, *, full=False, groups=None):
    schedule = settings()
    if mode not in ORDERS:
        raise ValueError("Unknown prompt order")
    parts = g.read(inventory) if groups is None else groups
    training = mode == "train"
    rows = [row for _, row in parts["train" if training else "test"]]
    codec, tokenizer = common.encoder(ck)
    data = tokenize(rows, "original" if training else mode, codec, full=full)
    plan = dict(
        mode=mode,
        protocol=api.SPEC,
        inventory=inventory,
        revision=codec.revision,
        tokenizer=tokenizer,
        tokens=data.description,
        microbatch=MICRO,
        final_batch=CHUNK if training else 1,
        batch=schedule["batch"] if training else 1,
        source=sources(),
    )
    return codec, data, plan


def receipt(ck, inventory, *, full=True):
    groups = g.read(inventory)
    plans = {mode: prepare(mode, ck, inventory, full=full, groups=groups)[2] for mode in ORDERS}
    for key in (
        "rows",
        "width",
        "tokens",
        "shortest",
        "longest",
        "positions",
        "unique",
        "endpoints",
        "trades",
        "duplicate_endpoints",
        "duplicate_descriptions",
    ):
        if plans["original"]["tokens"][key] != plans["reverse"]["tokens"][key]:
            raise ValueError("Different inventory after reversing the chain list")
    return dict(version="exchange-queries-1", orders=plans)


def checked(mode, ck, inventory, token_pin):
    if digest(RECEIPT) != token_pin:
        raise ValueError("Wrong token manifest")
    meta = json.loads(RECEIPT.read_bytes())
    ready = prepare(mode, ck, inventory)
    if meta["version"] != "exchange-queries-1" or meta["orders"][mode] != ready[2]:
        raise ValueError("Different question or checkpoint")
    return ready


def validate(hidden, n):
    if (
        type(n) is not int
        or n <= 0
        or hidden.dtype != torch.bfloat16
        or hidden.shape != (n, WIDTH, DEPTH)
        or hidden.nbytes > MAX_BYTES
        or hidden.device.type != "cpu"
        or not hidden.is_contiguous()
        or any(not torch.isfinite(x).all() for x in hidden.split(2))
    ):
        raise ValueError("Invalid last-block activations")


@torch.no_grad()
def extract(net, batch, plan, check):
    if (
        net.config.num_hidden_layers != 36
        or net.config.hidden_size != DEPTH
        or plan["microbatch"] != MICRO
        or plan["tokens"] != batch.description
        or batch.ids.shape != (plan["tokens"]["rows"], WIDTH)
    ):
        raise ValueError("Changed frozen GPT-OSS inputs")
    t = time.monotonic()
    hidden = cache.prefill(net, batch.ids, check, batch=MICRO)
    validate(hidden, len(batch.ids))
    note = dict(
        plan=plan,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sha256=common.raw_digest(hidden),
        seconds=time.monotonic() - t,
        resources=blocks.stats(),
    )
    print("prefix", plan["mode"], note["sha256"], note["seconds"], flush=True)
    return hidden, note


def read(folder, plan):
    path = folder / "prefix.safetensors"
    tag = folder / "prefix.json"
    if (
        folder.is_symlink()
        or path.is_symlink()
        or tag.is_symlink()
        or plan["mode"] != "train"
        or plan["source"] != sources()
        or path.stat().st_size > MAX_BYTES + 65536
    ):
        raise ValueError("Need a pinned training prefix")
    info = json.loads(tag.read_bytes())
    report = info["run"]
    if (
        report["plan"] != plan
        or report["torch"] != str(torch.__version__)
        or report["cuda"] != torch.version.cuda
        or info["sha256"] != digest(path)
    ):
        raise ValueError("Different cache identity")
    payload = load_file(path, device="cpu")
    if set(payload) != {"hidden"}:
        raise ValueError("Extra model inputs")
    hidden = payload["hidden"]
    validate(hidden, plan["tokens"]["rows"])
    if report["sha256"] != common.raw_digest(hidden):
        raise ValueError("Different training states")
    return hidden, report


def precompute(folder, ck, inventory, token_pin, *, guard=False, reserve=10, verify=False):
    _, batch, plan = checked("train", ck, inventory, token_pin)
    if verify:
        return read(folder, plan)[1]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache.budget(folder, reserve, plan["tokens"]["bytes"] + 1_000_000)
    print("train", plan["tokens"]["rows"], plan["tokens"]["tokens"], flush=True)
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        hidden, note = extract(net, batch, plan, check)
    path = folder / "prefix.safetensors"
    save({"hidden": hidden}, path)
    atomic_json(folder / "prefix.json", dict(run=note, sha256=digest(path)))
    return note
