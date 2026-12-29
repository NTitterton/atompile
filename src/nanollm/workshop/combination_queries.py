"""Two answer encodings for identical single-edit evidence and optimizer settings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest

from . import combination_controls as data
from . import pattern_prefix as enc

q = data.q
fit = enc.fit
TOKENS = Path("reports/combination-tokens.json")


def mapping(probes, order):
    """At each site and physical digit give the output column representing that digit."""
    if not probes or order not in q.ORDERS:
        raise ValueError("Missing observations or unknown encoding")
    picks = np.stack([q.order(order, p) for p in probes])
    if (
        picks.shape != (len(probes), 16, 4)
        or picks.dtype.kind not in "iu"
        or not (np.sort(picks, axis=2) == np.arange(4)).all()
    ):
        raise ValueError("Incomplete cut permutation")
    return picks.argsort(axis=2).astype(np.int64)


def prepare(part, order, pin, ck, *, exhaustive=False):
    if part not in q.game.PARTS or order not in q.ORDERS:
        raise ValueError("Unknown partition or encoding")
    cfg = enc.settings()
    probes = data.observations(part, pin)
    prompts = data.prompt_list(probes, part, order)
    codec, tokenizer = enc.common.encoder(ck)
    batch = enc.tokenize(prompts, codec, exhaustive=exhaustive)
    columns = mapping(probes, order)
    if len(batch.ids) % cfg["batch"] or len(batch.ids) % enc.MICRO:
        raise ValueError("Incomplete batches")
    plan = dict(
        mode=part,
        revision=codec.revision,
        protocol=data.PIN,
        ledger=digest(data.PLAN),
        feedback=pin,
        order=order,
        columns=data.a.stamp(columns.tolist()),
        tokens=batch.description,
        tokenizer=tokenizer,
        source=enc.source(),
        study=data.source(),
        queries=digest(Path(__file__)),
        microbatch=enc.MICRO,
        final_batch=cfg["batch"],
    )
    return codec, batch, plan, columns


def audit(pin, ck, record):
    plans = {}
    for order in q.ORDERS:
        _, batch, plan, _ = prepare("train", order, pin, ck, exhaustive=record)
        plans[order] = plan
        print(
            order,
            len(batch.ids),
            batch.description["tokens"],
            batch.description["longest"],
            flush=True,
        )
    a, b = plans.values()
    if (
        a["tokens"]["positions"] != b["tokens"]["positions"]
        or a["tokens"]["inputs"] == b["tokens"]["inputs"]
        or a["columns"] == b["columns"]
    ):
        raise ValueError("Inconsistent paired encodings")
    data.sweep.record(TOKENS, plans, not record)


def checked(order, seal, pin, ck):
    expected = data.sweep.verify_file(TOKENS, seal)
    if set(expected) != set(q.ORDERS):
        raise ValueError("Need both encodings")
    pack = prepare("train", order, pin, ck)
    if pack[2] != expected[order]:
        raise ValueError("Changed observation text, tokenizer or source")
    return pack


def precompute(folder, order, seal, pin, ck, *, reserve, guard, verify):
    _, batch, plan, _ = checked(order, seal, pin, ck)
    if verify:
        return enc.read(folder, plan)[1]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    enc.cache.budget(folder, reserve, plan["tokens"]["bytes"] + 1_000_000)
    with enc.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = enc.blocks.Weights(enc.backbone.checkpoint("gpt-oss", ck))
        hidden, note = enc.common.extract(net, batch, plan, check)
    path = folder / "prefix.safetensors"
    enc.save({"hidden": hidden}, path)
    atomic_json(
        folder / "prefix.json", dict(plan=plan, run=note, source=enc.source(), sha256=digest(path))
    )
    return note
