"""Generate matched prompts for the four permutations without changing grouping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile import marker_order as study
from atompile.fetch import digest

from . import paired_queries as engine
from .indexed_fields import write_once

enc, d, p = engine.enc, study.d, study.p
CLI = Path("scripts/workshop/marker_order.py")


def prepare(ck):
    links = study.settings()["sources"]
    job, _, drafts, model, context = engine.trained.inputs(links[str(p.TASKS)], links[str(p.FIT)])
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != context["tokenizer"] or codec.revision != p.REVISION:
        raise ValueError("Different tokenizer")
    return job, model, drafts["test"], codec, context


def encode(codec, draft, encoding, treatment, digits, exhaustive):
    question, markers = study.render(draft, encoding, treatment)
    text = codec.render(question)
    ids = codec.encode(text)
    if len(ids) != p.BASE or len(digits) != 2 or digits[0] == digits[1]:
        raise ValueError("Original question or digits differ")
    for fragment in markers:
        tokens = codec.encode(fragment)
        if len(tokens) != p.STRIDE:
            raise ValueError("Different marker length")
        text += fragment
        ids.extend(tokens)
        if exhaustive and (
            codec.encode(text) != ids
            or any(codec.encode(text + str(k)) != ids + [z] for k, z in enumerate(digits))
        ):
            raise ValueError("Ambiguous next token")
    if len(ids) != p.USED or codec.pad in ids or codec.encode(text) != ids:
        raise ValueError("Changed answer boundary")
    return text, ids + [codec.pad] * (p.WIDTH - p.USED)


def batches(inputs, reverse=False, *, exhaustive=False):
    _, _, drafts, codec, context = inputs
    base = {
        j: (block, plan)
        for j, block, plan in enc.chunks(
            codec, context["tokenizer"], drafts, "test", reverse=reverse
        )
    }
    encoding = p.settings()["encoding"]
    for i in study.query.sequence(study.BLOCKS, reverse):
        part = i % 2
        active = study.ORDERS[i // 2]
        previous, source = base[part]
        if source != context["groups"]["test"][str(part)]:
            raise ValueError("Different original grouping")
        original = previous.description
        digits = original["vocabulary"][6:8]
        plans = [
            encode(codec, draft, encoding, active, digits, exhaustive)
            for draft in drafts[p.sections("test")[part]]
        ]
        texts, rows = zip(*plans, strict=True)
        ids = np.asarray(rows, dtype=np.int64)
        original_markers = previous.ids.numpy()[:, p.BASE : p.USED].reshape(
            study.SIZE, 16, p.STRIDE
        )
        expected = original_markers.copy()
        for role, slots in (("designer", [1, 3, 5]), ("inspector", [7, 9])):
            if study.moved(active, role):
                expected[:, :, slots] = original_markers[:, ::-1, slots]
        if not np.array_equal(ids[:, p.BASE : p.USED].reshape(expected.shape), expected):
            raise ValueError("Reordered token identities disagree with the physical mapping")
        description = {**original, "prompts": d.stamp(texts), "inputs": enc.mark(ids)}
        if (
            len(set(texts)) != study.SIZE
            or not np.array_equal(ids[:, : p.BASE], previous.ids.numpy()[:, : p.BASE])
            or (active == "original") != (original == description)
            or not np.array_equal(ids[:, p.USED :], previous.ids.numpy()[:, p.USED :])
        ):
            raise ValueError("Changed drawings, repeated option list or padding")
        tokens = enc.prefix.Inputs(torch.from_numpy(ids), previous.lengths, description)
        plan = {
            **source,
            "tokens": description,
            "treatment": active,
            "index": i,
            "permutation": study.PIN,
        }
        yield i, tokens, plan


def registry(items):
    if set(items) != set(range(study.BLOCKS)):
        raise ValueError("Incomplete presentation ledger")
    entries = [items[j][1] for j in range(study.BLOCKS)]
    if len({z["tokens"]["inputs"] for z in entries}) != len(entries):
        raise ValueError("Duplicate marker inputs")
    return dict(
        version="marker-inputs-1",
        protocol=study.PIN,
        source=digest(Path(__file__)),
        groups=entries,
        tokens=sum(x["tokens"]["tokens"] for x in entries),
        queries=sum(x["tokens"]["rows"] * x["tokens"]["queries"] for x in entries),
    )


def tokens(ck, reverse, reserve):
    path = study.TOKENS
    if path.is_symlink() or path.exists() != reverse:
        raise ValueError("Create the receipt once, then rebuild to check")
    prepared = prepare(ck)
    result = registry({i: (v, plan) for i, v, plan in batches(prepared, reverse, exhaustive=True)})
    if not reverse:
        engine.run.cache.budget(path.parent, reserve, d.LIMIT)
    write_once(path, d.encode(result), reverse)
    print(path, digest(path), result["tokens"], result["queries"], flush=True)


def setup(ck, models, pin):
    prepared = prepare(ck)
    source, training, _, codec, _ = prepared
    inputs = {i: (v, plan) for i, v, plan in batches(prepared)}
    ticket = d.read(study.TOKENS, pin)
    if ticket != registry(inputs):
        raise ValueError("Different prepared presentations")
    weights = engine.trained.weights(models, training)
    job = dict(
        protocol=study.PIN,
        tokens=pin,
        source=digest(Path(study.__file__)),
        weights={k: v[2] for k, v in weights.items()},
        code={
            **source["code"],
            **engine.sources(),
            __name__: digest(Path(__file__)),
            "script": digest(CLI),
        },
    )
    return job, ticket["groups"], study.PLAYERS, weights, codec, inputs.__getitem__
