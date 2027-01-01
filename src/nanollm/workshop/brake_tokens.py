"""One shared, answer-free GPT-OSS prompt for the two players on each drawing."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from atompile import brake_tasks as tasks
from atompile.fetch import digest
from atompile.inspection_training import mark
from nanollm.posttrain import text

from . import rebuild_fit as common
from . import shim_prefix as prefix

p, d = tasks.p, tasks.d


def encode(codec, draft, encoding, digits, *, exhaustive):
    prompt, markers = p.question(draft, encoding)
    current = codec.render(prompt)
    ids = codec.encode(current)
    if len(ids) != p.BASE or len(digits) != 2 or len(set(digits)) != 2:
        raise ValueError("Different question width or digit encoding")
    positions = []
    for marker in markers:
        seq = codec.encode(marker)
        if len(seq) != p.STRIDE:
            raise ValueError("Different action or opening marker width")
        current += marker
        ids.extend(seq)
        positions.append(len(ids) - 1)
        if exhaustive and (
            codec.encode(current) != ids
            or any(codec.encode(current + str(k)) != ids + [v] for k, v in enumerate(digits))
        ):
            raise ValueError("Next-token ambiguity")
    if codec.encode(current) != ids or len(ids) != p.USED or len(positions) != 16:
        raise ValueError("Changed marker boundary")
    return current, ids + [codec.pad] * (p.WIDTH - p.USED), positions


def batch(codec, rows, cfg, *, exhaustive=False):
    n = len(rows)
    size = n * p.WIDTH * prefix.DEPTH * 2
    if (
        not n
        or n % p.MICRO
        or len(set(rows)) != n
        or size > prefix.LIMIT
        or codec.revision != p.REVISION
        or tuple(prefix.WORDS) != p.VOCAB
        or prefix.WIDTH != p.WIDTH
        or prefix.DEPTH != 2880
    ):
        raise ValueError("Wrong prompt group or model")
    vocab = [codec.single(k) for k in p.VOCAB]
    if len(set(vocab)) != len(vocab):
        raise ValueError("Ambiguous answer tokens")
    records = [
        encode(codec, row, cfg["encoding"], vocab[6:8], exhaustive=exhaustive) for row in rows
    ]
    texts, tokens, positions = zip(*records, strict=True)
    ids = np.array(tokens, np.int64)
    pos = np.array(positions, np.int64)
    if (
        len(set(texts)) != n
        or ids.shape != (n, p.WIDTH)
        or pos.shape != (n, 16)
        or not np.all(pos == np.arange(p.BASE + p.STRIDE - 1, p.USED, p.STRIDE))
        or np.any(ids[:, : p.USED] == codec.pad)
        or np.any(ids[:, p.USED :] != codec.pad)
    ):
        raise ValueError("Unexpected context or padding")
    desc = dict(
        prompts=hashlib.sha256(d.encode(texts)).hexdigest(),
        inputs=mark(ids),
        positions=mark(pos),
        width=p.WIDTH,
        used=p.USED,
        rows=n,
        tokens=p.USED * n,
        vocabulary=vocab,
        queries=p.COLS,
        bytes=size,
    )
    return prefix.Inputs(torch.from_numpy(ids), torch.from_numpy(pos), desc)


def chunks(codec, tokenizer, rows, mode, *, reverse=False, exhaustive=False):
    ranges = p.sections(mode)
    if len(rows) != d.SIZES[mode] or not d.fingerprint(tokenizer):
        raise ValueError("Incomplete contexts or tokenizer digest")
    cfg = p.settings()
    sources = {m.__name__: digest(Path(m.__file__)) for m in (tasks, p, d, text, prefix, common)}
    sources[__name__] = digest(Path(__file__))
    for i in reversed(range(len(ranges))) if reverse else range(len(ranges)):
        part = ranges[i]
        raw = rows[part]
        inputs = batch(codec, raw, cfg, exhaustive=exhaustive)
        note = dict(
            protocol=p.PIN,
            mode=mode,
            part=i,
            drafts=d.stamp(raw),
            microbatch=p.MICRO,
            final_batch=p.GROUP,
            last_batch=len(raw) % p.GROUP or p.GROUP,
            revision=codec.revision,
            tokenizer=tokenizer,
            tokens=inputs.description,
            source=sources,
        )
        yield i, inputs, note


def tokenize(design, ck, *, reverse=False, exhaustive=False):
    drafts = p.design(design)
    codec, tokenizer = common.encoder(ck)
    groups = {}
    for split in reversed(d.PANELS) if reverse else d.PANELS:
        groups[split] = {
            str(i): note
            for i, _, note in chunks(
                codec, tokenizer, drafts[split], split, reverse=reverse, exhaustive=exhaustive
            )
        }
    return dict(
        version="brake-tokens-1",
        protocol=p.PIN,
        design=design,
        groups=groups,
        tokenizer=tokenizer,
        nonpad=p.USED * sum(d.SIZES.values()),
        markers=p.COLS * sum(d.SIZES.values()),
    )
