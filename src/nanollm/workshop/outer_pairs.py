"""Encode matched prompts with the same length and digit boundaries in both views."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from atompile import brake_tasks as tasks
from atompile import outer_pairs as outer
from atompile.fetch import digest
from atompile.inspection_training import mark
from nanollm.posttrain import text

from . import rebuild_fit as common
from . import shim_prefix as prefix

p, d = tasks.p, tasks.d


def encode(codec, draft, encoding, digits, view, *, exhaustive):
    prompt, markers = outer.question(draft, encoding, view)
    current = codec.render(prompt)
    ids = codec.encode(current)
    if len(ids) != outer.BASE or len(digits) != 2 or len(set(digits)) != 2:
        raise ValueError("Different question width or digit encoding")
    positions = []
    for marker in markers:
        seq = codec.encode(marker)
        if len(seq) != outer.STRIDE:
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


def batch(codec, rows, cfg, view, *, exhaustive=False):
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
        encode(codec, row, cfg["encoding"], vocab[6:8], view, exhaustive=exhaustive) for row in rows
    ]
    texts, tokens, positions = zip(*records, strict=True)
    ids = np.array(tokens, np.int64)
    pos = np.array(positions, np.int64)
    if (
        len(set(texts)) != n
        or ids.shape != (n, p.WIDTH)
        or pos.shape != (n, 16)
        or not np.all(pos == np.arange(outer.BASE + outer.STRIDE - 1, p.USED, outer.STRIDE))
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


def chunks(codec, tokenizer, rows, mode, view, *, reverse=False, exhaustive=False):
    if mode not in outer.SPLITS or view not in outer.VIEWS:
        raise ValueError("Unknown split or view")
    ranges = p.sections(mode)
    if len(rows) != d.SIZES[mode] or not d.fingerprint(tokenizer):
        raise ValueError("Incomplete contexts or tokenizer digest")
    cfg = outer.settings()
    sources = {
        m.__name__: digest(Path(m.__file__))
        for m in (outer, outer.reward, tasks, p, d, text, prefix, common)
    }
    sources[__name__] = digest(Path(__file__))
    for i in reversed(range(len(ranges))) if reverse else range(len(ranges)):
        part = ranges[i]
        raw = rows[part]
        inputs = batch(codec, raw, cfg, view, exhaustive=exhaustive)
        note = dict(
            protocol=outer.PIN,
            view=view,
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


def check_pair(masked, visible):
    if (
        masked.shape != visible.shape
        or masked.ndim != 2
        or masked.shape[1] != p.WIDTH
        or not masked.shape[0]
    ):
        raise ValueError("Incorrect paired tensor shape")
    expected = np.zeros(p.WIDTH, dtype=bool)
    for offset in (4, 7):
        expected[outer.BASE + offset : p.USED : outer.STRIDE] = True
    if not np.all((masked != visible) == expected) or np.unique(masked[:, expected]).size != 1:
        raise ValueError("Only the outer digits can change")
    return np.flatnonzero(expected).tolist()


def tokenize(pin, ck, *, reverse=False, exhaustive=True):
    panels = outer.panels(pin)
    codec, tokenizer = common.encoder(ck)
    order = slice(None, None, -1 if reverse else 1)
    groups = {v: {k: {} for k in outer.SPLITS} for v in outer.VIEWS}
    changes = {}
    for split in outer.SPLITS[order]:
        chunks_by_view = [
            chunks(
                codec, tokenizer, panels[split], split, v, reverse=reverse, exhaustive=exhaustive
            )
            for v in outer.VIEWS[order]
        ]
        for pair in zip(*chunks_by_view, strict=True):
            (i, a, masked), (j, b, visible) = pair[order]
            if i != j:
                raise ValueError("Different view order")
            groups["masked"][split][str(i)] = masked
            groups["visible"][split][str(i)] = visible
            changes[f"{split}-{i}"] = check_pair(a.ids.numpy(), b.ids.numpy())
    for split in outer.SPLITS:
        for index, masked in groups["masked"][split].items():
            visible = groups["visible"][split][index]
            left = masked["tokens"]
            right = visible["tokens"]
            if (
                any(left[k] == right[k] for k in ("inputs", "prompts"))
                or left | {k: right[k] for k in ("inputs", "prompts")} != right
                or masked | dict(view="visible", tokens=right) != visible
            ):
                raise ValueError("Unmatched views")
    total = 2 * (p.TRAIN + p.TEST)
    return dict(
        version=outer.VERSION,
        protocol=outer.PIN,
        questions=pin,
        groups=groups,
        changes=changes,
        tokenizer=tokenizer,
        nonpad=p.USED * total,
        markers=p.COLS * total,
    )
