"""Complete the cut-opening assignments with frozen compact inference."""

from __future__ import annotations

import gzip
from pathlib import Path

import torch

from atompile import partner_choices as q
from atompile.fetch import digest

from . import compact_choices as old
from .indexed_fields import write_once

d, p, s = q.d, q.p, q.s
encoder = old.enc
ROOT = Path("runs/partner-choices")


def rearranged(ids, a):
    """Move just the three offer fields. The inspector's half stays fixed."""
    if ids.ndim != 2 or ids.shape[1] != p.WIDTH or type(a) is not int or not 0 <= a < 16:
        raise ValueError("Expected a complete shuffled prompt and a four-bit assignment")
    out = ids.clone()
    perm = [i ^ a for i in range(p.COLS)]
    blocks = out[:, p.BASE : p.USED].reshape(len(out), p.COLS, p.STRIDE)
    for k in (1, 3, 5):
        blocks[:, :, k] = blocks[:, perm, k]
    return out


def menu(codec, encoding, forms, previous, meta, a, *, exhaustive):
    j = meta["part"]
    if meta["view"] != "shuffled" or j not in (0, 1) or meta["index"] != 2 + j:
        raise ValueError("Expected the original shuffled presentation")
    span = p.sections("test")[j]
    rows = forms[span]
    maps = q.layouts()[a][span]
    digits = previous.description["vocabulary"][6:8]
    items = [
        encoder.original.encode(codec, form, encoding, pair, digits, exhaustive)
        for form, pair in zip(rows, maps, strict=True)
    ]
    texts, codes = zip(*items, strict=True)
    ids = torch.tensor(codes, dtype=torch.long)
    if not torch.equal(rearranged(previous.ids, a), ids) or len(set(texts)) != q.SIZE:
        raise ValueError("Re-encoded prompts disagree with moving the three cut fields")
    if exhaustive:
        encoder.isolate(codec, encoding, rows, maps, ids, digits)
    info = {
        **previous.description,
        "inputs": encoder.enc.mark(ids.numpy()),
        "prompts": d.stamp(texts),
    }
    tokens = encoder.prefix.Inputs(ids, previous.lengths, info)
    entry = {**meta, "tokens": info, "maps": d.stamp(maps), "assignment": a, "index": 2 * a + j}
    return tokens, entry


def tokenize(ck, reverse, reserve):
    cfg = q.settings()
    fit = cfg["sources"][str(s.FIT)]
    prior, model = q.prior.fitted(fit)
    forms = s.fresh(model["plan"]["questions"])
    encoding = p.settings()["encoding"]
    codec, tokenizer = encoder.common.encoder(ck)
    if codec.revision != p.REVISION or model["plan"]["tokenizer"] != tokenizer:
        raise ValueError("Changed tokenizer")
    groups = {}
    for j, batch, entry in encoder.chunks(
        codec, tokenizer, forms, "test", "shuffled", reverse=reverse
    ):
        if entry != prior[2 + j]:
            raise ValueError("Changed starting tokens")
        for a in reversed(range(p.COLS)) if reverse else range(p.COLS):
            _, group = menu(codec, encoding, forms, batch, entry, a, exhaustive=True)
            groups[2 * a + j] = group
        print("encoded", j, len(groups), flush=True)
    receipt = q.inputs([groups[k] for k in range(2 * p.COLS)])
    if q.TOKENS.is_symlink() or q.TOKENS.exists() != reverse:
        raise ValueError("Record once, then rebuild")
    old.cache.budget(q.TOKENS.parent, reserve, d.LIMIT)
    write_once(q.TOKENS, d.encode(receipt), reverse)
    print(q.TOKENS, digest(q.TOKENS), receipt["markers"], flush=True)


def setup(ck, models, doc, anchor):
    prior, _, players, files, codec, make = old.setup(
        ck, models, doc["fit"], anchor["job"]["arithmetic"]
    )
    if d.encode(prior) != d.encode(anchor["job"]) or players != q.old.PLAYERS:
        raise ValueError("Different compact weights, runtime or code")
    forms = s.fresh(doc["plan"])
    encoding = p.settings()["encoding"]

    def context(band):
        job, groups = q.task(doc, anchor, band)
        work = {}
        for i, ref in enumerate(groups):
            a = ref["assignment"]
            batch, meta = make(2 + ref["part"])
            tokens, entry = menu(codec, encoding, forms, batch, meta, a, exhaustive=False)
            if d.encode(entry) != d.encode(ref):
                raise ValueError("Changed cut assignment")
            work[i] = tokens, entry
        return job, groups, players, files, codec, work.__getitem__

    return context


def folder(root, band):
    q.group_indices(band)
    if root.is_symlink():
        raise ValueError("Expected a regular output directory")
    return root / ("part-" + str(band))


def record(root, doc, anchor, verify, reserve):
    if any(path.is_symlink() or path.exists() != verify for path in (q.RAW, q.REPORT)):
        raise ValueError("Write the score tape and report once")
    data, checks = {}, {}
    for i in range(len(q.BANDS)):
        job, groups = q.task(doc, anchor, i)
        raw, check = old.before.engine.collect(folder(root, i), job, groups, q.old.PLAYERS)
        data[str(i)] = raw
        checks[str(i)] = check
    packed = d.encode(data)
    if len(packed) > q.LIMIT:
        raise ValueError("Oversized new readout tape")
    if not verify:
        old.cache.budget(q.RAW.parent, reserve, q.LIMIT + d.LIMIT)
        write_once(q.RAW, gzip.compress(packed, compresslevel=6, mtime=0), False)
    sha = digest(q.RAW)
    if d.read(q.RAW, sha, q.LIMIT, packed=True) != data:
        raise ValueError("Changed pairing tape")
    report = d.encode(q.receipt(doc, anchor, data, checks, sha))
    if len(report) > d.LIMIT:
        raise ValueError("Oversized pairing report")
    write_once(q.REPORT, report, verify)
    print(q.REPORT, digest(q.REPORT), sha, flush=True)
