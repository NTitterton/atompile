"""Set aside the next drawings and check each independently shuffled option token."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile import shuffled_cuts as policy
from atompile.fetch import digest

from . import brake_tokens as enc
from . import cache
from . import three_neighbors as latest
from .indexed_fields import write_once

d, p, task = policy.d, policy.p, policy.task
prefix, common = enc.prefix, enc.common


def draw(verify, reserve):
    cfg = policy.settings()["sources"]
    previous = cfg[str(policy.history.PLAN)]
    pin = cfg[str(policy.r.QUESTIONS)]
    past, blocked = latest.history(pin)
    prior = d.read(policy.history.PLAN, previous)
    if d.encode(policy.history.register(pin, past, blocked)) != d.encode(prior):
        raise ValueError("Previous exclusion set has changed")
    past.update(policy.r.e.cycle(w) for w in policy.history.names(prior))
    record = policy.draw(past, blocked)
    if not verify:
        cache.budget(policy.PLAN.parent, reserve, d.LIMIT)
    write_once(policy.PLAN, d.encode(record), verify)
    print(
        policy.PLAN,
        digest(policy.PLAN),
        record["history"],
        record["rotations"],
        record["rejected"],
        flush=True,
    )


def encode(codec, draft, encoding, pair, digits, exhaustive):
    question, markers = policy.render(draft, encoding, pair)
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


def ordered(original, maps):
    n = len(maps)
    if original.shape != (n, 16, p.STRIDE):
        raise ValueError("Expected 16 full markers per drawing")
    out = original.copy()
    for i, pair in enumerate(maps):
        cuts, openings = policy.validate(pair)
        for axis in (1, 3, 5):
            out[i, :, axis] = original[i, list(cuts), axis]
        for axis in (7, 9):
            out[i, :, axis] = original[i, list(openings), axis]
    return out


def chunks(codec, tokenizer, rows, split, view, *, reverse=False, exhaustive=False):
    maps = policy.orders(split, view)
    encoding = p.settings()["encoding"]
    for j, previous, source in enc.chunks(codec, tokenizer, rows, split, reverse=reverse):
        span = p.sections(split)[j]
        selections = maps[span]
        n = len(selections)
        original = previous.description
        digits = original["vocabulary"][6:8]
        items = [
            encode(codec, q, encoding, pair, digits, exhaustive)
            for q, pair in zip(rows[span], selections, strict=True)
        ]
        texts, codes = zip(*items, strict=True)
        ids = np.asarray(codes, dtype=np.int64)
        reference = previous.ids.numpy().copy()
        markers = reference[:, p.BASE : p.USED].reshape(n, 16, p.STRIDE)
        reference[:, p.BASE : p.USED] = ordered(markers, selections).reshape(n, -1)
        if not np.array_equal(reference, ids) or len(set(texts)) != n:
            raise ValueError("Shuffled option identity or context differs")
        description = {**original, "prompts": d.stamp(texts), "inputs": enc.mark(ids)}
        if (view == "standard") != (original == description):
            raise ValueError("Unexpected prompt identity")
        tokens = prefix.Inputs(torch.from_numpy(ids), previous.lengths, description)
        doc = {
            **source,
            "tokens": description,
            "shuffle": policy.PIN,
            "view": view,
            "maps": d.stamp(selections),
            "index": j if split == "train" else 2 * policy.VIEWS.index(view) + j,
        }
        yield j, tokens, doc


def encode_all(pin, ck, reverse=False, exhaustive=False):
    test = policy.fresh(pin)
    links = policy.settings()["sources"]
    _, drafts, bank = task.locked(links[str(p.TASKS)])
    training = drafts["train"]
    codec, tokenizer = common.encoder(ck)
    earlier = d.read(p.TOKENS, links[str(p.TOKENS)])
    if codec.revision != p.REVISION or earlier["tokenizer"] != tokenizer:
        raise ValueError("Different model or tokenizer")
    panels = [("train", "shuffled", training)] + [("test", view, test) for view in policy.VIEWS]
    groups = {"train": {}, "test": {}}
    for split, view, rows in reversed(panels) if reverse else panels:
        for j, _, entry in chunks(
            codec, tokenizer, rows, split, view, reverse=reverse, exhaustive=exhaustive
        ):
            if split == "train":
                old = earlier["groups"][split][str(j)]
                if (
                    entry["drafts"] != old["drafts"]
                    or entry["tokens"]["positions"] != old["tokens"]["positions"]
                ):
                    raise ValueError("Different training rows or marker boundaries")
            section = groups[split]
            key = str(entry["index"])
            if key in section:
                raise ValueError("Repeated prompt group")
            section[key] = entry
    tokens = [q["tokens"] for panel in groups.values() for q in panel.values()]
    if (
        len({t["inputs"] for t in tokens}) != 11
        or len(tokens) != 11
        or sum(q["rows"] for q in tokens) != 3360
    ):
        raise ValueError("Incomplete prompt set")
    return dict(
        version="shuffled-inputs-1",
        source=digest(Path(__file__)),
        protocol=policy.PIN,
        plan=pin,
        groups=groups,
        tokenizer=tokenizer,
        training=links[str(p.TASKS)],
        payoffs=d.stamp(task.pack(policy.table(bank))),
        rows=sum(z["rows"] for z in tokens),
        tokens=sum(z["tokens"] for z in tokens),
        markers=sum(z["rows"] * z["queries"] for z in tokens),
    )


def record(pin, ck, reverse, reserve):
    path = policy.TOKENS
    if path.is_symlink() or path.exists() != reverse:
        raise ValueError("Write once, then rebuild")
    result = encode_all(pin, ck, reverse, exhaustive=True)
    if not reverse:
        cache.budget(path.parent, reserve, d.LIMIT)
    write_once(path, d.encode(result), reverse)
    print(path, digest(path), result["tokens"], result["markers"], flush=True)
