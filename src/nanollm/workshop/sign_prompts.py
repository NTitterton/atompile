"""Eight answer-free markers per signed forecast context."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from atompile import eight_signs as p
from atompile import sign_models as rules
from atompile.fetch import digest
from atompile.inspection_training import mark
from nanollm.posttrain import text

from . import rebuild_fit as common
from . import shim_prefix as prefix

PROMPT = """H16 gear. Pair mass {mass:09d} mDa. Torque {level:04d} pN nm. Separate static tests.
Each signed load must settle without damage, twist 20000 through 40000 millionths of a degree in that direction and recover on release.
Spring estimates in millionths of a degree by signed tooth pair
{forecast}
Answer 1 if the load passes its test, 0 otherwise."""
MARKER = " Q{label} {angle:05d}="
WIDTH = 384
USED = 255
HEIGHT = 8
MICRO = 4
SPLIT = 96


def question(x, shift):
    """The public API accepts exactly these three physical inputs."""
    rules.readouts([dict(inputs=x)])
    v = [(p.LABELS[j], x["estimate_udeg"][j]) for j in p.sequence(shift)]
    forecast = "\n".join(f"{k} {a:05d}" for k, a in v)
    prompt = PROMPT.format(mass=x["mass_mDa"], level=x["nominal_pN_nm"], forecast=forecast)
    return prompt, [MARKER.format(label=k, angle=a) for k, a in v]


def encode(codec, x, shift, digits, *, exhaustive=False):
    prompt, markers = question(x, shift)
    base = codec.render(prompt)
    ids = codec.encode(base)
    if len(ids) != 199 or len(digits) != 2 or len(set(digits)) != 2:
        raise ValueError("Different question or digit encoding")
    prefix_text = base
    positions = []
    for marker in markers:
        seq = codec.encode(marker)
        if len(seq) != 7:
            raise ValueError("Changed signed marker width")
        ids.extend(seq)
        positions.append(len(ids) - 1)
        prefix_text += marker
        if exhaustive and (
            codec.encode(prefix_text) != ids
            or any(
                codec.encode(prefix_text + str(k)) != ids + [tok] for k, tok in enumerate(digits)
            )
        ):
            raise ValueError("Ambiguous next digit")
    if ids != codec.encode(base + "".join(markers)) or len(ids) != USED or len(positions) != HEIGHT:
        raise ValueError("Marker boundary changed")
    return prompt + "".join(markers), ids + [codec.pad] * (WIDTH - USED), positions


def batch(codec, rows, *, exhaustive=False):
    n = len(rows) * len(p.SHIFTS)
    if (
        not n
        or n % p.GROUP
        or tuple(prefix.WORDS) != tuple("ABCDEF01234567")
        or prefix.WIDTH != WIDTH
        or prefix.DEPTH != 2880
        or n * WIDTH * prefix.DEPTH * 2 > prefix.LIMIT
    ):
        raise ValueError("Wrong GPT-OSS dimensions or batch")
    vocab = [codec.single(q) for q in prefix.WORDS]
    if len(set(vocab)) != 14:
        raise ValueError("Ambiguous action vocabulary")
    items = [
        encode(codec, row["inputs"], k, vocab[6:8], exhaustive=exhaustive)
        for row in rows
        for k in p.SHIFTS
    ]
    texts, ids, loc = zip(*items, strict=True)
    tokens = np.array(ids, np.int64)
    pos = np.array(loc, np.int64)
    if len(set(texts)) != len(texts) or not np.all(np.diff(pos, axis=1) == 7):
        raise ValueError("Repeated or misplaced markers")
    desc = dict(
        prompts=sha256(p.encode(list(texts))).hexdigest(),
        inputs=mark(tokens),
        positions=mark(pos),
        width=WIDTH,
        used=USED,
        rows=n,
        tokens=n * USED,
        vocabulary=vocab,
        queries=HEIGHT,
        bytes=n * WIDTH * prefix.DEPTH * 2,
    )
    return prefix.Inputs(torch.from_numpy(tokens), torch.from_numpy(pos), desc)


def partition(mode):
    if mode == "train":
        return (slice(0, p.N),)
    if mode == "test":
        return (slice(0, SPLIT), slice(SPLIT, p.TEST))
    raise ValueError("Unknown split")


def chunks(codec, tokenizer, rows, mode, *, reverse=False, exhaustive=False):
    part = partition(mode)
    if len(rows) != part[-1].stop:
        raise ValueError("Missing prompt inputs")
    sources = {m.__name__: digest(Path(m.__file__)) for m in (p, rules, common, prefix, text)}
    sources[__name__] = digest(Path(__file__))
    for i in reversed(range(len(part))) if reverse else range(len(part)):
        inputs = batch(codec, rows[part[i]], exhaustive=exhaustive)
        info = dict(
            protocol=p.PIN,
            mode=mode,
            part=i,
            microbatch=MICRO,
            final_batch=p.GROUP,
            revision=codec.revision,
            tokenizer=tokenizer,
            tokens=inputs.description,
            source=sources,
        )
        yield i, inputs, info


def tokenize(data, pin, ck, *, reverse=False, exhaustive=False):
    codec, tokenizer = common.encoder(ck)
    tables = {"train": data["training"], "test": data["evaluation"]}
    groups = {}
    for mode in reversed(tables) if reverse else tables:
        groups[mode] = {}
        for i, _, desc in chunks(
            codec, tokenizer, tables[mode], mode, reverse=reverse, exhaustive=exhaustive
        ):
            groups[mode][str(i)] = desc
    return dict(version="sign-tokens-1", protocol=p.PIN, board=pin, groups=groups)
