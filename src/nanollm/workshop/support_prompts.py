"""Five blank decision positions per support menu. Check all 20 legal continuations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile import paired_supports as p
from atompile.fetch import digest
from atompile.inspection_training import mark

from . import rebuild_fit as common
from . import shim_prefix as prefix

WIDTH = 384
USED = 351
AT = (338, 341, 344, 347, 350)
MICRO = 4
LIMIT = 384

PROMPT = """H16 carbon gear with S8. At 1070 pN nm target 20000 to 40000 microdegrees per signed load. Pair mass goes from 122294479 to 121998151 mDa.
Parent twists by axis number, sector pair, plus and minus
0 04 {a[0]:05d} {a[1]:05d}
1 15 {a[2]:05d} {a[3]:05d}
2 26 {a[4]:05d} {a[5]:05d}
3 37 {a[6]:05d} {a[7]:05d}
Each row gives carbon count, angle in degrees, radius and height in tenths of an angstrom, local energy change in ppm.
Five removals and losses
{cuts}
Restorations and gains
{fills}
Choose A to D for the best worst margin, then give each option's weakest axis 0 to 3."""
ASK = (" Pick\n", " A axis=", " B axis=", " C axis=", " D axis=")
OPTIONS = ("ABCD", "0123", "0123", "0123", "0123")


def chain(row):
    if type(row) is not list or len(row) != 5 or any(type(i) is not int for i in row):
        raise ValueError("Expected a carbon path")
    n, b, r, z, g = row
    if not (
        2 <= n <= 10 and 0 <= b < 360 and 0 <= r < 1000 and -500 <= z < 500 and 0 <= g < 100000
    ):
        raise ValueError("Invalid position or gain")
    return f"{n:02d} {b:03d} {r:03d} {z:+04d} {g:05d}"


def question(x, shift):
    if (
        set(x) != {"cuts", "fills", "twists_udeg"}
        or len(x["cuts"]) != 5
        or len(x["fills"]) != 4
        or len(x["twists_udeg"]) != 8
        or any(type(t) is not int or not 0 < t <= 99999 for t in x["twists_udeg"])
    ):
        raise ValueError("The encoder sees only layout and original twist features")
    cuts = "\n".join(chain(v) for v in x["cuts"])
    fills = "\n".join(
        letter + " " + chain(x["fills"][j])
        for letter, j in zip("ABCD", p.sequence(shift), strict=True)
    )
    return PROMPT.format(a=x["twists_udeg"], cuts=cuts, fills=fills)


def encode(codec, prompt, *, exhaustive):
    text = codec.render(prompt)
    ids = codec.encode(text)
    if len(ids) != 337:
        raise ValueError("Changed support header")
    for marker, options, pos in zip(ASK, OPTIONS, AT, strict=True):
        text += marker
        ids.extend(codec.encode(marker))
        if len(ids) != pos + 1 or codec.encode(text) != ids:
            raise ValueError("Changed marker boundary")
        if exhaustive and any(
            codec.encode(text + key) != ids + [codec.single(key)] for key in options
        ):
            raise ValueError("Answer merges with prompt")
    if len(ids) != USED:
        raise ValueError("Different support prompt size")
    return ids + [codec.pad] * (WIDTH - USED)


def batch(codec, rows, *, exhaustive=False):
    names = tuple(prefix.WORDS)
    vocab = [codec.single(q) for q in names]
    n = len(rows) * len(p.SHIFTS)
    size = n * WIDTH * prefix.DEPTH * 2
    if (
        not 0 < n <= LIMIT
        or n % p.BATCH
        or prefix.WIDTH != WIDTH
        or size > prefix.LIMIT
        or names != tuple("ABCDEF01234567")
        or len(set(vocab)) != 14
        or codec.pad in vocab
    ):
        raise ValueError("Changed dimensions or marker vocabulary")
    texts = [question(r["inputs"], s) for r in rows for s in p.SHIFTS]
    if len(set(texts)) != n:
        raise ValueError("Repeated menu")
    ids = np.asarray([encode(codec, t, exhaustive=exhaustive) for t in texts], np.int64)
    loc = np.tile(np.array(AT, np.int64), (n, 1))
    desc = dict(
        prompts=p.stamp(texts),
        inputs=mark(ids),
        positions=mark(loc),
        width=WIDTH,
        used=USED,
        rows=n,
        tokens=n * USED,
        vocabulary=vocab,
        queries=len(AT),
        bytes=size,
    )
    return prefix.Inputs(torch.from_numpy(ids), torch.from_numpy(loc), desc)


def partition(n):
    group = LIMIT // len(p.SHIFTS)
    if type(n) is not int or not 0 < n <= 2 * max(p.CAPS.values()) or n * 4 % p.BATCH:
        raise ValueError("Expected complete pairs")
    return [slice(i, min(n, i + group)) for i in range(0, n, group)]


def source():
    return {
        **{k.__name__: digest(Path(k.__file__)) for k in (p, common, prefix, common.text)},
        __name__: digest(Path(__file__)),
    }


def chunks(codec, sha, rows, mode, *, reverse=False, exhaustive=False):
    if mode not in p.CAPS or any(not r["id"].startswith(mode + "-") for r in rows):
        raise ValueError("Mixed sets")
    parts = partition(len(rows))
    codes = source()
    for j in range(len(parts))[:: -1 if reverse else 1]:
        inputs = batch(codec, rows[parts[j]], exhaustive=exhaustive)
        info = dict(
            protocol=p.PIN,
            mode=mode,
            part=j,
            microbatch=MICRO,
            final_batch=p.BATCH,
            revision=codec.revision,
            tokenizer=sha,
            tokens=inputs.description,
            source=codes,
        )
        yield j, inputs, info


def tokenize(ck, questions, training, *, reverse=False):
    q, _ = p.locked(questions, training)
    codec, tokenizer = common.encoder(ck)
    groups = {}
    for mode in list(p.CAPS)[:: -1 if reverse else 1]:
        rows = q["panels"][mode]
        groups[mode] = {}
        for i, _, info in chunks(codec, tokenizer, rows, mode, reverse=reverse, exhaustive=True):
            groups[mode][str(i)] = info
            print(mode, i, info["tokens"]["rows"], info["tokens"]["inputs"], flush=True)
    return dict(
        version="support-tokens-1",
        protocol=p.PIN,
        questions=questions,
        training=training,
        groups=groups,
    )
